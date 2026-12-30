"""Build from a clean Git revision or audit its installed wheel outside the checkout."""
import argparse
import hashlib
import importlib
from importlib import metadata, util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import sysconfig
from tempfile import TemporaryDirectory
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parents[1]
MODULES = ("pydyn.neighbors.libneighbor", "pydyn.dynamics._native_npt",
           "pydyn.dynamics._native_device")
PROFILES = ("neighbor", "npt", "device")


def revision():
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()

    if Path(git("rev-parse", "--show-toplevel")).resolve() != ROOT:
        raise RuntimeError("Run the audit tool from a PyDyn Git checkout")
    if git("status", "--porcelain", "--", "pydyn", "setup.py", "pyproject.toml",
           "MANIFEST.in", "tools/native_wheel.py"):
        raise RuntimeError("Commit changes to PyDyn and build inputs before auditing")
    return git("rev-parse", "HEAD")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cuda_images(path, arch):
    """Read native code and PTX separately. A PTX image cannot certify a cubin."""
    def targets(option, suffix):
        output = subprocess.check_output(["cuobjdump", option, str(path)], text=True)
        found = set()
        for line in output.splitlines():
            match = re.search(rf"\.(sm_[0-9]+\w*)\.{suffix}$", line.strip())
            if not match:
                raise RuntimeError(f"Unrecognized cuobjdump output for {path.name}: {line!r}")
            found.add(match[1])
        return sorted(found)

    cubin = targets("--list-elf", "cubin")
    ptx = targets("--list-ptx", "ptx")
    expected = {"sm_" + value for value in arch.split(";")}
    if set(cubin) != expected or not expected.issuperset(ptx):
        raise RuntimeError(
            f"CUDA target mismatch for {path.name}: requested {arch}, "
            f"found cubin={cubin}, PTX={ptx}. Check CUDAFLAGS and nvcc options."
        )
    return {"cubin": cubin, "ptx": ptx}


def environment(device):
    packages = ("pip", "setuptools", "wheel", "pybind11", "cmake", "numpy", "scipy", "ase", "torch")
    names = {d.name for d in metadata.distributions() if d.name}
    versions = {name: metadata.version(name) for name in sorted(names)
                if name.lower() in packages or name.lower().startswith(("cupy", "nvidia-"))}
    result = dict(python=sys.version, executable=sys.executable,
                  soabi=sysconfig.get_config_var("SOABI"), dependencies=versions)
    if device:
        import torch
        result["torch"] = dict(version=torch.__version__, cuda=torch.version.cuda,
                               cxx11_abi=torch._C._GLIBCXX_USE_CXX11_ABI)
    return result


def toolchain(cache):
    values = {}
    for line in cache.read_text().splitlines():
        if "=" in line and not line.startswith(("#", "//")):
            key, value = line.split("=", 1)
            values[key.partition(":")[0]] = value
    record = {key: values[key] for key in (
        "Python_EXECUTABLE", "CUDA_ARCHES", "CMAKE_BUILD_TYPE", "CMAKE_GENERATOR",
        "CMAKE_CUDA_FLAGS", "CMAKE_CUDA_FLAGS_RELEASE")}
    for key in ("CMAKE_COMMAND", "CMAKE_CUDA_COMPILER", "CMAKE_CXX_COMPILER", "CMAKE_CUDA_HOST_COMPILER"):
        if values.get(key):
            version = subprocess.check_output([values[key], "--version"], text=True)
            record[key] = {"path": values[key], "version": version.strip()}
    return record


def build(directory, profile, arch):
    commit = revision()
    if directory.exists():
        raise FileExistsError(f"Choose a new wheel output directory: {directory}")
    count = PROFILES.index(profile) + 1
    env = dict(os.environ, CUDA_ARCHES=arch, PYDYN_BUILD_NATIVE_NPT=str(int(count >= 2)),
               PYDYN_WITH_TORCH=str(int(count == 3)))
    suffix = sysconfig.get_config_var("EXT_SUFFIX")
    expected = {name.replace(".", "/") + suffix for name in MODULES[:count]}
    with TemporaryDirectory() as tmp:
        source = Path(tmp)
        # A Git snapshot excludes old object files and in-place extensions.
        archive = subprocess.check_output(["git", "archive", commit], cwd=ROOT)
        subprocess.run(["tar", "-xf", "-"], cwd=source, input=archive, check=True)
        subprocess.run([sys.executable, "-m", "pip", "wheel", ".", "--no-build-isolation",
                        "--no-cache-dir", "--no-deps", "-w", str(source / "dist")],
                       cwd=source, env=env, check=True)
        compilers = {p.stem: toolchain(p) for p in source.glob("build/*/temp*/*.cache")}
        if set(compilers) != set(MODULES[:min(count, 2)]) or any(
                c["Python_EXECUTABLE"] != sys.executable or c["CUDA_ARCHES"] != arch
                for c in compilers.values()):
            raise RuntimeError("CMake inputs differ from the requested interpreter or architectures")
        wheel, = (source / "dist").glob("*.whl")
        with ZipFile(wheel) as z:
            sources = {p.relative_to(source).as_posix() for p in (source / "pydyn").rglob("*.py")}
            if sources != {p for p in z.namelist() if p.startswith("pydyn/") and p.endswith(".py")}:
                raise RuntimeError("Wheel Python modules differ from the source snapshot")
            for name in sources:
                if (source / name).read_bytes() != z.read(name):
                    raise RuntimeError(f"Wheel source mismatch: {name}")
            names = {p for p in z.namelist() if p.endswith((".so", ".pyd"))}
            if names != expected:
                raise RuntimeError(f"Expected {sorted(expected)}, built {sorted(names)}")
            binaries, images = {}, {}
            for name in sorted(names):
                path = Path(z.extract(name, source / "dist"))
                binaries[name] = digest(path)
                images[name] = cuda_images(path, arch)
        # Only publish wheels whose actual targets passed the audit.
        report = dict(revision=commit, profile=profile, wheel=wheel.name, sha256=digest(wheel),
                      requested_arch=arch, cuda_images=images, binaries=binaries,
                      toolchains=compilers, environment=environment(count == 3))
        directory.mkdir(parents=True, exist_ok=False)
        shutil.copyfile(wheel, directory / wheel.name)
    path = directory / "build.json"
    path.write_text(json.dumps(report, indent=2) + "\n")
    print(path)


def verify(directory):
    if not sys.flags.isolated or Path.cwd().is_relative_to(ROOT):
        raise RuntimeError("Run python -I from outside the source checkout")
    report = json.loads((directory / "build.json").read_text())
    if report["revision"] != revision():
        raise RuntimeError("The checkout revision differs from the build")
    wheel, = directory.glob("*.whl")
    if wheel.name != report["wheel"] or digest(wheel) != report["sha256"]:
        raise RuntimeError("Wheel does not match build.json")
    root = Path(sysconfig.get_path("platlib")).resolve() / "pydyn"
    spec = util.find_spec("pydyn")
    if spec is None or not spec.origin or Path(spec.origin).resolve() != root / "__init__.py":
        raise RuntimeError(f"Expected installed PyDyn at {root}, found {spec}")
    with ZipFile(wheel) as z:
        files = {n for n in z.namelist() if n.startswith("pydyn/") and not n.endswith("/")}
        for name in sorted(files):
            installed = root.parent / name
            if not installed.is_file() or installed.read_bytes() != z.read(name):
                raise RuntimeError(f"Missing or stale installed file: {installed}")
    for path in root.rglob("*"):
        if path.suffix in {".py", ".so", ".pyd"} and path.relative_to(root.parent).as_posix() not in files:
            raise RuntimeError(f"Unexpected installed module: {path}")
    count = PROFILES.index(report["profile"]) + 1
    for name in MODULES[count:]:
        if util.find_spec(name) is not None:
            raise RuntimeError(f"Unexpected optional module: {name}")
    from pydyn.neighbors import CudaNeighborList  # Exercise the public import.
    if count >= 2:
        from pydyn.dynamics._native_execution import load_native
        load_native()
    if count == 3:
        from pydyn.dynamics._native_execution import load_device
        load_device()
    loaded = {}
    for name in MODULES[:count]:
        path = Path(importlib.import_module(name).__file__).resolve()
        if path.parent != root / name.split(".")[1]:
            raise RuntimeError(f"Wrong extension root: {path}")
        loaded[path.relative_to(root.parent).as_posix()] = digest(path)
    if loaded != report["binaries"]:
        raise RuntimeError("Loaded native libraries differ from the build")
    arch = report["requested_arch"]
    images = {name: cuda_images(root.parent / name, arch) for name in loaded}
    if images != report["cuda_images"]:
        raise RuntimeError("Installed CUDA images differ from the build")
    print(json.dumps(dict(root=str(root), revision=report["revision"], binaries=loaded,
                          requested_arch=arch, cuda_images=images,
                          environment=environment(count == 3)), indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    make = commands.add_parser("build")
    make.add_argument("--profile", choices=PROFILES, required=True)
    make.add_argument("--arch", required=True, help="CMake CUDA architectures, e.g. 89 or '89;120'")
    for command in (make, commands.add_parser("verify")):
        command.add_argument("directory", type=Path)
    args = parser.parse_args()
    if args.command == "build" and not re.fullmatch(r"[1-9][0-9]+(;[1-9][0-9]+)*", args.arch):
        make.error("--arch expects CUDA compute capabilities such as 89 or '86;89'. "
                   "GPU device indices are invalid.")
    if not shutil.which("cuobjdump"):
        parser.error("Put the CUDA toolkit's cuobjdump on PATH for the wheel audit")
    if args.command == "build":
        build(args.directory.resolve(), args.profile, args.arch)
    else:
        verify(args.directory.resolve())


if __name__ == "__main__":
    main()
