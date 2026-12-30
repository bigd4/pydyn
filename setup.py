"""Build the CUDA neighbor extension and optional prepared execution modules."""
import os
from importlib.machinery import PathFinder
from importlib.util import find_spec
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext


ROOT = Path(__file__).resolve().parent
NEIGHBOR = "pydyn.neighbors.libneighbor"
NPT = "pydyn.dynamics._native_npt"
DEVICE = "pydyn.dynamics._native_device"


def enabled(name, default=False):
    value = os.environ.get(name)
    if value is None:
        return default
    if value.lower() not in {"0", "1", "off", "on", "false", "true"}:
        raise ValueError(f"{name} must be 1/0, ON/OFF or true/false")
    return value.lower() in {"1", "on", "true"}


with_torch = enabled("PYDYN_WITH_TORCH")
with_npt = enabled("PYDYN_BUILD_NATIVE_NPT", default=with_torch)
if with_torch and not with_npt:
    raise ValueError("PYDYN_WITH_TORCH requires PYDYN_BUILD_NATIVE_NPT=1")

targets = [NEIGHBOR]
if with_npt:
    targets.append(NPT)
if with_torch:
    targets.append(DEVICE)


class CMakeBuild(build_ext):
    def run(self):
        if with_torch and find_spec("torch") is None:
            raise RuntimeError(
                "PYDYN_WITH_TORCH requires CUDA Torch in the build interpreter. "
                "Install the build dependencies there and use --no-build-isolation."
            )
        # Editable builds expose the checkout directly. Never delete a user's
        # separately built module or silently keep it in a reduced profile.
        if self.inplace:
            # setuptools otherwise skips copies if an old binary has a newer mtime.
            self.force = True
            for name in (NPT, DEVICE):
                if name in targets:
                    continue
                parent = Path(self.get_ext_fullpath(name)).parent
                spec = PathFinder.find_spec(name, [str(parent)])
                if spec is not None:
                    raise RuntimeError(
                        f"Disabled extension remains in the checkout: {spec.origin}. "
                        "Use a clean checkout or move the old binary aside."
                    )
        super().run()

    def build_extensions(self):
        self._build("pydyn/neighbors", NEIGHBOR)
        if with_npt:
            self._build("pydyn/dynamics/native", *targets[1:])

    def _build(self, source, *names):
        # A CMake cache can retain an old interpreter, compiler or Torch_DIR.
        # Build once per CMake project, including both dynamics targets.
        temp = Path(self.build_temp).resolve()
        temp.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=temp) as work:
            output = Path(work) / "out"
            args = [
                "cmake", "-S", str(ROOT / source), "-B", work,
                f"-DPython_EXECUTABLE={sys.executable}",
                f"-DCMAKE_LIBRARY_OUTPUT_DIRECTORY={output}",
                f"-DCMAKE_LIBRARY_OUTPUT_DIRECTORY_RELEASE={output}",
                "-DCMAKE_BUILD_TYPE=Release",
            ]
            if os.environ.get("CUDA_ARCHES"):
                args.append("-DCUDA_ARCHES=" + os.environ["CUDA_ARCHES"])
            if NPT in names:
                args.append("-DPYDYN_WITH_TORCH=" + ("ON" if with_torch else "OFF"))
            subprocess.check_call(args)
            subprocess.check_call([
                "cmake", "--build", work, "--config", "Release", "--parallel",
                os.environ.get("CMAKE_BUILD_PARALLEL_LEVEL") or "8",
            ])
            # Retain the actual compiler selections for clean-wheel audits.
            shutil.copyfile(Path(work) / "CMakeCache.txt", temp / (names[0] + ".cache"))
            for name in names:
                dest = Path(self.get_ext_fullpath(name))
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(output / dest.name, dest)


setup(
    ext_modules=[Extension(name, sources=[]) for name in targets],
    cmdclass={"build_ext": CMakeBuild},
    # Wheel assembly copies everything under build_lib, including old targets.
    options={"build": {"build_base": "build/" + targets[-1]}},
    zip_safe=False,
)
