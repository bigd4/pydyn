"""Optional extension discovery and installation failures in fresh interpreters.

Use independent package copies so already loaded binaries cannot hide missing
or broken files. 在新进程中区分未安装与无法加载的原生模块。
"""
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig
from textwrap import dedent

import pytest


@pytest.fixture
def package(tmp_path):
    source = Path(__file__).resolve().parents[1] / "pydyn"
    return shutil.copytree(source, tmp_path / "pydyn",
                           ignore=shutil.ignore_patterns("*.so", "*.pyd", "__pycache__"))


def probe(package, code):
    script = """
from pathlib import Path
import pydyn
import sys
assert Path(pydyn.__file__).resolve().parent == Path.cwd() / "pydyn"
import pydyn.dynamics
import pydyn.neighbors
assert "torch" not in sys.modules and "cupy" not in sys.modules
"""
    result = subprocess.run([sys.executable, "-c", script + dedent(code)],
                            capture_output=True, text=True, cwd=package.parent, timeout=120)
    assert result.returncode == 0, result.stdout + result.stderr


def test_absent_extensions_do_not_probe_torch(package):
    probe(package, """
        from pydyn.dynamics._native_execution import load_native, load_device
        assert load_native() is None and load_device() is None
        assert "torch" not in sys.modules
        try:
            from pydyn.neighbors import CudaNeighborList
        except ModuleNotFoundError as exc:
            assert exc.name == "pydyn.neighbors.libneighbor" and "build" in str(exc)
        else:
            raise AssertionError("The explicit CUDA neighbor request must fail")
    """)


@pytest.mark.parametrize("target,request_code", [
    ("neighbors/libneighbor", "from pydyn.neighbors import CudaNeighborList"),
    ("dynamics/_native_npt", "from pydyn.dynamics._native_execution import load_native; load_native()"),
    ("dynamics/_native_device", "from pydyn.dynamics._native_execution import load_device; load_device()"),
])
def test_interrupted_extension_install_reports_path(package, target, request_code):
    # A partial copy is visible to the import system but cannot be loaded.
    path = package / (target + sysconfig.get_config_var("EXT_SUFFIX"))
    path.touch()
    probe(package, f"""
        try:
            {request_code}
        except ImportError as exc:
            assert {str(path)!r} in str(exc) and "Rebuild" in str(exc), exc
            assert isinstance(exc.__cause__, (ImportError, OSError))
        else:
            raise AssertionError("An installed but broken extension was ignored")
    """)
