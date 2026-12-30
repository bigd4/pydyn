"""Offline CUDA wheel auditing. 核对 wheel 内的实际编译目标。"""
from pathlib import Path
import subprocess
import sys

import pytest

from tools import native_wheel


@pytest.mark.parametrize("arch", ["0", "89;0", ""])
def test_invalid_arch_fails_before_build(tmp_path, arch):
    out = tmp_path / "wheel"
    result = subprocess.run(
        [sys.executable, native_wheel.__file__, "build", out, "--profile", "npt", "--arch", arch],
        capture_output=True, text=True, timeout=15,
    )
    assert result.returncode == 2 and "--arch expects" in result.stderr
    assert not out.exists()


def test_inherited_cubin_and_repeated_translation_units(monkeypatch):
    # A build for 89 with an extra sm_86 -gencode emits both cubins but only 89 PTX.
    listings = {
        "--list-elf": ("ELF file    1: npt.1.sm_86.cubin\n"
                       "ELF file    2: npt.2.sm_89.cubin\n"
                       "ELF file    3: npt.3.sm_86.cubin\n"),
        "--list-ptx": "PTX file    1: npt.1.sm_89.ptx\n",
    }
    monkeypatch.setattr(subprocess, "check_output", lambda cmd, **kw: listings[cmd[1]])
    lib = Path("npt.so")
    with pytest.raises(RuntimeError, match="npt.so.*requested 89.*sm_86"):
        native_wheel.cuda_images(lib, "89")
    assert native_wheel.cuda_images(lib, "86;89") == {
        "cubin": ["sm_86", "sm_89"], "ptx": ["sm_89"],
    }


def test_linked_cubin_without_ptx(monkeypatch):
    listings = {"--list-elf": "ELF file    1: libneighbor.1.sm_89.cubin\n", "--list-ptx": ""}
    monkeypatch.setattr(subprocess, "check_output", lambda cmd, **kw: listings[cmd[1]])
    lib = Path("libneighbor.so")
    assert native_wheel.cuda_images(lib, "89") == {"cubin": ["sm_89"], "ptx": []}
    with pytest.raises(RuntimeError, match="CUDA target mismatch"):
        native_wheel.cuda_images(lib, "86;89")
    listings["--list-ptx"] = "PTX file    1: libneighbor.1.sm_86.ptx\n"
    with pytest.raises(RuntimeError, match="CUDA target mismatch"):
        native_wheel.cuda_images(lib, "86;89")
    with pytest.raises(RuntimeError, match="CUDA target mismatch"):
        native_wheel.cuda_images(lib, "89")
