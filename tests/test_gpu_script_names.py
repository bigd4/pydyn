"""Undefined-name check for the scripts the CPU suite never imports.
对 CPU 套件从不导入的脚本做未定义名检查。

The GPU scripts are invisible to everything else: ``py_compile`` cannot see a
NameError inside a function, the CPU suite does not import them, and a GPU job only
finds one after paying for a full sampling run.  Three such defects reached jobs
before this check existed.

**Scope**: the top level of ``tests/gpu_checks`` only; the glob does not recurse.
**范围**：仅 ``tests/gpu_checks`` 顶层；glob 不递归。

**What it covers**: a name that is *loaded* somewhere in the module but never bound
anywhere in it -- not by assignment, import, function or class definition, argument,
``for``/``with``/comprehension target, exception handler, or ``global``/``nonlocal``
declaration.  That is exactly the shape of the failures observed.

**What it does not cover**: it is not a scope analyser.  A name bound in one function
and used in another counts as bound, so an out-of-scope use can slip through; and it
cannot see runtime semantics at all -- a CuPy implicit conversion or a wrong dtype is
outside its reach.  A mature linter (ruff/pyflakes) would do better and is not
installed in the project environment.

GPU 脚本对其他检查手段都是盲区：``py_compile`` 看不见函数体内的 NameError，CPU 套件不导入
它们，GPU 作业要付完一整段采样才发现。在本检查出现之前，已有三个这样的缺陷跑进了作业。

**覆盖**：模块中某处被**读取**、却在模块内任何位置都没有被绑定的名字——赋值、导入、函数或类
定义、参数、``for``/``with``/推导式目标、异常处理器、``global``/``nonlocal`` 声明都算绑定。
这正是观测到的失败形态。

**不覆盖**：它不是作用域分析器。在一个函数里绑定、在另一个函数里使用的名字会被算作已绑定，
因此跨作用域误用可能漏过；它也完全看不到运行期语义——CuPy 隐式转换或 dtype 错误不在其能力
范围内。成熟 linter（ruff/pyflakes）会更好，但项目环境里没有安装。
"""

import ast
import builtins
from pathlib import Path

import pytest

#: Top-level scripts in ``tests/gpu_checks``.  The scan does not recurse, so a
#: script placed in a subdirectory would escape it -- state the scope rather than
#: call it "every script".
#: ``tests/gpu_checks`` 顶层的脚本。扫描不递归，放进子目录的脚本会逃过检查——如实写明
#: 范围，而不是声称"全部脚本"。
SCRIPTS = sorted(Path(__file__).resolve().parent.joinpath("gpu_checks").glob("*.py"))


def _bound_names(tree):
    """Every name the module binds anywhere, by any construct.
    模块中任何构造所绑定的全部名字。
    """
    bound = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound.add(node.name)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            bound.add(node.id)
        elif isinstance(node, ast.arg):
            bound.add(node.arg)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            bound.add(node.name)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                bound.add(alias.asname or alias.name.split(".")[0])
        elif isinstance(node, ast.Global):
            bound.update(node.names)
        elif isinstance(node, ast.Nonlocal):
            bound.update(node.names)
    return bound


def _loaded_names(tree):
    """Every name the module reads.
    模块读取的全部名字。
    """
    return {
        node.id
        for node in ast.walk(tree)
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)
    }


def _undefined(path):
    tree = ast.parse(path.read_text())
    available = _bound_names(tree) | set(dir(builtins)) | {"__file__", "__name__"}
    return sorted(_loaded_names(tree) - available)


@pytest.mark.parametrize("script", SCRIPTS, ids=lambda path: path.name)
def test_no_undefined_names(script):
    """A script that names something it never binds would crash at that line."""
    missing = _undefined(script)
    assert not missing, (
        f"{script.name} loads names it never binds: {missing}. py_compile cannot "
        "see this and a GPU job would find it only after sampling."
    )


def test_the_checker_would_catch_a_real_omission(tmp_path):
    """The checker must fail on the defect it exists for, not just pass."""
    broken = tmp_path / "broken.py"
    broken.write_text(
        "def main():\n"
        "    value = 1\n"
        "    return value + missing_name\n"
    )
    assert _undefined(broken) == ["missing_name"]


def test_the_checker_accepts_handler_and_comprehension_names(tmp_path):
    """Names bound by ``except ... as`` and comprehensions are legitimate."""
    fine = tmp_path / "fine.py"
    fine.write_text(
        "def main():\n"
        "    try:\n"
        "        pass\n"
        "    except ValueError as error:\n"
        "        print(str(error))\n"
        "    return [item * 2 for item in range(3)]\n"
    )
    assert _undefined(fine) == []


def test_every_gpu_script_is_covered():
    """A new script must not silently escape the check."""
    names = {path.name for path in SCRIPTS}
    assert {"pimd_acceptance.py", "pimd_rejudge.py", "pimd_restart_smoke.py"} <= names


def test_gpu_scripts_do_not_pass_copy_to_cupy_asarray():
    """``cp.asarray(x, copy=True)`` does not exist; ``cp.array(x, copy=True)`` does.

    This is not style policing.  Two device jobs were spent discovering it: the call
    raises TypeError only once a GPU is allocated and the first run has already been
    paid for, while a local import would have answered immediately.  The regression keeps
    the sixth occurrence from costing another job.

    这不是风格检查。已经为此花了两次设备作业：该调用只在分配到 GPU 后才抛 TypeError，
    而本地一次导入就能回答。加这条回归，避免第六次再花一个作业。
    """
    import ast
    from pathlib import Path

    root = Path(__file__).resolve().parent / "gpu_checks"
    offenders = []
    for path in root.glob("*.py"):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            if not isinstance(func, ast.Attribute) or func.attr != "asarray":
                continue
            if any(keyword.arg == "copy" for keyword in node.keywords):
                offenders.append(f"{path.name}:{node.lineno}")
    assert not offenders, (
        "cp.asarray does not accept copy=; use cp.array(..., copy=True): "
        + ", ".join(offenders)
    )


def test_gpu_scripts_do_not_np_asarray_device_arrays():
    """Device arrays must be converted explicitly, not with ``np.asarray``.

    Converting with ``np.asarray`` has cost five device jobs in this work: once as
    ``cp.asarray(copy=True)`` and four times as an implicit CuPy-to-NumPy conversion, one
    of those after the helper that fixes it already existed.  A CPU rehearsal cannot catch
    any of them, because on the CPU there is no CuPy object to convert.

    The scan is deliberately narrow.  ``np.asarray`` on a value that is already a NumPy
    array is correct and common -- the criteria helpers do it on series they just read --
    so only attribute chains rooted at the state, an extension, a force packet or an
    ensemble are flagged, because those are the ones that can be device-resident.

    设备数组必须显式转换。用 ``np.asarray`` 在本工作中已浪费五个作业，而 CPU 演练无法发现。
    扫描刻意收窄：对已是 NumPy 的值调用 ``np.asarray`` 是正确的（判据模块就在这么做），因此
    只标记以 state / extension / packet / ensemble 为根的属性链——只有这些可能是设备驻留的。
    """
    import ast
    from pathlib import Path

    # Match on the *attribute* rather than the variable name: a local alias such as ``st``
    # slipped past the previous root-name check, and the whole class of "mv quality into
    # a short name" would keep slipping past it.
    # 按**属性名**匹配而非变量名：局部别名（如 ``st``）曾绕过先前的根名检查，而"给变量起短名"
    # 这一类写法会持续绕过它。
    device_attributes = {
        "volume", "r", "p", "box", "bead_r", "bead_p", "forces", "energy",
        "virial", "kinetic_energy", "kinetic_virial", "centroid_p",
    }
    root = Path(__file__).resolve().parent / "gpu_checks"
    offenders = []
    for path in root.rglob("*.py"):
        # ``test_*.py`` here run on the NumPy backend (they are the CPU-verifiable half of
        # each suite), so ``np.asarray`` is correct in them.  Only the scripts that drive a
        # real device are checked.
        # 这些目录下的 ``test_*.py`` 跑在 NumPy 后端（它们是各套件中 CPU 可验证的一半），
        # 其中 ``np.asarray`` 是正确的。只检查真正驱动设备的脚本。
        if path.name.startswith("test_"):
            continue
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call) or not node.args:
                continue
            func = node.func
            if not (
                isinstance(func, ast.Attribute)
                and func.attr == "asarray"
                and isinstance(func.value, ast.Name)
                and func.value.id == "np"
            ):
                continue
            first = node.args[0]
            # Collect every attribute name anywhere in the expression being converted.
            # 收集被转换表达式中出现的所有属性名。
            attributes = {
                child.attr for child in ast.walk(first)
                if isinstance(child, ast.Attribute)
            }
            if attributes & device_attributes:
                offenders.append(
                    f"{path.relative_to(root)}:{node.lineno} "
                    f"({sorted(attributes & device_attributes)})"
                )
    assert not offenders, (
        "device arrays must go through an explicit host helper, not np.asarray: "
        + ", ".join(offenders)
    )
