# PyDyn 用户手册

[English](user_manual.md) | 中文

PyDyn 是一个基于 CuPy/CUDA 的分子动力学与最小化框架，支持原子、
晶胞和自旋自由度。它目前仍属于研究代码风格的项目：示例是最佳起点，
公共 API 也仍在逐步完善。

## 快速开始

先安装与本地 CUDA 运行时匹配的 CuPy 包，然后在仓库根目录以可编辑模式
安装 PyDyn。以 CUDA 12.x 为例：

```bash
pip install cupy-cuda12x
pip install -e .
```

也可以使用对应的可选 extra：

```bash
pip install -e ".[cuda12]"
```

检查环境中只安装了一个 CuPy 包：

```bash
pip freeze | grep -i cupy
python -c "import cupy as cp; print(cp.__version__); print(cp.cuda.runtime.runtimeGetVersion())"
```

需要时构建 CUDA 邻居表扩展：

```bash
python setup.py build_ext --inplace
```

在 CuPy/CUDA 环境正常工作的机器上运行测试套件：

```bash
python -m pytest -q
```

PyDyn 的运行时数组不使用 NumPy 回退方案。模拟状态数组是 CuPy 数组；
仅在 ASE I/O 等边界 API 中才转换为 NumPy。

## 示例导航

示例按功能分组。每个目录都有一个 `run.py` 入口点和一份简短的本地 README。

| 目标 | 示例 | 涉及的功能 |
| --- | --- | --- |
| 原子与晶胞最小化 | [atomic-fire](../examples/minimize/atomic-fire/README.md) | 使用 FIRE 松弛原子位置和晶胞矢量 |
| 仅自旋最小化 | [spin-fire-vse2](../examples/minimize/spin-fire-vse2/README.md) | 使用 FIRE 松弛 VSe2 自旋方向 |
| NVT 动力学 | [nvt-nhc-hotpp-carbon](../examples/dynamics/nvt-nhc-hotpp-carbon/README.md) | 使用 HOTPP 碳模型的 Nose-Hoover 链恒温器 |
| 3D NPT 检查 | [npt-emt-3d-hydro](../examples/dynamics/npt-emt-3d-hydro/README.md) | EMT 分方向 NPT，包括静水压和各向异性模式 |
| 2D 非静水压 NPT | [npt-hotpp-2d-nonhydro-graphite](../examples/dynamics/npt-hotpp-2d-nonhydro-graphite/README.md) | 真空方向固定时石墨面内压力的模拟 |
| 自旋动力学 | [llg-vse2](../examples/spin/llg-vse2/README.md) | 使用随附的 VSe2 磁性模型进行 LLG 自旋动力学模拟 |
| 磁性冒烟测试 | [heisenberg-smoke](../examples/spin/heisenberg-smoke/README.md) | 小型 Heisenberg/LLG 接口检查 |

简短的冒烟测试命令：

```bash
python examples/minimize/atomic-fire/run.py --steps 20
python examples/minimize/spin-fire-vse2/run.py --steps 20
python examples/dynamics/nvt-nhc-hotpp-carbon/run.py --steps 20
python examples/dynamics/npt-emt-3d-hydro/run.py --mode iso --steps 20
python examples/dynamics/npt-hotpp-2d-nonhydro-graphite/run.py --steps 20
python examples/spin/heisenberg-smoke/run.py --L 4 --steps 20
python examples/spin/llg-vse2/run.py 300 --steps 20
```

## 核心概念

### 状态

`State` 在 GPU 上存储原子数据：

- `r`：以 Angstrom 为单位的位置
- `p`：以 `amu * Angstrom / ps` 为单位的动量
- `m`：以 `amu` 为单位的质量
- `box`：以 Angstrom 为单位的晶胞矢量
- `atomic_number`：元素序数
- `pbc`：周期性边界条件标志
- `spin`、`nh_thermostat` 和 `mttk_barostat` 等扩展

通常使用 ASE 构造模拟状态：

```python
from ase.io import read
from pydyn import State

atoms = read("structure.xyz")
state = State().from_atoms(atoms)
```

### 上下文

`SimulationContext` 存储热力学目标和约束。压力和应力输入可使用 `bar`、
`GPa` 或 `eV/A^3`；PyDyn 内部使用 `eV/A^3`。

```python
from pydyn import SimulationContext, TargetStress
from pydyn.constraints import RemoveCOMMomentum

context = SimulationContext(
    target_temp=300.0,
    target_stress=TargetStress.constant({"x": 1.0, "y": -1.0}, unit="GPa"),
    constraints=[RemoveCOMMomentum()],
)
```

解析后的模拟上下文会在应用约束后计算粒子热自由度。这会影响温度和
Nose-Hoover 恒温器质量的计算。

### 力计算

PyDyn 通过 `ForceEvaluator` 路由力属性。单个力模型可以提供所有属性：

```python
from pydyn import ForceEvaluator
from pydyn.forces.emt_force import EMTForceModel

force_evaluator = ForceEvaluator.from_model(EMTForceModel())
```

更高级的设置可以通过 `ForceRegistry` 将不同属性路由至不同的力提供器，
例如由机器学习势提供原子力，由磁性模型提供自旋力矩。规范属性名称位于
[`pydyn/forces/properties.py`](../pydyn/forces/properties.py)。

### 系综

系综将 `State` 推进一个时间步。常用选项包括：

- `VelocityVerlet`：类似 NVE 的原子动力学。
- `NVTNoseHoover`：使用 Nose-Hoover 链恒温器的原子 NVT。
- `MTTKNPT`：对选定晶胞分量进行 LAMMPS 风格的分方向 NPT。
- `SpinLLG`：通过 LLG 进行自旋动力学模拟。

`Simulation` 驱动器负责初始化、步进、时间、步数和观察器通知：

```python
from pydyn import Simulation, SimulationContext, NVTNoseHoover
from pydyn.initializer import MaxwellBoltzmannDistribution

ensemble = NVTNoseHoover(t_tau=0.1, force_evaluator=force_evaluator)
sim = Simulation(
    state=state,
    context=SimulationContext(target_temp=300.0),
    dt=0.001,
    initializer=[MaxwellBoltzmannDistribution(300.0)],
    ensemble=ensemble,
)
sim.run(10000)
sim.finalize()
```

### 最小化

最小化使用自由度适配器而不是系综。请明确选择活跃变量：

- `AtomDOF`：原子位置。
- `CellDOF`：晶胞矢量。
- `SpinDOF`：自旋方向。
- `CompositeDOF`：在一次优化中组合多个适配器。

```python
from pydyn import AtomDOF, CellDOF, CompositeDOF, FIRE, Minimization

dof = CompositeDOF(state, [AtomDOF(state), CellDOF(state)])
optimizer = FIRE(dt_start=0.005, dt_max=0.05)
driver = Minimization(dof, optimizer, force_evaluator, context)
driver.run(max_steps=2000, fmax=0.01)
```

参见 [atomic-fire](../examples/minimize/atomic-fire/README.md) 和
[spin-fire-vse2](../examples/minimize/spin-fire-vse2/README.md)。

## 分方向 NPT

NPT 使用 LAMMPS 风格的分量名称：

- 法向分量：`x`、`y`、`z`
- 剪切分量：`xy`、`xz`、`yz`
- 耦合模式：`none`、`xy`、`xz`、`yz`、`xyz`

未列出的分量保持固定。这对 2D 薄层很重要：让真空方向保持非活跃，
以免真空发生塌缩。

静水压 3D NPT：

```python
from pydyn import BarostatConfig, MTTKNPT, SimulationContext, TargetStress

context = SimulationContext(
    target_temp=300.0,
    target_stress=TargetStress.constant(
        {"x": 1.0, "y": 1.0, "z": 1.0},
        unit="GPa",
    ),
)
ensemble = MTTKNPT(
    t_tau=0.1,
    barostat=BarostatConfig.iso(p_tau=1.0),
    force_evaluator=force_evaluator,
)
```

固定真空方向的 2D 面内 NPT：

```python
context = SimulationContext(
    target_temp=300.0,
    target_stress=TargetStress.constant({"x": 2.0, "y": -2.0}, unit="GPa"),
)
ensemble = MTTKNPT(
    t_tau=0.1,
    barostat=BarostatConfig(("x", "y"), "none", p_tau=0.5),
    force_evaluator=force_evaluator,
)
```

示例：

- [npt-emt-3d-hydro](../examples/dynamics/npt-emt-3d-hydro/README.md)
- [npt-hotpp-2d-nonhydro-graphite](../examples/dynamics/npt-hotpp-2d-nonhydro-graphite/README.md)

对于薄层体系，报告的压力仍按完整的 3D 晶胞体积归一化，其中包括固定的
真空厚度。

## 观察器与输出

观察器接收 `Simulation` 或 `Minimization` 驱动器。

常用观察器：

- `TableLogger`：以制表符分隔的标量日志文件。
- `ConsoleLogger`：将标量日志输出到 stdout。
- `HistoryRecorder`：在内存中记录标量历史，用于诊断和测试。
- `StateValidator`：所选模拟状态字段中出现 NaN 或 Inf 时抛出异常。
- `TrajectoryWriter`：将原子构型追加到 ASE 支持的文件中。
- `CheckpointWriter`：覆盖写入单帧检查点。

示例：

```python
from pydyn import TableLogger, TrajectoryWriter, StateValidator

observers = [
    StateValidator(fields=("r", "p", "box"), interval=1),
    TableLogger(
        "outputs/log.txt",
        {
            "Temp": lambda sim: sim.conditions.get_temperature(sim.state),
            "conserveE": lambda sim: sim.ensemble.get_conserved_energy(
                sim.state, sim.conditions
            ),
        },
        interval=100,
    ),
    TrajectoryWriter("outputs/trajectory.xyz", interval=1000),
]
```

## 单位

PyDyn 内部保持一套统一的单位约定，并在边界处进行转换。

| 物理量 | 内部单位 |
| --- | --- |
| 长度 | Angstrom |
| 时间 | ps |
| 能量 | eV |
| 质量 | amu |
| 动量 | `amu * Angstrom / ps` |
| 力 | `eV / Angstrom` |
| 位力 | eV |
| 压力/应力 | `eV / Angstrom^3` |
| 温度 | K |

方便时，可在输入边界使用 `TargetStress(..., unit="GPa")` 或
`TargetStress(..., unit="bar")`。

## 故障排查

- CUDA 邻居表扩展出现 `ImportError`：运行
  `python setup.py build_ext --inplace`。
- CuPy 找不到 CUDA：只安装一个与本地 CUDA 运行时匹配的 CuPy 软件包，
  例如 CUDA 12.x 使用 `cupy-cuda12x`。PyDyn 在运行时要求使用 CuPy
  数组，不会回退到 NumPy。
- NPT 拒绝某个分量：对应轴必须采用周期性边界条件。对于 `z` 方向非周期的
  2D 薄层，只能使用 `x`、`y` 等面内分量，并可选择使用 `xy`。
- 以不同的恒温器或恒压器配置复用 `State` 可能引发 `ValueError`。
  在开始物理设置不同的模拟之前，请移除或重新创建相应的模拟状态扩展。
