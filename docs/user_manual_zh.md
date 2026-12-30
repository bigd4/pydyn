# PyDyn 用户手册

PyDyn 支持 Python 3.10 及更高版本，并需要匹配的 CuPy/CUDA 环境。

## Python 前端与 Jupyter 示例

入口见 [Python 前端参考](python_frontend_zh.md) 和 [可执行 notebook](../examples/notebooks/md_frontend.ipynb)。默认 Cu＋EMT 小算例无需私有模型，但仍需要 CUDA／CuPy；可选 NEP＋sampling 路径加载原始模型产物。EMT 用于教学，不作为常驻后端性能算例。

通过 `sim.attach(callback, interval=100)` 注册普通函数；函数接收 `callback(sim)`，在完成步 100、200 等执行，位于 updater 和采样提交之后，按注册顺序调用。不自动调用第 0 步，间隔跨多次 `run()` 累计。请在 `prepare()` 前注册；修改注册表、间隔或回调身份后重新准备。显式间隔让常驻后端运行到下一回调再交给 Python；旧未知 observer 仍保留逐步调用。保存历史使用 `.copy()`／`State.copy()`，外部数值修改后通知缓存。

## 读取原子力、势能和维里

单卡模拟可在初始化后、成功恢复后、完整步之间或 `sim.attach` 回调中读取结果。
每次调用都返回独立、可写的 CuPy 数组。后续积分、替换数组或更换执行计划
都不会改动已保存的值。

```python
sim.initialize()
forces = sim.get_forces()
energy = sim.get_potential_energy()
virial = sim.get_virial()
sim.run(10)
```

三项的形状和单位依次为 `(N, 3)`（eV/Å）、`()`（eV）和 `(3, 3)`（eV）。
请在轨迹所用的设备和流上读取。读取使用当前状态和 `sim.conditions`，
可能再次计算物理模型。外部修改后仍须按原约定通知缓存，并遵守模型的流限制。
读取不会执行初始化器或推进时钟。

每个算子可使用自己的 `ForceEvaluator`。读取时从请求该属性的算子所用的求值器中
选择。若没有算子请求势能或维里，对应的读取方法会考虑求原子力的路径。
有多条适用路径时，通过 `sim.get_forces(route=evaluator)` 传入求值器实例，
或设置 `Simulation(..., default_force_route=evaluator)`。只有一条适用路径时
可自动选择。新增一条适用路径后，下一次读取就可能出现歧义。
路径不明确或未知、属性不可用以及分量名称错误时均报错。
珠子求值器暂不支持此接口。

线性组合可包含力模型和其他线性组合。`ForceEvaluator` 实例不能用作分量或
注册表中的模型。默认返回加权总量。所有分量都须支持所请求的属性，包括零权重分量。
用 `sim.get_forces(component="bias")` 读取直接分量时，不乘本层权重。
若该分量本身是组合，其内部权重仍然生效。三个方法都支持上述两个关键字。
若在步间开关 Python 分量的可选输出，读取或继续运行前须调用
`sim.invalidate_caches()`。只改变可选输出且原模型仍提供积分所需属性时，
可继续使用已准备的计划，在回调中读取后也一样。

`BiasedForceEvaluator(base, bias)` 使用物理求值器当前的属性路由。
若已准备执行计划，改动任何路由（包括 `base` 的路由）后须重新调用 `prepare()` 再读取。
元动力学沉积后读取下一次动量更新所需的沉积前结果包，缓存失效或恢复后也一样。
若几何修改不受支持，或模型没有安全的历史读取方式，则报错。

## 显式加速动力学

构造 `Simulation` 后调用 `sim.prepare()`，可启用实例专属的算子调度和受支持的 NPT、恒温器 CUDA 片段。`sim.prepare(backend="device")` 请求实验性的 resident 算子循环；返回报告区分完整 `resident` 执行、带受检 Python 边界的 `hybrid` 执行和 `fallback`。默认 `auto` 后端保留 prepared Python/CuPy 路径。`sim.prepare(optimize=False)` 清除计划。预热使用独立数组，不会推进已初始化轨迹。

调试时可在 `sim.run(nsteps)` 前调用 `sim.prepare(backend="checked")`。
驱动器按顺序调用原始算子，跳过属性请求前瞻、生成调度代码、算子融合和图捕获。
自定义整步方法只调用一次，内部算法由该方法决定。模型保留选定的求力后端和精确缓存检查。
调用 `sim.prepare(False)` 清除计划后恢复普通执行，普通执行仍可合并属性请求。
从检查点恢复后，如需继续受检执行，请重新选择 `checked`。

device 路径需要可选原生扩展、匹配的 CUDA/Torch 构建、受支持的内置算子和力提供者，以及 FP64 设备数组。普通 NEP 运行不会加载 sampling 包；自定义或不受支持的操作保留受检 Python 路径。解释速度结果前，应检查报告并与普通路径比较完整 MD 步。原生 graph 提交次数不是 kernel 次数；计划和 graph 指针不写入 checkpoint，恢复后应重新 prepare。

算子可各自持有不同的力 evaluator，系综不必统一持有 evaluator。hybrid device 执行保留各算子的路由。完整 resident 执行目前要求恰好一个不同的算子 evaluator；没有或存在多个 evaluator 时，准备报告会明确说明 resident 的回退原因，并继续尝试受支持的 hybrid/Python 路径。

覆盖 `SimulationContext.resolve` 时，`prepare(backend="device")` 会报告
`fallback`。Python 调度使用每步解析出的约束和自由度，因此可以将
`RemoveCOMMomentum` 等投影操作延迟到后续步骤。

两次运行之间增删约束后，请重新准备。Berendsen 温控器会采用新的粒子自由度。
若自定义约束可能在运行中改变自由度，设备准备会报告 `fallback`，
每次温控调用都按当时生效的约束计算自由度。

设备准备会检查内置温度日程在下一步入口的目标值。已有原子 Nosé–Hoover 链保留质量和动量。
PyDyn 在应用新外压之前拒绝已知的耦合时间、链长、自由度或参考温度冲突。例如从 300 K 启动后，直接改为常数 450 K 也会改变
参考温度。若要沿用原链升温，可使用 `LinearRamp(300., 450., 0., 1.)` 等
零时刻仍为 300 K 的调度。该链使用自定义日程时由 Python 调度，在温控调用处
校验。若传播开始后才报错，须从可信状态恢复。

`sim.attach(callback, interval=100)` 在总完成步数 100、200 等调用 `callback(sim)`，不会在第 0 步自动调用。普通、prepared 和 resident 路径使用相同的注册顺序。应在 prepare 前注册回调，修改注册后重新 prepare。受支持的显式间隔允许 resident 路径运行到下一次回调边界。

## 显式运行前准备（实验功能）

Python 组装方式不变。创建 `Simulation` 后，在 `sim.run(nsteps)` 前调用 `report = sim.prepare()`，即可准备实例内算子执行计划及支持的法向 MTTK NPT 动量/位置融合。未调用准备接口时保持通用路径；`sim.prepare(optimize=False)` 清除计划。

可选的原生 NPT 原型将法向配置下的动量/位置、晶胞、第二段动量演化及内置温压控链的子步循环交给 C++/CUDA 执行器。使用 `PYDYN_BUILD_NATIVE_NPT=1 CUDA_ARCHES=80 python -m pip install .` 构建（按 GPU 和工具链选择 `CUDA_ARCHES`），再照常调用 `sim.prepare()`。准备报告标明是否选中原生片段；未构建扩展时保留 CuPy 融合，普通 `run()` 默认路径不变。原生链分派在配对短测中已显示小幅完整步收益；收益依赖算例和设备，继续作为实验功能。这还不是完整的原生 NPT 循环：力计算、邻居、sampling 和回调继续走现有流程。原子动能仍在每个子步使用原有 CuPy 求和；自定义链实现保留 Python 分派。已安装但无法加载的扩展会报告构建/导入错误，不会静默回退。

未初始化的模拟会先执行原有初始化器和初始化回调。除此之外，准备过程不推进时间、不修改物理状态、不提交偏置历史；内核预热使用独立临时数组。返回字典包含 `prepare_seconds`、`optimized` 和 `fallbacks`；回退说明表示该片段不支持优化，不代表跳过物理检查。短轨迹的收益可能不足以抵消准备成本。支持的计划会报告 `Generated fixed operator call sequence`：消除逐节点解释及空请求作用域，保留带检查的 Python 回调边界；超长计划继续解释执行。

准备模式冻结算子顺序、时间系数、时间步长、提供者路由、回调身份、特化配置及状态数组布局。修改这些结构后必须重新 `prepare()`，否则旧计划会报错。坐标、动量、晶胞、力和支持的温压目标值仍为运行时输入，原位几何修改仍接受精确检查。公开 `run()` 在入口检查结构，单独 `step()` 每次检查，不透明回调边界再次检查；测速应优先使用 `run(nsteps)`。

使用 `NVTNoseHoover` 或 `MTTKNPT` 时，可在两次运行之间或已注册的回调中调用
`sim.ensemble.get_conserved_energy(sim.state, sim.conditions)`。读取守恒量后，
有效的执行计划可继续使用，步数和采样历史保持不变。使用 resident NEP 时，
在新几何上首次通过 Python 读取可能会构建邻居表并额外调用一次物理模型。
统计求值次数时，请将这些调用与积分所需的调用分开。修改回调周期或更换邻居表绑定后，
仍需重新调用 `prepare()`。

自定义算子、ensemble 覆盖、剪切控压和不支持的数组保留必要的通用执行。首个融合片段要求内置 NEP/EMT 提供者，可外包内置采样桥；任意 Python 力提供者仍作为带检查的边界。安全检查和采样提交顺序不变。计划不写入 checkpoint：恢复到新模拟后再次调用 `prepare()`。此功能默认关闭，不是任意 Python 自动 JIT，也不保证原生性能。

PyDyn 支持 Python 3.10 及更高版本，并需要匹配的 CuPy/CUDA 环境。

不可变的 `pydyn.dynamics.compiler` pointwise API 可组合受支持的 FP64 状态表达式。[不依赖私有模型的示例](../examples/dynamics/operator-compiler/run.py)展示生成区域并与独立 kernel 比较。力请求、几何发布、归约与未知回调仍是边界；生成区域覆盖率本身不是完整步加速证据。

## 加速 HotPP 简明教程

### 1. 准备环境和模型

需要同一个 Python 环境能导入 CUDA 版 PyTorch、CuPy、ASE、PyDyn 和带
`hotpp.inference.PreparedInference` 的 HotPP。第一次运行会编译并捕获 CUDA Graph，
启动可能需要几分钟；这不是每步 MD 的耗时。

加速接口读取 **eager 模型对象**，例如从已正确恢复训练权重的 `model` 导出：

```python
torch.save(model.cpu().eval(), "model.eager.pt")
```

仅改文件扩展名不能把 `.ckpt` 或 TorchScript 变成 eager 模型。
如果手头只有 `.ckpt`，先用对应训练配置恢复模型并严格加载权重，再导出；不要猜网络参数。
旧 TorchScript 文件继续使用 `MiaoForceModel(neighbor, model_file="model.pt")`。
两种接口对照时必须使用同一权重，不能仅因文件同名就认为模型相同。

### 2. 先运行小体系

在仓库根目录运行；`--structure` 使用 ASE 可读取的结构文件：

```bash
python examples/hotpp_dynamics.py --model model.eager.pt --structure model.xyz \
  --ensemble nve --steps 20 --dt-fs 0.25 --outdir outputs/hotpp-nve
```

默认初温 300 K、随机种子 1234，每运行 5 步暂停 1 秒，以避免持续占用 GPU。
输出 `thermo.csv` 和 `final.xyz`。温度初始化会重新生成动量，不沿用输入速度。
请在已安装兼容 CUDA、PyTorch、CuPy 和 HotPP 的 Python 环境中执行上述命令。
正式运行可设 `--pause 0`，但须先验证模型、
结构和时间步；示例默认值不是所有材料的推荐生产参数。

切换到 NVT 或 NPT：

```bash
python examples/hotpp_dynamics.py --model model.eager.pt --structure model.xyz \
  --ensemble nvt --steps 20 --temperature 300 --t-tau-ps 0.1 --outdir outputs/hotpp-nvt
python examples/hotpp_dynamics.py --model model.eager.pt --structure model.xyz \
  --ensemble npt --steps 20 --temperature 300 --pressure-gpa 0 \
  --t-tau-ps 0.1 --p-tau-ps 1 --outdir outputs/hotpp-npt
```

| 模式 | 积分器 | 加速模型固定输出 |
|---|---|---|
| NVE | `OptimizedVelocityVerlet` | 能量、力 |
| NVT | `NVTNoseHoover` | 能量、力 |
| NPT | `MTTKNPT`，三轴耦合 `xyz` | 能量、力、virial |

### 3. 嵌入自己的脚本

```python
import torch
from pydyn import ForceEvaluator, OptimizedMiaoForceModel, VerletCudaNeighborList
from pydyn.dynamics import OptimizedVelocityVerlet

torch.set_float32_matmul_precision("highest")
model = torch.load("model.eager.pt", map_location="cuda", weights_only=False)
neighbor = VerletCudaNeighborList(state.local.n_owned, 64, float(model.cutoff), skin=0.5)
provider = OptimizedMiaoForceModel(
    neighbor, model, runtime_properties=("potential_energy", "forces", "virial")
)
evaluator = ForceEvaluator.from_model(provider)
ensemble = OptimizedVelocityVerlet(evaluator)  # 仅固定盒子 NVE 快速积分器
```

这里的 `64` 是邻居初始容量提示，不是截断邻居数。`skin` 只影响候选邻居复用，
物理 cutoff 必须与模型一致。必须使用完整有向邻居表；PyDyn 几何保留 FP64。
Graph 的输出属性在构造时固定，NPT 必须提前包含 `virial`。
外部修改位置、盒子或元素后调用 `simulation.invalidate_caches({"local.r", "box", "local.atomic_number"})`，
只列出实际改动字段；不确定时用 `simulation.invalidate_caches()`。
如果要留存历史输出，使用 `.copy()`；不要依赖 Graph 缓冲区在后续调用中保持不变。

### 4. 对自己的模型复核

```bash
python tests/gpu_checks/hotpp_consistency.py --model model.eager.pt \
  --structure small.xyz --output outputs/hotpp-check.json --steps 20 --pause 2
```

该检查限定不超过 256 原子，比较普通接口、编译加速接口和独立 ASE 邻居表＋FP64
原始模型，并逐步比较 NVE/NVT/NPT。若有**同权重、未冻结**的 TorchScript 导出，
加 `--torchscript model.script.pt`，脚本会先逐张量核对权重，再走实际普通部署接口。
不传该选项时，普通接口使用同一 eager 权重，避免混用不同 checkpoint。

这里的使用范围是普通、冻结权重的短程 MiaoNet。电荷条件、长程、自旋等扩展不在此
教程和验证范围内。短轨迹一致性说明加速接入没有引入超出容差的偏差，不能代替
长时间能量漂移、温压分布、结构稳定性或模型本身准确性的检验。

## 原生 GPUMD NEP 接口

`NEPForceModel` 直接调用 GPUMD CUDA 内核，支持普通 NEP3/4/5 及 ZBL 模型。
Linux/WSL 下从外部 GPUMD 源码构建可选库，需要 `nvcc`；`--arch` 应匹配 GPU：

```bash
python tools/build_nep_backend.py --gpumd-source /path/to/GPUMD --arch 89
python examples/nep_nve.py --structure model.xyz --model nep.txt \
  --library build/nep/libpydyn_nep.so --steps 1000
```

```python
from pydyn import NEPForceModel, ForceEvaluator
from pydyn.dynamics import OptimizedVelocityVerlet
model = NEPForceModel("nep.txt", library="build/nep/libpydyn_nep.so", fixed_cell=True)
ensemble = OptimizedVelocityVerlet(ForceEvaluator.from_model(model))
```

也可用 `PYDYN_NEP_LIBRARY` 指定动态库。输出为 GPU 上的总能量（eV）、
`(N,3)` 力（eV/Å）和完整 `(3,3)` virial（eV，等于 `-体积×应力`）。
坐标须为当前设备上的连续 FP64 CuPy 数组，调用须使用 CUDA legacy default stream。
力数组借用原生缓冲区，下次计算会覆盖；保存历史结果时须 `.copy()`。

普通调用现在对完全相同的几何复用完整能量/力/virial，不会因分开请求而重算。
NPT 仅更新变化的元数据，元素不变时不下载、不重新映射。重新运行
`tools/build_nep_backend.py` 构建动态库，可进一步避免变盒时重新上传类型；旧库仍
可使用缓存的主机类型映射。现有采样和 NPT 脚本无需修改。
`publish_fresh_cache=True` 允许普通调用复用 `compute_fresh` 的结果，代价是额外快照。

重建库后，默认 `neighbor_backend="auto"` 选择 PyDyn 的 `VerletCudaNeighborList`；
旧库则回退到 GPUMD 内部搜索。显式 `neighbor_backend="pydyn"` 要求新接口，
`"gpumd"` 保留原生对照。PyDyn 提供有向邻居和周期像位移，GPUMD 保留径向／角向
筛选及描述符、能量和力内核。更新接口后须重新构建动态库。

仅对 `"gpumd"` 路径，`device_box=True` 使当前设备上的连续 FP64 CuPy 盒子、逆矩阵
和小盒子扩展矩阵驻留 GPU。用 `model.uses_device_box` 确认；旧库自动使用主机路径，
也可用 `device_box=False` 显式对照。GPU 验证盒子后仍返回 5 个控制整数（20 字节），
用于错误处理、大小盒分支和邻居网格分配，因此并非无同步后端。仅在改变时传输
PBC 和元素；盒子更新会保守地重建邻居表。

`fixed_cell=True` 表示两次普通 `compute` 调用之间，`compute_fresh` 可假定
元素、盒子和 PBC 不变，以省去元数据同步。NPT 或可变元数据应保持默认 `False`。
外部修改几何后须通知驱动器/积分器。单个模型实例不支持并发调用或多 GPU 分摊。
不支持电荷、自旋、温度依赖 NEP，也不隐式读取 `run.in` 或启用 DFT-D3。
链接的 GPUMD 后端遵循 GPL-3.0-or-later。

旧库可能在工作目录写入 `neighbor.out`；重建后的库禁用该诊断及其邻居计数下载，
仍在引擎创建时打印模型信息。仓库忽略旧诊断文件及整个 `benchmarks/` 验证输出目录。
建议在独立运行目录保存输出。
PyDyn 近邻路径检查坐标和盒子的有限性；原生 GPUMD 路径不扫描坐标。
两条路径均不扫描全部输出的 NaN/Inf，调用方仍须按需检查返回结果。

### 多力场与 sampling 共享近邻

先创建所有组件，再在任何计算或模拟初始化之前收集需求并绑定：

```python
from pydyn.neighbors import SharedNeighborList

# nep = NEPForceModel(..., neighbor_backend="pydyn")
# hotpp 为普通或加速 HotPP 实例
neighbors = SharedNeighborList.bind({"nep": nep, "hotpp": hotpp}, skin=0.3)
# 原有物理力合成和 ForceEvaluator 配置继续使用。
```

其他 NEP、普通／加速 HotPP 实例可作为额外条目加入字典。各组件通过
`neighbor_request()` 声明需求；隐藏内部近邻、没有此约定的后端会明确拒绝。
这个服务只共享近邻，不改变多个物理势的合成规则。其他组件实现相同的需求声明
和近邻接口即可参与；sampling 适配器及示例在独立的 `sampling` 分支开发。

为独立的输入缓冲区估算容量时，可在代表性构型上调用
`demand = neighbors.view("hotpp").edge_demand(state)`。用 `demand.n_edges`
和 `demand.max_neighbors` 读取此视图的总边数与每个中心的最大邻居数，
用 `candidate_edges` 和 `candidate_max_neighbors` 查看共享候选表的相应计数。
传入 `edge_capacity=` 或 `row_capacity=` 可分别检查拟用总容量和单行容量。
不足时会抛出 `ValueError`，列出所需与可用数量。此诊断会同步 GPU，并可能刷新邻居表。
在写入有容量上限的缓冲区前须按实际构型重新检查。手动绑定较宽的视图时，
视图可包含比模型实际使用量更多的边。

模型截断半径不同时，建议使用 `bind`。手动绑定时要核对每个模型实际拿到的
**视图**。例如，截断半径为 2.3 Å 的 HotPP 模型误绑 1.1 Å 的视图，即使主表
覆盖 3.2 Å 或增大 skin，PyDyn 也会在积分前拒绝。请按 `model.neighbor_request()`
重新绑定，该请求已包含 NEP 所需的舍入余量。HotPP 接受更宽的完整邻居表，
并按模型截断半径筛选。两种模型都需要保留不同周期像的有向边，不能使用半表
或采样专用的最小像视图。旧 `CudaNeighborList` 要求每个周期方向的盒高至少为
半径的两倍。HotPP 在范围内可能有多个周期像时可选 `SmallCellNeighborList`。
即使 MD 使用另一个模型，嵌入式 MC 的能量模型也须在 MD 启动前获得足够的邻居覆盖。

服务按最大 cutoff 加 skin 建立完整候选表，同一构型只刷新一次几何，再在 GPU
按各 cutoff 和 full／half 要求筛选；相同需求复用视图及 CSR 转换。
筛选复用主表距离，只压缩一次掩码。重新编译 NEP 动态库后，会直接消费候选 CSR，
整数周期像和行起点保持到下次重建，由 NEP 按原生物理 cutoff 筛选。
只有 NEP 的查询不再逐步生成筛选 CSR 和笛卡尔偏移，其他消费者的视图按需生成；旧库仍兼容。
Verlet 默认变盒策略现为 `"lammps"`：用盒子角点移动量扣减可用 skin，再检查原子位移。
NEP 自动创建的邻居表和 `SharedNeighborList` 均采用这个默认值。需要旧仿射策略时，
使用 `VerletCudaNeighborList(..., cell_policy="deformation")`，或在
`SharedNeighborList.bind(components, cell_policy="deformation")` 中显式指定。
小盒子多周期像或混合 PBC 在变盒时仍采用仿射安全界。这里采用的是 LAMMPS 重建规则，
CUDA cell-list 搜索及显式周期像接口仍为 PyDyn 实现，并非移植整个 LAMMPS 邻居模块。
“一次”指同一构型共享，整个轨迹仍按 Verlet 安全条件重建。变盒、坐标包裹、PBC、
原子数／顺序和元素变化均须校验。返回数组按只读约定使用，每个轨迹独占服务；
sampling 自身的几何和容量限制仍保留，不能静默截断或合并不同周期像。

PyDyn Verlet 仅在盒子改变时读取到主机，用于验证和形变安全界；GPU 上的 PBC
仍须下载。精确 GPU 缓存比较与合并的邻居安全检查仍检测原位修改。
NEP 外部求值入口本身不再需要主机盒子。筛选、快照及原生格式转换
仍有开销，共享不保证比 GPUMD 更快。cutoff 相差很大时最大候选表会占更多内存，
应以实际任务短跑决定统一共享还是分组共享。

[English](user_manual.md) | 中文

geometry-only、无约束和无 hook 的运行可使用
[HotPP 快速 NVE 示例](../examples/hotpp_optimized_nve.py)。NVT/NPT 应使用标准系综；
需要压力时应在 HotPP runtime 属性中包括 virial。

PyDyn 是一个基于 CuPy/CUDA 的动力学、Monte Carlo 与最小化框架，支持原子、
晶胞和自旋自由度。它目前仍属于研究代码风格的项目：示例是最佳起点，
公共 API 也仍在逐步完善。

### 邻居列表默认重建策略

`SharedNeighborList` 和 `VerletCudaNeighborList` 的默认 `cell_policy` 已从
`"deformation"` 改为 `"lammps"`。足够大的全周期晶胞使用晶胞角点运动的 skin
判据；非周期晶胞使用笛卡尔位移。小晶胞、多镜像和混合周期条件保留仿射安全
回退。需要原有策略时，请显式传入 `cell_policy="deformation"`。重建时固定原子
winding，整晶胞运动仍会触发安全检查。

### 原生执行的回退和失败

普通 NVE/NVT 的 resident 路径不要求设置压力目标。压力图仅支持经过验证的
CuPy 13.6.0 FP64 LU 接口；其他版本、未知接口或开启 linalg 错误检查时保留
经检查的 Python/CuPy 路径。该限制不影响普通 MD 的使用。

只有驱动器在预检时拒绝配置，并能确定尚未修改状态或抽取随机数，才可在同一实例上
修正后重试。PIMD MTK 的珠数组尚未填充且初始化器
列表为空时，可向 `sim.initializer` 追加 `RingPolymerInitializer()` 后重试，指定了
`trajectory_seed` 时同样适用。独立 MC 首次漏设温度时，补上 `mc.context.target_temp`
即可重试 `initialize()`、`step()` 或 `run(1)`。

一旦调用了 MD 初始化器或 MC 采样器，启动失败就会锁定实例，即使步数仍为零。
例如，NVE 中的 `MaxwellBoltzmannDistribution()` 和上下文都未指定温度时，
初始化器会在抽取动量前报错。此时请补上温度并新建模拟。

传播开始后，如果力计算、更新或
历史提交失败，`step_count` 和 `time` 保留在上一个完成步。如果提交后观察、日志、
延迟校验或保存失败，计数和时间包含已提交的当前步。两类失败都会锁定模拟。
这一规则适用所有执行路径，也适用于没有钩子的模拟。数组和历史可能已经改变。

常驻执行在分段中途失败时，使用 `sim.step_count` 和 `sim.time` 诊断已完成的进度。
静态偏置在 Python 端的结果和 `bias.runtime.last_step` 可能仍停在上一段成功返回时。
恢复时只使用已成功发布的检查点。

修复原因后，请新建模拟并从上一次成功保存的检查点恢复。没有可用检查点时，
请从原始输入重新开始。失败的实例拒绝 `run`、`step`、`prepare`（包括
`prepare(False)`）和保存。每个已注册的 `on_error(sim, error)` 只接收一次原始异常。

## 动力学导入入口

动力学驱动器、初始化器和系综统一从 `pydyn.dynamics` 导入，与
`pydyn.mc`、`pydyn.minimize` 并列：

```python
from pydyn import State, SimulationContext
from pydyn.dynamics import Simulation, VelocityVerlet, MaxwellBoltzmannDistribution
```

这是一次破坏性的导入路径变更。已有脚本应按下表更新：

| 原导入 | 新导入 |
| --- | --- |
| `from pydyn.simulation import Simulation` | `from pydyn.dynamics import Simulation` |
| `from pydyn.initializer import MaxwellBoltzmannDistribution` | `from pydyn.dynamics import MaxwellBoltzmannDistribution` |
| `from pydyn.ensembles.verlet import VelocityVerlet` | `from pydyn.dynamics import VelocityVerlet` |
| `from pydyn import Simulation, BarostatConfig` | `from pydyn.dynamics import Simulation, BarostatConfig` |

旧模块和顶层动力学类导出已删除，不提供兼容转发。原来的全部
`pydyn.ensembles.*` 实现模块迁入 `pydyn.dynamics.ensembles.*`；
类名和参数保持不变。`State`、`SimulationContext`、`ForceEvaluator`
等共享对象沿用原有导入方式。

## 自定义 MD 更新器与钩子

将 `update(state, conditions, completed_step)` 改为 `update(state, candidate)`，
将 `after_step(sim)` 改为 `after_step(sim, candidate)`。二者接收同一个
`pydyn.dynamics.StepCandidate`。`candidate.step` 和 `candidate.time` 给出本步
拟提交的步数和时间（ps）。`candidate.conditions` 保存传播时使用的目标值，
`candidate.conditions_clock` 给出传播起点的 `(step, time)`。

例如 `dt=0.001` ps 时，第 10 步的候选时钟为 `(10, 0.010)`，条件时钟为
`(9, 0.009)`。全部更新和历史提交成功前，公开进度保持在第 9 步。要在第 10 步
提交后写出结果，可使用可选的 `on_output(sim)` 钩子，或用 `sim.attach` 注册
观察器。启动时的操作仍放在 `on_initialize(sim)` 中。

## 缓存与外部状态修改

标准系综会自动合并同一结构、同一 provider 的后续属性请求；结构或实际依赖
变化后重新计算，动量变化不使纯几何势失效。自定义 updater 应从 `update()` 返回
本次持久修改的字段，如 `{"r"}` 或 `{"spin.spins"}`；没有修改时返回空集合，
未声明则保守刷新。内置 MC updater 自动报告接受 move 的修改。

在模拟之外直接修改数组后，请在下一步前通知相关缓存。
`{"local.r"}` 和短标签 `{"r"}` 都表示坐标发生了变化。

```python
sim.state.local.r[0, 0] += 0.01
sim.invalidate_caches({"local.r"})
# 不确定修改范围或改变未纳入缓存键的模型参数时：
sim.invalidate_caches()
```

频繁在快速 MD 步后读取势能时，可在构造 `OptimizedMiaoForceModel` 或
`DPA4CForceModel` 时设置 `publish_fresh_cache=True`，让普通读取复用已验证输出。
默认关闭，以免纯 MD 每步支付快照复制和校验成本。HotPP 可复用 runtime 已包含的
能量；DPA4C 的 fresh 请求必须包含 `POTENTIAL_ENERGY` 才能复用该能量。
仅请求力后再读未缓存的能量仍会补算。自定义 op 的声明契约见开发者手册。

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

### 原生扩展构建选项

使用 Python 3.10 及以上版本及其开发头文件、兼容的 C++17 编译器、nvcc
和支持目标 GPU 的驱动。默认安装编译 `libneighbor`。构建环境需要
CMake 3.20+、setuptools 61+、wheel 和 pybind11 2.11+。从干净的源码目录
选择一种构建方式。以下 Linux 示例针对 sm_89，请按硬件和工具链设置 `CUDA_ARCHES`。

```bash
# 默认近邻扩展
CUDA_ARCHES=89 python -m pip install .
# 增加原生 NPT
CUDA_ARCHES=89 PYDYN_BUILD_NATIVE_NPT=1 python -m pip install .
# 使用当前环境的 CUDA Torch，同时构建 NPT 和常驻执行器
python -m pip install "setuptools>=61" wheel "cmake>=3.20" "pybind11>=2.11"
CUDA_ARCHES=89 PYDYN_WITH_TORCH=ON python -m pip install --no-build-isolation .
```

最后一种方式需提前装好兼容的 CUDA Torch。常驻执行器不支持 CPU 版 Torch、
与 Torch 的 CUDA 主次版本不同的工具链、显式禁用 NPT，也不支持跨 Torch
版本或 C++ ABI 复用二进制。只满足基础依赖中的 Torch 最低版本无法保证
LibTorch 兼容。重新构建后启动新解释器。比较 wheel 时请在源码树外
[核对安装结果](../TESTING.md#verify-an-installed-wheel)。两条审计命令都需要在
`PATH` 中找到 `cuobjdump`。请传入计算能力，例如 `--arch 89` 或
`--arch '86;89'`。若继承的编译选项引入额外架构，审计会拒绝该 wheel。
NEP 计算另需单独构建桥接库。

缺少 `_native_npt` 时，符合条件的 NPT 步保留 CuPy 融合；缺少
`_native_device` 时，显式请求 device 会在适用时采用混合执行或报告回退。
以 `sim.prepare()` 的报告为准。显式使用 `CudaNeighborList` 需要
`libneighbor`。所需二进制已安装却加载失败时，请在当前环境重新构建。
比较性能前请确认实际执行路径一致。

可编辑安装时将上述命令的 `.` 换成 `-e .`。已安装构建依赖时，也可以用相同
的环境变量在源码目录原地重编译。先移走打算停用的旧扩展，或使用干净的源码目录。
默认配置的重编译命令如下。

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
| 定长自旋 MC 论文基准 | [mc-heisenberg-spirit-paper](../examples/spin/mc-heisenberg-spirit-paper/README.md) | 与 Spirit 论文公布的多尺寸 Heisenberg MC 结果比较 |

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

### 执行范围

`Simulation`、`MonteCarlo` 和 `Minimization` 都接受仅限关键字的参数
`execution_scope="single_gpu"`。这是默认值，也是目前唯一支持的值。
已有单卡脚本无需修改。若传入 `"partitioned"` 或未知范围，构造器会在修改轨迹前
拒绝该配置。让多张 GPU 可见不会合并独立任务，也不会建立通信。

直接步进、连续运行和恢复检查点时，只读属性 `driver.execution_scope` 均保持不变。
在 MD 中，无论选择哪种后端或是否发生回退，`sim.prepare()["execution_scope"]`
都报告相同的范围。用 `sim.prepare(optimize=False)` 清除计划时也会保留并报告该值。

自定义组件也必须支持单卡上的完整体系，无需单独声明执行范围。
准备 MD 计划后如更改观察器注册或力模型路由，请先重新调用 `sim.prepare()` 再继续运行。

### 状态

通过 `state.local` 读写当前 GPU 拥有的原子数据。晶胞 `state.box`（Å）、
周期标志 `state.pbc` 以及自旋和热浴等扩展仍属于 `State`。

**迁移脚本。** 读取已移除的顶层属性或向其赋值都会引发 `AttributeError`。
请同时更新回调和自定义算子。

| 已移除的 `State` 顶层属性 | 当前访问方式 | 含义 |
| --- | --- | --- |
| `r` | `state.local.r` | 位置，单位为 Å |
| `p` | `state.local.p` | 动量，单位为 amu·Å/ps |
| `m` | `state.local.m` | 质量，单位为 amu |
| `atomic_number` | `state.local.atomic_number` | 原子序数 |
| `N` | `state.local.n_owned` | 原子数组和邻居表的行数 |
| `N` | `state.n_global` | 全体系归一化使用的原子总数 |

两个计数均为只读，在单卡上相等。为模型分配缓冲区时，使用模型自身的中心数和输入槽数。
构造器关键字保持不变，例如 `State(r=r, p=p, m=m, atomic_number=z)`。
[驱动器检查点](#保存与续跑完整任务)也保留原字段名。

**自定义扩展更名。** `State.register_extension()` 检查实际注册名的首段
（`name=` 优先于 `descriptor`）。`atom`、`system` 和 `local` 是保留命名空间，
带点的名称如 `atom.anchor` 也受此限制。发生冲突时，注册接口在修改状态前
抛出 `ValueError` 并提示更名。若牵引点扩展原名为 `atom`，可改用 `tip` 注册，
并同步更新扩展查询、力模型依赖、算子声明和缓存失效调用。
用 `tip.position` 表示牵引点位置，`atom.position` 仍表示 `state.local.r`。
详见[弹簧示例](developer_manual_zh.md#状态扩展)。

**保存快照。** 同一驱动器中的 `sim.state` 对象保持不变。借用的 `state.local`、
数组和切片仅在本次回调或本次公开访问期间有效。每次进入回调，以及每次
`run()`、`step()`、`prepare()`、清除计划、恢复存档、替换数组或重新绑定后，
都要重新获取这些视图。`backend="auto"` 也遵循此规则。存储变化后，旧的 CuPy
或 DLPack 视图可能仍可读。以下回调在视图有效时复制第一个原子的位置。

```python
history = []

def record_first_atom(sim):
    history.append((sim.step_count, sim.state.local.r[0].copy()))

sim.attach(record_first_atom, interval=100)
```

使用 `state.copy()` 获得状态及其扩展的独立副本。
在两次运行之间编辑坐标后，调用 `sim.invalidate_caches({"local.r"})`。

若将同一个自旋扩展同时注册为 `spin` 和 `moments`，执行
`branch = state.copy()` 后，副本拥有独立的扩展。副本中接受的自旋更新
同时反映在 `branch.spin` 和 `branch.moments` 上，原状态的自旋保持不变。
数值相同的两个独立扩展在复制后仍相互独立。如需按原时钟和采样器历史
续跑，请使用驱动器检查点。

通常使用 ASE 构造模拟状态：

```python
from ase.io import read
from pydyn import State

atoms = read("structure.xyz")
state = State().from_atoms(atoms)
```

`State.from_atoms()` 默认按 ASE 单位读取原子动量并转换为 amu·Å/ps
（`momentum_units="ase"`）。ASE 结构没有动量时，导入后的原子动量为零。
原先在导入后手动将 ASE 动量换算为 PyDyn 单位的脚本，请移除这一步。
若旧脚本已将 PyDyn 单位的动量数值写入 ASE 对象，可用
`State().from_atoms(atoms, momentum_units="pydyn")` 原样读入。

`state.volume` 为 `abs(det(state.box))`，单位为 Angstrom³，返回零维 CuPy
数组（未设置盒时为 `0.0`）。具体邻居表后端仍可能要求右手、非奇异晶胞。

`SpinExtension.magnetic_moment` 保留历史名称，返回**无量纲归一化磁化矢量**
`sum(spins) / sum(magnitude)`，不是以 Bohr 磁子为单位的总磁矩，也不是单位方向。
总磁矩大小为零时返回零矢量，未填充自旋时返回 `None`。若需要总磁矩，使用
`cp.sum(state.spin.spins, axis=0)`。定长自旋表示对不超过 `0.01` Bohr 磁子的
输入磁矩将方向和大小倒数置零，但在归一化分母中保留其输入大小。ASE 输入须在
`atoms.info["spin"]` 中提供磁矩矢量。

`SpinMTTKNPT.get_spin_temperature` 与 `SpinExtension.get_spin_temperature`
使用同一方向矢量估计式，分母接近零时返回零。对于只依赖方向的 Heisenberg 模型，
仅改变磁矩大小不会缩放这一诊断温度。

#### 导入时选择晶格基

NumPy 或 CuPy 晶胞可直接传给 `transform_cell_basis(box, pbc, *, reduce_cell=False, right_handed=False)`。从 ASE 导入时，`State.from_atoms` 接受相同选项，默认返回状态。两个选项彼此独立，默认均关闭，保留输入基矢的顺序和朝向。

- `reduce_cell=True` 保留手性。三根基矢均周期时做 Niggli 约化。两根周期时，在这两根基矢张成的平面内做 Gauss 约化，保留非周期基矢及其槽位。只有一根或没有周期基矢时保留输入基。
- `right_handed=True` 将满秩左手胞转换为右手胞。三根输入基矢不张成三维空间时抛出 `ValueError`。已经约化的立方盒也可能是左手胞，控压器要求行列式为正时可开启此选项。

下面的倾斜薄膜沿第一、三根基矢周期，中间一行指向真空方向。两个选项都在实验室坐标系中换基，保留粒子笛卡尔位置（含晶胞外的原子）和动量，并保留输入的 ASE `Atoms` 对象。

```python
import numpy as np
from ase import Atoms
from pydyn import State

slab = Atoms("Si2", positions=[[0, 0, 0], [9, 1.5, 4.5]],
             cell=[[4, 0, 2], [-6, -2, 12], [7, 3, 4]],
             pbc=[True, False, True])
state, U = State().from_atoms(
    slab, reduce_cell=True, right_handed=True, return_transform=True,
)
np.testing.assert_allclose(state.box.get(), U @ slab.cell.array)
np.testing.assert_array_equal(state.box.get()[1], slab.cell.array[1])
```

`return_transform=True` 一并返回状态和总整数换基矩阵 `U`，后者是主机上的 NumPy 数组。按行存储基矢时，`H_new = U @ H_old` 且 `abs(det(U)) = 1`。分数坐标行向量按 `s_old = s_new @ U` 映回原表示，周期映像的整数行向量也使用同一公式。复制状态、恢复检查点、创建或推进模拟均直接使用保存的晶胞。请按导入后的晶格基设置分方向的控压参数。

直接用数组创建状态时，先对晶胞换基。函数返回独立的 `float64` 晶胞数组和 `int64` 矩阵 `U`。输入为 NumPy 晶胞时，两者均为 NumPy 数组。输入为 CuPy 晶胞时，两者均为 CuPy 数组，且位于输入晶胞所在的设备。PBC 可用一个标志设置全部三行，也可按行分别指定。下面用笛卡尔坐标直接创建同一个薄膜体系。

```python
import cupy as cp
from pydyn import State, transform_cell_basis

box = cp.array([[4., 0., 2.], [-6., -2., 12.], [7., 3., 4.]])
pbc = cp.array([True, False, True])
new_box, U = transform_cell_basis(box, pbc, reduce_cell=True, right_handed=True)
r = cp.array([[0., 0., 0.], [9., 1.5, 4.5]])
state = State(r=r, p=cp.zeros_like(r), m=cp.full(2, 28.085),
              atomic_number=cp.array([14, 14]), box=new_box, pbc=pbc)
cp.testing.assert_allclose(state.box, U @ box)
```

三维约化需要匹配的 ASE 和 NumPy 版本。ASE 3.20.0 和 3.20.1 的 Niggli 实现使用了自 NumPy 1.24 起移除的 `np.int`。已验证的组合包括 ASE 3.20.0 与 NumPy 1.23.5，以及 ASE 3.25.0 与 NumPy 2.2.6。

### 界面 DMI 与冻结 eager SOC 场

`InterfacialDMIForceModel` 接收有向半键 `bonds` 和可选整数镜像 `images`，
r_ij = r_j-r_i + image @ box。二选一提供极矢量 `normals`（3 或 M×3），
或轴矢量 `d_vectors`（M×3，eV）。默认 J=0.001 eV、D0=0.00055 eV，
D_ij=D0*(单位法向 × rhat_ij)。每条镜像键只出现一次；反向时镜像和 D 都取反。
不同周期镜像不会合并。连接关系显式给出，不做截断搜索。由法向计算的 D 随当前
坐标/晶胞更新；结构法向变化时，调用方同步更新 `normals`，原位修改会使缓存失效。
O(3) 变换中坐标/法向为极矢量，自旋/D/磁场为轴矢量。

`EagerSOCMiaoForceModel(neighbors, loaded_model, cutoff=3.0)` 接收已加载
state_dict 的 eager HOTPP SOC 模型并独立复制。对于使用 `torch.save(model, path)`
保存的可信 eager 模型，可用
`EagerSOCMiaoForceModel(neighbors, model_file=path, cutoff=3.0)`。
两个入口均冻结自有的 CUDA FP32 模型，保留输入磁矩梯度。模块缺少 cutoff
元数据时显式传原始输入 cutoff，近邻须为覆盖它的完整有向列表。适配器仅保留严格位于模型截断内的边，并保留范围内的不同周期镜像。
每次请求使用新的输入字典和计算图，保持原模型的特征定义。
它请求 `magnetic_forces`，即完整 F_m=-∂E/∂m；不使用 HOTPP 的方向导数输出。

两个接口均给出 MAGNETIC_ENERGY（eV）、MAGNETIC_FORCES（eV/μB）和
SPIN_TORQUES=固定名义磁矩*F_m（eV）；eager 接口另提供总 POTENTIAL_ENERGY。
这些接口用于自旋求场，耦合原子 MD 需要另行路由原子力。SIB 内部已有磁矩倒数和
交叉积。可选布尔 `magnetic_mask` 必须匹配名义磁矩 >0.01 μB 的位点；非磁性 marker
要求名义磁矩和方向严格为零，保留全部几何信息。

SIB 中间态允许方向数组非单位化，m=固定名义磁矩*vector；两个接口和
`SpinExtension.copy()` 都不重新单位化。DMI 在球外按双线性公式延拓，eager 路径
按原 HOTPP 在该原始 m 处的能量求导，两者的球外行为可能不同。

在 TorchScript 的 `MiaoForceModel(..., spin=True)` 接口中，`SPIN_TORQUES` 请求
方向导数。显式请求 `MAGNETIC_FORCES` 得到原始磁矩的完整负梯度，先请求方向或几何
导数也适用。启用自旋的 TorchScript 调用关闭 JIT 优化，以保证梯度完整。

[使用示例](../examples/spin/dmi-soc-sib/README.md) 对两条路径采用同一 SIB，
dt=0.001 ps、alpha=0.1、T=0 K，仅运行 4 步。状态/积分和输出 FP64，模型 FP32，
关闭 autocast。Tesla 单位 B=F_m/μB_eV_per_T；SPIN_TORQUES 的单位是 eV。
`python -m tools.validate_spin_fields --help` 给出外部模型工厂和 ASE full 标签入口，
分别检查解析标签、原始 FP32 模型、独立 ASE/FP64 对照、拟合误差及少量 SIB 步。
入口不训练、不运行生产轨迹。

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

新模型推荐继承 `ForceModel`，该基类保留 `self.state` 用于存放输入快照。
普通求值也可使用实现了 `compute()` 并提供 `results` 字典的普通 Python 对象。
若外部修改需要清理私有结果缓存，请实现 `invalidate_results()`。没有此方法时，
`sim.invalidate_caches()` 只清空模型的 `results`，保留其他字段，例如
`self.state` 中的电子态标签。

更高级的设置可以通过 `ForceRegistry` 将不同属性路由至不同的力提供器，
例如由机器学习势提供原子力，由磁性模型提供自旋力矩。规范属性名称位于
[`pydyn/forces/properties.py`](../pydyn/forces/properties.py)。

`LinearCombinationForceModel` 和 `ForceRegistry` 现在都拒绝将
`ForceEvaluator` 及其子类的实例用作提供器。此限制适用于
组合分量、`default_model`（包括重新赋值）、`mapping` 的值、`register()`、
`ForceRegistry.from_model()` 和 `ForceEvaluator.from_model()`。
各算子仍可使用自己的求值器。`BiasedForceEvaluator(base, bias)` 和
`BeadForceEvaluator` 的第一个参数仍可传入物理力求值器。

按名称请求属性时，显式注册的模型优先于默认模型。若希望一次计算多个属性，
请为这些属性注册同一个实例。两个实例即使比较相等，也会分别接收计算请求和
缓存失效通知。若在准备执行后更改了注册关系，请重新调用 `sim.prepare()`。

`ForceEvaluator.compute()` 和 `compute_fresh()` 返回借用结果。需要长期保留的
数组请在下次求值、修改输入或使缓存失效前复制。可以在同一次请求中直接向 A 取力，
再从包含 A 的组合取能量。若自行接入 A，请确保组合再次调用 A 求能量时，
先前返回的力仍然有效。把其他物理量写入仍在使用的力缓冲区可能悄悄改变结果。
详见[提供器约定](developer_manual_zh.md#力属性协议)。

HotPP 模型文件必须来自可信来源：优化加载器通过
`torch.load(weights_only=False)` 反序列化 Python 对象。校验和只能确认文件身份，
不能使不可信模型变得安全。

`HeisenbergForceModel` 默认使用 Python 原子对循环搜索邻居，工作量为 O(N²)，
并伴随 GPU 标量同步，适合小型冒烟测试。更大体系可传入 `VerletCudaNeighborList`；
需要显式枚举周期镜像的小晶胞可使用 `SmallCellNeighborList`，并遵守各后端的几何限制。

### 系综

系综将 `State` 推进一个时间步。常用选项包括：

- `VelocityVerlet`：类似 NVE 的原子动力学。
- `NVTNoseHoover`：使用 Nose-Hoover 链恒温器的原子 NVT。
- `MTTKNPT`：对选定晶胞分量进行 LAMMPS 风格的分方向 NPT。
- `MTTKNPH`：经典 MTK 控压，活塞由 Nosé–Hoover 链调温，粒子温度自由演化。
- `SpinLLG`：通过 LLG 进行自旋动力学模拟。

`Simulation` 驱动器负责初始化、步进、时间、步数和观察器通知：

```python
from pydyn import SimulationContext
from pydyn.dynamics import Simulation, NVTNoseHoover, MaxwellBoltzmannDistribution

ensemble = NVTNoseHoover(t_tau=0.1, force_evaluator=force_evaluator)
sim = Simulation(
    state=state,
    context=SimulationContext(target_temp=300.0),
    dt=0.001,
    initializer=[MaxwellBoltzmannDistribution(300.0)],
    ensemble=ensemble,
    execution_scope="single_gpu",
)
sim.run(10000)
sim.finalize()
```

`MaxwellBoltzmannDistribution` 要求有限且严格为正的温度；只有
`target_temp=None` 才回退到上下文温度。零、负值、非有限值、布尔值和字符串会在
修改动量前被拒绝。初始化器将全部 `3N` 个动量分量重标定到动能 `1.5 N kB T`，
随后由 `Simulation` 应用约束。对 `RemoveCOMMomentum`，单次投影后的温度
不保证恰好等于目标值，但系综平均符合目标。在投影前直接改用减少后的自由度会降低
平均温度。

`NVTBerendsen` 要求有限且为正的 `t_tau` 和目标温度。每步动量缩放限制在
`[0.9, 1.1]` 内；在开平方前限制缩放因子的平方，使强降温步也不会因负根号产生 NaN。

若要重放一条新轨迹，请在模拟设备上于初始化前调用 `cp.random.seed(seed)`，
并使用相同软件及启动抽样顺序。原子动量初始化使用 CuPy 全局随机流。每个 SIB
算子从全局流抽取第一份噪声和一个种子，随后用自己的生成器抽取 LLG 热噪声。
完整检查点会恢复该生成器。在所有噪声均取自全局流的旧版本中，同一种子可能产生不同轨迹。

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

`MTTKNPT` 和 `SpinMTTKNPT` 要求晶胞为右手系，且 `det(state.box)` 有限并严格大于零。
交换边长 8 Å 的立方晶胞的两行后，行列式为 −512 Å³，物理体积为 512 Å³。
初始化、公开 `run()` 或直接调用 `step()` 遇到这种晶胞时均抛出 `ValueError`，
沿用已有活塞续算时也会检查。

NPT 的应力分量采用实验室笛卡尔坐标系，名称沿用 LAMMPS 的写法。

- 法向分量：`x`、`y`、`z`
- 剪切分量：`xy`、`xz`、`yz`
- 耦合模式：`none`、`xy`、`xz`、`yz`、`xyz`

经典 `MTTKNPT` 和 `MTTKNPH` 的活塞热浴按独立的晶胞运动计数。仅启用 `x`、`y`、`z`
三个法向分量时，`couple="xy"` 有**两个**活塞自由度。x、y 两个方向共用一个相对伸缩速率，
z 可以独立伸缩。对相同的三个轴，`couple="none"` 有三个自由度，`couple="xyz"` 有一个。
每启用一个剪切分量，再增加一个自由度。作为对照，LAMMPS 22 Jul 2025 Update 4 的活塞热浴
在上述三维 `couple xy` 配置下计为三个自由度。[LAMMPS 实现](https://github.com/lammps/lammps/blob/stable_22Jul2025_update4/src/fix_nh.cpp#L1857-L1876)

`couple="xy"` 要求每一步的 x、y 目标压力相同，两轴测得的瞬时压力可以不同。
如果自定义调度在运行中首次给出不同的目标压力，PyDyn 会在推进该步前抛出
`ValueError`。时钟、粒子和活塞都停在上一个已完成的时间步。
要给 x、y 设定独立的目标压力，请使用 `couple="none"`。

在 NPT 或 NPH 的两步之间，可调用 `update_target_stress` 修改指定分量。
例如，薄膜的 x、y 独立控压，目标分别为 1 GPa 和 −0.5 GPa。
下面的设置使 x 在接下来的 0.1 ps 内从 1 GPa 线性升至 5 GPa。

```python
from pydyn import LinearRamp

ramp = LinearRamp(1.0, 5.0, sim.time, sim.time + 0.1)
sim.context.update_target_stress({"x": ramp}, unit="GPa")
```

更新从下一步起生效，y 的目标仍为 −0.5 GPa。如果 y 原先也有斜坡，它会按原来的模拟时钟继续。
`unit` 仅用于本次传入的分量。若设置了 `couple="xy"`，可传入
`{"x": ramp, "y": ramp}` 让两条耦合轴一起加载。

赋值 `sim.context.target_stress = TargetStress({"x": 1.0, "y": 1.0}, unit="GPa")`
会替换整组目标，此时应写全所有受控分量。若有缺失，程序会在下一步改写状态前抛出
`ValueError`。新的静压以该步开始时的晶胞为参考。
粒子动量、活塞动量和热浴链都从当前状态继续演化。仅更改未控 z 分量的目标时，原控压阶段延续。
换压时若释放了原有 `auto` 或 `device` 计划，模拟会用普通步进继续。
显式选择的 `checked` 计划会按新压力阶段重建。若设置目标后立即调用
`sim.prepare(backend="device")`，会先用当前晶胞绑定新外压，再准备设备执行，时钟仍停在步与步之间。

仅把 0.3 GPa 改写为 3000 bar 会沿用原有外功参考。用等价压力新建驱动，也可以接续复制的 `State`。
NPT 和 NPH 都按受控分量比较静压。换算成 eV/Å³ 后，从已保存值最多走两个浮点间隔即可到达的新值
视为相同，相邻两个双精度数之间为一个间隔。超过容差时，运行中的驱动开始新的控压阶段，
新建驱动则在写入状态副本前抛出 `ValueError`。

三维薄膜只沿 x、y 控压时，晶胞高度固定。经典 NPT 和 NPH 的活塞都只对 x、y 动量
施加 MTK 修正。原子可以在原子间作用力下沿 z 运动，NPT 的粒子恒温器也会调节 z 动量。
在相同的薄膜设置下，LAMMPS 22 Jul 2025 Update 4 的 `fix npt` 和 `fix nph` 使用
`mtk yes` 时，活塞会修正三个方向的速度，因此两种引擎的面外速度可有不同的演化。
[LAMMPS 速度更新](https://github.com/lammps/lammps/blob/stable_22Jul2025_update4/src/fix_nh.cpp#L1938-L1962)

静水压 3D NPT：

```python
from pydyn import SimulationContext, TargetStress
from pydyn.dynamics import BarostatConfig, MTTKNPT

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

对于薄层体系，报告的压力仍按包含真空区域的完整三维晶胞体积归一化。

## 经典 NPH

`MTTKNPH` 施加外应力，粒子温度自由演化。下例沿用 `state` 中的初始动量，
对三向周期的右手晶胞施加 +1 GPa。NPH 使用 `state` 中保存的晶胞。若 ASE 输入是
左手胞，可在 `State.from_atoms` 中指定 `right_handed=True`。单独约化会保留手性。
300 K 参考温度用于确定活塞质量和热浴链质量，
粒子可以从静止开始。

```python
from pydyn import SimulationContext, TargetStress
from pydyn.dynamics import BarostatConfig, MTTKNPH, Simulation

context = SimulationContext(
    target_temp=300.0,
    target_stress=TargetStress.constant(dict.fromkeys("xyz", 1.0), unit="GPa"),
)
ensemble = MTTKNPH(BarostatConfig.iso(p_tau=1.0), force_evaluator)
sim = Simulation(state, context, dt=0.0005, initializer=[], ensemble=ensemble)
sim.run(1)
enthalpy_eV = ensemble.get_conserved_energy(sim.state, sim.conditions)
```

对于在实验室 `xy` 平面内周期的薄膜，使用
`BarostatConfig(("x", "y"), "xy", p_tau=1.0)`，并指定相同的 `x` 和 `y` 目标压力。
PBC 标志按晶胞行排列。晶格行依次沿 `x, y, z` 时，PBC 为 `(True, True, False)`。
同一晶胞按 `y, z, x` 排列时，PBC 为 `(True, False, True)`。两种表示使用相同的
压力设置。两个面内方向按相同比例伸缩，沿薄膜法向测量的晶胞高度保持固定。

新活塞需要有限且严格为正的参考温度。活塞保存静态外功所用的参考晶胞和目标应力。
使用相同控压设置从 NPH 切换到经典 NPT 时，将 `sim.state.copy()` 传给新的 `Simulation`，
NPT 会沿用副本中的活塞及其热浴链。若将 `couple="xy"` 改为 `couple="xz"`，即使三轴控压下
两者都有两个自由度，驱动仍会在写入状态副本前抛出 `ValueError`。
如果旧版 NPT 在这种部分耦合配置下按三个模式推进，也须新建活塞。
新驱动原样接续复制的活塞时，会核对受控压力使用静态目标还是时间调度；
对于静态目标，还会核对各受控分量的数值。若与已保存的绑定不符，
会在初始化写入副本前抛出 `ValueError`。若要使用新活塞，复制状态，在副本上执行
`state_copy.remove_extension("mttk_barostat")`，再创建新模拟。
NPH 可以在初始化时创建活塞。如果在已初始化的模拟中移除活塞，
下一步会在步前钩子或算子更新粒子和晶胞之前报错。

默认 NPT 和 NPH 的活塞 Nosé–Hoover 链均为三节。从 NPT 复制状态切换到 NPH 时，
链长匹配即可沿用已演化的链。若来源 NPT 使用二节或四节链，默认 NPH 会在初始化
写入状态前抛出 `ValueError`。

所有受控分量的目标应力和活塞温度均为静态时，`get_conserved_energy` 返回以 eV 计的扩展焓，
外功从参考晶胞起算。比较焓漂移时，分别以各静压阶段的初始焓为基准。
对仅控制 x、y 的薄膜，省略 z 目标、给 z 常数或给 z 斜坡，轨迹和
扩展焓均相同。受控分量的应力或活塞温度随调度改变时，此方法返回 `None`。

## 固定晶胞路径积分分子动力学

`PIMDNVE` 用于环聚合物哈密顿动力学，`PIMDNVT` 用 PILE-L 控温。两者都通过
`Simulation` 运行。下面仅传入一个根种子，在周期性铜晶胞中以 300 K 初始化四个珠子，
并读出质心维里动能和逐珠平均势能，单位均为 eV。

```python
from ase.build import bulk
from pydyn import (
    EMTForceModel, FORCES, ForceEvaluator, POTENTIAL_ENERGY,
    RingPolymerExtension, SimulationContext, State, VIRIAL,
)
from pydyn.dynamics import BeadForceEvaluator, PIMDNVT, RingPolymerInitializer, Simulation

state = State().from_atoms(bulk("Cu", cubic=True))
state.register_extension(RingPolymerExtension(P=4))
forces = BeadForceEvaluator(
    ForceEvaluator.from_model(EMTForceModel()), (FORCES, POTENTIAL_ENERGY, VIRIAL)
)
ensemble = PIMDNVT(forces, tau=0.1, kind="cayley")
sim = Simulation(
    state, SimulationContext(target_temp=300.0), dt=0.00025,
    initializer=[RingPolymerInitializer()],
    ensemble=ensemble, trajectory_seed=2026,
)
sim.run(4)
values = ensemble.get_estimators(state, sim.conditions)
print(values["K_cv"], values["PE"])
```

运行 NVE 时改用 `PIMDNVE(forces, kind="cayley")`，保留目标温度以确定环上弹簧的频率。
默认的 `kind="exact"` 对简正模做解析谐振传播。Cayley 对内部模做一次整步旋转。
只有一个珠子时弹簧消失，NVE 退化为速度 Verlet。NVT 的 `tau` 是质心阻尼时间，
单位为 ps。

可选的非负整数 `trajectory_seed` 为环聚合物初始化和实际启用的 PILE-L 热浴分别派生随机流。
要复现轨迹，用相同的输入、根种子和数组后端重新构建各组件。初始化器显式传入的 `rng`，
或热浴显式传入的 `seed` 或 `rng`，优先于该组件的派生种子。在 CUDA 默认配置下，
初始化器从 CuPy 全局流抽样，每个 PILE-L 算子从该流抽取自己生成器的种子，
之后由该生成器抽样。使用相同种子时，轨迹可能与逐次使用全局流的旧版本不同。

珠坐标和动量的形状均为 `(P, state.local.n_owned, 3)`。同一原子的各珠应处于共同的展开周期像中。
`state.local.r` 和 `state.local.p` 是珠坐标和动量的算术平均。初始化器根据给定温度抽取内部模和动量。
`Thermal(sim).kinetic_energy` 给出物理动能估计量，`Thermal(sim).centroid_kinetic_energy`
给出质心动量的瞬时动能。请针对所关心的观测量检查珠数和步长收敛。
完整的估计量还包括 `K_prim`、`K_vir`、`V_spring`、`p_prim`、`p_cv` 和
`stress_cv`。压力与应力的单位均为 GPa，要求晶胞体积为正。

启用 `RemoveCOMMomentum` 时，两种压力估计量均给出质心系的机械压力。单珠时，
`p_cv` 逐帧等于用该帧动量和力计算的经典维里压力。原始估计量 `p_prim` 从全体系的
压力中扣除一份 `kB*T/V`，与珠数无关，其中 `T` 为目标温度。两种估计量的正则平均
相同，逐帧涨落可以不同。对于平移不变的有限周期体系，若要求包含质心自由平移的
状态方程压力，应在该平均值上加回 `kB*T/V`。

标量路径在每个珠子上求物理势，支持批量求值的模型可以合并多个独立的珠图。即使常规
邻居安全检查关闭或间隔较长，每个珠子仍会按自身几何检查候选邻居表。非自旋 HotPP TorchScript 模型可通过
`MiaoForceModel` 的 `bead_batch_size` 选择每批珠数（默认 1），使用完整的有向邻居表和
可接收多个独立图的原子序数模型。`bead_batch_max_edges` 可限制每次前向传播的有向边数。

原子轨迹帧记录
质心。续跑完整珠状态请使用[完整检查点](#保存与续跑完整任务)。

### 固定盒质心伞形采样

用 `CentroidBiasBeadEvaluator` 包装物理 `BeadForceEvaluator`，再将其传给 `PIMDNVT`。
包装层对每个原子的连续珠坐标取平均，在该质心构型上求值一个静态谐和窗口。窗口中心为 `target`，
强度为 `kappa`，有效偏置能为 `U_bias = V = 0.5*kappa*(CV-target)**2`。环哈密顿量增加
`P*V`，每个珠子都受到同一个笛卡尔偏置力 `-grad(V)`。通用包装层和笛卡尔 `HarmonicUmbrella`
无需 Torch 即可运行。`MolecularCount` 与 `CoordinationRestraint` 在 CPU 上用 eager Torch 求值。

示例中的 `MolecularCount` 按当前质心重建有向邻居表，沿晶胞的周期轴选取最近像。每个原子的
配位数 `n_i` 是其邻居的三次开关权重之和。开关在 `d0` 到 `dmax` 之间从 1 降到 0，两个距离的单位均为 Å。
CV 为 `sum_i w(n_i)`，其中高斯平滑区间权重为
`w(n) = 0.5*(erf((n-lower)/(sqrt(2)*width)) - erf((n-upper)/(sqrt(2)*width)))`，
默认 `lower=0.8`、`upper=1.2`、`width=0.2*(upper-lower)`。
CV 和 `target` 均为无量纲计数，`kappa` 以 eV/计数² 表示。
`normalize=True` 输出每个原子的平均权重，此时窗口参数的尺度也会改变。

通过 `sim.attach` 注册 `ColvarLogger`，间隔按已完成的步数计。`PE` 是逐珠物理势能的平均值，单位为 eV。
当物理求值器提供势能和维里时，`ensemble.get_estimators(state, sim.conditions)` 单独返回
`U_bias` 和 `CV`。可像日志记录器一样，用 `biased.last_evaluation(sim.state)` 直接读取同一已求值帧的
标量，无需求力。PLUMED 风格 COLVAR 中，`time` 用 ps，`cnb` 为无量纲计数，`umb.bias` 用 kJ/mol。
PyDyn 内部能量用 eV。

运行[单窗口 H₂ 示例](../examples/dynamics/pimd-coordination-umbrella/README.md)设置窗口中心、强度和记录间隔。
用 `--kappa` 输入 eV/计数²，或用 `--sigma` 输入计数宽度并按 `kappa = kB*T/sigma**2` 换算。
`PIMDMTKNPT` 和 `PIMDMTKNPH` 会在推进前拒绝质心伞形偏置。每个窗口使用新建的模拟和 COLVAR 文件。
BZP、变胞伞形、动态偏置和多窗口分析留待后续支持。受支持的固定盒伞形采样
可用[完整检查点](#保存与续跑完整任务)续跑。

## 变胞路径积分分子动力学

`PIMDMTKNPT` 用 PILE-L 给珠子控温，用带 Nosé–Hoover 链的 MTK 活塞控制晶胞。逐珠求力器须提供力、势能和维里。下例对四珠铜晶胞施加 1 GPa 静水压力。两个阻尼时间和积分步长的单位均为 ps。

```python
from ase.build import bulk
from pydyn import (
    EMTForceModel, FORCES, ForceEvaluator, POTENTIAL_ENERGY, RingPolymerExtension,
    SimulationContext, State, TargetStress, VIRIAL,
)
from pydyn.dynamics import (
    BarostatConfig, BeadForceEvaluator, PIMDMTKNPT, RingPolymerInitializer, Simulation,
)

state = State().from_atoms(bulk("Cu", cubic=True))
state.register_extension(RingPolymerExtension(P=4))
forces = BeadForceEvaluator(
    ForceEvaluator.from_model(EMTForceModel()), (FORCES, POTENTIAL_ENERGY, VIRIAL)
)
pressure = TargetStress.constant({"x": 1.0, "y": 1.0, "z": 1.0}, unit="GPa")
ensemble = PIMDMTKNPT(forces, BarostatConfig.iso(p_tau=1.0),
                      tau_t=0.1, kind="cayley")
sim = Simulation(
    state, SimulationContext(target_temp=300.0, target_stress=pressure), dt=0.00025,
    initializer=[RingPolymerInitializer()],
    ensemble=ensemble, trajectory_seed=2026,
)
sim.run(4)
print(ensemble.get_pressure(state, sim.conditions), float(state.volume))  # GPa, Å³
```

压力以压缩为正。活塞使用质心维里应力，`get_pressure` 返回该张量的迹除以三，单位为 GPa。晶胞形变作用于各原子环的质心，内部模按物理力、环上弹簧和 PILE-L 演化。由于未记录 PILE-L 的交换热量，`get_conserved_energy` 返回 `None`。

对 xy 平面周期的薄膜，可用 `BarostatConfig(("x", "y"), couple="xy", p_tau=1.0)`，并为 x、y 设置相等的目标压力。如需施加面内剪切，在受控分量和目标应力中都加入 `"xy"`。薄膜应力用包含真空层的三维总体积归一化。晶胞必须为右手系，周期晶格矢量须张成所有受控的笛卡尔轴。此系综要求粒子动量无约束。

每个受控分量的惯量为 `P * N * kB * T_ref * p_tau**2`，其中 `P` 为珠数，`N` 为原子数，`T_ref` 为物理参考温度（K）。已初始化的环给出 `T_ref` 时使用该值，否则取热浴的初始参考温度。运行中更改热浴目标温度会保留该惯量。在内存中的 `State.copy()` 上切换经典与环聚合物控压时，应从副本移除已有的 `mttk_barostat` 扩展，以初始化新的活塞。

只注册 `RingPolymerExtension(P=4)` 时，请在 `sim.initializer` 中加入 `RingPolymerInitializer`。如果初始化器列表为空，预检查提示缺少珠数组，可补上初始化器，在同一个模拟对象上再次调用 `sim.initialize()`。珠坐标和珠动量已填好的状态可以直接启动。在副本上保留活塞并重新采样时，采样温度须与活塞绑定的参考温度相同。初始化器优先使用显式设置的 `target_temp`，省略时取当前热浴目标温度。

### 等焓控压

`PIMDMTKNPH` 沿用 MTK 晶胞传播和 Nosé–Hoover 活塞链，珠动量在没有 PILE-L 的情况下演化。
目标温度决定环上弹簧的频率和活塞热浴。可选默认的 `kind="exact"` 或 `kind="cayley"`。
沿用上文四珠铜算例从初始状态到定义 `pressure` 的部分，即可启动下例的 NPH 模拟。
在 NVE 和 MTK NPH 中，根种子只用于环聚合物初始化。

```python
from pydyn.dynamics import PIMDMTKNPH

ensemble = PIMDMTKNPH(forces, BarostatConfig.iso(p_tau=1.0), kind="cayley")
sim = Simulation(
    state, SimulationContext(target_temp=300.0, target_stress=pressure), dt=0.00025,
    initializer=[RingPolymerInitializer()],
    ensemble=ensemble, trajectory_seed=2026,
)
sim.run(4)
print(ensemble.get_conserved_energy(sim.state, sim.conditions))  # eV
```

目标温度和受控应力恒定时，扩展焓等于环聚合物哈密顿量除以珠数，再加活塞动能、活塞链能量和
相对于参考晶胞的外功。目标温度或任一受控轴的应力随时间变化时，`get_conserved_energy`
返回 `None`。只有未受控轴的目标随时间变化时，仍可读取扩展焓。BZP 控压留待后续支持。
PIMD NPT/NPH 续跑请使用[完整检查点](#保存与续跑完整任务)。

## 磁性 Monte Carlo

PyDyn 提供独立的 Metropolis Monte Carlo driver，以及可嵌入 `Simulation` 的
updater。0.1 版只改变磁性自由度；原子位置、动量、元素种类、晶胞和原子数均
保持固定。

使用 move、能量适配器、目标分布和 seed 构建 sampler：

```python
from pydyn import MonteCarlo, SimulationContext
from pydyn.forces import ForceEvaluator, MAGNETIC_ENERGY
from pydyn.mc import (
    CanonicalTarget,
    CartesianSpinMove,
    ForceEvaluatorEnergy,
    MetropolisSampler,
)

evaluator = ForceEvaluator.from_model(model)
sampler = MetropolisSampler(
    moves=[CartesianSpinMove(width=0.25)],
    energy=ForceEvaluatorEnergy(evaluator, [MAGNETIC_ENERGY]),
    target=CanonicalTarget(),
    seed=20260904,
)
mc = MonteCarlo(
    state=state,
    context=SimulationContext(target_temp=500.0),
    sampler=sampler,
)
mc.run(1000)
print(mc.step_count, mc.attempt_count, mc.acceptance_rate)
```

`CartesianSpinMove` 添加对称三维高斯位移，可同时改变磁矩方向和长度。
`SpinRotationMove(theta_max=...)` 在球冠上均匀取样，保持被选位点的长度。
两者都要求 `CanonicalSpinExtension` 中存在 active 位点，不改变自旋动量，且
只使用 sampler 注入的随机生成器。

如果在 `mc.initialize()` 之后、首次试探之前为同一晶格载入另一套自旋初态，
请保持非活跃位点的自旋和自旋动量为零。载入后调用
`sampler.synchronize(mc.state, mc.conditions)` 刷新能量和活跃位点，
用 `cupy.copyto` 原位写入已有数组时也需要这一步。同步会保留随机流
和初始化时确定的每轮试探次数。

一次 attempt 是一次 proposal 和接受判决。一次 sweep 包含配置的
`attempts_per_sweep`；默认情况下，磁性 move 请求每个 active 位点一次尝试。
attempt 和 sweep 都不表示物理时间。canonical target 要求有限、严格为正的
静态温度。

按 attempt 索引派生的随机流，使链可由初态、seed、move schedule 和 move
参数复现。保存物理 `State` 的同时保存 `sampler.state_dict()`，并通过以下方式
恢复到匹配的 sampler：

```python
sampler.load_state_dict(saved_sampler, restored_state, resolved_conditions)
```

加载时会核对版本、move 名称、归一化权重、move 配置、计数器，以及恢复状态的
当前能量，然后才允许继续运行。这两个方法在内存中导出和载入采样器状态。
要将受支持的 MC 任务完整保存到磁盘，请使用驱动器的[完整检查点](#保存与续跑完整任务)。

当 sampler 嵌入 `Simulation` 时，两次 MC 更新之间的 MD 步会让 sampler 的
能量缓存过期，直接 `sampler.state_dict()` 得到的快照可能无法通过恢复时的
能量核对。嵌入式 checkpoint 应通过 updater 保存，它会在序列化前用当前状态
刷新能量缓存：

```python
saved_sampler = updater.state_dict(simulation.state, simulation.conditions)
updater.load_state_dict(saved_sampler, restored_state, resolved_conditions)
```

updater 快照是版本化的，在嵌套的 sampler 状态旁记录 cadence
（`interval`、`attempts`）；恢复到 cadence 不同的 updater 会被拒绝。
嵌套的 sampler 快照可通过 `saved_sampler["sampler"]` 取出，直接交给
`MetropolisSampler.load_state_dict`。也可以等价地把状态和条件传给
`sampler.state_dict(simulation.state, simulation.conditions)`。物理时钟
（`step_count`、`time`）和热浴状态属于 MD checkpoint，不包含在 sampler
快照中。

混合动力学使用 step 边界 updater：

```python
from pydyn import MonteCarloUpdater
from pydyn.dynamics import Simulation

simulation = Simulation(
    state=state,
    context=context,
    dt=0.001,
    initializer=initializers,
    ensemble=ensemble,
    updaters=[
        MonteCarloUpdater(sampler=sampler, interval=100, attempts=64)
    ],
    observers=observers,
)
```

传播结束后，更新器按 `candidate.step` 判断本步是否执行 MC。到期时先将采样器能量
与 MD 修改后的状态同步。MC 尝试不推进 `Simulation.time` 或 `Simulation.step_count`。
下一次力计算和观察器都能看到接受后的自旋变化。

正确性回退路径对每个 trial 重算总能量。力 provider 可以提供精确的局部
`delta_energy`；`LandauHeisenbergForceModel` 已对单个 canonical spin 提供该
路径，但局部差分不是必需条件。因此通用 ML 势可以正确运行，但可能较慢。
本版本不提供自动步长调节、cluster sampling、原子 move、元素交换、体积 move、
半巨正则、GCMC 或 NPT MC。

参考 [mc-landau-heisenberg](../examples/spin/mc-landau-heisenberg/README.md)
和 [tspin-mc-hybrid](../examples/spin/tspin-mc-hybrid/README.md)。前者报告分块
标准误和多 seed MC/TSPIN 构型比较；后者明确区分 MD 物理时间与 MC attempts。

## 观察器与输出

观察器的 `interval` 必须是正整数，布尔值和浮点数会在构造时被拒绝。

观察器接收 `Simulation` 或 `Minimization` 驱动器。

常用观察器：

- `TableLogger`：以制表符分隔的标量日志文件。
- `ConsoleLogger`：将标量日志输出到 stdout。
- `HistoryRecorder`：在内存中记录标量历史，用于诊断和测试。
- `StateValidator` 检测到 NaN 或 Inf 时抛出异常。`fields` 是相对于 `sim.state`
  的属性路径，默认为 `("local.r", "local.p", "box")`。显式选择字段时也要使用属性路径。
- `TrajectoryWriter`：将原子构型追加到 ASE 支持的文件中。
- `CheckpointWriter`：覆盖写入单帧检查点。

示例：

```python
from pydyn import TableLogger, TrajectoryWriter, StateValidator

observers = [
    StateValidator(fields=("local.r", "local.p", "box"), interval=1),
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


## 原生 pyGAS 采样

在匹配的 Python 3.10+ CUDA 环境中运行 `pip install -e ".[sampling,cuda12]"`。
PyDyn 内置固定版本的 pyGAS，来源提交记录在 `pydyn/bias/upstream.json`，无需兄弟仓库。
基础包保持轻量；导入 CV/模型时才加载 Torch。

通过 `pydyn.bias.base` 使用上游的 CV、偏置和 procedure API。
`PyGASForceModel` 可以接收 Python `torch.nn.Module`、`.pt`、`.pt2` 或 manifest。
Python 模型会被独立复制、转换为 FP64，并在内存中 script，无须手工导出中间文件。
需要部署时调用 `pydyn.bias.base.artifact.export_model_bundle`。
`.pt2` 严格检查 Torch/CUDA/C++ ABI、设备和尺寸范围；失败不会自动回退 `.pt`。

```python
from pydyn.bias import SamplingConfig, PyGASForceModel, BiasedForceEvaluator
from pydyn.forces.evaluator import ForceEvaluator
from pydyn.dynamics import Simulation, VelocityVerlet
from pydyn.neighbors.cuda_neighbor import CudaNeighborList

config = SamplingConfig(mode="static", atomic_numbers=tuple(map(int, atoms.numbers)),
                        cv_size=1, neighbor_rc=cutoff, max_neighbors=capacity)
bias = PyGASForceModel(cv_bias_model, config,
                      CudaNeighborList(len(atoms), capacity, cutoff), log_dir=log_dir)
evaluator = BiasedForceEvaluator(ForceEvaluator.from_model(physical_model), bias)
sim = Simulation(state, context, dt_ps, initializers,
                 VelocityVerlet(evaluator), hooks=[bias])
sim.run(steps)
```

完整命令行示例为 `examples/nep_sampling.py`：NEP 势与用户定义的平均有向邻居距离 umbrella。
显式提供 structure/model/library/output、center（Å）、stiffness（eV/Å²）、cutoff（Å）、
temperature（K）、dt（ps）、max-neighbors 和 steps。这个工程 CV 带硬邻居截断，
不是通用生产 CV。物理势与偏置的 E/F/维里相加，全部力消费者必须共用上述 evaluator。

示例默认 `--neighbor-mode shared`。从 `pydyn.neighbors` 导入 `SharedNeighborList`，
在初始化前调用 `SharedNeighborList.bind({"nep": physical_model, "sampling": bias}, skin=0.3)`，
即可共享最大截断的候选近邻图。使用 `--neighbor-mode pydyn` 或 `gpumd` 对照独立搜索。
各组件的几何和容量检查仍然保留。
内置采样视图由共享服务集中执行这些检查。排查近邻差异时，可为 `PyGASForceModel`
设置 `debug_neighbor_checks=True`，启用适配器和 runtime 的严格输入检查路径。

支持 cvonly/static/metad/wtmetad/opes，以及标准 NVE、Nose-Hoover/Berendsen NVT、
MTTK NPT。MetaD/WTMetaD 必须显式给出 deposit_interval；OPES 的 pace 等参数由模型定义。
要求全 PBC、CUDA FP64 几何、右手晶胞，各晶胞高度严格大于两倍偏置截断；约束仅支持
移除质心动量。旧 `CudaNeighborList` 使用 FP32；共享 PyDyn Verlet 几何使用 FP64，
原生 NEP 仍保留自身的混合精度，不能声称全流程 FP64。
本适配层不支持 optimized Verlet、spin、嵌入 MC、随机重启、多 walker 或原生 FFS/path 停止；
上游的 monitor 构造/导出及 GPUMD FFS/path 工作流仍由内置工具提供。

偏置 MD 使用[驱动器 NPZ](#保存与续跑完整任务)。在运行前调用
`sim.checkpoint_every(100, "latest.npz")`，或在完整步之间调用
`sim.save_checkpoint("latest.npz")`。驱动器在必需输出和延迟校验成功后发布定期存档，
保存已提交的偏置历史和下一次更新所需的力包。
`GASCVlog.txt` 保留 bias/CV/mean-force 列，
对应完整步号位于 `GASCVsteps.txt`；单独高斯日志不是完整重启。

`pydyn-sampling gui`（或 `python -m pydyn.bias gui`）启动内置图编辑器，
同一 CLI 提供 `reweight`、`opes-reweight`、`opes-flooding`。
图编辑器负责构建和导出模型，PyDyn 执行使用上述 Python API。
显式指定 workspace/output，将运行产物放在忽略的 `workspace/<task>/`。
仓库 agent 技能位于 `agents/skills`：原生 MD 使用 `pydyn-sampling`，模型/导出/分析
使用 `pygas-workflow`，GPUMD 部署使用 `gpumd-gpu-sampling-wsl`；脚本和模板已使用内置命名空间。

### 采样邻居配对短测

在 GPU 计算节点、源码仓库根目录运行 `python -m tools.benchmark_sampling_pairs --help`。工具在独立进程中比较当前候选图直出 pairs 与冻结的旧过滤路径，不增加生产邻居模式选项。显式提供结构、NEP 势和动态库、CV 产物以及包含 `SamplingConfig` 字段的 JSON 文件。元素顺序由结构确定，若配置包含 `atomic_numbers` 则必须一致。工程替代夹具可用 `--gan-repeat 3 --umbrella 2.0 0.2` 代替 `--structure` 和 `--cv-model`，要求支持 Ga/N 的势、static 模式和单个 CV，不能据此复现生产任务性能。

使用 `--comparison geometry` 可比较融合采样生命周期检查与冻结的 `512adb8` 实现，两条路径都使用候选 pairs。默认 `--comparison pairs` 仍比较旧过滤路径与候选 pairs。报告标明比较类型，几何诊断分别记录精确坐标/晶胞检查和快照复制的耗时。

```bash
python -m tools.benchmark_sampling_pairs --structure structure.xyz --model nep.txt --library build/nep/libpydyn_nep.so --cv-model bias.pt --sampling-config sampling.json --temperature 300 --dt 0.001 --ensemble npt --t-tau 0.1 --p-tau 1.0 --pressure 0 --skin 0.3 --output benchmarks/pairs-comparison
```

时间及阻尼常数单位为 ps，压力为 GPa，温度为 K，skin/cutoff 为 Å。单 CV 静态模型的 `sampling.json` 示例为 `{"mode":"static","cv_size":1,"neighbor_rc":3.0,"max_neighbors":64,"log_interval":100}`，科学参数必须匹配实际模型。MetaD/WTMetaD 须提供 `deposit_interval` 和足以容纳预热及计时步沉积的 `history_capacity`；OPES 容量及模型参数也须匹配。初始动量按 `--seed` 和指定温度确定性生成并去除质心动量，不使用结构文件中的速度。

默认预热 20 步、计时 200 步、五组配对重复，输出目录须不存在。默认不写采样日志；提供 `--write-logs` 后按配置的日志间隔输出。完整步验收使用无分项探针的区间墙钟时间；另起诊断运行记录包含/扣除子调用的阶段时间、候选 CSR 实际调用数、逐步 p95 和探针开销。诊断 p95 包含同步开销。显存字段区分采样到的设备用量、CuPy 池和 Torch 分配量，并非精确的单进程总峰值。原始报告、身份信息和 GPU 背景负载保存在忽略目录。该工具比较 PyDyn 的新旧路径，不测独立 GPUMD 的完整步性能。

`Simulation.prepare(backend="device")` 显式启用实验性常驻后端；默认 `backend="auto"` 保持原准备路径。可选 `_native_device` 扩展链接当前 Python Torch 环境的 LibTorch：构建 `pydyn/dynamics/native` 时设置 `-DPYDYN_WITH_TORCH=ON`、当前 `Python_EXECUTABLE` 和目标 `CUDA_ARCHES`，并重建提供候选 ABI v1 的 NEP 桥接库。缺少可选扩展会报告回退，已安装但不兼容的二进制明确报错。准备报告区分 `resident`、`hybrid` 和 `fallback`，列出原生片段、Python/回读边界、缓冲区及准备成本。

原生循环支持标准法向 MTTK NPT、连续 FP64 状态、全三维 PBC、共享邻居，以及 static 模式下原始 pyGAS `pairs_v1` TorchScript 产物，CV 维数由配置指定。直接加载 GPUMD 使用的同一个原始 `.pt`，不需要重新导出、转换成 masked 模型或修改 pyGAS 上游。PyDyn 用 DLPack 持有坐标和晶胞视图，C++ 回读有效边数后建立 pairs 的零复制切片，调用模型原有前向和自动求导，不替换 CV、偏置或 virial 公式。动态模型段不捕获 CUDA Graph。仍限定于已核验的 CuPy 13.6 BLAS/LU 配置；沉积模式、非 TorchScript 编译产物、旧 masked 产物及不支持的配置保留明确的 Python 路径。MD 后端已移除 umbrella 专用内核和模型识别。比较引擎应使用同一原始模型文件和匹配的 LibTorch，分别报告模型执行、输入交接与 MD 耗时。

设备模式下 `sim.state` 身份不变，数组是后端存储的实时视图；历史须使用 `.copy()` 或 `State.copy()` 保存。准备、重新准备及 `prepare(False)` 可能重新绑定数组，此前保存的裸数组引用不保证代表当前状态。公开返回、回调和 checkpoint 边界通过流依赖暴露有效状态，支持此时的原位数值修改。同布局替换数组在下次进入时导入并重新绑定；正常连续运行不逐步导入状态。形状、dtype、设备、种类、PBC、算子结构或冻结的模型配置变化要求重新准备。不支持其他线程或流并发修改。历史结果与 checkpoint 仍独立持有存储。

常量和线性温压调度在原生循环内解析。温度斜坡保持时间零参考温度对应的链质量，各子步使用当前目标温度。`attach` 注册的回调和已识别的内置 observer 按间隔返回 Python，旧未知 observer 保留逐步 Python 边界；日志及回调保持先提交再观察的顺序。片段失败后锁定轨迹，不重放参考步骤。`prepare(False)` 发布并分离状态后清除计划。checkpoint 不保存图、指针或工作区，须用同一模型产物恢复并重新准备。该模式保持显式实验定位，吞吐收益以完整步实测为准。

报告中的 `buffer_bytes` 仅统计常驻 CuPy 存储及 CuPy 捕获池，不含 Torch 图池、候选图、NEP 或驱动分配；峰值显存须独立测量。

原生循环短测工具 `tools.benchmark_native_execution` 支持 `--stepwise` 和 `--observer-interval N`，分别测量逐步公开入口与内置标量历史 observer 的交接成本。固定容量屏蔽可能增加模型计算及显存，即使减少提交也不保证提高吞吐。

### 可组合的逐原子 CUDA 编译

`Simulation.prepare()` 会根据 `ensemble.op_list` 将受支持的算子转换为 FP64 CUDA 片段。算子顺序和时间系数仍由 `op_list` 决定，不要求指定系综名称或固定积分序列。基础类的原始 `PositionOp` 和受支持的 `MomentumOp` 可参与融合。自定义逐分量计算通过同一份描述生成独立或融合内核：

```python
from pydyn.dynamics.compiler import PointwiseOp, PointwiseProgram, Store, field, timestep, exp

damping = PointwiseOp(PointwiseProgram((
    Store("p", field("p") * exp(-0.2 * timestep())),
)), label="Example damping")
# 按需要的时间系数把 damping 加入 ensemble.op_list。
report = sim.prepare()
for region in report["operator_compilation"]:
    print(region["operator_indices"], region["kind"], region["reason"])
```

该阻尼表达式仅演示组合，不代表平衡系综恒温器。`field("r")`、`field("p")` 表示当前笛卡尔分量，`field("m")` 表示其所属原子的质量。Store 按顺序执行，可修改 `r` 或 `p`；表达式支持四则运算、`exp`、`expm1`、`sqrt` 和显式 `fma`，不支持跨原子访问或任意 Python 自动追踪。程序描述不可变；替换程序或修改算子结构后须重新准备。独立执行 `PointwiseOp` 要求当前设备上连续、无存储重叠的 FP64 CuPy 数组。

准备报告给出生成的 CUDA 源码、哈希和分段原因。求力、几何通知、不支持的算子及代码规模上限会形成边界。归约、NEP、原始 pyGAS 模型和 Python 回调保留现有执行路径。这些逐原子片段使用准备后分派器；显式选择设备后端时，受支持的 NPT 组合可转换为下述原生算子程序。覆盖率或内核数量本身不代表完整步加速。`prepare(False)` 清除准备计划。可运行的独立／融合对照见 [operator-compiler/run.py](../examples/dynamics/operator-compiler/run.py)。

### 从算子列表编译原生 NPT 程序

`prepare(backend="device")` 现在可将受支持的法向 MTTK NPT 算子从 `ensemble.op_list` 转为有序原生指令表。标准十个算子全部覆盖：压力链、恒温链、压力驱动、动量、位置和晶胞更新。编译器保留每项时间系数，插入明确的求力及几何通知边界，动量与位置使用独立原生指令，额外合并未确认完整步收益，已清理。链和压力驱动使用捕获的归约及已有数值内核，整步并未合成一个大核。

原生循环按指令表执行，不再依赖固定算子下标。因此，将动量、位置或压力驱动拆成多个子步、修改系数、改变恒温算子的数量，在每项都满足支持条件时仍可原生执行。重排定义的是用户自己的积分方案，编译器不保证其物理适用性。准备后再修改结构须重新准备。`report["operator_compilation"]` 给出原始下标、指令类型和子步长。仅跨越明确保持已知提供者几何输入的算子合并求力请求；实际力结果复用仍检查精确几何。

该执行 IR 支持已识别的内置法向 NPT 原语、连续 FP64 存储、共享邻居 NEP 接口和原始静态 `pairs_v1` pyGAS 产物。未知算子、覆盖方法／配置、剪切、自定义 hook 及不支持的模型模式保留明确回退；自定义 observer 保留 Python 交接。它不是任意 Python/CUDA 自动转换器。checkpoint 保存物理及模型状态，不保存指令表或图指针。默认 `auto` 后端仍走局部准备路径。

转换器本身读取算子元数据，但原始 pyGAS 适配器仍检查内置系综类型：组合列表时应使用受支持的内置 NPT 容器。普通 `Ensemble` 仍在采样初始化阶段被拒绝。

### 将自定义逐原子算子接入原生 NPT

显式 `PointwiseOp` 现在可以直接插入内置 NPT 的 `op_list`，并由 `prepare(backend="device")` 编译为原生指令节点。例如，在组装好的 `sim` 上：

```python
from pydyn.dynamics.compiler import PointwiseOp, PointwiseProgram, Store, field, timestep, exp

op = PointwiseOp(PointwiseProgram((
    Store("p", field("p") * exp(-0.1 * timestep())),
)), label="Example damping")
sim.ensemble.op_list.insert(4, (op, 0.3))
report = sim.prepare(backend="device")
print(report["execution_type"], report["fallbacks"])
sim.run(100)
```

阻尼仅演示自定义组合，不是平衡系综恒温器。只有显式、不可变、纯状态逐分量表达式进入原生路径；不能读取任意 Python 状态、调用提供者或跨原子归约。每个节点保留自己的子步长及顺序写入语义，不重新引入跨动量／位置的额外融合。报告中的 `pointwise` 节点给出源码、哈希与读写字段。

写 `r` 会在原时点使几何结果失效；仅写 `p` 不增加无关求力。最后一次几何变化之后仍须存在原列表中的求力节点，否则整段明确回退，不为优化额外插入物理求值。结构、程序、元数据和布局修改均需重新准备；同布局数组替换与原位修改遵守常驻状态边界契约。原始 pyGAS 模型、NEP及其检查保持原样。扩展需重编译到指令ABI 4，默认auto路径不变。

### 普通原子 MD 的原生执行

`prepare(backend="device")` 也支持内置 `VelocityVerlet`、`NVTNoseHoover` 和 `NVTBerendsen` 的算子列表及受支持的拆分、重排组合。它们与 NPT 共用原生指令循环，使用共享邻居 NEP，可选原始静态 `pairs_v1` pyGAS；NVE/NVT 无需压力链扩展。常量及线性温度调度仍是运行时输入。`auto` 不变，不支持或自定义实现保留原路径。可选设备扩展需重编译至指令 ABI 4。

准备报告区分连续常驻执行与含 Python 交接的路径。普通 MD 保留精确几何检查、独立物理力／偏置力、回调顺序及 sampling 跨模式 checkpoint。公开边界上的同布局数组替换会导入后端存储；替换 State 扩展对象需要重新准备。

### 自旋算子计划

`TSPINNVE`、`TSPINNVT`、`SpinLLG`、`SpinNVTNoseHoover` 及法向 `SpinMTTKNPT` 可使用 `prepare(backend="device")`，通过原生数值节点执行，并在提供者／RNG 处明确交回 Python。报告标记为 `hybrid`，逐算子列出节点和交接原因；整步完成后的回调仍由原驱动按原顺序执行。本模式不扩展 pyGAS 的自旋采样支持域。

计划有效期间活动自旋掩码／自由度须固定。自旋数值、动量和有效惯量可在公开边界修改；布局、算子／配置或扩展对象变化须重新准备。SIB 保留两次磁力请求、一次共享噪声及独立预测态。从[完整检查点](#保存与续跑完整任务)恢复后重新准备执行计划。该模式仍显式、实验性启用；原生节点覆盖不等于完整步加速。

自旋测速明确区分夹具：`benchmark_layered_spin --fixture bulk32` 使用 32 位点验证体系，`--fixture pair` 使用双位点体系，限制 Heisenberg 参考提供者昂贵的逐轴去重比较开销。每组两条路径的夹具和参数完全相同，小夹具结果不能外推大体系吞吐。Canonical spin 的跨模式执行计划对照使用独立持有的 `State.copy()` 快照。

### 注册自定义算子与局部 Python 交接

升级自定义 `Operator` 时，请检查 `modifies` 声明。继承的默认值已由 `()` 改为
`None`。写入范围未知时会同时通知 `r` 和 `box`。若记录算子位于首次读取力或维里之前，
额外通知可能使带 pyGAS 偏置的 NPT 积分步中止。只需在整步完成后输出数据时，
请用 `sim.attach(callback, interval=1)`。在子步中只读状态的算子应显式声明
`modifies = ()` 并用 `reads` 列出读取的状态字段。修改状态的算子须声明全部写入字段。
详见[迁移示例](developer_manual_zh.md#系综与算子协议)。

`pydyn.dynamics.compiler.register_pointwise(MyOperator, program)` 将一个精确算子类注册为静态、仅访问状态的 `PointwiseProgram`。声明 `planning_mode="read_then_write"`，使 `reads` 和 `modifies` 与程序的读写集合一致，属性请求与扩展请求为空。算子使用[物理字段标识](developer_manual_zh.md#state-核心字段)，`field()` 和 `Store()` 仍用短名称。注册者保证原 `apply()` 对所有实例与 IR 等价。各实例参数不同时，可分别构造 `PointwiseOp`。子类不继承注册，覆盖方法或元数据会回退，重新注册使已有准备计划失效。注册不接受 CUDA 或 Python 源码字符串。

设备混合计划中的未知算子现在保留为局部 Python 节点，其前后受支持节点继续原生执行。未知节点阻断属性预取，调用前后对提供者执行完整结果失效，保留原时间系数、几何通知和数组替换导入；校验成功后才继续下一条指令。中途异常锁定轨迹，禁止清除计划和重放。自定义整步方法、被采样适配器拒绝的配置以及全列表均不可编译时仍保留原路径。此功能不代表任意 Python 自动编译，也不保证混合执行更快。

用 `format_execution_plan(sim.prepare(backend="device"))` 查看原生／Python 节点、回退原因、提供者路由、指令区间与图提交数。指令区间右端不包含在内；图提交数不是 CUDA 核数量，也不是测速。连续 NEP 路径与混合路径使用同一个逐原子注册定义，原生复杂归约与自旋适配仍由内置实现维护。本轮不恢复此前没有收益的跨节点融合。

```python
from pydyn.dynamics import Operator
from pydyn.dynamics.compiler import (
    PointwiseProgram, Store, field, register_pointwise, format_execution_plan,
)

class ScaleMomentum(Operator):
    planning_mode = "read_then_write"
    reads = ("atom.momentum",)
    modifies = ("atom.momentum",)

    def apply(self, state, context, dt):
        state.local.p *= 0.99

register_pointwise(
    ScaleMomentum,
    PointwiseProgram((Store("p", field("p") * 0.99),)),
)
# Insert explicitly at the desired position in your simulation's op_list.
sim.ensemble.op_list.insert(1, (ScaleMomentum(), 1.0))
print(format_execution_plan(sim.prepare(backend="device")))
```
## Uhlenbeck--Ford 参考势

`UFMForceModel` 计算截断内的 `U(r)=-epsilon*log(1-exp(-(r/sigma)**2))`，
提供能量、原子力和 virial，单位为 eV 和 Å。每个无序原子序数对必须显式给出
`UFMParameter(epsilon=..., sigma=..., cutoff=..., shifted=...)`，不使用隐式混合规则。
参数不可变且要求正值。可传入覆盖全部截断的半邻居表，或通过
`SharedNeighborList.bind({"reference": ufm}, skin=...)` 显式绑定。

`UFMParameter.scaled(p=..., temperature=..., sigma=...)` 在构造时一次性设置
`epsilon=p*kB*temperature`，默认 `cutoff=4*sigma`；参数温度不跟随恒温器变化。
默认不平移能量。`shifted=True` 减去截断处能量，使能量连续到零，但不改变截断内
的力与 virial，也不平滑截断处的力。零距离处对数发散，重叠原子会报错。


## 物理力模型的线性组合

`LinearCombinationForceModel` 支持任意非空数量的具名分量。省略权重时全部为 1；
同一组有限实数权重用于能量、力和 virial，可为负值且不要求和为 1。
可用属性取已声明分量能力的交集，未知声明保留运行时检查。Delta 模型必须预测
相对于基线的残差。TI 耦合路径使用 `reference:1-lambda, target:lambda`。

```python
from pydyn import LinearCombinationForceModel, ForceEvaluator

mixed = LinearCombinationForceModel({"base": base, "delta": delta})
evaluator = ForceEvaluator.from_model(mixed)
# 在完整步之间调整修正项的强度
mixed.set_weights({"base": 1.0, "delta": 0.5})
```

如果分量或注册项只用 `ForceEvaluator.from_model(base)` 包装单个模型，
请直接传入 `base`。嵌套的线性组合保留原有分组。组合模型和注册表均不会自动解包
求值器或取其默认模型。外层 `ForceRegistry` 为所请求的整个属性选择提供器。
如果在单个分量内部还需按属性选择不同提供器，则没有通用的等价改写。
此时请用一个提供器实现这些路由，并向底层提供器传递缓存失效通知、
fresh 请求和批次边界通知。

分量名称和模型固定，`weights` 为只读映射。在完整步之间调用
`set_weights()` 原子地替换完整权重映射。
更新清除组合结果、分量快照及子模型结果，邻居资源仍由提供者独立维护；已有优化 Verlet 参数键检查
自动刷新保存的旧力。连续改变哈密顿量会做功，本身不等于平衡 TI。

默认仅计算请求的属性。若观察器需要力计算时同步的未加权分量能量，构造时设置
`retain_component_energy=True`。零权重分量仍计算请求属性。通过
`component_result(name, property)` 读取分量结果，历史数据须显式复制；组合结果
和分量结果拥有独立存储，公开结果应视为只读。共享邻居表显式绑定到子模型。
权重为不依赖坐标的外部系数；依赖坐标的权重需要额外梯度项，不属于此接口。


### 偏置作为普通力模型组件

CV/偏置的正式命名空间是 `pydyn.bias`，与 `pydyn.forces` 并列。
旧的 `pydyn.sampling` 导入和 CLI 保留为兼容别名，共享同一模块和类。
新安装可使用 `bias` extra，原 `sampling` extra 仍可用。

使用 `LinearCombinationForceModel({"physical": physical, "delta": delta,
"bias": bias}, {"physical": 1., "delta": 1., "bias": 1.})` 组合任意非零数量
的不同力提供者，再交给 `ForceEvaluator.from_model()`。权重默认全为一，
允许有限的负值或零值，无需归一化。每个偏置实例须在 `hooks` 中注册一次；
可组合多个独立偏置，各自维护历史，并在每个完整 MD 步结束后提交一次。
所有用力算子都须经过已注册的偏置，但可以保留自己的 evaluator。
重复查询或失效 E/F/virial 不重复求值或沉积。权重缩放输出包，偏置算法
仍使用自己的未缩放参数和历史。在完整步之间调用 `set_weights()`；
已准备执行的模拟改变权重后须重新 prepare。
`BiasedForceEvaluator(base, bias)` 作为同一组合的兼容构造入口保留，
包括 NVE 中只声明 forces 的物理模型。

当前 resident 偏置路径仅支持一个原始静态 TorchScript 偏置与一个 native
NEP，且二者权重均为一。更多组件、其他权重及沉积模型走有检查的 Python
路径。组合能力、native 覆盖和实测吞吐分别报告。

### 可选组件 checkpoint

算子、扩展、hook 和 updater 可声明共同的
`state_dict(state, conditions)` / `load_state_dict(payload, state, conditions)`。
统一收集器按实际注册组件收集，共享对象只保存一次。NHC/MTTK 保存全部
链变量、dummy endpoint 和参考目标；偏置保存历史及沉积前的力包。

`CheckpointWriter("latest.xyz", components=True)` 发布不可变的原子帧和组件
状态代次，以及 `latest.xyz.components.json` 校验清单。数据使用 NumPy 数组
和保留容器类型的 JSON，不使用 pickle。单独的原子帧仍不是精确 MD 重启。
`read_component_checkpoint()` 读取伴随状态；恢复相匹配的核心 State 和
时钟并配置好组件后，调用 `restore_component_state()`。加载前检查组件类、
注册位置/共享关系和时钟；部分组件加载失败后锁定轨迹，不继续传播。
checkpoint 不实例化任意类，也不保存 prepared plan。

### 偏置 MD 迁移到 NPZ

原 `pydyn.bias` 的存取函数和配对写入器已移除，改用下节的驱动器方法。
新版驱动器不读取旧 JSON 清单和配套的 MD、采样文件。已有任务可保留匹配的旧版本，
也可从可信输入开启新轨迹。重命名清单无法补回遗漏的历史。

新建驱动器时保持物理势、偏置、钩子顺序、权重、求力后端和科学回调一致，
启动前调用 `sim.restore_checkpoint(path)`。驱动器直接核对模型身份。
自定义物理势需声明 `checkpoint_identity()`，并导出随轨迹变化的状态。
有私有阶段下标的调压器也须导出并恢复下标。加载会恢复偏置力包，不重新求值或重复沉积。
日志在新分段中继续写入。

恢复 NPT 时按存档步结束时请求的目标压力配置驱动器。若回调将目标从 0 GPa 改为
1 GPa，即使活塞仍绑定 0 GPa 的参考晶胞，也要配置 1 GPa。下一步会绑定新载荷。
若保存前已通过 `sim.prepare()` 完成绑定，续跑会保留该参考晶胞。

## 保存与续跑完整任务

[English](user_manual.md#save-and-resume-a-complete-run)

受支持的驱动器将已完成步的状态保存到一个 `.npz` 文件。迁移到 `state.local` 后，
驱动器 NPZ v1 和 v2 的核心字段名和单位保持不变。存储物理模型历史时使用 v2，
其余情况使用 v1。离线帧的 `frame.positions` 和 `frame.momenta` 等属性名也保持不变。

驱动器检查点现在记录 `execution_scope`。旧版 v1 和 v2 文件若无此字段，视为
`"single_gpu"`。若执行范围不匹配，恢复操作会在写入所存状态前报错。

如需回退，请使用原 PyDyn 版本、配套脚本和该版本最后一份可信存档。
试用新版本时请单独保留这份存档。

用相同的科学配置新建驱动器，在初始化、prepare 或执行之前调用
`driver.restore_checkpoint(path)`。
构造时可以保留原有 initializer。恢复直接使用已保存的状态，跳过启动初始化器。新任务省略恢复调用。

```python
driver.checkpoint_every(4, "outputs/latest.npz")
driver.restore_checkpoint("outputs/latest.npz")
driver.run(12 - driver.step_count)
driver.save_checkpoint("outputs/latest.npz")
```

如果 NPT 生产段沿用了 NVT 的恒温链，或在 NPT 状态副本上更换过活塞，
可以直接用相同配置的新 NPT 模拟恢复该生产段。驱动器 NPZ
会恢复保存的恒温链和活塞，无需重跑平衡段。自行注册的其他扩展名和
共享关系仍须保持一致。

对于 MD 和 MC，`run(n)` 继续执行 `n` 步或 sweep。目标是总步数时，减去恢复后的 `step_count`。
`checkpoint_every(interval, path)` 在全局已完成步数达到间隔的整数倍时保存。
例如，恢复第 6 步且间隔为 4 时，下次自动保存发生在第 8 步。
在回调中启用或修改间隔，从当前步末尾开始生效。第 2 步启用间隔 3 时，
将在第 3、6 步保存。
也可以在两个周期保存点之间的完整步边界调用 `save_checkpoint(path)`。
每次保存先完整写入临时快照并回读校验，成功后再原子替换原文件。

校验、写入或替换失败时，驱动器保留已完成的计数并停止。这条规则同样适用于
MD、蒙特卡洛扫描和 FIRE 迭代。修复存储问题后，使用原力场后端创建新驱动器，
从最后成功发布的文件恢复。例如第 8 步保存失败，最近可信存档在第 4 步，
就从第 5 步重新推进到第 8 步，合并结果时对这些步采用新输出分段。
若从未成功发布存档，则从初始输入重新开始。

新驱动器的时间步长、科学配置、系统布局和力模型身份须与检查点相匹配，
包括力路由和组合权重。模型内容须相同，目录和文件名可以不同。
可以调整目标总步数和输出目录。配置失配会在恢复时抛出错误。
如果开始写入驱动器状态后某个组件加载失败，须用新驱动器再尝试。

PIMD 调整浴温后续跑时，在新驱动器上配置当前浴温。默认环初始化器会沿用检查点中
保存的原始采样温度。显式配置的环参考温度须与保存值一致。修改当前状态前，
驱动器分别核对环的 `T_ref` 和初始化器显式指定的采样温度。环参考值留空时沿用存档值。

续跑后的内置文本和轨迹输出从新分段开始。例如 `thermo.tsv` 和
`trajectory.xyz` 分别续写到 `thermo.part001.tsv` 和
`trajectory.part001.xyz`。已有分段保留，后续恢复选取下一个可用分段编号。
观察器继续使用恢复后的全局步数，新分段从下次满足输出间隔的步开始记录。
可以在 `restore_checkpoint()` 之前或之后将表格日志或轨迹写入器加入
`driver.observers`。后续多次调用 `step()` 或 `run()` 时，同一写入器继续使用该分段。

[铜 NVE 示例](../examples/dynamics/unified-checkpoint/run.py) 使用 ASE EMT、
Maxwell–Boltzmann 初始化器、表格日志和轨迹写入器。请在仓库根目录运行以下命令。

```bash
PYTHONPATH=. python examples/dynamics/unified-checkpoint/run.py --total-steps 6 --output-dir outputs/resume-cu
PYTHONPATH=. python examples/dynamics/unified-checkpoint/run.py --total-steps 12 --restart outputs/resume-cu/latest.npz --output-dir outputs/resume-cu
```

### 读取结构和速度做分析

用 NumPy 即可在 CPU 上读取 v1 或 v2 驱动器检查点中的原子帧。读取器以只读模式
打开文件，无需构造驱动器或加载原来的势模型。

```python
from pydyn.checkpoint import read_checkpoint_frame

frame = read_checkpoint_frame("outputs/latest.npz")
positions = frame.positions      # Å
velocities = frame.velocities    # Å/ps，或 None
atoms = frame.to_atoms()         # 可选，转换为 ASE 结构
```

`frame.step` 是保存时的 MD 步数、MC sweep 数或优化迭代数。除坐标外，帧还提供
`atomic_numbers`、`masses`（amu）、`cell`（Å）、`pbc` 和 `momenta`（amu·Å/ps）。
速度由每个原子的动量除以其质量得到。动量或质量缺失时，`velocities` 为 `None`。
质量已保存且动量为零时则返回零速度。`to_atoms()` 需要保存点含有坐标和原子序数，
据此构建独立的 ASE 结构。动量和质量齐全时，结构中也包含已转换为 ASE 单位的动量。

PIMD 的原子帧给出质心坐标和动量。FIRE 的原子帧给出 `State` 中的原子动量，
优化器的虚拟速度单独保存。要带着珠子、优化器或其他轨迹历史继续运行，请使用
`restore_checkpoint()`。

`TrajectoryWriter` 将各步采样的结构写成供可视化的轨迹，其输出路径和间隔与
`driver.checkpoint_every(interval, path)` 独立。要分享某个保存点的结构，可以用
ASE 将这一帧导出为扩展 XYZ 文件。

```python
from ase.io import write

write("frame.extxyz", frame.to_atoms())
```

用这个文件开始新的 PyDyn 计算时，调用 `State().from_atoms(ase.io.read("frame.extxyz"))`
即可。默认的 ASE 单位换算会在文本精度内还原保存的原子速度。

### 支持的配置

| 驱动器 | 完整检查点支持范围 |
| --- | --- |
| `Simulation` | 经典 NVE（Verlet 和 optimized Verlet）、Berendsen 与 Nosé–Hoover NVT、MTK NPT/NPH，以及内置 SpinLLG、spin NVT/NPT 和 TSPIN NVE/NVT。 |
| PIMD 的 `Simulation` | PIMD NVE/NVT 及 MTK NPT/NPH，保存环聚合物状态和内置 PILE 噪声。固定盒质心伞形采样支持内置谐势或配位配置。新建驱动器时配置珠数相同的环聚合物扩展。 |
| pyGAS 或嵌入 MC 的 `Simulation` | 受支持的经典 NVE/NVT/MTK NPT 原生 pyGAS 保存已提交历史和力包。嵌入 MC 使用内置 Metropolis 采样器与支持续跑的 move 配置。 |
| `MonteCarlo` | `MetropolisSampler` 搭配 `ForceEvaluatorEnergy`、内置正则目标和 attempt 随机流，以及 `CartesianSpinMove` 或 `SpinRotationMove`。进度按 sweep 计数。 |
| `Minimization` | FIRE 支持原子、晶胞、自旋或组合自由度，恢复时 DOF 布局须匹配。注册的 State 扩展须提供可移植状态方法。`run(max_steps, fmax=...)` 可能在收敛时提前结束。 |

已有 MTK 活塞保留创建时确定的惯量。例如经典 NPH 降温后可在零温活塞热浴下继续，
也可从零开始升温。新建活塞仍需正参考温度。预填珠的 PIMD 环在改变浴温后可保留
`T_ref=None`。完整 MTK 续跑要求文件包含惯量的原始参考信息。

多个嵌入式 MC 更新器必须保留采样器和尝试随机流的共享关系。原本独立的采样器
仍须相互独立。缺少这些所有权记录或必要 MTK 参考信息的旧存档将被拒绝。
对旧文件，请先用写入时的版本验证原配置和实际续跑行为。

恢复已保存的 CUDA 随机流时须使用相同版本的 CuPy。PILE 支持内置种子流和
受支持的 NumPy 或 CuPy 随机数发生器。例如，`PIMDNVT(forces, rng=np.random.default_rng(42))`
在主机上抽样，再在珠子所在的设备上施加噪声。恢复时须配置相同类型的生成器。
任意自定义 PILE RNG 不受支持。
固定盒质心伞形采样支持 `HarmonicUmbrella`，以及搭配 `MolecularCount`、
内置切换函数和已配置 `centroid_pairs` 的 `CoordinationRestraint`。

内置力模型身份覆盖 EMT、UFM、NEP、HotPP、DPA4C、经典自旋模型及其线性组合。
读取 optimized eager HotPP 或 eager SOC 文件时，用 `model_file=` 配置，
适配器会对实际加载的文件计算哈希。内存传入的 eager HotPP/SOC 模块须通过
`checkpoint_identity()` 提供前向配置，PyDyn 同时计算参数和 buffer 的内容哈希。
自定义力模型缺少身份时会报错并指出模型名称。若模型的后续求值依赖历史，
请在模型上实现 `state_dict(state, conditions)` 和 `load_state_dict(payload, state, conditions)`。
这也适用于 `ForceEvaluator` 或线性组合内的模型。若文件缺少所需模型历史，恢复会报错。
构造新驱动器时仍须提供外部势文件和其他应用输入。
恢复 prepared MD 后请再次调用 `prepare()`。

对于内置表格日志、轨迹和 COLVAR，分段后缀加在文件扩展名之前。
pyGAS 的分段后缀加在配置的日志目录名上，目录内沿用原有文件名。
自定义回调自行管理输出文件，也可以实现 `start_output_segment()` 接入分段。

若回调对象的历史会影响下一步，应实现 `state_dict(state, conditions)` 和
`load_state_dict(payload, state, conditions)`。驱动会校验这些有状态回调的相对顺序、
共享注册关系和调用间隔。纯输出记录器可增删。FIRE 先初始化观察器，再载入已保存的历史。
自定义无状态可调用对象可声明 `checkpoint_stateless = True`。普通函数或无状态对象
若会修改轨迹，恢复时请按原有间隔和顺序重新注册，并将需续跑的科学状态放入驱动
或可保存的组件。纯输出历史可在新分段重新开始。

原子轨迹帧和可选组件伴随状态继续使用原有接口。完整续跑使用驱动器 NPZ。

## 用热力学积分求绝对自由能

热力学积分（TI）把目标体系连到一个自由能已知的体系，再沿两者之间的人工路径积分
Hamiltonian 的导数：

```
dF = integral_0^1 <dH/dlambda>_lambda dlambda
```

平均是**在固定 λ 下**取的，所以每个 λ 都是一次独立模拟、一条独立的平衡轨迹。
PyDyn 只提供两个构件，刻意不多给：

* `UFMForceModel`——Uhlenbeck--Ford 参考势，在零距离呈对数发散，可从理想气体
  出发构造参考路径；
* `LinearCombinationForceModel`——按配置权重相加物理势，并暴露每个分量
  **未加权**的能量。

### 两条路径

| 路径 | Hamiltonian | 被积函数 | 从 → 到 |
|---|---|---|---|
| `reference` | `K + lambda U_ref` | `U_ref` | 理想气体 → 参考流体 |
| `coupling` | `K + (1-lambda) U_ref + lambda U_target` | `U_target - U_ref` | 参考流体 → 目标体系 |

两条路径都从自由能**已知**的体系（λ=0）走到下一个（λ=1），所以贡献相加：

```
F_target = F_ideal + dF_reference + dF_coupling
```

每个 λ 单独构造模型、独立跑一条轨迹：

```python
from pydyn import UFMParameter, UFMForceModel, LinearCombinationForceModel
from pydyn.neighbors import SharedNeighborList

ufm = UFMForceModel(None, {(1, 1): UFMParameter.scaled(
    p=100, temperature=2000, sigma=1.4, cutoff=5.6, shifted=True)})
SharedNeighborList.bind({"target": target, "reference": ufm}, skin=1.0)
mixed = LinearCombinationForceModel(
    {"target": target, "reference": ufm},
    {"target": lam, "reference": 1.0 - lam},
    retain_component_energy=True,     # coupling 路径
)
```

### API 给了什么、没给什么

`mixed.results` 是驱动动力学的缩放后总量。**被积函数不是它**，而是未缩放分量之差：

```python
u_target = mixed.component_result("target", "potential_energy")
u_ref = mixed.component_result("reference", "potential_energy")
dH_dlambda = u_target - u_ref
```

把加权总量除回去会在端点附近完全损失有效位数（那里有个权重趋于零），所以即使权重为
零也会计算该分量。请求的分量结果均为与 mixed packet 同步发布和失效的自有快照；
若需跨后续求值留存，仍须自行复制。

pair 参数单位为 eV 和 Å，按每个无序原子序数对显式给出，不使用隐式混合规则。
UFM 默认在 cutoff 处不平移，与未设置 `pair_modify shift yes` 的 LAMMPS
`pair_style ufm` 一致。设置 `shifted=True` 会减去 cutoff 处的能量，与
LAMMPS 的 `pair_modify shift yes` 对应；TI 示例采用这个能量连续的选项。

每个窗口都应记录它实际跑的方向，这样积分器可以从元数据（`known_end`）推导每条路径的
符号，而不是把它硬编码。落在两个积分之外的符号，任何求积检查、端点检查或跨实现对照
都看不见；逐窗口记录它，才让它变成可检查的而不是靠记忆的。同理也要记录原子质量与规定
温度——理想气体项同时依赖这两者，而它们都无法从轨迹里事后恢复。

结果是**目标模型在经典、固定 (N, V, T) 系综下的 Helmholtz 自由能，每原子，采用
Stirling 约定，相对于该模型自身的能量零点**。它在有限 `N` 下并不精确（精确正则配分
函数的精确修正项为 `ln(N!)/N - ln(N) + 1`），不是 Gibbs 自由能，也不是量子核自由能；单一质量的
理想气体项只描述单组分体系。

平衡 TI **在每个窗口内保持 λ 固定**，可把各窗口并行到不同进程。
λ 网格、采样长度、参考势参数都是科学决策，本 API 不代你决定。特别是——**统计误差小
并不代表求积收敛**：把 λ 上的梯形求积与 `s = sqrt(lambda)` 变换网格上的求积对比，
只能作诊断，差值不是误差界或收敛证明。还须加密 λ 网格并检查分块长度。

完整工作流（窗口运行器 + 积分器，含一致性检查与两种求积诊断）见
`examples/dynamics/ti-hotpp-ufm-window`。它们是**示例脚本而非库 API**，因为上面那些
统计与求积约定并不普适。示例积分器要求每个窗口至少有两个生产样本、两个非空统计块，
并拒绝非有限的均值或标准误。这只是统计量有定义的最低要求；仍须用更长轨迹检查
样本独立性与分块长度敏感性。


窗口运行时启用 `retain_component_energy=True`，让力请求同时保留未加权分量能量。
