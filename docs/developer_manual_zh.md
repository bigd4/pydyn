# PyDyn 开发者手册

重构需要维持或建立的跨模块契约见[全局架构规格](architecture_zh.md)。

[算子编译、融合与适配开发指南](#算子编译融合与适配开发指南)

## 显式回调调度

`Simulation.attach(callback, interval)` 用 `CallbackObserver` 包装 `callback(sim)`。`pydyn.observers` 中的 `scheduled_interval` 与 `due_observers` 统一通用／准备路径和原生分段的调度判断。只有精确匹配的受支持调用实现具有可跳过的间隔；未知对象和覆盖后的调用保留逐步语义。知道调度不表示信任回调内容，每次调用后仍检查结构并在常驻路径发布状态。结构签名包含注册、间隔、被包装 callable 身份和调用实现；任意可变闭包内容属于运行数据。保持累计步数、注册顺序、不自动触发第 0 步、先提交后观察及失败锁定。前端调度不修改数值内核。公开使用方法见 [前端参考](python_frontend_zh.md) 及 notebook。


## 准备后的动力学执行

准备 `auto` 路径时，NPT 仿射执行器和链执行器按 `ExecutionPlan.program`
中的算子条目绑定。同一算子对象出现两次时，每个条目都保留自己的系数、
求力路由和执行边界。融合的动量与位置更新保留两个来源条目。原生仿射执行器
从一个整步时长推导两次半步动量更新，因此标准十项模式仅用于判断能否启用
该优化。其他分裂方式沿用声明的顺序和系数。签名检查仍读取当前 `op_list`
以识别改动。

测试工具 `tools._prepared_runtime_reference.runtime_path("reference")`
在准备阶段需要重新绑定压力时拒绝对照。历史 NPT 内核对每个轴都施加
MTK 修正，因此仅在受控分量恰为 `("x", "y", "z")` 时才允许该融合。
只控制一个或两个法向轴时，解释器分开执行动量与位置算子，并在
`report["fallbacks"]` 中注明。测量历史融合内核耗时时应排除这些运行。

最多 128 个节点/请求的准备序列现生成固定的 Python 调用顺序，源码只使用内部数字绑定名，不拼接用户提供的文本。有请求的节点保留嵌套上下文管理器有效期，无请求节点不创建 `ExitStack`。钩子可信类型判断移至准备阶段，不透明回调返回后仍检查结构；超长序列保留解释执行。法向 NPT 融合片段提前准备轴索引、维度和时间参数，启动前对当前数组和返回的力统一检查一次；不缓存设备数组指针、几何有效性或力有效性。`tools/_prepared_runtime_reference.py` 与 `_prepared_fusion_reference.py` 冻结原解释器和融合片段供配对测速。Python 调用计数与吞吐测速分别运行；生成的调用顺序仍由 Python 执行，并非原生 MD 循环。

可选 `_native_npt` 扩展只持有静态法向轴、原子数、时间系数及 Python 分配器/类型引用。每次调用重新取得并检查当前连续 FP64 CuPy 数组和设备，再分配独立输出；不保存跨调用的设备指针或系数。每段仿射演化只启动一次 CUDA 内核，在块共享内存中按原顺序计算系数，再更新独立输出，禁用 FMA 收缩。位置和晶胞仍在原有的两个几何通知边界分别发布；力请求保留原作用域，不支持的返回布局使用同一力结果回退到 CuPy。内核遵循当前 CuPy 流，预热使用独立临时状态，内核错误交给已有失败轨迹处理，执行器不进入 checkpoint。只有标准序列、配置及提供者通过检查后才选中；auto 模式的此片段不包含物理力内核。测试工具 `tools._native_execution_reference.native_path(False)` 可禁用原生选择；`python -m tools.benchmark_native_execution` 使用输入速度，分别测量 generic/CuPy/仅原生仿射/native 并记录实际原生启动次数。应以独立进程交替重复，`--profile` 和 `--diagnostic` 与无探针完整步计时分开。

原生链执行器在准备阶段绑定四阶子步时间。控压链在当前流的一个 CUDA 内核内完成全部递推；原子温控链由 C++ 调度子步，每个子步从当前动量重新计算动能项并调用原有 CuPy 求和。动能 `pow(p, 2.0)` 单独编译，保留与 CuPy 默认一致的 FMA 选项；链递推禁用 FMA。临时存储由每次调用独立持有，所有当前数组在写入前检查。原有验证、动态温度/自由度、链末端哑元及原位更新语义不变。覆盖链辅助方法时回退，并作为不透明回调边界；修改这些方法或四阶权重后须重新准备。预热只使用临时状态。测试工具 `tools._native_chains_reference.chain_path(False)` 在准备阶段禁用链特化，提供仅原生仿射对照；链调用计数确认实际执行，不能仅依据二进制存在。本轮仍非完整 C++ 模拟循环，Python 分派减少本身不证明吞吐提升。

准备后的原生温控链可将动量缩放与下一子步动能项生成合并：先舍入并发布每个更新后的 FP64 动量，再计算 `pow(p, 2.0)/m`，每个子步仍执行一次原有 CuPy 求和，每次调用独立持有临时存储。最后一个子步只缩放，不跨子步解析递推动能。控压驱动力内核可先逐元素相加物理和动能 virial，再提取分量，避免总张量临时数组。内置分量提取延后至回退时执行；自定义分量回调保留原有顺序。不支持的存储继续使用普通表达式。

`Simulation.prepare()` 通过 `pydyn.dynamics._execution` 构建实例独有的计划；`compile_force_plan` 仍只扩展属性请求，不证明缓存有效。计划节点绑定算子调用、原请求作用域和几何通知。公开 run 入口、独立 step 入口及不透明回调边界检查结构签名；不支持的 ensemble 覆盖仍调用原 step。标量温压目标和数组内容保持动态输入，不将固定指针或编译计划写入 checkpoint。

内置法向 MTTK NPT 的首个相邻动量/位置片段可由 `pydyn.dynamics._npt_fusion` 执行。一个系数内核加一个流演化内核，保留半步/整步系数、单位转换、有序 MTK 修正和禁用 FMA 收缩的 FP64 运算。输出独立持有存储。力布局不支持时，使用已取得的力结果调用 `MomentumOp._apply_forces`，避免重复求值；其他提供者和未知钩子保持边界。预热只使用临时状态。动态邻居准备、提供者快照、链演化及偏置提交仍独立执行。

以原容差验证准备/通用轨迹和沉积历史跨模式续算。性能对照使用相同初态的通用执行、仅准备分派、准备加融合三条路径，仅在测试工具中禁用融合。准备成本与无探针完整步分开统计，不从局部内核收益或波动内的中位数变化推断吞吐改善。首轮实现保持显式开启的实验功能。


## HotPP 真实联合验证

`tests/gpu_checks/hotpp_consistency.py` 必须独立运行，因为 pytest 的公共 fixture
会模拟 Torch。脚本以同一权重比较普通 MiaoForceModel、PreparedInference 和
独立 ASE `(i,j,S)` 邻居表＋eager FP64 模型；可选 TorchScript 输入须逐张量匹配
eager 权重。检查缓存复用、原位坐标更新、`publish_fresh_cache`、完整 virial，
并逐步对照 NVE/NVT/NPT 的位置、速度、盒子及温控/压控状态，NPT 盒子必须实际变化。
记录模型、结构和代码哈希，机器相关结果不入库。分段小体系短跑不替代性能测速
或长时间系综分布验证。

## Prepared 与 resident 执行约定

device 准备按首次使用顺序从执行计划收集算子的 evaluator，并按身份去重。
可选的系综 evaluator 只参与签名检查、兼容性检查和不透明边界的失效操作。
resident 执行要求恰好一个算子 evaluator。缺失或存在多条路由时，
在分配前给出原因，hybrid 报告也保留该原因。

`pydyn.dynamics._execution` 将算子结构和路由冻结在实例专属计划中。公共 run、直接 step 入口及不透明回调之后重新验证结构；数值数组与热力学目标保持实时读取。生成调用序列仅绑定内部数值名称，保留力请求作用域、算子顺序、几何通知和异常退出。原生 pointwise 降低只接受不可变的受支持程序，不编译任意用户源码。未知算子形成显式 Python 边界，在确认游标继续前完整失效并验证 provider；部分步骤失败后锁定轨迹。

可选 resident 后端拥有设备状态缓冲区，使用独立数据预热，仅捕获受支持的内置 graph 节点。普通力提供者的资格检查不得为此导入 `pydyn.bias` 或 Torch。共享 NEP 候选邻居适配器要求三维全周期和版本化 ABI；不受支持的 provider 继续执行受检 Python 请求。报告应区分实际执行的原生区域、hybrid 边界及 fallback；graph 提交数不能写成 CUDA kernel 数。checkpoint 恢复后重新建立计划，不恢复 graph 指针。分别验证普通与原生完整步骤、续算和 provider 缓存。

NEP 驻留循环与普通 Python 读取分别使用独立的引擎。`SharedNeighborList`
按需创建 Python 端的 Verlet 邻居表。`native_support()` 与 `ResidentExecution.key()`
统一使用生效的 `(delay, every, check, safety_check)` 重建调度，初始值为
`(0, 1, True, True)`。建表后签名使用实际设置。即使回调读取诊断量，
仍需在不透明回调返回后复核计划。观测请求在算子请求作用域之外执行，
可能填充 Python 端的力缓存。单独统计额外的物理求值，保留已经提交的沉积前
偏置结果供下一次动量更新使用。

### 原生扩展构建和加载

参见[构建选项](user_manual_zh.md#原生扩展构建选项)和
[安装核验](../TESTING.md#verify-an-installed-wheel)。setuptools 按所选扩展组合
隔离构建目录，每个 CMake 工程在本次构建中只配置一次，并使用全新缓存。
直接使用 CMake 时也需指定新目录、当前 `Python_EXECUTABLE` 和目标
`CUDA_ARCHES`，构建常驻执行器时再加 `-DPYDYN_WITH_TORCH=ON`。
`libneighbor` 的 CUDA 设备链接需禁用 pybind11 隐式启用的链接时优化。
源码包须包含原生构建所需文件。默认安装无需单独安装 sampling 包。

在准备执行时查找可选模块。只有加载常驻扩展时才为它导入 Torch。
在绑定常驻缓冲区或捕获图之前检查算子计划、Torch、CUDA 和 C++ ABI。
安装损坏时保留原始导入错误。文件哈希校验留在独立工具中。工具记录
Git 提交、编译器、CUDA 编译参数、Python、依赖、相关 Torch ABI 及 SHA-256。
`requested_arch` 与 CMake 缓存只表示输入。用 `cuobjdump` 逐库读取实际镜像，
将 cubin 与 PTX 目标分别记入 `cuda_images`。每个库的 cubin 目标集合须与
请求完全一致，PTX 不能替代缺失的 cubin。安装后按同一请求和记录复核已加载的库。
这些检查用于识别受测产物，不保证重复构建逐字节相同。报告、二进制及测速结果不提交。

## 原生 NEP 后端约定

`pydyn/forces/native/nep_bridge.cu` 持有 GPUMD NEP 对象和 GPU 缓冲区，
内部搜索路径在 GPU 上把 AoS 坐标转换并周期性包裹为 SoA。CuPy 输出视图保留 engine 所有者，
在模型对象销毁或原子数变化后，旧视图仍保持有效；同一 engine 的下次求值会覆盖力。
原生 virial 顺序 `xx yy zz xy xz yz yx zx zy` 转为完整笛卡尔张量。
普通调用以模型输入行数、坐标、盒子、元素和 PBC 的精确快照缓存完整 E/F/virial，
不依赖 context；动量和偏置历史变化不使物理势失效，几何/元素原位编辑须失效。
固定盒子的 fresh 调用复用元数据。
`invalidate_results()` 同时清除结果与静态绑定，保留 GPU 分配。
独立校验的元数据快照在结果失效后保留：仅元素变化时下载编号并向量化映射。
新库提供 `pydyn_nep_configure_cell`，NPT 只传小型盒子/PBC，不再上传元素类型。
旧库兼容路径复用主机类型映射，但变盒时仍上传类型；须重新构建库才能启用新入口。
更换 engine 时清空元数据。fresh 始终重算并清除旧快照；仅显式设置
`publish_fresh_cache=True` 才发布新快照和完整结果，默认 False。
`evaluation_count`、`type_mapping_count`、`configuration_count` 分别统计实际求值、
类型映射和原生元数据更新次数。拒绝非默认 CUDA stream。

新库还提供 `pydyn_nep_configure_device_cell`：盒子参数是 GPU 指针，PBC 和可选类型
仍是主机指针。engine 持有 GPU `Box`/`ExpandedBox`，内核直接读取；构建补丁
`tools/nep_device_patch.py` 检查源码锚点，不支持的布局明确拒绝。求逆和扩展在 GPU
完成，保留原生 FP64/FP32 精度划分，但不承诺与 CPU 运算逐位一致。配置时只下载
有效性、大小盒选择、三个网格维数，共五个整数；主机分配/调度及原生邻居重建检查
仍会同步。GPU 和主机路径在变盒时均强制重建邻居。配置失败后清除元数据快照，
因为 GPU 缓冲区可能已被修改；恢复旧盒子也必须重新配置。

构建脚本 `tools/build_nep_backend.py` 只修改构建目录中的 GPUMD 源码副本：
把主机端 `exit(1)` 转为异常、保证析构不抛异常、禁用隐式 `run.in`/DFT-D3。
另禁用 `neighbor.out` 诊断及计数下载；GPU 盒子补丁修改几何读取和邻居失效，
不改 NEP 描述符/力公式。记录源码、补丁、设备盒子头文件和库的哈希，不修改外部 checkout。
当前适配基于 GPUMD `256ae010`；内部搜索路径仍受原生邻居容量和密度限制。
模型、构建快照、二进制和机器相关验证证据不入库；分发后端须保留 GPL-3.0-or-later 声明。

旧库的 `neighbor.out` 诊断输出由 Git 忽略；整个 `benchmarks/` 同样忽略。
验证脚本默认写入 `benchmarks/fast/nep_native`。实际求值前及任何失败调用都会清空结果，
保证失败时不暴露旧结果。PyDyn 近邻路径检查坐标／盒子有限性，原生内部路径只
校验盒子；两者均不扫描全部输出有限性，调用方须按需检查输出。

### 外部近邻和共享服务约定

新库导出 `pydyn_nep_configure_types` 和 `pydyn_nep_compute_external`。
后者接收设备 AoS 坐标、int32 邻居编号、int64 CSR 行起点、FP64 笛卡尔周期像位移
及安全行容量上界。打包内核按元素相关的径向／角向 cutoff 筛选并生成原生 SoA 平面。
构建补丁跳过 `find_neighbor_list_small_box`，改用动态 stride；各类盒子均复用
现有显式位移描述符、力和 ZBL 内核，不执行其内部搜索，也不受固定 2000 stride
限制。容量增长不截断，int32 平面索引溢出明确拒绝。累加顺序可与原生不同。
Python 候选 cutoff 略向外扩以覆盖 FP32 边界误差，物理 cutoff 由原生筛选保持。
必须保留不同周期像，包括自身周期像，不能仅按原子对去重。

可选 ABI `pydyn_nep_compute_candidates` 用 int64 周期像三元组和设备 FP64 行优先
盒子代替笛卡尔偏移。只有精确内置 Verlet／共享视图在库支持时使用；旧库与未知
提供者保留筛选偏移路径。候选 CSR 行起点和整数像仅在重建时更新；打包内核以
相同的非 FMA FP64 运算生成当前偏移，再执行原生 FP32 元素相关径向／角向 cutoff。
必须筛选整个候选图，包括 skin 和其他组件更大的 cutoff，候选最大行数仍是容量上界。

`Simulation` 在初始化、正步数 `run`、直接调用 `step`、准备执行和每次观测
回调返回后，沿算子的实际属性请求路径检查邻居绑定。嵌入式 MC 由更新器通过
`force_requests()` 声明能量路径。包装层向可选的
`validate_neighbor_binding(properties, *, state=None)` 传递子组件实际读取的
属性和当前状态。每对原子只能返回一个像的邻居表可实现 `validate_image_coverage(state)`。
旧 CUDA 表在公共入口和搜索时分别检查盒子。
没有回调的连续内部步省去驱动层重复遍历。提供者在使用邻居表时
仍检查各自的绑定，覆盖直接调用。

自定义 HotPP 邻居表须声明 `list_type="full"` 和 `cutoff` 或 `rc`。索引使用
整数，笛卡尔偏移使用有限的 FP32 或 FP64 数值，数组均位于状态所在设备。
外部数据在索引或添加珠子偏移前检查索引范围和有限性。提供者负责返回范围内
的所有周期像。较宽的表在计算边数预算和构造模型输入前筛去多余的边，缺失的边
无法通过筛选补回。半径匹配的内置邻居表保留各自原有的截断运算。

可选的 `NeighborView.edge_demand(state)` 诊断从最近一次重建中读取保留的主表
候选边总数与单行最大值，按当前筛选后 CSR 的行长计算视图需求。每个周期像独立计数，
半表遵循原有方向约定。不可变的主机计数区分 `n_owned`（未声明归属的扁平输入为
`None`）、`n_centers` 和 `n_slots`。结果只描述模型专用筛选或填充前的几何视图，
不能替代周期像校验、保证存储有效期或授权修改模型上限。普通邻居查询不运行此诊断。

`SharedNeighborList.bind` 在绑定前收集全部 `NeighborRequest`，不接受不支持外部
近邻或已经执行的组件。每轨迹的主 Verlet 表按最大 cutoff 加 skin 建立；精确几何
快照控制刷新，小 cutoff 复用主表几何内核的距离平方，每种筛选掩码只压缩一次，
再共同索引各边数组。候选边仅在重建时排序，相同需求
复用数组和 CSR。数组按只读借用约定使用，近邻安全检查独立于力缓存。
各消费者直接检查自身多周期像、MIC 和容量契约，或委托具有相同声明的内置视图。
`NeighborRequest(image_mode="minimum", max_neighbors=...)` 声明全 PBC、FP64、
唯一最小像和容量要求，晶胞高度须严格大于两倍 cutoff。`find_minimum_pairs` 复用
主服务已校验的当前晶胞，以一个 GPU 扫描检查周期像、重复边及容量并生成有序 int64 边。
仅相同需求、相同构型共享检查结果；晶胞变化后即使不重建拓扑也须重新校验。
host box 传输仍存在。未知提供者保留完整检查，不能通过同名方法或信任标志跳过。
物理力合成规则不变。

筛选几何按需生成：仅 NEP 查询候选表时不生成笛卡尔偏移、筛选掩码或筛选 CSR；
其他消费者仍从同一个已校验图获取精确 cutoff 视图。
内置 NEP 共享路径一次查询直接获取 CSR；自定义外部提供者仍检查类型和索引范围。
CSR 行起点从有序中心编号在 GPU 直接查找，容量取建表时已经统计的候选最大行数，
是安全上界而非本步实际最大值，因此不再逐步下载容量标量。空行和 Verlet 复用时
邻居跨 cutoff 也必须满足上界。消费者边界仍做精确几何匹配，检测未通知的原位修改。

纯几何快照把 FP64 坐标、整数元素及盒子的精确比较合并为一次扫描／归约，
保留参数、PBC 和类型检查；不支持的布局退回通用比较，不使用近似相等或假定修改已通知。
邻居安全检查独立地合并有限性、元素、不变盒子位移和盒子变化标志，仅同步一次状态。
变盒策略默认 `cell_policy="lammps"`：参考和当前盒子的周期方向高度都严格大于
两倍候选半径且全 PBC 时，用盒子角点位移扣减 skin。轴对齐盒子的原点固定为零，
只需高角点位移；一般盒子取八角点位移中的最大两项之和。剩余 skin 不得为负，
在带浮点保护余量的半 skin 阈值处或超过阈值即重建。采用的是 LAMMPS
`Neighbor::check_distance` 描述的规则，保留 PyDyn 的保守浮点余量和调度外安全检查。
保存建表时每个原子的整数绕行数，以融合 GPU 扫描扣除该固定绕行数对应的周期像
偏移变化，再检查位移。不可逐步重新包裹来比较，否则会隐藏整盒跳跃。
无 PBC 时只检查笛卡尔原子位移；小盒子多周期像及混合 PBC 变盒时仍用仿射安全界，
不能把单盒角点界直接用于任意周期像倍数或无界的非周期分数坐标。
`cell_policy="deformation"` 显式选择旧仿射策略，`"rebuild"` 在任意变盒时重建，
共享服务将策略传给主表。各策略使用相同搜索、周期像排序、精确快照和 NEP 候选 ABI。
外部 NEP 入口不需要主机盒子；PyDyn Verlet
仅在盒子改变时下载以校验和计算形变界；主机 PBC 直接读取，设备 PBC 仍须下载。
不能宣称整条路径没有 CPU 传输或同步。共享搜索不代表完整 MD 加速，
还须计入筛选、快照、CSR／SoA 转换和显式周期像内核成本。
`tests/test_shared_neighbors.py` 对照独立 ASE 周期像近邻；
`tests/test_nep_external.py` 覆盖盒子／周期像、ZBL、逐元素 cutoff、空表和元素变化
的原生 E/F/virial 一致性。这不等于独立 NEP 公式验证或长时间系综验证。

`tests/test_nep_contract.py` 不执行 GPU 计算。可选 GPU 测试需要
`PYDYN_NEP_LIBRARY` 与 Ga/N 模型的 `PYDYN_NEP_MODEL`。
`tools/validate_nep_backend.py` 使用 GaN 检查静态数值、九分量应变导数、
未包裹坐标和 100 步轨迹，再测完整 NVE；该脚本会启动 GPU 工作，应明确选择执行。
原生对照证明接口一致性，不等价于独立 NEP 实现验证；旧驱动器的测速结论不能直接
套用到更新后的上游驱动器。

#### 离线比较边容量预留

在仓库根目录导入[离线工具](../tools/edge_reserve.py)，
无需 CUDA 即可分析已保存的 `EdgeDemand` 计数。
每个序列保持相同的体系、布局、视图（含全表或半表的方向约定与各个独立周期像）
和单位。记录 cutoff、skin、密度、温度和可比历史数据的来源。工具只接收非负整数对
`(n_edges, max_neighbors)`。初始主表用 `(candidate_edges, candidate_max_neighbors)`。
可选的 `shell` 在初始构型上略微增大 cutoff，统计新范围内的**全部**边。

先冻结预估，再采集独立轨迹。固定比例对照 `margin` 增加 20% 后向上取整。
提供历史数据时，分别取初始视图与各历史帧在两个维度上的最大值。

```python
from tools.edge_reserve import assess_reserve, estimate_reserves

estimates = estimate_reserves(
    (10, 3), (20, 6), shell=(14, 5), history=[(14, 2), (12, 4)]
)
frames = [(10, 3), (12, 3), (10, 4), (14, 5), (14, 5), (8, 2)]
reports = {k: assess_reserve(v, frames) for k, v in estimates.items()}
assert reports["initial"]["miss_counts"] == (3, 3)
assert reports["initial"]["growth_events"] == 3
```

按总边数和单行最大值分别读取峰值 `peak`、相对初始预留的最大缺口
`max_shortfall`、超限帧数 `miss_counts`、最大闲置 `max_excess` 与平均闲置
`mean_unused`。某一维超限时该维闲置为零。例中任一维超限的帧占比
`miss_fraction` 为 4/6。回放只将超限维度扩至
`max(needed, ceil(1.2 * previous))`。同帧同时扩容在 `growth_events` 中记一次，
在 `growth_counts` 中每维各记一次。实际缓冲区变化另行记录。
预估不会设置运行时默认值，也不能替代当前构型和容量检查。

### NPT + sampling 优化进度

以下基线针对 `6d1a464`，具体实现状态另列。用户提供的 RTX 5090
完整 NPT + sampling 步计时为：PyDyn Shared 13.195 ms，原生
GPUMD/GPU-Sampling 约 6.147 ms；尚未独立复现。NEP、邻居列表和
cache/snapshot 的分项分别为 4.227、2.036、0.684 ms，需先确认是否嵌套，
才能归因或相加。原生完整步计时也没有采用相同的探针设置。

1. **配对诊断工具已实现。** `python -m tools.benchmark_sampling_pairs` 为新旧路径分别创建独立轨迹，保持相同输入并交替运行顺序。无分项探针的完整步测速与带同步的诊断分开运行。诊断记录包含/扣除子调用的墙钟耗时，以及 `pydyn_nep_compute_candidates` 和旧过滤 CSR 的实际调用数；候选路径未启用时直接失败。报告记录动态库/模型/源码身份、组间波动、诊断 p95 和探针开销。这些数据不是独立 CUDA 内核耗时。显存采样区分包含其他进程的设备用量、CuPy 池和 Torch 分配峰值，不能据此声称精确的单进程总峰值。原生产任务的历史差距仍需使用其实际输入复现。
2. **候选图直接生成 sampling pairs 已实现。** `NeighborView.find_minimum_pairs` 更新共享候选图后直接按采样 cutoff 筛选，FP64 位移和距离平方运算顺序与普通过滤路径一致，禁用 FMA 收缩。融合扫描生成选择结果并检查最小周期像，稳定压缩保留重建时的排序并生成 int64 pairs，发布前完成重复边和容量检查（按行路径见第 16 项）。容量按有效采样邻居计数，不按更大的主候选图计数；不同周期像不通过去重静默丢弃。仅通过检查的结果进入精确几何/request 缓存。其他消费者的普通视图与笛卡尔偏移仍按需生成。即使无需重建，几何变化后也须重新筛选距离；公开接口及采样 ABI 不变。
3. **采样生命周期比较已融合。** 当前 CUDA 设备上的连续 FP64 数组通过一次 GPU 扫描/归约比较偏置自身持有的坐标和晶胞快照，仅回读一个检查状态。每次调用仍精确比较数值并检测原位修改；不支持的存储布局保留分别调用 `array_equal` 的回退。NaN 仍不相等，检查遵循当前 CuPy 流。快照的独立所有权与创建时机不变。`--comparison geometry` 对照冻结的 `512adb8` 分别检查实现，两条轨迹都使用候选 pairs；诊断单独记录检查与快照复制耗时。跨提供者快照复用仍待开发：必须定义内部有效期，保留晶胞/元素/PBC 和参数失效、未知提供者检查、回滚及续算安全性。不能只凭步号复用，NPT 子步会在同一步内改变几何。
4. **对角 NPT 仿射演化已融合。** 内置的仅含法向分量配置（各向同性、各向异性或选定法向轴）对位置、动量和晶胞行向量采用 FP64 逐分量指数演化。私有分派依据配置保证对角结构，不通过近似比较设备数值猜测；含剪切分量、自定义配置和不支持的 dtype 保留 `solve_linear_evolution` 的对称特征值分解。融合内核保留零速率 `exprel` 极限、负子步、MTK 修正、当前 CuPy 流和输出独立所有权，不改算子分裂、链递推、力求值规划或 checkpoint 状态。`tests/test_npt_linear_flow.py` 对照标量解析解、谱分解参考、定向轨迹和回退；真实 NEP 采样测试在既有容差下对照沉积历史轨迹及续算。后续第 5–16 项已优化候选排序、输出校验、NPT 系数准备、精确比较、原子动能准备、晶胞动量驱动力运算、邻居分箱前处理、搜索命中缓存、输出流交接、静态外功梯度后处理、箱内稳定排序和 sampling 按行压缩。快照创建及跨提供者生命周期共享仍是独立待研究项；进一步修改仍须独立的无探针完整步对照。

5. **候选图重建排序已按中心原子分行。** 两遍计数/填充搜索本身已输出连续的中心行。最大行长不超过 1024 时，通过块内双调排序按 `(j,Sx,Sy,Sz)` 排列新生成的各行，周期像采用有符号 int64 比较，保留重复键和不同周期像；生成的 CSR 行边界沿用至下次重建。更长的行保留全局字典序排序。此私有原位操作只接受独立持有的搜索输出，不能处理借用视图；不改变搜索几何、保护余量、skin、容量、重建调度或精确快照失效规则。`tools/_neighbor_sort_reference.py` 保留旧全局排序，供独立配对轨迹使用；`tests/test_candidate_sort.py` 覆盖空行、块容量边界、大整数周期像、重复边保留和回退。

6. **采样输出处理减少重复主机传输。** 同设备上的普通 CUDA 张量，若均为连续 FP64 且合计不超过 131072 个元素，则合并到最多 1 MiB 的临时存储后统一归约有限值状态；更大或异构输出保留分别归约、堆叠标量状态后一次回读的路径。合并检查失败时重新检查原张量，定位首个无效字段。必需输出的形状、dtype 和设备检查保留，CPU、混合设备和张量子类继续串行验证，并按字典顺序报告首个失败字段。不缓存检查结论：候选求值和提交时均重新检查可变输出。适配器只在同设备、同 CUDA 流上复用固定 virial 排列索引，转换后的 virial 仍独立持有重排存储。历史、克隆、事务顺序和 checkpoint 内容不变。`tools/_sampling_outputs_reference.py` 保留串行检查及每次创建索引的实现，供回归和完整步配对测试使用。

7. **仅含法向压控的 NPT 演化直接准备轴系数。** 内置配置和连续 FP64 操作数在小内核中由晶胞动量及质量计算三个指数/exprel 系数对，再用第二个内核更新晶胞、位置或动量，避免构造速率矩阵、速度数组及单位换算后的力数组。动量内核按分量顺序对法向速率求和，除以 `active_count * N`，仅在受控法向轴施加该 MTK 修正。源项除质量或换算单位后，再乘以步长和 exprel。系数每次重新计算，不跨状态变化复用。含剪切、自定义配置、覆写速率构造方法和不支持的布局保留矩阵/谱分解路径。`tools/_npt_coefficients_reference.py` 在配对轨迹和测速中恢复原矩阵准备流程。

8. **精确几何比较直接归约到状态标量。** 力缓存和 sampling 的已检查连续 FP64 快照使用并行块比较及每次独立的状态标量，避免完整布尔掩码和额外归约。浮点数仍按数值精确相等比较：NaN 不匹配、正负零匹配；同 dtype 整数 species 保留全部位。PBC、参数、扩展、dtype、形状和设备检查仍在原有边界执行，不支持的存储保留通用比较，每次在当前 CUDA 流初始化独立状态。`tools/_geometry_reduction_reference.py` 保留原掩码归约用于配对验证。

9. **原子温控器合并动能逐元素准备。** 内置 NHC 在支持的连续 FP64 数组上用一个逐元素内核计算 `pow(p, 2.0)/m`，保留原 CuPy 求和，将求和后的能量单位换算移入随后执行的链式内核。每个四阶子步仍根据当前动量重新计算动能，不跨子步沿用旧值。链权重、递推、虚拟端点、动量缩放、验证和 checkpoint 不变。自定义算子、实例方法覆写和不支持的存储继续使用原准备路径，`tools/_thermostat_kinetic_reference.py` 保留该实现供配对验证。

10. **晶胞动量驱动力运算已融合。** 经检查的内置路径保留原总/动能 virial、静态外功梯度和动态晶胞体积计算。一个小内核提取法向或对称剪切分量，减去外功梯度（或体积乘动态目标），按原顺序加入活跃法向 MTK 修正和轴耦合，关闭 FMA 后更新晶胞动量。不会把静态非静水外功替换成瞬时目标压力。未知配置、分量/耦合方法覆写及不支持的数组保留原分量运算。输入只读借用，仅更新原晶胞动量；`tools/_npt_drive_reference.py` 保留未融合运算，用于精确分量测试和完整轨迹测速。

11. **cell-bin 前处理融合 winding 和分箱运算。** 保留原 FP64 分数坐标和笛卡尔包裹矩阵乘法，检查内核合并有限值/范围校验与整数 winding 生成；另一内核按原顺序完成减原点、缩放、floor、clip 和 int64 cell ID 构造，并关闭 FMA。分箱内核同时将内部生成且已 clip 的 ID 计入长度受限的 int64 直方图，省去通用 bincount 的范围回读；任意外部 ID 仍需通用校验。非法分数坐标仍在发布候选图前报错，状态标量每次独立且遵循当前流。全周期边界恒为零/一，省去无用的极值归约和回读；混合及非周期晶胞仍使用实际极值。不支持的存储和 bin 范围保留原数组运算，搜索距离运算、周期像枚举、排序、cutoff、skin 和重建判据不变；第 12 项另述 count 阶段缓存及按需 fill。`tools/_cell_prepare_reference.py` 保留原前处理，用于精确候选图及轨迹对照。

12. **搜索计数时缓存有界的行前缀。** 对 128–65,536 个原子，count 内核在不超过 64 MiB、当前流独占的临时数组中保留每原子前 64 条邻居/周期像记录，同时继续统计全部边。容量内的行按原扫描顺序直接写入 CSR；溢出行执行原来的精确 fill 搜索。显式周期像、FP64 cutoff 运算、带符号 int64 winding 还原、排序和重建判据不变。小体系及临时空间超预算的体系保留两遍搜索。`tools/_cell_capture_reference.py` 冻结原两遍建表，用于候选图和轨迹对照。这是以临时显存换取减少重复距离计算，不是增加邻居数上限。

13. **采样输出统一进行流交接。** 保留原 Torch virial 重排；对当前共同 CUDA 设备上的精确类型、连续 FP64 张量，若生产流与消费流不同，在全部输出就绪后统一记录并等待一个事件。同一流无需事件。每个输出仍通过独立 DLPack capsule 持有 Torch 存储，保留 bias/force 借用别名以及重排后 virial 的独立所有权。张量子类、其他布局/dtype/设备及共轭或负视图保留逐张量通用转换。模型、有限值和 commit 校验不变，不引入主机就绪令牌或无管理指针。`tools/_output_handoff_reference.py` 保留原逐项流协商，用于测试和测速对照。

14. **静态外功梯度后处理已融合。** 经检查的连续 FP64 路径保留 CuPy 原来的带选主元 LU 分解，再用一个当前流内核完成行列式符号/log/exp 后处理和两次 3×3 矩阵乘法。保留奇异状态、张量外功模型、压力/sigma 原位修改和独立输出所有权；目标压力为零时也不跳过计算。未知 LU 签名或结果布局、显式线性代数错误检查、自定义外功对象及不支持的存储沿用原表达式。`tools/_work_gradient_reference.py` 冻结原表达式，用于矩阵、非静水/剪切轨迹及沉积历史续算对照。性能验收依据完整步配对计时，不以矩阵微基准替代。

15. **箱内原子采用稳定局部排序。** 对内部共同生成的 IDs、计数和偏移，先将原子编号分散写入各箱，再在当前流中用 bitonic 排序恢复每箱原子编号升序。结果与原稳定全局 `argsort` 顺序相同，候选扫描顺序和有界捕获前缀不变。临时数组和输出均由本次调用独立持有；单箱超过 1024 项或索引范围不支持时保留全局排序，空表返回独立 int32 空数组。`tools/_cell_bin_reference.py` 保留原建图实现，用于精确候选图和独立轨迹对照。该私有生产者路径不接受任意外部 CSR。

16. **最小周期像 pairs 按候选 CSR 行压缩。** 经检查的路径按候选顺序扫描每行，将选择结果压成位图并计算有效边数，同时检查显式周期像与 MIC 的一致性、跨 warp 分块重复边及有效行容量。仅对行计数求前缀和；错误字位于扫描范围之外，总边数和错误状态一次回读，检查通过后才分配并发布 pairs。第二个内核按原顺序写出 int64 pairs，不再生成全局有效边索引数组。FP64 距离运算、精确几何快照和按 request 缓存不变。缺少规范 CSR 行边界或存储不支持时保留候选掩码压缩；未知提供者仍独立检查。`tools/_pair_compaction_reference.py` 冻结原方法，用于测试和测速。

性能验收仍逐项进行：稳定的局部分项收益与无探针完整步结果分开报告。完整步中位数下降若小于组间波动，不能认定吞吐量已改善。单独的状态回读或标量分派微基准不足以支持改变快照所有权或删除精确比较；跨提供者快照有效期复用仍是独立研究项。

验收应包括现有容差下与原生 NEP 的能量/力/完整位力一致性、独立 ASE
`(i,j,S)` 邻居对照、cutoff 穿越、空列表与容量失败、晶胞/周期像模式及支持的
回退路径、原地修改、真实 CV/偏置 NPT、沉积高斯和断点续算。
性能验收以无分项探针的稳态完整步为准，固定输入、NEP/CV 产物、设备、
cutoff/skin、系综、步长和输出频率；记录预热与 GPU 后台负载，至少五组配对
重复，报告中位数/p95、力求值次数、重建次数、候选/有效边数、同步及显存占用。
诊断使用扣除子调用的分项计时或 CUDA 时间线，单独说明探针开销；不能用单个
内核或纯 NEP 的提升代替完整步收益。机器相关原始报告与产物哈希保存在已忽略
的输出目录，不写入维护文档。

[English](developer_manual.md) | 中文

本手册介绍 PyDyn 的架构与扩展约定。
适用于添加力模型、系综、状态扩展、最小化器、观察器或示例的贡献者。

## 单体系 NVE 基线

在 Git 检出目录按 [P05 复现实验](../TESTING.md#p05-single-system-nve-calibration)
操作。为每次运行预留一张 GPU 和新的输出目录，保持软件环境不变。两个工具均使用
`Simulation.run`、未经 `prepare` 的 `VelocityVerlet` 和共享全邻居表。可选
PyDyn 搜索配原生 NEP（`--potential nep`，用 `--library` 或
`PYDYN_NEP_LIBRARY` 指定库），或可信的 HotPP TorchScript
（`--potential torchscript`）复现原对照。
[Flash 验证](../TESTING.md#additional-nve-runs-with-flash)采用
`--potential flash`，配合可信的 eager 模型和相同权重的 ASE 导出文件。
验证工具在构造时选择固定版本的引擎，保留现有优化接口的默认行为。除计时外，
还要核对实际融合层、径向模式、图捕获次数和容量。ASE 读取的末帧必须全周期。精确重放时请提供动量。
缺失动量时，工具根据 `--seed` 和以 K 为单位的 `--temperature` 采样高斯动量并
去除质心动量。`--dt` 使用 ps，`--skin` 使用 Å。

`python -m tools.benchmark_nve` 用新进程轮换三种负载。通过 `summary.json`
核查路径、模型、库、初态和设备指纹，以及各次计时和离散程度。启动计时覆盖 GPU
库导入至驱动初始化。预热在同一条轨迹上推进，包含首次模型求值，进入计时窗口后
沿用全局步数。三种负载均在相同的保存边界切分运行。`quiet` 无输出。
`production` 每 `--observe-every` 步写入总能量和温度，`frequent` 每步写入。
后两者的 ms/步和模拟 ns/日均计入日志刷新与关闭、至少两个不同路径的周期 NPZ
发布及最终设备同步。计时结束后再回读观测和存档步号。

独立诊断进程逐步同步。`result.json` 记录邻居重建、观测与保存步号、步末同步
耗时、力请求次数，以及推进和观测实际触发的模型调用次数。仅在符合
[S10 前提](architecture_zh.md#s10-验证依据与发布决定) 时，用含预热的总步数
核查冷启动 `2n`/`n + 1`。整卡占用和 CuPy 内存池保留量仅在预热后和步边界
采样，可能漏掉瞬时峰值。Torch 分配器峰值覆盖该进程的生命周期。各项统计彼此
重叠，不能相加。存档核心 GPU 数组字节数只表示逻辑载荷。在 PATH 上提供
Nsight Systems 并追加 `--nsys`，可按方向统计 CUDA 复制活动及同步 API 的
CPU 耗时。每条跟踪在独立进程中覆盖计时窗口。须检查分析器警告。缺测项为
`null`，同步 API 耗时可能包含主机开销。

用相同体系参数运行 `python -m tools.validate_large_cell`，在 `report.json`
中核查独立数值参考和新进程续跑结果。省略 `--limits` 时仅记录校准数据。
可先在 GPU 上用 `--collect-only` 采集，再以相同输出目录运行 `--analyze-only`
在 CPU 上复核。所有生成文件均留在版本库之外。

## 设计原则

### 温压控链融合

原子/正则自旋 NHC 与 MTTK 晶胞热浴把每个子步的串行链递推合并为一个 FP64 CUDA
内核。三个四阶权重、子循环数、正反向 kick、末端虚拟变量和算子顺序均不变。
原子/自旋动能归约与动量缩放仍逐子步执行；压控链在内核中对活跃分量求和，
缩放后重新计算动能。不开启 fast-math/FMA 收缩，遵循当前 CuPy 流，链状态留在 GPU，
checkpoint 格式不变。非连续或非 FP64 链数组仍走原 CuPy 递推；校验、自由度与
动量缩放语义仍由算子负责。`tests/test_chain_fusion.py` 覆盖不同链长/子循环、
负时间步、非默认流和等向/定向/剪切 NPT 对照；数值一致不等于系综统计收敛。

- 运行时数组数据存放在 CuPy 中。仅在 ASE I/O 等边界 API 处转换为 NumPy。
- 使用 [`pydyn/forces/properties.py`](../pydyn/forces/properties.py) 中的规范力属性名称。
- 在输入/输出边界明确标示单位，并在算子和力模型内部使用 PyDyn 内部单位。
- 优先使用精简协议，避免全局类型耦合。公共结构协议位于
  [`pydyn/protocols.py`](../pydyn/protocols.py)。
- 状态扩展必须通过描述符注册，并应携带足够的元数据，以拒绝不兼容的复用。
- 示例是 API 接口的一部分。当功能引入新工作流时，应添加或更新示例。

### 在哪里校验

在工作流首次接收输入或允许修改输入时校验，并在依赖该输入的状态被改写前完成。
例如，在两次 `run()` 之间把外压从 1 GPa 改为 5 GPa，代表新的加载阶段。
整组替换目标时漏填某个受控轴是可预见的输入错误，应在该边界发现。如果两个耦合轴的压力调度
可能在运行中出现分歧，就在相应步检查已经求出的目标值。已有校验的前提仍然成立时，
沿用其结果。逐算子重复校验或引入 GPU 与主机同步时，应能说明它防止了哪种具体错误。

## 包结构

| 领域 | 文件 | 职责 |
| --- | --- | --- |
| 状态与扩展 | [`pydyn/state.py`](../pydyn/state.py) | 原子数组、ASE 转换、扩展注册表 |
| 模拟上下文与调度 | [`pydyn/context.py`](../pydyn/context.py), [`pydyn/schedules.py`](../pydyn/schedules.py) | 热力学目标、压力转换、调度值 |
| 动力学驱动器 | [`pydyn/dynamics/driver.py`](../pydyn/dynamics/driver.py) | 初始化、步进、观察器生命周期 |
| 系综与算子 | [`pydyn/dynamics/ensembles`](../pydyn/dynamics/ensembles) | 算子分裂动力学 |
| 动力学初始化器 | [`pydyn/dynamics/initializer.py`](../pydyn/dynamics/initializer.py) | 速度和正则自旋动量初始化 |
| Monte Carlo | [`pydyn/mc`](../pydyn/mc) | move、sampler、独立驱动器和嵌入式 updater |
| 力模型与路由 | [`pydyn/forces`](../pydyn/forces) | 力属性提供器与求值器 |
| 最小化 | [`pydyn/minimize`](../pydyn/minimize) | 自由度适配器、FIRE、优化驱动器 |
| 邻居表 | [`pydyn/neighbors`](../pydyn/neighbors) | CUDA 和小晶胞邻居表 |
| 观察器 | [`pydyn/observers.py`](../pydyn/observers.py) | 日志记录、验证、轨迹、检查点 |
| 插件 | [`pydyn/plugins.py`](../pydyn/plugins.py) | 可选的运行时注册辅助工具 |
| 示例 | [`examples`](../examples/README.md) | 可执行的工作流文档 |
| 测试 | [`tests`](../tests) | 回归测试与协议矩阵 |

## 算法子系统边界

`pydyn.dynamics`、`pydyn.mc` 和 `pydyn.minimize` 各自拥有算法与驱动器。
动力学包包括原子 MD、自旋 LLG 和 TSPIN；其公共类采用惰性导出。
导入动力学包、基础算子或插件时，不应加载 CuPy、Torch 或具体 GPU 积分器。

三种驱动器共享 State 及扩展、上下文、力求值、观察器和结构协议。
`Simulation` 按 `dt` 推进物理时间，`MonteCarlo` 按 sweep/attempt 采样且没有
物理时间字段，`Minimization` 按广义力收敛条件或最大迭代数停止。
嵌入式 MC 通过 updater 协议组合，不要求统一驱动器继承体系。

**执行范围。** 三种驱动器均在构造时绑定仅限关键字的参数
`execution_scope="single_gpu"`。在写入轨迹前拒绝 `"partitioned"` 和其他不支持的值。
`driver.execution_scope` 为只读属性，选择后端、回退和清除计划均不改变它。
单卡执行无需建立通信。读取属性不会触发集体通信。

所有组件都必须支持单卡上的完整体系，包括包装器的子组件、后加的观察器、
动态解析出的约束、温压日程和替换后的力提供器。只有驱动器选择执行范围，
组件没有独立的范围声明。保留各接口的输入和设备检查。若更改已准备的 MD 计划所依赖的结构，
请重新调用 `prepare()`。

`MTTKBarostatExtension.static_external_work()` 保留对动力学外功数据类型的
函数内导入；状态扩展仍位于 `state.py`，因此这里保留了跨子系统的类型依赖。

## 模拟生命周期

`Simulation.initialize()` 按以下顺序执行：

1. 如果系综提供 `validate_context`，则验证系综的模拟上下文。
2. 将调度解析为 `ResolvedSimulationContext`，验证钩子和提交方法签名。
3. 运行初始化器。
4. 让每个算子扩展状态。
5. 验证必需的状态扩展。
6. 验证必需的力属性。
7. 应用约束。
8. 初始化可选 updater。
9. 调用 `on_initialize(sim)` 并初始化观察器。

**归约与事件边界。** Maxwell 初始化在约束投影前按全体系动能缩放动量。
每次去除质心运动都要计算总动量和总质量。保留 `op_list` 中同一算子的每次调用。
标准 `MTTKNPT` 每步调用两次原子热浴，每次包含 `tloop * len(FOURTH_ORDER_COEFFS)`
个子步，每个子步都用当前已舍入的动量重算动能。两次晶胞动量更新各用当时的构型维里和
动能维里。每次调用活塞链包含 `ploop * len(FOURTH_ORDER_COEFFS)` 个子步，
每个子步在缩放前后分别计算活塞动能。几何变更后，在下一次读取前通知钩子。
自定义整步重写按一次不透明调用处理。

在完成步 `k`，`Simulation.step()` 按 `(k, t)` 解析本步传播条件。`before_step` 和
传播结束后，冻结的 `pydyn.dynamics.StepCandidate` 保存 `step=k+1`、`time=t+dt`
（ps）、`conditions` 和 `conditions_clock=(k, t)`。依次将它传入
`update(state, candidate)`，每次更新后立即使受影响的力结果失效。接着对每个历史
钩子调用一次 `after_step(sim, candidate)`。这一过程中公开进度保持在 `(k, t)`。

全部提交成功后一次性更新两个计数器。先调用 `on_output(sim)`，再按注册顺序调用
到期的观察器。观察阶段收到保存请求时，先结束当前批次，完成所有回调和力的延迟校验，
再发布检查点。保存间隔发生变化时也结束批次，按新间隔检查当前步是否到期，
再决定下一批长度。预备和混合执行沿用这些边界。常驻循环在设备上逐步验证提交，并报告
已完成的连续步数。自定义更新器和钩子保留 Python 调用。

常驻分段内若已有若干步在设备端提交，随后发生错误，则报告完成的步数和时间，
禁止发布正在写入的缓冲区。静态偏置的 Python 结果和时钟一起保留在上次成功发布的
边界。单独推进时钟会把旧的力结果误标为当前值。

初始化写入、传播、更新、提交、输出或延迟校验失败时，即使没有钩子也调用
`_mark_failed(error)`。先锁定，再对每个 `on_error(sim, error)` 通知一次。
清理时保留原始异常，禁止重放部分执行的步骤。提交失败时不观察、不保存。
输出失败时保留已完成进度，丢弃待保存请求。

只有驱动器在预检失败时能确定尚未修改状态或抽取随机数，才允许在同一实例上修正。
PIMD MTK 在为 `trajectory_seed` 包装初始化器列表之前检查是否缺少珠初始化器，
独立 MC 在调用采样器之前检查温度。MD 在调用初始化器或 `extend_state` 之前
设置 `writes_started`。因此，即使 `MaxwellBoltzmannDistribution()` 在抽取动量前
就报告缺少温度，模拟仍会锁定。

## 力属性协议

新模型推荐继承 `ForceModel`。普通求值也支持满足 `ForceProviderLike` 协议的
普通 Python 对象，只需实现 `compute()` 并提供 `results` 字典。

规则：

- 当能力验证应采用严格模式时，声明 `implemented_properties`。
- 在 `compute(state, context, properties)` 中，使用相同的规范键将每个明确请求的结果写入
  `self.results`。
- 使用 `begin_compute()` 前完整声明 `cache_state_fields`、`cache_context_fields`
  和 `cache_parameter_key()`。任一字段声明为 `None` 表示未知，默认不复用结果；
  空集合才表示无此类依赖。旧的 `cache_inputs_same` 钩子已由这些声明替代。
- 不要返回诸如 `"energy"` 的临时属性名称；应使用 `POTENTIAL_ENERGY` 或
  `MAGNETIC_ENERGY`。

这个最小力模型接收 `State`，读取 `state.local.r`，用短名称 `"r"` 声明缓存依赖。

```python
import cupy as cp
from pydyn import ForceModel
from pydyn.forces.properties import FORCES, POTENTIAL_ENERGY, VIRIAL


class HarmonicForce(ForceModel):
    implemented_properties = [FORCES, POTENTIAL_ENERGY, VIRIAL]
    cache_state_fields = frozenset(("r",))
    cache_context_fields = frozenset()

    def cache_parameter_key(self):
        return (self.k,)

    def __init__(self, k):
        super().__init__()
        self.k = k

    def compute(self, state, context, properties=None):
        properties, should_compute = self.begin_compute(state, context, properties)
        if not should_compute:
            return

        if FORCES in properties:
            self.results[FORCES] = -self.k * state.local.r
        if POTENTIAL_ENERGY in properties:
            self.results[POTENTIAL_ENERGY] = 0.5 * self.k * cp.sum(state.local.r**2)
        if VIRIAL in properties:
            self.results[VIRIAL] = cp.zeros((3, 3), dtype=float)
```

通过 `ForceEvaluator` 使用：

```python
from pydyn import ForceEvaluator

force_evaluator = ForceEvaluator.from_model(HarmonicForce(k=1.0))
```

对于混合提供器，请使用 `ForceRegistry.register(properties, model)`。
通过 `mapping`、`register()` 或任何一次 `default_model` 赋值设置提供器时，
须在写入前拒绝 `ForceEvaluator` 及其子类的实例。此规则也适用于
`ForceRegistry.from_model()` 和 `ForceEvaluator.from_model()`。

`group_by_model(properties)` 按首次使用顺序返回只读映射。
可迭代 `.items()` 或直接用注册的实例查找。转换为 `dict` 可能合并比较相等的实例，
遇到不可哈希的提供器还会报错。普通请求和 fresh 请求均按实例身份分组。
MC 能量缓存失效时，每个选中的实例只接收一次通知。只有全部请求项都属于
同一实例时，才能使用提供器的局部能量差。

一次请求可以直接向 A 取力，再从包含 A 的组合取能量。组合可能再次调用 A。
输入不变时，A 须在整次请求中保持先前交出的力有效，包括嵌套调用、前瞻、
`compute_fresh` 以及先调用 `invalidate_results()` 再执行 `compute()` 的刷新回退。
只要借出的值仍有效，就可以删除缓存条目。NEP 可以在原力缓冲区重算相同输入的力，
把能量写到该位置则会破坏先前的力。必要时由提供器分开存放各项输出或交出独立结果。

求值器直接借用结果，不探查提供器内部结构，也不检测存储重叠。提供器须隔离仍在使用的
输出和缓存，保证结果在调用流上就绪。其他流复用存储前须等待调用方最后一次读取完成，
附带输出也遵守此顺序。DLPack 视图本身无法约束后续写入。旧版偏置适配器只将刷新请求
转交给所选的物理路径。显式全量失效仍会覆盖整个基础注册表。

力提供器能力声明依次查找实例属性与完整 Python MRO。
`ForceModel.implemented_properties = []` 是兼容占位符，不代表空能力集合；
子类显式声明的空列表代表空集合，`None` 则将验证交给返回结果。显式 registry
路由继续保持既有优先级。

DPA4C 是限定版本的适配器，要求 Torch 2.11.0 / CUDA 12.8。升级时必须在目标
环境重新验证 DeepMD 私有 runner/输入接口、图顺序和 dtype、能量/力/维里输出，
以及 fresh/cache 等价性。元数据测试须可独立于该环境运行；未经真实模型执行验证
不可放宽版本锁。

### 公开结果快照

`Simulation` 允许在初始化后的完整边界以及提交后的输出阶段读取。读取时校验
已准备的计划，并按求值器实例身份选择算子的实际请求。没有算子时使用系综
自身声明的请求。更新器的所有权和兼容属性不参与选路。显式 `route`
优先于 `default_force_route`。此偏好仅用于诊断，不计入检查点身份。

若没有算子请求势能或维里，检查原子力路径能否提供该属性，不能试算候选模型。
检查各算子所用求值器的当前注册表，显式属性映射优先。力模型可以嵌套组合。
`ForceEvaluator` 实例不能用作分量或注册表中的模型。对所有分量声明的属性
递归求交集，包括零权重项。在注册时、初始化和固定计划前，以及用户全量
失效时，从内到外逐层刷新声明。恢复时先刷新声明，再比对检查点身份，
无需重放初始化。筛选候选路径和检查历史时不更改声明。
普通积分步无需额外遍历。

`BiasedForceEvaluator(base, bias)` 适配器沿用物理求值器当前的属性路由。
若显式映射和独立的默认模型使物理提供者集合可能随可选输出变化，只对这对
求值器与模型保留原始请求，计划签名中省略其可变输入字段。其他请求仍受
写入边界约束，缓存失效仍按实际输入字段判断。已准备的路由变化后须重新准备，
包括 `base` 的路由变化。

校验所选属性的邻居绑定，再用已发布的条件调用
`ForceEvaluator.compute`。校验结果后在当前流上复制。普通 Python 模型可返回
FP32 力或标量势能。内部借用与线性组合仍要求 FP64。总量缓存的有效期可能
长于分量包。若 `component` 指定的分量缺少所请求的值，则按需重新组合该属性。
按名称返回直接分量时，不乘本层权重，保留该分量内部的权重。

普通 `compute` 必须保持科学历史。有检查点状态或兼任已注册钩子的求值器和
提供器须实现 `validate_result_read(sim, properties)` 才能支持公开读取。
若后续普通请求会改变历史或使用错误的结果包，此纯检查必须报错。任何分量求值前，
须根据实际请求检查选中的求值器和提供器。即使只读取具名分量，也须递归检查
各层组合，包括要求保留的分量势能和零权重项。
pyGAS 校验轨迹、已提交的时钟和精确几何，
然后复用或重新发布沉积前的结果包。普通积分步无需增加历史复制或校验。

### 轨迹绑定和短期读取

单卡、无历史模型可通过内部模块 `pydyn.forces._binding` 复用同一定义。
每条轨迹调用一次 `bind()`。每个 `ForceDefinition` 工厂须返回提供器，
由 `bind()` 构造外层 `ForceEvaluator`。默认路由或显式路由的工厂若返回
求值器，绑定时均须拒绝。工厂须在目标设备上分别创建所有可变资源，
包括 NEP 引擎或 HotPP 模型，以及共享邻居服务。配置和模型文件须保持固定。
能力、依赖与检查点身份仍由实际提供器声明。

```python
from pydyn.forces._binding import ForceDefinition, borrow_result

definition = ForceDefinition(lambda: HarmonicForce(k=1.0))
first = definition.bind()
second = definition.bind()
history = []

def record(sim):
    evaluator = sim.ensemble.force_evaluator
    with borrow_result(evaluator, sim.state, sim.conditions, [FORCES]) as result:
        history.append(result.retain()[FORCES])
```

分别将这两个普通求值器传给各自的 `VelocityVerlet`，在需要记录的轨迹上调用
`sim.attach(record)`。显式属性路由可用
`definition.bind({VIRIAL: definition, POTENTIAL_ENERGY: other})`。
默认提供器只创建一次，能量交给另一个定义。

每次只借用一个提供器的无历史结果。诊断读取按请求检查 FP64 CuPy 存储、
设备及物理形状，力对应归属原子行，能量和维里为全局量。提供器依赖描述
当前输入，不能据此判定结果可复用。所有读取都应在调用流上提交，
NEP 仍仅支持默认流。原始数组只能读，退出代码块时借用到期。
若此前输入发生变化、结果失效或提供器再次求值，则提前到期。
仅 `retain()` 复制数据。动量更新仍直接读取力，编译区段不支持其布局时，
回退路径只消费一次已取得的力。

### 单卡模型输入与结果范围

Python 提供者可在每次调用 `compute()` 时构建只读的 `ModelInput`，
按原有协议发布 `results`，无需修改积分器或原生循环。
[周期弹簧提供者](../tests/test_model_view.py) 用四个归属原子、两个计能中心、
六个依赖槽和十行力贡献表示五条有向边。其 `topology` 在当前设备上提供
以下整数 CuPy 数组，索引从零开始。

| 输入 | 含义 |
| --- | --- |
| `slot_owners` | 每个槽对应的归属原子行。多个槽可指向同一个原子。 |
| `center_slots` | 每个计能中心对应的槽。归属原子不能重复。 |
| `derivative_slots` | 每行力贡献对应的槽，按模型输出顺序排列。 |
| `edge_centers`、`edge_slots` | 每条有效边的中心序号和邻居槽。 |
| `images` | 形状为 `(n_edges, 3)` 的有符号整数像偏移，非周期方向为零。 |

索引数组均为一维。同一原子对的不同周期像须保留，同一对归属原子在同一方向、
同一周期像上最多出现一次。排除零像自环。坐标和晶胞使用 FP64 CuPy 数组，原子序数使用整数
CuPy 数组。三个布尔周期性标志也可放在主机上。槽内坐标不含像偏移，
`view.displacements` 给出以 Å 为单位的 `r_j + image @ box - r_i`。

在下面的 `compute()` 片段中，提供者自行提供 `topology` 和求值函数
`evaluate`。`raw_results` 只包含本次请求的键。

```python
from pydyn.forces import ModelInput, ResultScope

view = ModelInput(state, **topology)
raw_results = evaluate(view, properties)
scope = ResultScope(forces="derivative", potential_energy="center", virial="center")
self.results = view.resolve(raw_results, scope)
```

三项范围均须声明。结果使用同一设备上的 FP64 CuPy 数组。

| 键 | 分项贡献 | 已归约结果 |
| --- | --- | --- |
| `FORCES`（eV/Å） | `"derivative"` 物理力 `(n_derivatives, 3)` | `"owned"` 归属原子力 `(n_owned, 3)` |
| `POTENTIAL_ENERGY`（eV） | `"center"` 各中心能量 `(n_centers,)` | `"global"` 标量 `()` |
| `VIRIAL`（eV） | `"center"` 各中心完整张量 `(n_centers, 3, 3)` | `"global"` 张量 `(3, 3)` |

`resolve()` 在发布前按 `slot_owners[derivative_slots]` 累加带符号的力，
并对各中心的贡献求和。返回的结果独立于模型原始缓冲区。求值后丢弃视图。
评估器输出仍按借用处理，观察器保存历史时须复制数组。

### 可选加速力计算生命周期

普通失效时，`ForceEvaluator`、`LinearCombinationForceModel` 和 MC 适配器
`ForceEvaluatorEnergy` 调用所选提供器的 `invalidate_results()`，成功后不再额外清理。
若没有这个钩子，只清空公开的 `results` 字典，保留数组内容。调用方不会读写
`provider.state`。全量失效也覆盖不依赖 `State` 的提供器。

`ForceModel.invalidate_results()` 清空 `results` 和 `self.state` 中的输入快照，
保留独立管理的邻居表和运行时资源。若私有结果缓存需要响应外部失效，
提供器须在这个钩子中自行清理。部分失效时，若查询依赖或核对精确缓存命中出错，
调用方仍会尝试使该提供器的结果失效。若钩子抛出异常，调用方会尽力清空其
`results`。两种情况下都会继续通知其余选中的提供器，再抛出首个异常。
再次使用私有缓存前，应先成功重置或重建出错的提供器。

`ForceEvaluator.compute_fresh()` 优先调用提供器的 `compute_fresh()`，否则要求
先通过可靠的 `invalidate_results()` 使结果失效，再调用 `compute()`。两种能力
均没有时明确报错。求值失败时，求值器尝试清理出错提供器的结果，不发布部分结果。

精确快照只复制声明字段，比较值、shape、dtype、设备、扩展类型、模型输入行数和参数键，
不使用数值容差。扩展字段写作 `spin.spins` 等属性路径；context 字段是 context
属性名。legacy 自旋方向、模长和完整磁矩在修改通知中属于同一失效域，
`spin.momenta` 独立。参数键可含标量、数组和嵌套 list/tuple/dict；参数或权重未纳入键时，
更改后必须显式调用 `sim.invalidate_caches()`，编译模型权重变更应重建 provider。
动能、kinetic virial 和完整 conserved energy 仍按当前动量与扩展状态组装。

优化 Verlet 自己保存独立力数组，并检查 provider 身份、`state.local.n_owned` 和参数键。
它要求力仅依赖几何，且无约束和 hook。在外部修改坐标后调用
`sim.invalidate_caches({"local.r"})`，同时通知积分器和 provider。

`OptimizedMiaoForceModel` 与 `DPA4CForceModel` 支持构造参数
`publish_fresh_cache=False`。开启后 fresh 成功即保存精确快照供普通读取复用；
HotPP 发布 runtime 已产生的属性，DPA4C 只发布本次请求并物化的属性。
DPA4C 开启时立即验证输出，不将尚未完成有限值检查的 batch 结果发布为缓存。
关闭时保留原 fast 路径；`begin_batch()`/`end_batch()` 的有限值检查机制仍有效。

### 算子需求规划与修改通知

只有具体算子类显式声明 `planning_mode = "read_then_write"` 且
`reads` 和 `modifies` 均已知，才允许属性预取。算子须在写入状态之前，
对当前构型请求全部 `required_properties`。读取或写入范围未知时停止预取。
规划器按求力评估器与提供者的实例组合逆向扫描，仅在提供者的输入仍有效且缓存
支持精确复用时合并相容的请求。
实际计算仍在原 op 的读取处发生，顺序和时间系数不变。普通执行遇到路由或声明
变化会重新规划。准备执行后，即使将提供器替换为比较相等的实例，也需重新
调用 `prepare()`。
未知子类、实例覆盖 apply 和内部访问预测结构的 `SIBSpinOp` 保持不透明，
后者仍对当前态和预测态各求一次力。首版不跨 step、constraints 或任意 observer 前瞻。

updater 的 `update()` 返回修改字段集合；空集合表示无持久修改，`None` 或未识别
字段表示未知。Simulation 在每个 updater 后立即通知相关 evaluator 和积分器。
MC proposal 的 `metadata["changed_fields"]` 仅在接受并 commit 后汇总到
`sampler.last_changed_fields`；拒绝不报告持久修改。完整能量试探在 apply 后先
失效再计算，拒绝则回滚并清除 trial 缓存；已接受 trial 的精确有效结果可以保留。
`synchronize()` 只对声明完整精确缓存的 provider 使用普通读取，未知 adapter 强制刷新。

### Verlet 邻居服务

`VerletCudaNeighborList` 在 `cutoff + skin` 构建 GPU 全表或半表，并在每次
返回时按请求的物理 cutoff 过滤。它支持正交和斜晶胞、混合周期性、整数镜像、
变胞与显式失效。默认安全检查可在 `every`/`delay` 调度允许复用之前提前重建。

offset 是 FP64 CuPy 数组，满足
`edge = state.local.r[j] - state.local.r[i] + offset`；`last_image_shifts` 提供相应的
整数镜像。消费者必须根据自身累加约定选择全表或半表。checkpoint 不保存邻居缓存，
因此恢复运行时应调用 `invalidate("restart")`。

## 系综与算子协议

`Ensemble` 按 `op_list` 中的顺序执行各个 `(operator, timestep_fraction)`。
用 `reads` 声明 `apply()` 直接读取的状态字段，用 `modifies` 声明可能写入的字段。
原地更新的字段须同时列入两项。核心字段使用[物理标识](#state-核心字段)，
扩展沿用 `spin.spins` 等名称。用 `required_extensions` 列出所需的扩展槽位。
调用 `self.force_evaluator` 的算子另用 `required_properties` 声明求力请求。
提供者自行声明其输入。

读写声明各自独立。缺省或 `None` 表示未知，`()` 表示空集。
`Ensemble.reads` 和 `Ensemble.modifies` 分别按首次出现的顺序返回去重后的字段元组。
只要一个算子的某项声明未知，即使其他算子声明了字段，该项汇总结果仍为 `None`。

迁移坐标更新算子时，仍通过 `state.local.r` 访问坐标，改用
`modifies = ("atom.position",)` 声明写入。旧声明 `("local.r",)` 和 `("r",)`
都解析为同一标识。普通、预备和混合执行在仅写入坐标后、下一个算子执行前，
均以 `{"r"}` 调用一次 `geometry_changed`。写入 `system.cell` 时通知 `box`。
在两次运行之间从外部修改坐标后，调用 `sim.invalidate_caches({"local.r"})`。

**迁移自定义算子。** `Operator.modifies` 的默认值已由 `()` 改为 `None`。
写入范围未知时，驱动会保守地向几何钩子同时通知 `r` 和 `box`。在带 pyGAS 偏置的
`MTTKNPT` 积分步中，如果在首次读取力或维里前插入沿用该默认值的记录算子，
这次读取可能触发偏置在步初构型上提前求值。随后更新坐标时，pyGAS 已有待提交的
求值结果，因而会停止该步。

若只需在整步完成后读取并输出数据，可用 `sim.attach(callback, interval=1)` 注册观察器。
若需要在特定子步只读状态，请显式声明 `modifies = ()` 并列出实际读取的状态字段。
下面第一个算子只记录子步时长，第二个算子保存独立的晶胞快照。

```python
from pydyn.dynamics import Operator


class RecordSubstep(Operator):
    reads = ()
    modifies = ()

    def apply(self, state, context, dt):
        self.last_dt = dt


class RecordCell(Operator):
    reads = ("system.cell",)
    modifies = ()

    def apply(self, state, context, dt):
        self.last_box = state.box.copy()
```

修改状态的算子须声明所有可能写入的字段。写入范围未知时保留 `modifies = None`。
这些声明描述 Python 扩展如何访问状态。原生编译还会独立检查算子实现和元数据。

下面的算子直接读取动量，通过评估器取得力并更新动量。

```python
from pydyn.constants import Constants
from pydyn.dynamics import Operator, operator_effects
from pydyn.forces.properties import FORCES


class MyMomentumOp(Operator):
    planning_mode = "read_then_write"
    reads = ("atom.momentum",)
    modifies = ("atom.momentum",)
    required_properties = (FORCES,)

    def __init__(self, force_evaluator):
        self.force_evaluator = force_evaluator

    def apply(self, state, context, dt):
        results = self.force_evaluator.compute(state, context, properties=[FORCES])
        state.local.p += dt * results[FORCES] * Constants.e_to_mv2


effects = operator_effects(MyMomentumOp(force_evaluator))
assert effects.reads == effects.writes == ("atom.momentum",)
assert effects.force_evaluator is force_evaluator
assert effects.required_properties == (FORCES,)
```

`operator_effects(op)` 返回规范化后的声明和算子使用的评估器实例，不触发求力。
`force_evaluators()` 只声明归属。多个算子可以使用同一个评估器。

```python
from pydyn.dynamics import Ensemble, PositionOp


class MyEnsemble(Ensemble):
    def __init__(self, force_evaluator):
        self.force_evaluator = force_evaluator
        self.op_list = [
            (MyMomentumOp(force_evaluator), 0.5),
            (PositionOp(), 1.0),
            (MyMomentumOp(force_evaluator), 0.5),
        ]


ensemble = MyEnsemble(force_evaluator)
assert ensemble.reads == ("atom.momentum", "atom.position", "atom.mass")
assert ensemble.modifies == ("atom.momentum", "atom.position")
```

`Simulation.initialize()` 检查所需扩展，并在各算子自己的求力路径上验证其请求的属性。

## 从 ASE 导入原子动量

`State.from_atoms()` 将 ASE 原子动量乘以 `1000 * ase.units.fs`，得到
amu·Å/ps。`CheckpointFrame.to_atoms()` 导出时除以同一因子。
显式指定 `momentum_units="pydyn"` 可保留已用 PyDyn 单位表示的动量数值。
两种模式下，ASE 结构没有动量数组时均导入零动量。

## 外部结构导入时的晶格基

`pydyn.transform_cell_basis` 接受 3×3 行向量晶胞，以及标量或长度为 3 的 PBC 标志（布尔值或整数 0/1），按 `(new_box, U)` 返回 `float64` 晶胞和 `int64` 换基矩阵。两个数组均独立拥有存储，使用输入晶胞的数组后端和设备。两个选项均关闭时返回原基和单位矩阵。数组调用方可将所选基传入 State 构造函数。`State.from_atoms` 在晶胞传到设备前，共用同一实现对 ASE 输入换基。它默认返回状态，指定 `return_transform=True` 时也返回主机上的 NumPy 换基矩阵。复制、检查点恢复和传播均使用保存的晶胞。

基矢按行存储，将各步换基复合到整数矩阵 `U` 中，并用实验室坐标系中的原始基矢构造 `H_new = U @ H_old`。纯约化满足 `det(U) = +1`，左手胞转右手胞满足 `det(U) = -1`。三维全周期时输出晶胞须具有 Niggli 约化度量。两根基矢周期时，在其平面内做 Gauss 约化，仅修改 `U` 中与两根周期矢量对应的行列子块，适用于不相邻的周期槽位。一维和零维周期约化返回单位矩阵。即使只有部分方向周期，右手化也要求三根输入基矢满秩。分数坐标和周期映像的行向量从旧基到新基右乘 `U⁻¹`，从新基回到旧基右乘 `U`。笛卡尔数组保留实验室坐标分量，位置保留输入所处的周期映像。

## State 核心字段

`pydyn._state_fields.CORE_FIELDS` 只描述字段。稳定标识和版本定义物理含义。
`path` 从当前 `State` 解析。通过 `state.local` 读写原子字段。
访问已移除的顶层属性会引发 `AttributeError`。注册扩展时这些名称仍为保留名。
替代方式见[脚本迁移表](user_manual_zh.md#状态)。

| 字段标识（版本 1） | 访问路径 | 轴顺序 | 单位 |
| --- | --- | --- | --- |
| `atom.position` | `local.r` | 原子、笛卡尔分量 | Å |
| `atom.momentum` | `local.p` | 原子、笛卡尔分量 | amu·Å/ps |
| `atom.mass` | `local.m` | 原子 | amu |
| `atom.atomic_number` | `local.atomic_number` | 原子 | 1 |
| `system.cell` | `box` | 晶胞基矢、笛卡尔分量 | Å |
| `system.periodicity` | `pbc` | 晶胞基矢 | 1 |
| `system.atom_count` | `n_global` | 标量 | 1 |

`State._bind_core` 为构造、ASE 导入、MD 恢复预检和三个驱动的恢复发布建立
新的 `LocalAtoms` 容器。预检暂存的浅副本不写入原容器。绑定时使用已有数组，
不额外复制。同布局替换不改变 `state.local.n_owned`，单卡上的
`state.n_global` 直接读取该计数。本地数组按归属原子数分配，全体系归一化使用原子总数。
模型使用各自的中心数和输入槽数，边界副本不计入归属原子数。

`CACHE_FIELDS` 和 `CACHE_ALIASES` 将物理标识、依赖名和路径映射到同一字段。
仍可用 `"r"`、`"p"` 等短名称声明依赖。依赖原子总数时使用 `"system.atom_count"`。
依赖名 `"n_global"` 仍然有效，已移除的 `"N"` 不再参与映射。遇到未知修改仍保守失效。
`BeadView` 等扁平的模型输入保留自己的数组和表示本次求值行数的 `N`。

保留 `State` 原有的构造器关键字。驱动器 NPZ v1 和 v2 按各持久化字段的 `name`
存储数据，六个键仍为 `r`、`p`、`m`、`atomic_number`、`box` 和 `pbc`。
原子总数由单卡布局确定，不单独写入 NPZ。初始化前动量可以为空，
周期性标志可以是主机端元数据。现有 NPZ 单位表省略无量纲字段。
离线读帧程序无需 GPU 库即可导入这些描述。
回退时请一起恢复原代码、配套脚本和对应存档。

保持同一驱动器内的 `State` 对象身份不变。使用时解析 `state.local`，
通过 `field.read(state)` 获取当前值。每次进入回调，以及每次 `run()`、`step()`、
准备、清除计划、恢复存档、替换数组或重新绑定后，重新获取所有者、数组和切片。
`backend="auto"` 也遵循此规则。旧的 CuPy 和 DLPack 视图可能指向已复用的存储。
在访问有效期内用 `.copy()` 或 `State.copy()` 保留历史。

模块导入时从 `r`、`box`、`atomic_number` 和 `pbc` 确定几何依赖，
常规力求值不遍历描述表。在配置或存档边界，`extension_owners(state)`
按对象身份对当前注册名分组。注册发生变化后须重新分组。
扩展仍自行定义其科学字段和恢复逻辑。

`State.copy()` 复制 `PERSISTENT_FIELDS` 中的数组，按对象身份对每个
扩展调用一次 `copy()`，再按原槽位顺序注册，保留交错排列的别名。
恢复时，`match_on_restore` 要求质量、原子序数和周期标志完全一致。
若存档含动量而新驱动器尚未设置动量，`layout_if_absent` 提供坐标数组
的布局，用于校验和选择目标设备。恢复时不运行初始化器。

`RESIDENT_FIELDS` 排除可作为主机元数据的周期标志。每个扩展的数组只
绑定一次，同时保留全部槽位与对象的对应关系。若同布局的 ASE 导入替换了
`state.local`，则在导入数组或清除计划并解除绑定前重新确定当前所有者。
力缓存快照通过 `CACHE_FIELDS` 从本地字段的两种写法找到同一个当前值。

## 状态扩展

扩展可添加自旋、恒温器变量或恒压器变量等可选状态域。

规则：

- 定义稳定的 `descriptor`，例如 `"spin"` 或 `"nh_thermostat"`。
- 扩展名必须为非空字符串，不得以 `_` 开头或覆盖 State 的数据、方法、属性。
  注册失败不修改注册表；重复注册已有扩展名会替换扩展；删除未注册名称为空操作，
  不会删除 State 核心字段。
- `state.register_extension(extension)` 默认使用 `extension.descriptor`，
  可用 `name=` 指定其他名称。实际注册名的首段不能是 `atom`、`system` 或
  `local`，带点的名称如 `atom.anchor` 也受此限制。PyDyn 从 `CORE_FIELDS`
  中的物理标识和访问路径自动派生这些保留命名空间。发生冲突时，注册接口在
  修改 `State` 前抛出 `ValueError` 并提示更名。
- 实现 `copy()`，使缓存状态与复制状态相互独立。
- 实现 `configure_same_as(other)`，使缓存和复用的模拟能够检测不兼容配置。
- 对于动态辅助变量，将配置元数据与动态变量分开存储。例如，
  `NHThermostatExtension` 会存储恒温器质量，以及创建这些质量时使用的 `t_tau`、
  `tchain`、目标温度和粒子自由度。

用法：

```python
spin = state.get_extension("spin", required=True)
```

若扩展不存在，`required=True` 会抛出包含有用信息的异常。

**迁移扩展。** 若弹簧的牵引点原先使用 `atom` 槽位，请在构造模拟前改用
`state.register_extension(anchor, name="tip")` 注册。同步更新所有槽位引用，
包括引用该扩展的算子 `reads` 和 `modifies` 声明。力模型通过
`state.get_extension("tip", required=True)` 获取牵引点，并用
`cache_state_fields = frozenset({"atom.position", "tip.position"})`
声明对两个位置的依赖。核心标识 `atom.position` 仍指向 `state.local.r`。
在两段运行之间将牵引点沿 x 方向移动 0.05 Å 后，通知驱动 `tip.position` 已变化。
对于自定义扩展，驱动可能保守地同时清除其他缓存结果。

```python
sim.run(1)
sim.state.get_extension("tip", required=True).position[0] += 0.05
sim.invalidate_caches({"tip.position"})
sim.run(1)
```

定长自旋温度使用 `SpinExtension.get_spin_temperature` 的方向矢量估计式；
`SpinMTTKNPT` 委托给该实现，并复用分母接近零时的处理。对于只依赖方向的
哈密顿量，磁矩大小不得额外缩放这一诊断量。

## 最小化架构

最小化分为三个部分：

- `DOFAdapter`：将状态变量的一个子集映射到优化器坐标。
- `FIRE`：根据广义力更新坐标。
- `Minimization`：管理循环、力求值、收敛检查和观察器。

适配器声明 `required_properties`，然后将力求值器的结果投影到自身的自由度空间。
这样，原子、晶胞、自旋和复合优化就可以统一使用同一个驱动器。

参考示例：

- [atomic-fire](../examples/minimize/atomic-fire/README.md)
- [spin-fire-vse2](../examples/minimize/spin-fire-vse2/README.md)

`AtomDOF.set_x` 和 `CellDOF.set_x` 可将 `state.local.r` / `state.box` 替换为输入
坐标的视图。旧数组引用和 DLPack 视图不会跟随替换。提供器必须重新读取当前数组，
并在存储身份或布局改变时重建视图及捕获执行；调用方不可假设最小化各步之间几何
缓冲区身份不变。

## Monte Carlo 扩展架构

`pydyn.mc` 核心刻意采用结构协议，并且不依赖具体拓扑。`MoveLike` 验证状态并
返回 `ProposalLike`，但不了解目标分布；`TargetDistributionLike` 将能量差转为
log target-weight ratio；只有 move 提供
`log q(current|trial) - log q(trial|current)`；`EnergyLike` 提供总能量，并可选
提供局部差分。`MetropolisSampler` 在 log 空间组合这些量，并拥有调度、RNG、
缓存和统计。上述通用协议均不导入 canonical spin 类。

### Proposal 事务

pending proposal 只能沿一条终止路径完成：

```text
pending --apply--> applied --commit--> committed
   |                    |
   +------revert------> reverted
```

`PatchProposal` 只保存受影响的数组元素，不复制完整 `State`。重复 apply、commit
或 revert 都会报错。pending 状态直接拒绝不会写数组；apply 后拒绝会按逆序恢复
patch。试算发生非预期异常时，采样器会分别尝试回滚和使提供器缓存失效，不增加
计数。即使清理再次失败，也会重新抛出原始异常。非有限试算能量属于确定性
普通拒绝，不得污染当前状态或能量缓存。

局部差分与全能量路径的执行顺序有意不同：

```python
# 此时 current state 尚未修改。
current = energy.total_energy(state, conditions)
proposal = move.propose(state, conditions, rng)
delta = energy.delta_energy(state, proposal, conditions)

if delta is None:
    proposal.apply()
    trial = energy.total_energy(state, conditions)
    delta = trial - current
# 否则 proposal 仍为 pending，trial = current + delta。
```

局部差分接受时，sampler 才 apply/commit，并使 provider 的旧状态缓存失效。
全能量接受时，provider 已缓存 trial state。全能量拒绝会 revert，并使 trial
缓存失效。MD 等外部所有者修改状态后必须调用 `synchronize()`。

`MetropolisSampler.synchronize(state, conditions)` 在刷新能量前调用各 move
可选的 `synchronize_state(state, conditions)`。该钩子只刷新派生数据，
不抽取随机数，也不推进计数器。每个磁性 move 在设备上独立保存掩码快照。
同步时将当前掩码与快照比较，绑定或内容变化时重建活跃位点索引。
嵌入式 updater 在每个到期批次开始时同步一次。批次内的 proposal 只核对
对象身份并复用索引，不扫描掩码。

`MetropolisSampler.state_dict()` 序列化的是能量缓存，而 `load_state_dict`
会拒绝能量与缓存不一致的恢复状态。嵌入式场景中两次 MC 更新之间缓存有意
保持过期，因此嵌入式 checkpoint 必须经过 `MonteCarloUpdater.state_dict()`，
或向 `MetropolisSampler.state_dict()` 传入 `state` 和 `conditions`；两条路径
都会在序列化前用当前状态刷新缓存。刷新只触及能量缓存，不影响 attempt
计数器和随机流，续跑保持确定性。updater 快照是版本化映射，包含 cadence
（`interval`、`attempts`）和嵌套的 sampler 状态；`load_state_dict` 在触及
sampler 之前拒绝未知字段、不支持的版本和 cadence 不一致。

`AttemptRandomStream` 从 `(master_seed, attempt_index)` 派生 NumPy generator。
一次 attempt 内的 move 选择、proposal 数据和接受判据共享该 generator。move
不得使用 NumPy 或 CuPy 全局 RNG，只把少量 trial 数据传到状态所在的 CuPy
后端。只有完成的接受/拒绝才推进 attempt index；异常不推进。

### 新增 move 或 target

新的固定拓扑 move 应实现 `name`、`validate`、`propose`、`default_attempts` 和
可序列化的 `state_dict`。metadata 必须包含可选局部能量 provider 所需的完整
old/new 信息。所有热力学项都应留在 move 外部；非对称 proposal 只报告自身的
proposal-density ratio。新的 target 可独立在 `log_weight_ratio` 中加入化学势、
压力、Jacobian 或其他系综项。

原子位移 move 可以使用同一事务机制 patch `state.local.r` 的一行，但必须使力和邻居
缓存失效，并保持元素种类、动量和所有 extension 不变。元素交换必须明确质量、
电荷、按元素索引参数、动量和 extension 数据策略。只改变 `state.local.atomic_number`
会遗漏这些处理。

插入/删除和 GCMC 需要单独设计 `StateTopologyEditor`。它必须同步 resize 所有
核心数组，让每个 extension 声明插入/删除行为，重建邻居/力缓存，让 observer 和 checkpoint
支持原子数变化，并保存完整的被删除粒子记录以便回滚。target 和
proposal 还必须加入化学势、体积、粒子数因子与 proposal 概率。不得用固定行
patch 类伪装 GCMC。

### Driver 与 updater 生命周期

`MonteCarlo` 解析静态 canonical conditions，拥有 sweep 计数和 observer 调用，
但没有 `time` 字段。`MonteCarloUpdater` 在 `Simulation` 中复用相同 sampler。
Simulation 在 ensemble state extension、状态验证、力属性检查和 constraint 之后
初始化 updater。更新器按 `candidate.step` 判断是否到期，并将 `candidate.conditions`
传给采样器。拒绝一次试探仍消耗该次尝试编号及随机抽样。历史钩子看到回退后的状态。

首版只提供 canonical Cartesian spin 位移和固定长度旋转 move。总能量重算始终
是规范回退路径；局部差分和静态邻居拓扑只能改善模型开销，不能成为正确性要求。
GPU 热路径中应避免每个 proposal 都进行全数组验证或 host 同步。

## 观察器

观察器是可调用对象，其参数为具备模拟驱动器接口的对象。可选的 `initialize()` 和
`finalize()` 钩子由驱动器管理。

应尽可能使用内置观察器：

- `TableLogger`：用于标量文本日志。
- `ConsoleLogger`：用于终端诊断。
- `HistoryRecorder`：用于测试。
- `StateValidator` 从 `sim.state` 按实际属性路径检查 NaN/Inf，
  默认路径为 `("local.r", "local.p", "box")`。算子和缓存的短名称不适用于这里。
- `TrajectoryWriter`：用于 ASE 轨迹输出。
- `CheckpointWriter`：用于最新状态的检查点输出。

自定义观察器：

```python
class MaxForcePrinter:
    def __call__(self, driver):
        if driver.step_count % 100 == 0:
            print(driver.step_count, driver.current_forces)
```

除非观察器有意用作诊断/控制工具，否则不应修改模拟状态。

## 分方向 NPT 开发说明

`BarostatConfig` 定义启用的晶胞分量及其耦合。修改 NPT 行为时，请遵循以下规则：

- 经典 MTK 静态外功使用晶胞的带符号行列式。在初始化器执行或活塞创建前，以及每次公开
  `run` 或直接 `step` 的入口，检查 `det(state.box)` 有限且严格为正。
  prepared 执行和沿用复制活塞时同样适用。一次多步运行只需在入口检查一次。
  自定义组件写入晶胞时须保持这一条件。
- `SimulationContext.update_target_stress` 将传入的单位用于指定分量，其余分量保留原调度、
  单位换算系数和时间起点。直接赋值会替换整组目标。接收新配置时检查每个受控分量是否都有目标。
  整组替换缺少受控分量时，应在发布本步条件、写入模拟状态或捕获驻留控压计算前报错。
- 需要某个轴的分量也要求该轴具有周期性边界条件。
- 若耦合法向分量声明的内置压力调度不兼容，即使初值相同，也在初始化时报错。
  每一步首次写状态前，直接比较当步已解析的耦合分量目标值，避免重复调用调度器。
  目标值分歧时，在钩子或算子推进状态之前
  抛出 `ValueError`。
- 自定义 `BarostatConfig` 若覆写 `validate_specification(self, context, *, defer_custom=False)`，
  调用父类方法时应按关键字传回 `defer_custom`。经典 NPT 和 NPH 传入 `True`，因为驱动会逐步
  核对耦合轴的实际目标值。若需读取调度声明，`SimulationContext` 使用 `context.target_stress`，
  `ResolvedSimulationContext` 在提供声明时使用 `context.target_stress_spec`。
- 经典 `MTTKNPT` 和 `MTTKNPH` 的活塞热浴链反馈及其扩展能量项使用相同的 `pressure_dof`。
  每组耦合法向分量、每个未耦合的受控法向分量及每个受控剪切分量各贡献一个自由度。
  三个法向均受控且 `couple="xy"` 时，第一个链变量的反馈目标为 `2 * K_piston = 2 * kB * T`。
  x、y 两个方向都对活塞动能 `K_piston` 有贡献。
- 经典 NPT 和 NPH 活塞的 MTK 动能修正对受控法向轴的动能维里求和，配套的粒子动量修正
  也仅施加在这些轴上。仅 x、y 受控时，x、y 上的修正系数为 `(rate_x + rate_y) / (2 * N)`，
  z 上为零，`couple="xy"` 时同理。粒子所受的物理力仍在三个方向生效。原生仿射扩展
  `_native_npt` 和常驻设备扩展 `_native_device` 通过 `active_axis_mtk` 声明支持这项规则。
  部分轴控压遇到旧版扩展会回退；重新编译对应扩展即可启用该原生路径。
- 新的经典 NPT 驱动接收 NPH 状态副本时，须在初始化器、钩子或系综扩展写入状态前核对活塞的
  受控分量、阻尼时间、耦合组和模式数。模式数相同也可能对应不同的耦合组，例如 `xy` 和 `xz`。
  兼容时沿用已有活塞及其热浴链。
  在公开的 `run()`、`step()` 入口重新核对已有活塞的绑定。对于缺少耦合标记的旧状态，
  必须能根据写入版本的计数规则和保存的元数据唯一确定耦合组。
- 接纳复制的活塞时，在初始化器写入前核对接收算子的 `pchain`。链质量 `R`、坐标 `xi`
  和动量 `p_xi` 的形状均为 `(pchain + 1,)`，末项为哑元，质量为 1，坐标和动量为 0。
  链长匹配时，切换系综会保留链已经积累的坐标和动量。
- 活塞仅根据 `BarostatConfig.components` 的应力调度判定外压是否静态。受控分量全为常数时，
  使用参考晶胞外功。有受控分量随调度变化时，按瞬时应力推进，静态守恒量返回 `None`。
  其他分量的调度仍可通过已解析的上下文读取。若上下文未提供分量级静态信息，沿用其全局静态标志。
- 运行中的 NPT 或 NPH 在下一步积分开始时应用新的受控压力。新的静压目标生效时，
  以当前晶胞和全部受控应力分量一次性重建静水压和偏应力的参考外功，保留粒子、活塞
  和热浴链的连续状态。受控分量进入斜坡时，切换为瞬时应力驱动。新驱动接纳复制的
  活塞时，在初始化写入前核对已保存的静压绑定。在同一静压阶段内比较静态能量的漂移。
- 运行中判断是否换压与接纳复制的活塞时，共用逐分量比较。对每个受控分量，以 eV/Å³ 表示的
  有限静压目标与该分量已绑定的值最多可相差两个相邻双精度浮点数的间隔（2 ULP），此时保留
  原有外功参考。容差随目标值附近可表示的数值间距变化。
- 薄层压力仍是以完整晶胞体积归一化的三维应力。

示例与检查：

- [npt-emt-3d-hydro](../examples/dynamics/npt-emt-3d-hydro/README.md)
- [npt-hotpp-2d-nonhydro-graphite](../examples/dynamics/npt-hotpp-2d-nonhydro-graphite/README.md)
- [`tests/test_npt_emt.py`](../tests/test_npt_emt.py)

### 经典 NPH

`MTTKNPH` 复用经典 NPT 的活塞热浴链、晶胞动量更新和仿射传播。每一步采用对称分裂，
粒子动量和晶胞演化前后各执行活塞与热浴链的半步。系综创建 `mttk_barostat` 扩展，
省去粒子恒温器。

静态目标下，扩展焓为势能、粒子动能、活塞动能、活塞链动能和坐标项，以及参考晶胞
外功之和。静水压下的外功为 `P_ext * (V - V_ref)`。存在偏应力时还包含参考晶胞的
应变功。与采用不同能量零点的引擎对照时，应比较相对初态的焓变化。

活塞算子在 `required_extensions` 中声明 `mttk_barostat`。因此 `Simulation`
在首次初始化时检查晶胞行列式有限且为正，后续每次公开调用 `run()` 或直接调用
`step()` 时检查一次。NPH 在初始化写入前检查受控轴的周期性，也会核对状态副本中
已有活塞的布局和目标绑定。初始化可以创建缺失的活塞。此后每个积分步（包括
`run(n)` 内的每一步）都要求活塞存在，并在首个步前钩子或算子写状态前检查受控轴
的周期性。
周期子空间由 `state.pbc` 选中的晶胞行张成。受控法向或剪切分量涉及的每一根
实验室笛卡尔轴都必须位于该子空间内。同步重排晶胞行和 PBC 标志会保留这个子空间。
计算新活塞质量所用的参考温度须有限且严格为正。

[经典 NPH 轨迹测试](../tests/test_classical_nph.py) 通过公开驱动覆盖这些校验，并在相同物理时长下缩小步长检查扩展焓。

## 固定晶胞环聚合物动力学

`RingPolymerExtension` 持有展开的珠坐标和动量。算子将珠均值同步到共享状态。
对质心施加动量约束时，所有珠动量加上相同的改变量，内部模保持原值。
实正交变换的质心模为 `sqrt(P) * mean(beads)`。采用物理珠质量时，
模温度为 `P*T`，质心温度为 `T`。各珠用完整的物理力更新动量。物理势能对珠取平均，
环聚合物哈密顿量对珠求和。原始动能估计量等于 `3*N*P*kB*T/2` 减去弹簧能除以 `P`。
质心维里估计量为 `3*N*kB*T/2 - sum((r_b - r_c) * F_b)/(2*P)`。

`RemoveCOMMomentum` 只对全体系质心模的总动量做一次投影。启用此约束时，
`p_prim` 的理想项为 `(N*P - 1)*kB*T/V`，未启用时为 `N*P*kB*T/V`。
弹簧项和力维里项沿用原有的珠数归一化。`stress_cv` 使用实际质心动量计算，
其迹除以三即为 `p_cv`。单珠时该值逐帧等于经典机械压力。

两次物理力半步更新之间应做一次完整的 Cayley 旋转。连续执行两次半步 Cayley 旋转会
改变模的相位和分裂积分的稳定性。PILE-L 按各内部模的频率施加阻尼，质心则使用指定的阻尼时间。

`Simulation(trajectory_seed=...)` 按组件用途以及同类组件的顺序派生种子。未显式设置
`rng` 的内置环聚合物初始化器使用轨迹局部副本，并在状态所属的数组后端创建生成器。
首次积分前，给实际 `op_list` 中未配置随机源的内置 PILE-L 算子绑定随机流。
同一算子的多个位置共用一个随机流。每次 PILE 抽样沿用现有的种子、流编号和抽样序号。
NVE 和 MTK NPH 仅使用初始化随机流。

多个珠共用 Verlet 表时，标量和批量路径均须逐珠检查相对上次建表时的位移和晶胞。
应在 provider 复用缓冲区前保存各珠独立的求力结果和图输入。

运行 `python -m tests.gpu_checks.pimd_fixed_cell`，可比较单珠 Cu–Ag 系统与速度 Verlet
轨迹，并将八珠谐振子采样得到的两种动能估计量与有限珠数解析值对照。

### 质心伞形求力和观测约定

`CentroidBiasBeadEvaluator` 将物理求力请求和缓存失效转交给 `BeadForceEvaluator`。它将展开的
`(P, N, 3)` 珠坐标取均值，连同晶胞、可选邻居对和 `pbc` 传给静态偏置求值器。偏置返回
以 eV 为单位的 `energy`、可选标量 `cv`，并按请求提供以 eV/Å 为单位的笛卡尔 `forces` 与
以 eV 为单位的 `virial`。力和维里用与珠坐标同后端的 FP64 数组。邻居回调接收同一份质心几何和
周期标志。`centroid_pairs` 对截断内的每对不同原子，各输出一次正向和反向边。配位路径以 FP64
选择并扣除周期像，然后才按 CV 配置将短位移转换为内部精度。

包装层对每次非空逐珠求值请求计算一次偏置。`H_bias = P*V` 经链式法则给每个珠子施加 `-grad(V)`。
合并后的力包持有独立的力、维里和能量数组，并保存独立的 `physical_energy` 数组。
`get_ring_polymer_hamiltonian` 对珠总势能求和，`PE` 对珠物理势能取平均。应力使用合并维里，
沿用已有的质心动能项和压力归一化。

`ColvarLogger` 在已完成步的回调中运行。`last_evaluation` 将当前珠坐标、晶胞和 PBC 与独立快照核对，
再读取最后一次半步力更新所用的标量，无需求力。驱动器的缓存失效会清除观测并传递给物理求值器。
PIMD MTK 控压系综在入口检查系综和算子的求力路由，并拒绝该包装层。质心模块无需 Torch。
使用 `python -m pytest tests/gpu_checks/colvars --confcutdir=tests/gpu_checks/colvars -q`
在共享 mock 之外用真实 Torch 运行配位测试。

## 变胞环聚合物动力学

`PIMDMTKNPT` 和 `PIMDMTKNPH` 均按物理力更新各珠动量。晶胞仿射形变和相应的动量演化作用于各原子环的质心，随后把珠平均值写回共享状态。内部模沿用固定晶胞传播子，两次半步力更新之间执行一次完整步长的 Cayley 旋转。

压缩为正的应力乘以体积等于 `K_c + (W_sum - G_sum)/P`。`K_c` 是质心动能维里，`W_sum` 是逐珠维里之和，`G_sum = Σ (r_b - r_c) ⊗ F_b` 对珠和原子求和。估计量与活塞驱动使用同一分子项。受控目标为静态时扣除外功梯度，随时间变化时扣除瞬时目标应力乘以体积。若受控法向轴集合 `A` 非空，每个受控法向加上 `sum(K_c[a,a] for a in A) / (len(A) * N)`，再对耦合轴的驱动取平均。剪切分量取对称的非对角应力。单珠时位移项为零。

珠初始化完成后，用 `N = state.n_global` 计算各活塞质量 `W_i = P * N * kB * T_ref * tau_i**2`（eV ps²）。运行初始化器之前，可以只声明珠数。创建或接纳活塞之前，须确认两个珠数组的形状均为 `(P, state.local.n_owned, 3)`。重新采样已有活塞的环时，须在抽取随机数或写入采样结果之前，将实际采样温度与活塞绑定的参考温度核对。环已设定 `T_ref` 时使用该值，否则取热浴的初始参考温度。两种情况下，活塞热浴链的质量均取决于热浴的初始参考温度。热浴目标变化时保留绑定的参考惯量。复制状态时保留活塞来源，并在公开驱动入口、速度或珠初始化器写入前校验。经典普通与自旋 NPT 均须执行该检查。行列式、周期子空间、受控分量耦合及外功均复用共享 MTK 校验。回归覆盖首次控压产生的晶胞变化、多珠应力与活塞驱动、复制活塞的兼容性。

`PIMDMTKNPH` 沿用同一算子顺序，省去两个 PILE-L 半步。首尾两个半步仍积分 Nosé–Hoover 活塞链。
解析后的目标温度和受控应力恒定时，以 eV 报告 `H_RP/P + K_piston + E_chain + W_ext`。
`H_RP` 对珠动能和物理势能求和，再加环上弹簧能。`K_piston` 等于 `sum(box_p**2 / W) / 2`。
活塞链能量由 `sum(p_xi**2 / R) / 2` 和 `kB*T * (pressure_dof * xi[0] + sum(xi[1:]))`
相加得到，末尾虚拟链节贡献为零。`W_ext` 使用与活塞驱动相同的参考晶胞外功势。
沿用经典 NPH 对调度元数据的判断。目标温度或任一受控分量有调度时暂停报告扩展焓，
其他分量的调度保留静态外功和扩展焓诊断。

NPH 回归用各自的活塞质量对照单珠和经典驱动的首步应变。四珠测试从相邻珠的循环差分重算
弹簧能，从观测到的形变重算外功，核对四项能量及其总和，并在相同物理时长下对照两个步长的
最大误差及后半程与前半程的均值差。

平衡体积分布的验证入口为 `python -m tests.gpu_checks.pimd_volume_reference --help`。
同一体积耦合谐振子在单珠下有闭式体积分布，四珠参考通过积分消去全部笛卡尔简正模得到。
使用 `python -m tests.gpu_checks.pimd_volume_analysis --help` 对比独立轨迹，分别估计
平均体积和体积标准差的分块误差。

## 插件注册表

当外部包希望按名称注册力类或系综类时，
[`pydyn/plugins.py`](../pydyn/plugins.py) 中的插件注册表非常有用。

```python
from pydyn.plugins import ForcePlugin, register_plugin, create_force_model


class MyPluginForce(ForcePlugin):
    name = "my_force"
    version = "0.1"
    implemented_properties = []

    def compute(self, state, context, properties=None):
        ...


register_plugin(MyPluginForce, plugin_type="force")
model = create_force_model("my_force")
```

插件类必须继承匹配的插件基类、声明 `name`，并通过运行时 `validate()`。

## 示例规范

添加面向用户的能力时，应添加或更新示例。

使用当前布局：

- `examples/minimize/...`
- `examples/dynamics/...`
- `examples/spin/...`
- 共享输入放在 `examples/assets/...` 下

入口点应命名为 `run.py`，接受 `--steps`，默认将输出写入 `outputs/` 目录，
并在本地 README 中说明启用的自由度。

## 测试矩阵

开发和 PR 审阅期间，从受支持的操作或常见配置错误出发，合并相关修改后对受影响的工作流
做定向测试。PR 要区分实测结果与推断后果。可按需选择下列检查。

```bash
python -m pytest tests/test_forces.py -q
python -m pytest tests/test_ensembles.py -q
python -m pytest tests/test_examples.py -q
```

所有 PR 均按[回归风险选择测试](../CONTRIBUTING.md#choose-tests-by-risk)，
包括[重构路线图](roadmap.md)中的任务。判断哪些工作流可能得到不同的结果时，
也要考虑用户关闭新功能时的行为。
例如，共用的单位换算即使只改一行，也可能影响多个驱动。
独立交付的 PR 按下表中适用的最高风险等级选择测试。

| 影响范围 | 示例 | 合并前的验证 |
|---|---|---|
| 小改动，调用方明确，影响局部 | 增加可选的 COLVAR 输出器 | 测试公开入口，并运行最接近的一项现有回归测试。跳过全量。 |
| 模块级改动，共享行为的影响可限定在一个子系统 | 给 PIMD 力包和观测输出增加可选偏置能 | 测试受影响的子系统及其调用方，覆盖有偏置和无偏置的 PIMD。跳过全量。 |
| 跨子系统改变共享行为，或无法可靠列清受影响的调用方 | 修改多个驱动共用的力缓存失效规则 | 正式交审前，在可用的 CUDA/CuPy 环境中对候选版本运行一次 `python -m pytest tests/ -q`。 |
| 仅修改文档、注释或模板 | 更新开发手册 | 检查内容、链接、结构和差异，跳过代码测试。 |

多个关联代码 PR 一起交付时，各 PR 做定向检查，合并前对最终组合树运行一次全量测试。
保留[规定的独立审查轮次](../CONTRIBUTING.md#independent-review)。
修复后复查受影响的工作流，只有出现更广泛的回归风险时才重跑全量。
在 PR 中记录测试范围、受测提交、命令、结果、跳过项和环境限制。
明确标注未完成的检查，并说明复用既有证据的依据。

按[测试环境](../TESTING.md#test-environment)和
[GPU 集中调度规范](../CONTRIBUTING.md#schedule-gpu-validation)安排验证。
多卡作业一次预留全部参与设备，作业内允许子进程使用 CUDA。

### 重构验收

真实模型、长时间运行和多卡等高成本检查只覆盖受影响的组合，包括共享代码的调用方。
[分任务验收用例](../TESTING.md#checks-by-task)是后续实现目标。五个阶段都保留
可运行的参考路径，各任务按依赖推进。P18 对每个组合单独判定，单凭 pytest 通过
无法取得生产默认资格。

S10 的[科学验收](../TESTING.md#scientific-acceptance)由 P05/P06 定标。先测量同一路径
重复运行的波动，在对比候选版本前固定参考版本、精度、运行长度、容差、统计判据、
性能和显存限值。禁止看过结果后放宽标准。

1. 精确核对时钟、程序和事件顺序、随机事件身份、提交次数、失败边界和进程间一致性。
   每个布局内核对每个全局 ID 有唯一归属，各输出按配置的节奏核对。
2. 用独立数值参考核对子步、能量、力和完整维里。与连续运行对比首个续步、下一次相关事件
   和预定短窗口末态。
3. 检查 NVE 能量漂移和步长收敛，或 NVT/NPT 的平衡分布及不确定度。
   统计一致不能掩盖首步错误。生产计时覆盖单个大体系的输出完成和至少两次成功存档。
   多体系批处理吞吐量单列。

[非静水 NPT 续跑](../TESTING.md#nonhydrostatic-npt-restart)在晶胞已形变后改变一个
独立轴的目标。一路立即保存，另一路先 `sim.prepare()` 再保存。两路各自在新进程用
原后端恢复，与相同操作的连续运行对照。核对已绑定和待生效的载荷、参考晶胞、
外功梯度、首个活塞半步及随后的晶胞。从 0.3 GPa 等值换算到 3000 bar 必须保留原参考。
[P06 定标](../TESTING.md#p06-pressure-calibration)通过晶胞伸缩反推首个活塞半步，
用独立的主机端计算核对。另用常驻设备的 Si NEP 轨迹估计压力、温度和体积的自相关与不确定度。
[Flash NPT 验证](../TESTING.md#additional-directional-npt-runs-with-flash)
增加短程变胞测试，在 xy 耦合不变时保存待生效的 z 载荷。续跑前核对实际后端和径向
模式。图捕获计数不属于存档的科学身份。200 步的轨迹不能用于验收平衡分布。

### 回归测试范围

为以下变更添加回归测试。

- 新的规范力属性和结果验证。
- 新的算子元数据和必需的力属性。
- 状态扩展的复制/配置兼容性。
- 模拟或最小化的初始化失败。
- 新系综的物理趋势冒烟测试。
- 当示例属于公共工作流时，对其执行冒烟测试。

## 贡献检查清单

交付变更前：

- 在适当情况下，从 [`pydyn/__init__.py`](../pydyn/__init__.py) 导出公共 API 名称。
- 运行时数组保留在 CuPy 上。
- 单位要么采用内部单位，要么在边界处显式转换。
- 力属性使用规范常量。
- 算子声明必需的属性、必需的扩展以及修改的状态字段。
- 状态扩展实现 `copy()` 和有意义的配置比较。
- 示例和文档链接到新工作流。
- PR 按[测试矩阵](#测试矩阵)记录受影响的工作流和相应的验证结果。

将边界情况列为合并阻塞项时，说明它涉及的模拟或扩展工作流，或接口明确承诺的行为，
并给出复现条件和后果。定级既要看结果会错到什么程度，也要看用户怎样会进入该状态。
例如，刻意给已初始化的 5 GPa 驱动装入绑定到 1 GPa 的活塞，单凭这一操作不足以阻塞合并。
如果受支持的恢复或状态移交也会造成这种错配，应在接收活塞的入口评估问题。

## 采样集成与来源同步

`pydyn.bias.base`、`.entrypoints`、`.tools` 从 pyGAS **main** 的 Git blob
确定性导入，`upstream.json` 记录提交、原文件 SHA256 与迁移后 SHA256。
`python tools/sync_pygas.py --source /path/to/pygas --ref main` 不读取源仓库脏工作区。
`--check` 检查本地已记录快照，不查询远端。同步前拒绝覆盖本地修改；上游删除需显式审查。
包装适配应修改同步脚本的 relocation 规则，不直接改生成文件。不会在 `sys.modules`
注入通用 `base`/`tools` 别名。技能在仓库根供 agent 使用，并镜像为安装包资源供 GUI 调用。
`upstream_docs` 是上游文档快照，原生契约维护在本手册与用户手册中。
编辑器元数据、缓存、egg-info、上游二进制不导入。旧原型来源另记在
`integration_origin.json`，不把它描述为 pyGAS main 已提交代码。

Python 模型被独立复制并在内存中 script，序列化内容参与检查点身份。
BiasRuntime 拥有历史/OPES 状态，evaluate 生成带 owner/revision 的候选，commit
仅推进一个完整步。初始化产生 step 0 力包但不沉积 MetaD。几何通知保持算子顺序，
位置和盒子变化合并到下一个力请求再求值。适配器按 `candidate.step` 核对待提交的
求值结果，并以 `write_logs=False` 提交。全部历史提交成功后，`on_output` 在观察器
之前写出已提交的结果。独立 runtime 提交和单独的初始化事件仍直接写日志。
驱动器不导入采样算法。偏置加和不修改物理力数组，失效走提供器 API。
驱动器 NPZ 同时保存 MD 状态、各偏置已提交的历史和沉积前的力包。
重复查询与重启不重复沉积。未知扩展、不支持的积分器、嵌入 updater 和改几何约束明确拒绝。
原生 NEP 仍要求默认 CUDA 流，采样桥不会放宽该限制。

采样需求声明最小像语义及容量。仅类型精确为内置 `NeighborView` 且需求匹配时，
才复用服务检查后的有序边，替代适配器重复排序/求逆与 runtime 重复扫描输入有限性、
索引和容量。私有 runtime 路径仍检查形状、设备、总边容量、步号/历史和全部输出；
公开 `BiasRuntime.evaluate` 始终完整检查。未知提供者或 `debug_neighbor_checks=True`
保留严格路径。元素顺序与配置的 GPU 副本比较，避免逐次下载并建立 Python 元组；
精确几何保护和 CUDA 流同步仍保留。`test_checked_neighbors.py` 覆盖严格路径对照及
包含温压控状态的完整续算。

### GPU-Sampling ABI 参考

2026-09-18 核查兄弟 GPUMD `GPU-Sampling-dev@3332787be85bb9d57af00c7518967f372a28bc27`，
读取 `src/main_sampling/gas-metad.cu`、`gas-opes.cu`、`gas-model-runner.cu`。
未提交改动仅在 `FFS_src/FFS_WORKFLOW_MANUAL.md` 与 `FFS_src/remote-runner/`，保持原样，
不影响本次接口源码检查。输入为行晶格、Å、FP64 几何和 int64 有向边；输出为 eV、
eV/Å 及 xx,yy,zz,xy,xz,yz,yx,zx,zy 九分量维里，转换为 PyDyn 完整 3×3 矩阵。
GPUMD 在当前偏置求值后添加计划高斯，step 0 不沉积；OPES 使用独立八 tensor 状态
和显式步号 ABI。源码检查不替代真实模型验证，也不是 MD 一致性测试。

### 验证入口

设置 `PYDYN_NEP_MODEL` 为 Ga/N 势、`PYDYN_NEP_LIBRARY` 为编译后的后端，启用
`tests/gpu_checks/sampling/test_nep_cache.py`。四步 MetaD/NPT 回归比较共享路径与
禁用缓存的 GPUMD 搜索，检查物理势仅计算五次、类型映射仅建立一次，并以绝对容差
1e-10 检查断点续算。它不证明系综收敛，也不要求不同近邻后端逐位相等。

真实 Torch 测试避开共享 mock：
`python -m pytest tests/gpu_checks/sampling --confcutdir=tests/gpu_checks/sampling -q`；
上游回归为 `python -m pytest pydyn/bias/upstream_tests -q`。
PyDyn 全量套件通过子进程调用前者。先初始化 workspace，再运行
`python -m tests.gpu_checks.sampling.run_cuda workspace/TASK --dual`，
`--reuse-artifacts DIR` 用于明确验证已有保存模型。同模块的 `audit_contracts`
检查 ABI 边界和独立 C++ loader。报告放在 workspace；短程工程测试不证明生产稳定性、
科学收敛或加速收益。AOTI 保留上游 OPES 缓冲复用防护和严格装载检查。

### 候选采样邻居验证

`tools/_sampling_pairs_reference.py` 冻结 `ae2ad15` 的旧过滤实现，仅供测试和短测子进程使用，不是生产回退或运行选项。回归将新旧路径与严格适配器、独立 ASE 邻居对照，覆盖 cutoff/容量边界、错误后修复及沉积历史续算。设置 `PYDYN_PAIRS_MODEL`、`PYDYN_PAIRS_LIBRARY` 和 `PYDYN_PAIRS_STRUCTURE` 后，可用 `tests/gpu_checks/sampling/test_nep_pairs.py` 验证实际用户势；结构须支持其显式 3 Å 工程 CV。测试检查原生 E/F/完整 virial 一致性，以及候选/过滤/严格路径下 NVE/NVT/NPT 与 MetaD 全状态续算，沿用既有容差，不代表长期系综统计验证。

### 常驻设备执行

`_resident_state` 先分配再发布实例拥有的状态及扩展缓冲区，仅在边界导入被替换的数组，取消恒温链双向搬运。`_resident_execution` 检查支持域、绑定 DLPack 持有的 Torch 视图、使用独立数据预热图片段，并在 Python 边界发布独立的偏置和历史结果。`_native_device.ResidentProgram` 释放 GIL 执行 NPT 循环，受支持的连续运行不调用 Python `Simulation.step()`；未知回调保留明确边界或原准备路径。结构、布局和模型配置变化使计划失效，数组数值仍是运行时输入。

恒温链图保持 CuPy 动能归约和四阶子步。限定用途的 cuBLAS 桥接沿用已核验的 FP64 GEMM 选择和带主元批量 LU，计算动能 virial 及静态外功梯度，不替换行列式算法或用零压力捷径省略张量外功。仿射核仅写后端拥有的存储，保持有序 MTK 运算并禁用 FMA 收缩。原生控制复用现有 CUDA 分箱、搜索、排序及 pairs 内核，保留带符号周期像、严格 cutoff、容量检查和精确快照。沿用大胞角点运动 skin 判据和小胞仿射保守界；非默认重建调度保留 Python 路径。NEP 经候选 ABI v1 在传统默认流调用，借用物理力不被总力或偏置覆盖。几何、分配、重建和验证的必要回读保留为明确的 C++ 边界。

常驻采样执行器直接加载原始 static `pairs_v1` TorchScript 模型，调用其原有前向与自动求导，不按模型名识别，也不包含 umbrella 专用公式或求导内核。CV 输出形状按配置维数检查，FP64 输出在合成前和提交时分别验证。邻居控制器继续检查稳定前缀排序、行容量、整数周期像和重复边；`sampling_handoff` 只回读设备有效边数，再建立零复制 Tensor 切片。运行时状态字典保持原样，不注入 mask/count 字段。动态模型段不捕获 CUDA Graph。DLPack 保持跨框架所有权和默认流依赖，精确快照以及公开历史结果独立持有的约定不变。静态模型不得隐藏可变轨迹状态，沉积模型继续由 Python 管理。公开边界通过完整序列化模型签名冻结自定义属性、张量与方法，不依赖具体 CV 配置名。checkpoint 身份和协议不变；旧 `masked_pairs_v1` 模型和 masked 参考辅助类仅保留 Python 兼容路径，不自动转换。

可选扩展使用当前 Torch 环境的 CMake 路径并核对 CUDA/C++ ABI；扩展缺失可回退，已安装但不兼容必须报错。报告须区分原生覆盖范围、逐步 Python observer 等混合执行。准备不推进轨迹或提交历史；清除时等待在途工作并分离状态，恢复清除计划。旧局部图及原生链对照放在独立测试检出中。无探针区间、同步诊断、cProfile 和显示图节点的 CUDA 时间线分开运行，统计真实 NEP 调用和复制，图/分配器显存与逻辑缓冲区分别说明。本轮不以中间片段的性能门槛替代完整路径验证。

原生恒温链图在释放 Python 持有的捕获缓冲区前等待自身最后一次提交的事件；跨流重放也使用同一原生事件，不重复维护 CuPy 事件生命周期。

### 类型化逐原子算子编译器

`pydyn.dynamics.compiler` 分离不可变表达式 IR、CUDA 生成、算子转换和按读写依赖分段。`PointwiseOp` 的独立与准备后执行使用同一程序。首版支持逐分量 FP64 运算及顺序执行的 `r`／`p` 写入；字段和函数名使用固定白名单，用户标签不进入源码。单程序最多 32 个 Store、32 层表达式、256 个表达式节点；融合片段最多 8 个算子，使用保守的 96 运算规模预算。单个程序超过融合预算时仍独立执行。这是源码规模限制，尚非寄存器占用调优或自动调优。

内置算子按精确类型和定义时保存的方法身份识别；未知提供者及覆盖实现保留受检查的外部节点。求力保留在片段首节点的原请求边界，后续力／属性请求会切断融合。存在 hook 时，几何修改算子终止片段，保持通知时点。仅在片段写入前允许回退；已经取得的力结果消费一次，不重复调用提供者。自定义逐分量程序没有隐式 hook 或提供者调用；首节点请求作用域可包含其后的纯数学计算，但不会移入后续求力调用。

生成器使用显式 FP64 最近舍入指令并禁用隐式 FMA 收缩；基础动量算子显式保留原内核的 FMA，时间系数与单位转换保留主机运算顺序。C++17 十六进制常量保持 FP64 数值。预热只使用独立临时状态；每次启动重新绑定当前数组和力指针，遵循当前 CuPy 流。在写入前检查存储重叠、设备、dtype、布局和力参数。状态写入沿用基础逐原子算子的原位语义，不修改借用的物理力。程序配置纳入准备计划校验，checkpoint 不保存编译计划。

生成的逐原子片段由准备后分派器执行。设备后端另提供下述原生 NPT 算子程序，以已有归约图及逐算子内核作为显式节点。显式的纯状态 PointwiseOp 程序已可作为独立图节点接入；任意 Python 操作和自定义归约仍保留外部边界；内核次数减少不代表已经证明完整步吞吐提升。

### 带读写语义的原生 NPT 指令 IR

`compiler/npt.py` 读取准备计划中的有序操作。每条原生指令都指向对应的来源条目，
重复使用同一个算子时也保留各自的位置。属性需求和几何写入决定结果包的请求和失效。
常驻图构建沿用这些条目的求力路径、时间系数和已转换的逐原子表达式。
归约标记仅供计划内部使用。

动量和位置保留独立指令。准备阶段仅在几何有效期内合并已知 NEP／静态偏置请求。显式几何指令使原生结果失效；求力指令保留精确坐标／晶胞比较。C++ `ResidentProgram` 执行校验后的操作码，在一个连续运行段内不调用 Python 算子。图槽位、压力链时间数组及压力驱动系数由实际列表生成，支持重复节点及不同压力链子循环数。全局归约保留原 CuPy 捕获顺序、单位转换及每个子步重算动能的语义。

可选设备扩展公开 `operator_plan_abi=4`，已安装但不兼容的扩展须重编译。`configure_plan` 一次性校验操作码和资源，安装或执行后禁止替换。编译／预热使用独立数据，捕获不重放真实状态；运行失败不重放可能已经部分完成的参考步骤。原生存储、模型身份、流交接及 checkpoint 契约沿用常驻后端。算子和晶胞配置方法在定义时保存身份，覆盖实现不得静默进入编译路径；新编译器拒绝的适用条件也不得被旧固定模式绕过。兼容路径用于未贯通的集成组合及测试工具中的基线对照，不提供生产测速开关。

### 已验证的优化负结果与清理约定

以下为同算例、同卡配对实验的历史结论，不是不同版本之间的累计收益。主算例为 GaN 27,648 原子、NPT 300 K／0 GPa／1 fs、skin 0.3 Å、NEP 与工程 umbrella；五组独立进程，预热20步、计时200步。表中的“未确认”表示收益未超过波动或并非五组均改善，不表示所有硬件和模型上永远无效。

| 尝试 | 完整步证据（ms/步） | 处理及再次尝试条件 |
|---|---|---|
| 恒温链先复制到固定工作区再重放图 | 7.004 → 6.983；组间标准差0.027／0.040；每步多16次D2D复制 | 删除已经无生产调用的搬运式 `ThermostatGraph`。保留直接绑定常驻状态的图，不能恢复同样搬运方案仅以提交数减少作为收益证据。 |
| 原生 NPT 指令表合并动量／位置 | 独立5.055，融合5.067；标准差0.044／0.048 | 删除指令融合转换、双步长字段及对应解释器分支；私有指令ABI升级为2。标准列表保持14条含边界指令。普通 auto／兼容执行器共用的原有仿射核仍保留，不能据这个消融删除整套积分核。 |
| 仅固定 Python 调用序列／早期局部融合 | 早期 generic 8.842、plan 9.047、fused 8.798，未确认稳定改善 | 不再作为独立加速方向重复开发；计划冻结、力请求及回退基础仍被后续执行器使用，予以保留。 |
| 分模式仿射系数计算 | 五组均慢0.025–0.049 | 已在此前回退，不重新引入相同特化。 |
| 恒温 scale/next-terms 与 virial 加法合并 | 7.032 → 7.014，小于标准差0.023／0.029 | 未证明单独吞吐收益；目前被有效常驻后端复用，不能把历史 Python 调度结果当作当前原生后端消融。保留数学实现，不宣称独立收益；移除前需隔离依赖并在当前后端实测。 |
| umbrella 专用解析公式／填充容量模型路径 | 不满足“原始 pyGAS 模型负责科学计算”的现行边界 | 专用公式已移除；原始模型及旧协议兼容读取保留，不把模型替换当作MD引擎优化。 |
| TorchScript 图优化开关 | 同模型GPUMD关闭4.003，开启4.217 | 当前采样关闭图优化，未证明开启收益；换模型或工具链后才重新对照，并验证续算。 |

新原生算子计划约5.067与旧特化C++约5.068相当，明显优于Python调度约6.950；保留它的组合能力和常驻执行。NVE/NVT逐原子编译已有独立正向证据，也不因NPT没有新增融合收益一并删除。既有缓存、安全检查、原始模型、默认auto模式和checkpoint兼容契约不受本次清理影响。

重试负结果须说明发生了什么变化（如状态搬运被取消、瓶颈占比、输入规模、模型或工具链），先冻结参考，再做同卡交替配对完整步测试。分项探针、时间线和端到端计时分别运行；五组均改善且中位数差超过双方组间标准差较大者才确认吞吐提升。原始报告及冻结实验产物留在忽略的 `benchmarks/`，不为已否决路线新增生产开关。

显式 `PointwiseOp` 使用操作码 8。准备时通过有界生成器编译独立内核，在独立状态上预热，再捕获对常驻数组的提交。C++ 重放图，无需逐步调用 Python。每个片段持有生成的内核和图内存池。资源槽位与求力归约槽位分别记录。`reads` 和 `modifies` 的原始描述符从程序中取得物理标识。覆盖任一描述符或其他读写元数据会导致回退或使现有计划失效。坐标写入保留显式几何指令。归约和历史更新仍各自保留边界。

### 普通原子指令（设备 ABI 4）

算子语义转换与常驻状态绑定、NEP／可选 pyGAS 适配分离。基础位置和动量使用已有 FP64 逐原子生成器，动量保留原显式 FMA；原子恒温链直接绑定自身扩展，不依赖压力链。Berendsen 捕获原幂运算、求和及单位转换顺序，先裁剪缩放平方再开方；零温在设备上选择恒等缩放，不新增标量回读。温度和自由度定义必须是受支持的内置实现。

压力资源按需分配。无偏置 NEP 跳过 pairs 筛选与模型执行，独立持有物理力副本并保留当前几何检查。共用原生游标要求 Python 边界成功后明确确认；失败后不重放部分执行的步骤。捕获图的所有输入必须持有到最后一次执行事件完成。

### 分层原生算子覆盖表

全部 14 种具体内置／显式算子已有原生数值节点。节点可能是生成的单核，也可能是捕获的已有核与归约序列；这不代表整个算子列表融合成一个 CUDA 大核。普通 NVE、NHC NVT、Berendsen NVT 及受支持的法向 NPT，可通过共享邻居 NEP 和可选原始静态 pyGAS 连续常驻执行。磁力提供者与 CuPy RNG 保留受检查 Python 边界，五种自旋组合均明确报告为 `hybrid`。

| 具体算子 | 路径 | 保留边界或限制 |
|---|---|---|
| `base.PositionOp` | NVE/NVT | NEP 常驻路径内无 |
| `base.MomentumOp` | NVE/NVT | 其他提供者保留受检查求力边界 |
| `BerendsenTemperatureOp` | Berendsen NVT | 混合模式保留温度校验边界 |
| `NoseHooverChainThermostatOp` | NHC NVT/NPT | 混合模式保留链校验边界 |
| `MTTKNPTBarostatOp` | normal NPT | 混合模式保留温度校验边界 |
| `npt.BoxMomentumOp` | normal NPT | 其他提供者保留受检查 virial 边界 |
| `npt.MomentumOp` | normal NPT | 其他提供者保留受检查求力边界 |
| `npt.PositionOp` | normal NPT | 几何 hook 保留原位置 |
| `npt.BoxOp` | normal NPT | 几何 hook 保留原位置 |
| `PointwiseOp` | supported atomic lists | 显式仅状态 IR，不包含任意 Python |
| `TSPINDriftOp` | TSPINNVE/TSPINNVT (hybrid) | 磁力提供者仍经受检查外部边界 |
| `TSPINKickOp` | TSPINNVE/TSPINNVT (hybrid) | MAGNETIC_FORCES 请求 |
| `TSPINNoseHooverChainThermostatOp` | TSPINNVT (hybrid) | 活动域／链校验 |
| `SIBSpinOp` | SpinLLG/SpinNVT/SpinNPT (hybrid) | 一次 RNG、两次磁力请求、独立预测态 |

`_hybrid_execution` 将每个节点绑定到 `plan.program` 的对应条目，沿用该条目的
时间系数、evaluator 和几何通知，并复用编译时选定的逐原子表达式。没有局部
Python 算子时直接复用已规划的请求。否则，共用规划器再次扫描相同的读写声明，
遇到每个 Python 算子都停止前瞻，即使它声明了 `read_then_write`。混合执行
会预先绑定约束，Berendsen 图还会捕获粒子自由度，因此覆盖
`SimulationContext.resolve` 时保留 Python 调度。
选择常驻或混合执行前，按有序程序中实际出现的内置原子温控算子检查输入。
仅在无约束或全部使用原版 `RemoveCOMMomentum` 时绑定粒子自由度，
并将固定自由度声明纳入准备签名。其他约束交由准备式 Python 路径处理，
即使两次温控之间有回调，各次调用也都使用当时的自由度。

重绑外压阶段或分配设备存储前，先核对已知温控输入。即使自定义了解析器，
原版原子 Nosé–Hoover 算子仍能确定耦合时间和链长。使用原版解析器时，
按下一步入口的时钟校验常数或内置日程的当前目标。仅温控链需要第零步、
零时刻的质量参考温度。预检不调用用户日程或自定义约束的属性读取方法。
未知量交给 Python 在运行时判断。已知冲突会保留 `sim.conditions` 和外功参考态。
通过检查后仍按原有准备流程换压。混合执行还在发布条件、
调用钩子和传播之前核对该步解析出的原子链参考温度。步内钩子改动的温度规格
从下一步起生效。常驻循环沿用自身的调度检查和时钟。重绑保留 Q、W、R 和广义动量。

共用指令游标在每个 Python 边界暂停。边界记录给出来源索引、属性和真实态或预测态。
Python 在规划的作用域内发起受检请求，校验结构并导入允许的数组替换后才确认边界。
失败时锁定游标和轨迹，禁止重放。传播结束后，驱动依次执行更新器、提交历史、
发布进度并通知观察器。未知算子、方法覆盖及自定义 `ensemble.step` 保留原实现。

Canonical spin 的活动掩码和活动自由度被冻结，修改后须重新准备；自旋坐标、动量以及受检查的正有限惯量仍是运行时输入。活动行保留原升序，非活动行不变，每个恒温链子步重新执行原动能归约。SIB 保留原分量公式、一次 `cupy.random.randn(N, 3)`，两次磁力求值复用同一份噪声；预测态采用独立 `State.copy()`，不替换成另一种归一化公式。捕获的前因子、噪声及预测缓冲区始终由执行器持有。保存的裸常驻数组是实时视图，保留历史必须复制。

图和指令位置不进入 checkpoint。既有普通 sampling checkpoint 可跨执行模式恢复，模型身份检查不变。内置 SIB 的完整驱动器检查点保存算子持有的噪声流。常驻计划的 SIB 分段对照使用相同初始 CuPy 随机状态。功能覆盖和吞吐分开验收：五组完整步配对必须全部改善，且中位数差大于两路径组间标准差的较大者，才确认加速。`tools/benchmark_native_execution.py` 支持 `--ensemble nve|nhc|berendsen|npt`；`tools/benchmark_layered_spin.py` 在明确标注的小夹具上报告真实磁力模型求值与 Python 交接次数。

自旋测速明确区分夹具：`benchmark_layered_spin --fixture bulk32` 使用 32 位点验证体系，`--fixture pair` 使用双位点体系，限制 Heisenberg 参考提供者昂贵的逐轴去重比较开销。每组两条路径的夹具和参数完全相同，小夹具结果不能外推大体系吞吐。Canonical spin 的跨模式状态恢复使用独立持有的 `State.copy()` 快照验证，不新增磁盘 checkpoint 格式。

图捕获和预热之前必须校验链存储，修复输入后重新准备也遵守这一顺序。重新准备先刷新正则自旋活动自由度再冻结元数据；改变活动域后，调用方仍须提供兼容的链状态，不自动重置质量或历史。当前小型自旋夹具未证明混合执行有吞吐收益；原生数值节点覆盖保留为显式实验能力，不提升为默认路径。

## 算子编译、融合与适配开发指南

本章说明如何使用和扩展当前算子执行框架。所有示例中的 `sim` 都指已构造、但尚未推进轨迹的 `pydyn.dynamics.Simulation`；模型、结构和 GPU 环境由调用方准备。示例用于演示接口，不能直接作为新的物理积分方案。现有算子的覆盖范围见前面的“分层原生算子覆盖表”。

### 1. 选择执行方式

算子列表仍是计算流程的唯一组装入口。每项是 `(operator, coefficient)`，执行顺序就是列表顺序，传给算子的实际时间为 `sim.dt * coefficient`。`prepare()` 不替你更换系综或重新排列算子。

| 调用 | 用途 | 边界 |
|---|---|---|
| 不调用 `prepare()` | 普通执行，允许符合条件的属性请求前瞻 | 按原 `apply()`／系综逻辑运行 |
| `prepare(backend="checked")` | 调试时按顺序解释执行 | 跳过属性请求前瞻、生成调度代码、算子融合和图捕获 |
| `prepare(optimize=True, backend="auto")` | 准备调度并编译可融合的逐原子片段 | 仍可由 Python 驱动，不保证整步原生 |
| `prepare(optimize=True, backend="device")` | 请求常驻状态和原生指令执行 | 实际可能为 `resident`、`hybrid` 或 `fallback` |
| `prepare(False)` | 发布状态并清除执行计划 | 不恢复初始状态、不回滚已完成步骤 |

```python
from pydyn.dynamics.compiler import format_execution_plan

report = sim.prepare(backend="auto")
print(format_execution_plan(report))
sim.run(1000)
```

若目标是使用已支持的 C++ 连续执行，将上例的后端改为 `device`。不要把 `device` 理解为更激进的逐原子融合开关：当前常驻路径以原生节点串联和图提交为主，未将整个 `op_list` 变成一个 CUDA 核。

`prepare()` 在必要时执行正常初始化；编译和预热使用独立临时数据，不试跑真实轨迹。修改算子结构、注册定义、时间系数、设备或数组布局后须重新准备。数组数值和支持的温压调度仍是运行时输入。默认执行方式不因提供了注册定义而自动切换。

### 2. 融合发生在哪里

逐原子生成器将相邻、可描述的运算组合为一个 CUDA 核，保留列表顺序和每个算子的时间系数。当前片段最多包含 8 个程序，追加程序时还受 96 个表达式运算的保守预算限制。后续求力／属性请求、不透明算子以及有 hook 时的位置几何通知会切断片段；归约和邻居访问不属于该逐原子 IR 的表达能力。不能为了提高融合比例删除这些语义边界。

| 报告字段／类型 | 含义 |
|---|---|
| `fused_kernel` | 多个逐原子程序生成一个核 |
| `standalone_kernel` | 单个逐原子程序生成一个核 |
| `native_numerical_nodes` | 原生数值节点，内部可能含多个核与归约 |
| `python_operator` | 混合计划中的局部 Python 算子 |
| `boundary` | 逐原子规划器保留的外部边界 |
| `execution_type` | 整条计划实际为受检、常驻、混合或回退执行 |
| `instruction_range` | 混合计划的半开指令区间，右端不包含在内 |
| `graph_submissions` | 该混合节点每步的静态图提交数，不是 CUDA 核数量 |

连续原生计划也会显示 `atomic_momentum`、`force_request` 等指令名称。这些是指令类别，不应与 `fused_kernel` 混为一谈。不同后端提供的报告字段可以不同；通过 `.get()` 读取可选字段，不依赖固定图槽位。

### 3. 新算子优先直接使用 PointwiseOp

只需要逐原子表达式时，用一份不可变程序同时定义独立和编译执行。以下例子对动量乘固定因子，仅演示算子接口，不是恒温器：

```python
from pydyn.dynamics.compiler import PointwiseOp, PointwiseProgram, Store, field

scale = PointwiseOp(
    PointwiseProgram((Store("p", field("p") * 0.99),)),
    label="ScaleMomentum",
)
# 位置必须由你的积分方案决定；这里的 1 只是插入示例。
sim.ensemble.op_list.insert(1, (scale, 1.0))
report = sim.prepare(backend="device")
```

`field("p")`、`field("r")` 是当前原子当前笛卡尔分量；`field("m")` 是该原子质量。`Store` 按元组顺序执行，后面的语句读到前面已经更新的值。读取字段不是把数组下载到 CPU，也不是将当前位置固化为常量。

| IR 操作 | 当前公开适配范围 |
|---|---|
| 读取 | `field("r")`、`field("p")`、`field("m")` |
| 写入 | `Store("r", ...)`、`Store("p", ...)` |
| 时间参数 | `timestep()`，等于本算子的 `sim.dt * coefficient` |
| 运算 | 加、减、乘、除、取负；`exp`、`expm1`、`sqrt`、显式 `fma` |
| 常量 | 有限实数，单位由算子定义负责 |
| 不支持 | 跨原子索引、邻居遍历、归约、随机数、任意 Python/CUDA 文本、自旋扩展写入 |

底层 IR 为内置动量算子保留了 `force`，但公开 `PointwiseOp` 和 `register_pointwise` 都拒绝含 `force` 的程序。自定义求力算子应走受检查的提供者路径，不能把旧力地址嵌入表达式。

需要时间相关表达式时，例如参考位置漂移，可写：

```python
from pydyn.dynamics.compiler import timestep

drift = PointwiseOp(
    PointwiseProgram((
        Store("r", field("r") + timestep() * field("p") / field("m")),
    )),
    label="ReferenceDrift",
)
```

不要在已有积分器里再随意插入这个漂移而造成重复积分。IR 不自动推断单位；尤其力到动量的单位换算不能照搬位置表达式。生成器保留有序 FP64 运算，`fma(a, b, c)` 显式允许融合乘加；它不等价于所有情况下分别舍入的 `a*b+c`，必须与参考算法一致。

### 4. 为已有 Python 类注册适配

需要保留自己的类和通用实现时，注册与其等价的静态程序：

```python
from pydyn.dynamics import Operator
from pydyn.dynamics.compiler import register_pointwise

class ScaleMomentum(Operator):
    planning_mode = "read_then_write"
    reads = ("atom.momentum",)
    modifies = ("atom.momentum",)
    required_properties = ()
    required_extensions = ()

    def apply(self, state, context, dt):
        state.local.p *= 0.99

register_pointwise(
    ScaleMomentum,
    PointwiseProgram((Store("p", field("p") * 0.99),)),
)
sim.ensemble.op_list.insert(1, (ScaleMomentum(), 1.0))
sim.prepare(backend="device")
```

注册者须保证 `apply()` 与 IR 对所有实例的运算和副作用等价。
`reads` 和 `modifies` 使用物理标识，IR 保留短名称 `r`、`p` 和 `m`。
注册时检查两项声明均与程序一致，且属性和扩展请求为空。旧类省略 `reads` 时，
仅编译时从 IR 获取读取字段，公开的读取范围仍为未知。
显式声明 `reads = None` 会导致注册失败。注册只匹配精确类，子类不继承。
覆盖实现或元数据会回退或使已准备计划失效，重新注册后也须重新准备。

注册程序是类级静态定义，不会读取 `self.factor` 等实例参数。如果不同实例需要不同常量，分别构造 `PointwiseOp`；改变参数时创建新的不可变程序并重新准备。需要每步动态参数但现有 IR 无法表达时，先保留 Python 算子，不要把准备时数值冒充运行时输入。添加注册无需修改 C++ 指令循环。

### 5. 暂时无法编译的算子

普通算子仍可直接实现 `apply(state, context, dt)`。如未注册且不能由内置适配器识别，在符合混合后端条件的列表中会形成局部 Python 节点。不要为了让它进入编译路径伪造 `planning_mode`、`reads`、`modifies` 或请求元数据。

```python
class CustomMomentumOp(Operator):
    planning_mode = "opaque"
    reads = ("atom.momentum",)
    modifies = ("atom.momentum",)

    def apply(self, state, context, dt):
        state.local.p = state.local.p.copy() * 0.99
```

若无法准确声明修改字段，使用 `modifies = None`，它表示未知修改，不等于空元组。该边界阻断属性预取，调用前后完整失效提供者结果；随后检查计划结构、导入允许的数组替换，再继续下一条原生指令。具有未知修改的算子保留位置和晶胞几何通知。提供者必须支持结果失效，否则不建立这种局部混合计划。

```mermaid
flowchart LR
    A[原生节点] --> B[返回 Python 边界]
    B --> C[失效缓存并调用原 apply]
    C --> D[失效缓存、校验与重新绑定]
    D --> E[确认边界并继续原生节点]
    C --> F[异常：锁定轨迹，不重放]
    D --> F
```

步内交接不更新时间／步数、不提交历史、不触发整步 observer；这些仍在整步完成后执行。部分执行失败后禁止准备或清除计划。常驻数组是实时视图，保存历史用 `.copy()` 或 `State.copy()`；不允许其他线程或流并发修改。图、指针和游标位置不写入 checkpoint。

局部回退有适用范围：自定义整个 `ensemble.step()`、被采样适配器拒绝的配置、全列表无原生节点和不支持的状态布局仍保留原路径。混合交接有检查与调度成本，小体系可能变慢；功能覆盖不代表性能收益。

### 6. 扩展复杂原生算子的代码位置

归约、链状态、自旋和求力适配仍由内置实现维护，不能通过当前公开静态注册直接扩展。需要新增这类能力时，按以下职责修改并分别验证，不另写固定系综循环。

| 文件 | 责任 |
|---|---|
| `pydyn/dynamics/compiler/ir.py` | 不可变表达式、合法字段和程序大小检查 |
| `pydyn/dynamics/compiler/registry.py` | 精确类注册及原方法／效果校验 |
| `pydyn/dynamics/compiler/planner.py` | 逐原子转换、配置签名和融合边界 |
| `pydyn/dynamics/compiler/codegen.py` | 有序 FP64 CUDA 生成、布局检查和启动 |
| `pydyn/dynamics/compiler/npt.py` | 按实际列表生成普通原子 MD 原生指令；文件名保留历史命名 |
| `pydyn/dynamics/_hybrid_execution.py` | 原生片段、局部 Python 交接和报告 |
| `pydyn/dynamics/_resident_execution.py` | 常驻状态与 NEP／原始静态 pyGAS 的连接 |
| `pydyn/dynamics/native/instruction_cursor.h` | 共用指令游标、暂停确认与失败状态 |

新的内置适配应声明原方法身份、状态需求、读写集合和请求时点，先校验后写入；编译／捕获只用独立临时数据。任何被捕获的输入都须持有到最后一次图执行完成。跨 CuPy/Torch/NEP 的流和所有权契约不因增加原生节点而简化。修改私有二进制接口时同步 ABI 并拒绝不兼容旧扩展。

### 7. 验证与性能验收

开发、审阅和合并前验收遵循[测试矩阵](#测试矩阵)。真实 GPU 测试在计算节点运行，使用当前 Python 环境配套扩展，并让子进程能够使用本作业 GPU。

```bash
python -m pytest tests/gpu_checks/sampling/test_operator_registry.py     --confcutdir=tests/gpu_checks/sampling -q
```

新增适配至少覆盖：原始／准备路径相同初态对照、不同时间系数、准备无副作用、结构与注册失效、数组替换、几何通知顺序、未知节点阻断预取、失败后不重放。使用 cProfile 或调用计数确认原生片段未偷偷执行 Python `apply()`；不能只检查报告文字。数值对照保留现有容差，涉及力／virial 时同时检查科学定义和存储所有权。

性能比较使用独立初态和新进程，在同卡交替进行五组预热 20 步、计时 200 步的短测。完整步只在计时边界同步，分项探针、调用计数和时间线另跑，单列准备成本。记录真实求力、Python 交接、图提交与轨迹误差；五组均改善且中位数差超过两路径组间标准差的较大者才确认提速。数据放入忽略的 `benchmarks/`。本接口扩展没有新增融合性能结论，不恢复开发手册已记录的无收益方案。

### 可选执行适配器

核心动力学不会为了探测 provider/hook 而导入可选集成包。集成包注册精确类型的
不可变信任检查和 resident binding；准备后的签名冻结注册身份。未知子类和方法
覆盖保留经检查的 Python 边界。集成包负责模型序列化、历史发布、几何校验和日志
调度；普通 NEP 的 model/history binding 为空。

仿射参考回退在下个图节点前将返回数组写入 resident buffer，已获取的力包只使用
一次。chain helper 覆盖保留参考递推。CUDA 源码转换逐项验证目标文本恰好出现
一次，未知布局在 capture 前失败。温度 ramp 的链质量使用参考温度，子步使用当前目标。


## UFM 力模型契约

UFM 使用不可变的无序元素对参数，能量平移标志纳入参数缓存键。邻居表必须为
覆盖最大截断的半表，保留不同周期镜像，并只计算一次合法的自镜像边。未知提供者
保留索引、FP64 偏移、周期镜像和重复边检查；仅精确内置 `NeighborView` 可复用
当前几何的已检查数据。单元素快速路径仍先精确比较元素快照。能量平移不改变力
和 virial；此模型通过普通 ForceModel 协议运行，没有 TI 或动力学生命周期依赖。


## 线性力组合契约

`LinearCombinationForceModel` 的每个分量都须为提供器。`ForceEvaluator`
及其子类的实例即使具有 `compute()` 和 `results` 也须拒绝。嵌套组合保留
原有层次，不展开权重或改变求和顺序。外层 `ForceRegistry` 将各属性路由到
各自的提供器。分量及顺序固定，权重只读并在完整步之间原子更新。
缓存键包含全部权重和子模型参数键；系数更新、
外部完全失效和失败传播到全部子模型的结果缓存。按完整依赖声明决定精确缓存，
额外分量能量保留在构造时确定。调用下一模型之前复制当前子模型的借用数组，
再累加拥有独立存储的结果；校验分量及总量的 FP64 形状、设备和有限性。
fresh、批边界和失败传播覆盖每个子模型，包括零权重分量。未知提供者保留检查，
不据此推断 native/resident 资格；复用验证工具时保留 ForceEvaluator 方法身份。

### CUDA 图捕获与循环资源回收

Python 提交图捕获时暂缓自动循环垃圾回收，避免旧 CuPy 分配的析构在捕获期间
调用 cudaFree、使新图失效。捕获体异常时终止捕获，随后恢复调用方原有的 GC
设置；begin/end 失败也恢复设置。预热、数值运算和捕获临时数组的所有权不变。


## 力评估器归属与可选组件重启

组件通过纯查询 `force_evaluators()` 声明持有的 evaluator；显式空集合不同于
缺少声明，旧的 `force_evaluator` 属性仍作为兼容来源。驱动器按对象身份
收集实际算子路由及系综、hook、updater 的声明，不猜测 updater 内部结构。
初始化按算子自身的 evaluator 验证属性。prepared signature 冻结归属方法
身份和路由，包括 opaque callback；`SimulationHook` 提供无状态默认方法。

PyGASForceModel 同时是可加和 ForceModel 和生命周期 hook，组合统一使用
LinearCombinationForceModel，旧 evaluator 仅适配 registry。缓存键使用力包
代次而非历史 revision：完整步的力包在沉积前产生，供下一步首个 kick 复用。
几何通知即使坐标不变也推进代次。完全失效后仅重新发布已有 pending/committed
力包，不重算、不重复提交。定义时方法身份和组件权重共同约束 resident
适配器，任意组合不会误用只支持单位权重的 native 内核。

StatefulComponent 是成对方法的可选协议。`pydyn.checkpoint` 保存稳定注册位置、
共享关系及独立拥有的可移植值，不导入 Torch 或偏置模块。各组件负责配置和
形状校验；NHC/MTTK 保留全部数组、dummy endpoint 和参考数据。加载任何组件前
核对布局与时钟，部分加载失败须重新恢复。payload 不含进程身份、指针或执行
计划。CheckpointWriter 的可选伴随状态先发布不可变文件，再原子发布清单，
使用 `allow_pickle=False` 并校验原子帧和组件状态哈希。该伴随状态补充原子帧；
偏置轨迹的完整续跑统一使用驱动器 NPZ。

旧 registry 兼容适配器在普通/fresh 请求前刷新当前属性能力与输入依赖；路由变化或新增依赖须通过精确缓存键/字段比较使组合包失效，prepared 路由仍然冻结。

物理 provider 覆写基础缓存策略时，旧兼容适配器不再声明外层精确缓存，由 provider 自行决定重算。Resident MD 不内联 `on_error`；覆写回调在已检查的失败边界执行，其方法身份仍纳入 prepared 签名。


### 完整驱动器检查点格式

[English](developer_manual.md#complete-driver-checkpoint-format)

`Simulation`、`MonteCarlo` 和 `Minimization` 通过
`pydyn._driver_checkpoint.CheckpointDriver` 共享完整检查点入口。NPZ 格式保存
带类型的 JSON 记录、单位、驱动器种类、全局完成步或 sweep 计数、科学配置、
完整的核心 State 数组及各驱动器的进度状态。读取使用 `allow_pickle=False`。
外部模型路径和可执行类由调用方配置的对象决定。输出配置和目标运行长度
独立于科学配置签名。

在驱动器 NPZ 元数据中保存 `execution_scope`。仅当受支持的 v1 或 v2 文件缺少该字段时，
默认取 `"single_gpu"`。写入状态或加载组件历史前，先核对存档与驱动器绑定的执行范围。
执行计划不写入检查点。

在保存边界，刷新并同步临时 NPZ 后关闭文件。原子替换前，用恢复所用的解码器
读取该文件，校验配置、核心数组的有限性、回调布局和驱动器进度。MD 校验时钟和
扩展模板，MC 校验尝试统计与随机流元数据，FIRE 校验向量和优化器历史。
校验不能修改当前运行实例。自定义组件负责自身载荷的科学语义。
这些额外检查只在保存时执行。

MD 观察期间，组件写入器先登记请求。所有必需输出和延迟力校验
成功后，才依次处理这些请求。各清单最后发布。即便存在更新的便捷结构帧，
恢复仍以组件清单指向的不可变存档为准。不同目的地各自独立发布。
一旦失败，丢弃待处理请求，先锁定驱动器再通知错误处理器，并保留原始异常。

偏置 MD 将每个偏置登记为钩子，使用驱动器的常规检查点协议。应用状态前按顺序核对钩子身份、
物理模型内容、组合路由和权重。按已声明的归属收集钩子、物理势历史和控制器状态。
通过求力路由也能访问同一偏置时，其历史仍只保存一次。发布前及恢复前，结合活塞校验
请求的配置、已解析的条件、时钟和已生效的载荷。待生效的目标仅能在下一次压力入口绑定。

在独立副本上分别核对显式环 `T_ref` 和初始化器显式指定的温度是否与储存的参考温度一致。
恢复时跳过启动采样。内置 `PointwiseOp` 按有序写入、表达式和精确 FP64 常量匹配。
标签、编译内核和设备绑定不参与科学身份判定。

更新器可用无副作用的 `checkpoint_owners()` 返回稳定名称到嵌套对象的映射。
组件布局按首次出现的顺序编号，写入状态前比较。嵌入式 MC 同时声明采样器和尝试随机流，
各更新器的载荷仍分别携带自己的快照。

驱动器 NPZ 按完整注册名集合、类型和状态声明匹配内置扩展，仅识别精确的内置类型。
暂存校验和就地恢复使用同一份按归属对齐的数据。算子、钩子、更新器和未知组件保持原顺序。
发布前在独立副本上重建无别名的内置恒温链和活塞，保留须由调用者提供的扩展与共享槽位。
根据算子布局和原始 `chain_reference_temp` 核验 MTK 实际保存的 `W`、`R`。
首次计算惯量前将标量参考温度转为 Python `float`，避免 NumPy 输入精度导致中间乘积在恢复时舍入不同。
PIMD 的 `W` 使用独立的 `ring_inertia`，`R` 使用链参考温度。环未指定参考温度时保留空值。
禁止用后续浴温补全缺失的惯量来源。另行核对已施加载荷和链尾哑元。

PIMD 在按根种子包装初始化器前检查原始列表。独立 MC 在进入扫描失败处理范围前
检查初温。一旦初始化可能已写入状态或消耗随机数，即使进度为零也须在失败后锁定。

标量温度和 FIRE 的实数控制参数按精确数值匹配，支持等值的 Python 和 NumPy 标量。
数组仍校验 dtype，整型控制参数和布尔标志仍校验类型。

回调状态使用相同的配对导出和载入协议。当前格式校验有状态回调的相对注册顺序与调用间隔，
共享对象只恢复一次。[S08 的目标契约](architecture_zh.md#s08-失败与恢复)还要求
影响后续演化的无状态操作显式声明身份和调度规则。只读输出可独立变更。

恢复后，驱动器在打开每个输出写入器前为其预留分段，
包括经观察器列表添加或由 `attach()` 包装的写入器。写入器关闭后再打开时沿用同一分段。
FIRE 先初始化观察器再加载其状态，
首次运行时沿用已初始化的观察器。普通函数可以使用外部输出目的地；若函数持有影响积分的隐藏历史，
应由支持检查点的组件管理该历史。

发布时在目标目录写入临时文件，关闭后用 `os.replace` 替换目标文件。
周期保存发生在生命周期回调和观察器执行后的完整边界，使用全局计数，
跨恢复和连续多次 `run()` 生效。MD 驱动器将周期运行切分至下一保存步，
使 native 和 prepared 执行可以发布同一个边界。恢复先校验格式、单位、
驱动器种类、科学配置和核心布局，再写入状态。MD 适配器核对时钟、算子系数及
组件注册位置和共享关系，独立构造缺少的内置链模板，并就地恢复已注册对象。
一旦开始写入状态，后续失败将锁定驱动器，须用新配置的实例重新尝试。

力模型签名描述配置和属性路由。内置提供者使用精确类的方法，自定义提供者
显式实现 `checkpoint_identity()`，返回字符串键、标量、列表和实数或布尔
NumPy 数组组成的可移植数据。自定义提供者须标识决定力的配置，子类须自行
声明身份。组合记录有序的组件名和权重。NEP 和 HotPP 的文件加载适配器
对实际载入的字节计算哈希。DPA4C 使用适配器的产物哈希与执行身份。内存传入
的 eager 模块声明前向配置，参数和
buffer 分别按形状、数据类型及内容哈希标识。力缓存、近邻容量和后端求值次数
属于临时状态。需要保存运行状态的适配器提供成对的
`state_dict(state, conditions)` 和
`load_state_dict(payload, state, conditions)`，其中包括下一次使用会影响科学
结果的已提交偏置及 bead 估计器力包。
遍历科学配置时，记录通过注册表和组合模型访问的各个物理力模型。共享模型的历史
只存一份，加载前校验其路由槽位。兼任偏置 hook 的模型沿用组件状态。携带额外
物理模型历史的文件使用 v2，使旧版读取器能明确拒绝；v1 已能完整表示的轨迹仍使用 v1。

内置驱动器的进度包括 MD 时间、扩展和组件历史、PIMD 和 SIB 噪声流、
MC 采样尝试流和计数，以及 FIRE 的速度、混合系数和正功计数。恢复 CUDA
随机流要求 CuPy 版本和随机数发生器布局相同。PILE 也支持内置种子流和
受支持的 NumPy 随机数发生器。自定义随机组件须为所持有的随机流提供可移植状态。新实例从检查点恢复时
跳过启动初始化。prepared plan、native graph 指针和运行时句柄由常规执行
接口重新建立。科学状态成功恢复后才预留观察器分段。内置文件写入器和
pyGAS 日志目录使用排他的同级路径预留。自定义观察器或 hook 可通过
`start_output_segment()` 接入。

#### 扩展检查点支持

`pydyn.checkpoint.read_checkpoint_frame()` 从 v1 或 v2 驱动器检查点中仅读取公共
原子帧和步数。分析路径只依赖 NumPy，转换为 ASE 对象时再导入 ASE。采用相同核心
`State` 的新系综可直接使用这个接口提取原子帧。

在 `Simulation` 下精确续跑时，沿用 MD 适配器和现有算子的保存协议。新增的自定义
系综或算子用 `checkpoint_config()` 声明科学参数。无历史的组件声明
`checkpoint_stateless = True`。持有历史的组件（包括持有随机流的组件）实现
`state_dict(state, conditions)` 和 `load_state_dict(payload, state, conditions)`。
在新建的驱动器上预先注册所需的状态扩展。若扩展通常在初始化时创建，也可以在适配器中
补上恢复时准备扩展布局的逻辑。

步进方式不同的新驱动器可以复用 `CheckpointDriver` 和 NPZ 格式。由
`_checkpoint_adapter()` 提供 `configuration`、`collect` 和 `restore`，分别
描述配置、收集进度和恢复进度。在回调和延迟力检查均成功完成的步边界发布检查点。
用新进程恢复，再将第一个续跑步与连续运行对照。

### GaN 偏置的外部对齐与计时边界

使用 `tests/gpu_checks/sampling/nep_parity.py`，显式传入 `--model`、
`--library`、`--gpumd`、`--output`。脚本导出同一原始模型的 TorchScript/AOTI，
核对实际 GPU-Sampling 的 E/F/virial 和 CV 日志三列，并检查 PyDyn 精确续跑。
旧日志六位有效数字的输出精度与力包误差分别报告。

将已通过的输入目录传给 `tests/gpu_checks/sampling/lammps_parity.py`
（`--inputs`、`--model`、`--library`、`--lammps`、`--output`，可选
`--plumed-kernel`）。`--metal-pressure-factor` 应来自对应 LAMMPS 源码的
`force->nktv2p`，不能用新版物理常数重建旧可执行文件的 virial。每帧显式
PLUMED 距离图都须等于完整 MIC 截断图。偏置能量使用同帧 PLUMED COLVAR；
独立检查并报告原始 thermo 的时序，包括先 `getBias` 后 `performCalc` 的版本。

`tools/benchmark_native_execution.py --composition canonical|legacy` 分开记录
初始化、准备、预热和无探针的稳态 MD。使用相同初始数组、势、原始模型及工具链，
至少五对交替的新进程测量，核对最终状态与实际执行覆盖。报告空闲 GPU 检查、
中位数和跨次平均耗时的 P95；分配器数据不含原生 NEP，不能当作总峰值显存。
短工程测例不代表科学收敛，也不代表大型生产体系的吞吐。

可移植 WSL 工具显式接收调用者环境，按当前 Python 版本推导 site-packages；ABI 审查显式传入 C++ loader。确定性导入排除上游开发验证档案，保留固定提交的指南链接并记录排除项；算法源码不变。

## 固定名义磁矩求场契约

`InterfacialDMIForceModel` 使用显式有向半镜像键及 s=m/固定名义磁矩的球外延拓。
精确缓存包含几何、自旋方向、名义磁矩/倒数和全部键/法向/D/mask 参数；公开入口
先验证再查缓存，失败清空结果。法向为极矢量，自旋/D/磁场为轴矢量，覆盖反射。

`EagerSOCMiaoForceModel` 持有冻结的模型。调用方传入的模块会深拷贝，
可信的 `model_file` 则从同一份字节缓冲区加载并计算检查点身份哈希。
每次均在 fresh 原始磁矩叶张量上开启梯度，包括调用方处于 no_grad/inference 模式时。禁止复用含 mi/si/几何派生量的
字典或已消费计算图。保留原模型的内部特征定义，读取完整 `magnetic_forces_p`，
复制为独立 FP64 输出，再乘固定名义磁矩一次形成 SPIN_TORQUES。禁用结果缓存。
近邻保留自身几何安全检查，未知提供者须声明 full/cutoff 并通过完整数据验证。
验证后的边用当前 FP64 坐标和笛卡尔镜像偏移按模型截断筛选，保留原顺序与不同周期镜像。

`MiaoForceModel(..., spin=True)` 在每次 TorchScript 模型调用内禁用 JIT 优化。
方向、几何与完整磁力请求共享自旋特征。预热优化可能省去磁矩长度的径向梯度，
而后续的 `magnetic_forces` 请求需要该梯度。退出模型调用时恢复调用方的 JIT 设置。

SIB 保留两次场请求和独立预测状态。`SpinExtension.copy()` 分别复制方向、大小及
倒数，保持非单位中间态和名义磁矩精确值。子类构造函数仍通过 `spins=` 接收当前
磁矩。标记位点保留几何，名义磁矩和方向恒零。
本次接口不提供原子力/virial 路由。

测试位于 `tests/test_interfacial_dmi.py` 和独立 real-Torch 目录：
`python -m pytest tests/gpu_checks/spin_fields --confcutdir=tests/gpu_checks/spin_fields -q`。
常规测试通过子进程调用后者，避免共享 Torch mocks。覆盖完整梯度、原始磁矩有限差分、
径向场、名义磁矩缩放、时间步收敛、O(3)、置换、输入/计算图/实例独立性、缓存及 marker。
可选真实 HOTPP 测试使用相同权重和独立 ASE 近邻/FP64 对照。
`tools.validate_spin_fields` 接受外部已加载模型及 ASE full 标签，明确记录 Tesla
换算，将拟合误差与适配误差分开，仅做至多 8 步的验证。
