# PyDyn 速度优化与 fast 分支开发报告

日期：2026-09-10。Git 基点：`2edf540014ebe4ba4821c9cb8252ed04d7556581`。

本分支汇集 HotPP 推理接入、DPA4C 引擎热路径、单新力求值 NVE、FP64 积分融合，
以及 9 月 10 日另一轮开发完成的整数镜像 skin 邻居服务。保留
`State → Simulation → Ensemble → ForceEvaluator → Provider/Neighbor` 的既有结构。
训练实验、pyGAS 采样 hooks、模型权重和大体积基准快照留在原工作区。

**历史性能收益已测量；新 FP64 skin 服务与本次精简分支尚无独立速度验收。**
下文区分 Git 基点、两轮性能基线和最终源码，不能把不同实验的倍率相乘，
也不能把其它层数的 GaN 结果归给两层、宽度 32 的 MiaoNet。

## 1. 最小差异与代码组织

| 边界 | 纳入的必要改动 | 简化方式 |
|---|---|---|
| 普通位置/动量算子 | CuPy FP64 单核更新；其它 dtype 保留原算式 | 用函数内模块导入替代三个自修改全局懒加载包装，保持轻量 import |
| 快速 NVE | `OptimizedVelocityVerlet`，保存上步末力，融合第一半 kick 与 drift | 直接调用共用积分 kernel；不另建 MD driver |
| 力路由 | `compute_fresh` 可选能力、batch 边界 | 普通/fresh 共用 `_compute` 的分组、属性和结果校验；无 fresh 能力则回退普通 compute |
| Simulation | 可选 `begin_run/end_run`，在 run 退出前刷新 provider 检查 | 只在 run 内增加生命周期，不修改构造、step、initialize、finalize 的通用接口；清理异常不掩盖传播异常 |
| HotPP | `OptimizedMiaoForceModel` | 复用 `TorchMLForceModel` 的 DLPack 和结果转换；普通/fresh 共用 `_evaluate` |
| DPA4C | 可选 `DPA4CForceModel` | 保留独立 canonical 图适配与缓存，复用 evaluator/ensemble 的加速能力 |
| skin 邻居 | `verlet_cuda_neighbor.py`、`_cell_list.py`、`_image_kernels.py` | 公开服务负责失效/调度，两个私有文件负责建表/当前几何；不纳入已无调用的 `_verlet_kernels.py` |
| 构建/公开 API | 惰性导出、pybind11 fallback、正确的 `Python_EXECUTABLE` 与可选 `CUDA_ARCHES` | 只保留干净 checkout 构建所需改动，不打包本机环境或二进制 |
| 复现 | 核心测试、独立 DPA4C 合约测试、一个可传模型/结构的 HotPP 验证入口 | 汇总历史小型结果文件；不引入依赖其它实验脚本的大型 runner 链 |

`fast` 从上述 Git 基点创建在独立工作树。没有覆盖原 `sampling` 的未提交文件，
也没有把其它开发的采样生命周期、训练配置、训练曲线、NEP 文件或模型 checkpoint
混入本次提交。DPA4C 适配器在 Git 基点中不存在，所以仍是较大的新增文件；
它是保留既有 DPA4C 加速能力的必要内容，不把它压缩成难维护的一行式代码。

最终 `pydyn/` 运行源码差异为 **15 个文件，+1614/-9 行**，其中 DPA4C 新适配器占
796 行。共用主干的净增加仅为 `base.py` 10 行、`simulation.py` 15 行；新增能力主要
位于独立 provider/neighbor/ensemble 文件。文档、测试和约 50 KB 的证据文件另计。

## 2. 执行流程与适用条件

```text
普通系综：每个算子 → evaluator.compute → provider 缓存判断/求值

纯 NVE 快路径：
run 开始 → 可选 begin_batch
首次普通求力
每步：保存的末力 → fused kick/drift → compute_fresh → final kick
run 结束或传播失败 → 可选 end_batch

HotPP 求值：
FP64 当前几何 → skin 候选表/物理 cutoff → DLPack 输入视图
→ persistent staging → PreparedInference/compile/CUDA Graph
→ 独立拥有存储的公开结果
```

### HotPP

- 传入可信的 eager MiaoNet 对象或 `torch.save(model)` 文件。旧 frozen TorchScript
  继续使用 `MiaoForceModel`。
- 网络计算保持模型 dtype，MD 几何/动量用 FP64；HotPP runtime 的总能量 FP64 归约
  与邻居 FP64 几何是不同层面的精度措施。
- 物理 cutoff 必须与模型一致。运行属性在构造时固定：NVE 默认 E/F；需要压力或 NPT
  时显式包括 virial。不能事后在已捕获的 E/F 图中临时请求 virial。
- 静态 species/batch/n_atoms/scaling 使用持久输入；变化时重建必要缓存。输出复制
  保证下次图回放不会覆盖之前保存的结果。
- 普通 compute 发布几何快照；fresh 不比较/复制该快照，并使旧快照失效。
  回到普通 compute 时会重新建立缓存。
- `PreparedInference` 仍属于外部 HotPP 仓库。本分支未复制/提交兄弟仓库。
  本次环境 HotPP Git HEAD 为 `902c4fa12cb4992f5c12fe940ee9d7eb73d7e37c`，
  实际 `hotpp/inference.py` SHA-256 为
  `2c9702ee49829f86e7ecee6a798e21bade31c47b6b6ccb1ed42a89a0b2a4b7ca`；
  Git HEAD 本身不能替代工作树源码指纹。需具备 `staged_inputs`、
  `static_input_keys`、`capacity_multiple/factor` 等已验证接口。

节点预计算、聚合后线性变换、flatten、编译、CUDA Graph、分散 padding 边、
可选径向线性折叠都在 HotPP runtime 内。PyDyn 负责接入与调度，避免重复实现这些变换。

### 快速 NVE 与 DPA4C

`OptimizedVelocityVerlet` 限制为一个明确声明 `geometry_only=True` 的默认 provider、
无 constraints、无几何/历史依赖 hooks。NVT/NPT、多 provider、偏置与几何修改回调
应使用标准系综。外部编辑 r/box/species 后，继续快速积分前调用 `invalidate_forces()`；
只读 observer 与纯动量修改不需要失效。异常后应从完整一致状态恢复，不能继续使用半个积分步。

DPA4C 保留 canonical lower、双 CSR、FP32 边向量以及独立的 DeepMD 图缓存。
固定盒/type/PBC 的 fresh 路径缓存 CuPy/Torch 视图，按需仅物化 force；AOTI 内部仍计算
E/F/virial。batch 内有限值检查在 GPU 累计，`Simulation.run` 返回前统一读取；直接
`step()` 仍即时检查。普通 compute 保留完整结果/几何验证。
`reproducibility="bitwise"` 做确定性边排序，`"tolerance"` 为较快的默认模式。
两种模式不能混作逐位相等的性能对照。新的通用 skin 服务尚未迁入 DPA4C。

## 3. 最新 skin 邻居服务（已包含）

完整 API 与证明见 [中文](VERLET_NEIGHBOR_SERVICE_CN.md) /
[English](VERLET_NEIGHBOR_SERVICE.md)。

- 候选表半径 `Rc + skin`，每次只返回当前严格满足 `r < Rc` 的边；一次
  `flatnonzero` 压缩同时供 i/j/offset 取值。
- 保存 `(i,j,S)` 整数镜像，按当前晶胞计算 `offset = S @ H`，避免变胞时复用旧
  Cartesian offset。保留周期自镜像，支持小胞、多镜像、斜胞、混合 PBC、包裹/未包裹坐标。
- 固定盒使用保守 half-skin 位移判据；变胞时用最小奇异值保证候选完整性：
  `sigma_min(H0^-1 H) * (Rc + skin) - 2 max|r - r0 H0^-1 H| > Rc + 舍入余量`。
  余量非正立即重建；可选 `cell_policy="rebuild"` 在盒改变时重建。
- `every/delay/check` 控制调度，默认 `safety_check=True` 可以在调度窗口外强制重建。
  关闭安全检查只适合用户已另行证明位移上界的情形，不推荐为通用加速手段。
- full/half、较小 cutoff 视图、显式 invalidate、重建原因统计，以及原子数/元素/PBC/
  设备/步号回退失效。HotPP 明确拒绝 half 表。
- GPU 分箱排序和两遍 count/fill 按实际边数分配；`MN=64` 是初始容量统计值，
  **不是最多只允许 64 个邻居**。当前排序 O(N log N)，不是严格 O(N) 全流程。

此版本解决了正确性和适用范围问题，但每次完整几何校验、盒/PBC 读取、变形判据、
动态分配仍有同步与管理成本。较大体系还受密度、cutoff、skin、镜像数和 Graph padding
影响，不能仅凭缓存命中就断言新服务比旧版本更快。

## 4. 历史性能证据与加速比

以下数字来自原工作区已完成的报告与原始汇总；小型原始汇总随本分支保存在
[`benchmarks/fast`](../benchmarks/fast/README.md)。本次没有新训练，也没有补做已停止的
GaN 规模矩阵或未完成的 2L32/GPUMD 配对。

### 4.1 第一轮 HotPP 接入（9 月 5–6 日）

RTX 4090/WSL，匹配同一碳 checkpoint 的普通 TorchScript 与优化路线。
300 K 初速度、1 fs、E/F NVE；20 步预热、200 步计时、5 次独立进程，取进程均值的中位数。
计时包括真实移动、邻居处理、求力、结果转换和积分，编译/加载/文件输出另计。

| 碳原子数 | 普通 ms/步 | 优化 ms/步 | 加速比 |
|---:|---:|---:|---:|
| 64 | 21.620 | 3.153 | 6.86× |
| 256 | 20.482 | 3.379 | 6.06× |
| 1152 | 31.126 | 5.840 | 5.33× |
| 4096 | 100.248 | 15.641 | 6.41× |

### 4.2 二次审查（9 月 8 日，旧版已包含第一次加速）

同权重/初态、20+200 步、5 次独立进程。所有正式完成记录各有 200 次真实力求值、
计时区间 0 次 Graph 捕获。这里的“旧版”是冻结的当时工作树，**不是 Git 基点**。

| 碳原子数 | 旧 ms/步 | 新 ms/步 | 再加速 | 新 P95 ms |
|---:|---:|---:|---:|---:|
| 64 | 3.231 | 2.298 | 1.41× | 2.327 |
| 256 | 3.474 | 2.535 | 1.37× | 2.562 |
| 1152 | 5.911 | 4.361 | 1.36× | 4.691 |
| 4096 | 15.832 | 12.543 | 1.26× | 12.758 |
| 13824 | 54.211 | 44.633 | 1.21× | 44.845 |

P95 是独立进程每步均值的 P95，不是单步延迟 P95。13824 原子已实测，20000 原子未测。
各轮温度、位移、cutoff 边界、模型 dtype、图容量和源码有具体条件；这些值均非新 skin 的验收。

用户停止 GaN 后保留的完整配对属于 **一层、宽度 64**，使用特定的
`capacity_factor=1.05, fuse_radial=True`：

| GaN 原子数 | 配对次数 | 旧 → 新 ms/步 | 再加速 |
|---:|---:|---:|---:|
| 1000 | 4 | 2.408 → 1.726 | 1.39× |
| 8000 | 4 | 7.412 → 3.583 | 2.07× |
| 16000 | 3 | 12.907 → 6.161 | 2.10× |

### 4.3 DPA4C 引擎加速（9 月 6 日）

RTX 4090，Torch 2.11/cu128，DeepMD 3.2.1.dev；同一势。
近冻结测试步长 `1e-6 fs`，每步仍执行求力，但重建很少，不能换算成正常生产的 ns/day。

| 原子数 | 原始 → 优化 ms/步 | 加速比 |
|---:|---:|---:|
| 1000 | 11.960 → 1.139 | 10.50× |
| 8000 | 13.169 → 1.214 | 10.85× |
| 27000 | 18.634 → 2.507 | 7.43× |
| 64000 | 41.173 → 5.671 | 7.26× |
| 125000 | 76.382 → 11.431 | 6.68× |
| 216000 | 157.617 → 19.433 | 8.11× |
| 300000 | 209.623 → 26.256 | 7.98× |

更接近移动生产的对照：1000 原子、1000 K、1 fs、500 步，标准无 skin 为 11.954 ms，
标准 skin=0.2 Å 为 6.007 ms，优化同 skin 为 3.767 ms；对应引擎再加速 **1.59×**。
两条带 skin 路径同为 98 次重建、403 次复用，末态 r/p/E/F/完整 virial 逐位相等。
这是短轨迹正确性，不是长时间能量漂移或热力学收敛证明。

历史同轮 GPUMD+NEP 的近冻结 1000 原子为 1.489 ms，PyDyn+DPA4C 为 1.139 ms。
二者势函数、cutoff（5/6 Å）和计算结构不同；该吞吐比较不能解释为等精度模型排名，
也不能拿来直接与下述 HotPP 移动轨迹比较。

### 4.4 两层、宽度 32、1000 原子 HotPP 记录的边界

现有 `optimized_n1000.json` 的模型是 **architecture-only 随机权重**，总参数 28121，
可训练参数 28057；不是完成训练的 checkpoint。记录为 300 K、1 fs、skin=1 Å、
20 步预热后同一进程连续 5 个 200 步块：
`2.745, 2.777, 2.726, 3.523, 3.551 ms/步`，中位数 **2.777 ms/步**，
约 **36.0 万 atom·step/s**。这是探索性速度记录。

五个块不等于五个独立进程，GPU 空闲采样未形成该次运行的完整证据，且 JSON 未记录
PyDyn 邻居源码指纹，无法严格确定其对应邻居快照。不能作为最终 fast/skin 的速度验收。
固定图 2.150 ms 与端到端值也不构成可严格相减的耗时分解。
180 MiB 是 Torch reserved，不是总显存。随机权重还会影响运动与重建频率。
没有足够的同条件 GPUMD 配对来给出此模型相对 NEP5 的正式倍数。

## 5. 框架评分与方案选择

评分是工程判断：正确性/适用边界 3、效率 3、简洁性 2、验证/复现 2，满分 10。
它不是势函数的拟合精度，也不是客观硬件排名。9 月 8 日七项平均为 **7.7 → 8.4**。

| 流程 | 9/8 旧 → 新 | 本次 fast 的处理 |
|---|---:|---|
| HotPP 模型变换/compile/Graph | 7.9 → 8.8 | 保留外部已验证 runtime，明确依赖源码指纹 |
| 邻居与过滤 | 7.0 → 8.3 | 新整数镜像服务替换旧实现；正确性覆盖扩大，效率分待重测，旧 8.3 不直接沿用 |
| CuPy/Torch 数据边界 | 8.1 → 8.1 | 保留输入视图和独立输出所有权 |
| 属性路由与缓存 | 6.9 → 8.5 | 共用普通/fresh 路由，补充回退与分组校验 |
| 纯 NVE 积分器 | 7.9 → 8.7 | 去掉间接 kernel 包装，保留严格使用条件 |
| 通用系综与生命周期 | 7.8 → 7.8 | 仅增加 run 边界，不引入采样框架 |
| 验证与文档 | 8.1 → 8.7 | 一份主报告、可携带的验证入口与小型证据文件 |

对新增 skin 服务当前分项评估为正确性 **2.9/3**、简洁性 **1.7/2**、验证 **1.8/2**；
效率 **待测/3**，暂不给伪精确总分。DPA4C 路径按现有独立验证与规模结果评为
**8.5/10**（2.7+2.5+1.5+1.8），主要保留扣分是特殊 AOTI 工具链与独立图缓存复杂度。

当前最有证据支持的方案：普通 MiaoNet 使用 compile + CUDA Graph + persistent staging，
FP64 MD 状态/能量归约，纯 NVE 使用 fresh + 融合积分，通用 NVT/NPT 使用标准系综。
HotPP 默认容量因子保留 1.2、关闭径向折叠；新 skin 默认启用安全检查。
这是推荐起点，不能称为已经证明对所有尺寸/模型都最优。

曾试过但不默认纳入的路线：

- 分段聚合：一层/两层筛选约 0.74×/0.48×，更慢。
- 径向线性折叠：一层模型有收益，两层/五层筛选更慢；保留可选开关，默认关闭。
- 盲目降低容量：碳 1.1 触发重新捕获，严重拖慢；1.05 仅有上述 GaN 一层专项证据。
- DPA4C 把 skin 内所有候选边直接送入模型：改变物理图，不接受。
- 部分早期碳实验实际导入了错误源码：历史报告已排除，不作为加速证据。

尺寸相关的下一步应优先测 1000 原子的实际 2L32 权重，再在需要时扩展 8k–16k：
固定结构密度、cutoff、物理时间步和精度，扫描 skin/容量，记录重建率、候选/活跃边数、
padding、捕获次数、独立进程中位数/P95和总显存。先确认新 skin 的端到端成本，
再考虑固定盒元数据缓存、减少检查同步和更便宜的分箱；不能删除安全判据换取表面速度。

## 6. 本次分支验证与复现

在独立 `fast` 工作树构建原 CUDA 扩展；使用本机既有 Python 3.12 / CUDA 12.8 / CuPy / Torch 环境。

| 检查 | 本次结果 |
|---|---|
| 无 pybind11 子模块的 CUDA 扩展构建 | 成功使用已安装的 pybind11 3.1.0 与 CUDA 12.8，架构 89 |
| `python -m pytest tests -q` | **361 passed**，60.67 s；1433 个已有 ASE/NumPy 弃用警告 |
| 独立真实 DPA4C `.pt2` 合约 | **32 passed, 1 skipped**，37.95 s；跳过的是未提供可选未压缩 graph ABI 模型 |
| Carbon64：独立 ASE + 同权重 eager FP64 | **8/8 检查帧通过**，含变胞/重建/包裹与 NVE 30 步、NVT/NPT 各 50 步，dt=0.1 fs |
| HotPP half 表误用 | 正确拒绝 |
| 原工作区保护 | 原 tracked diff 完全一致；选取的原始文件哈希均未变化 |

本次真实模型最大误差：能量 **1.693e-6 eV/atom**，力 **1.349e-4 eV/Å**，
完整 virial 分量 **1.378e-5 eV/atom**，均低于 1e-4/1e-3/1e-3 的验收阈值。
所有检查帧的独立 `(i,j,S)` 集合一致、无重复；NPT 末态盒最大分量变化约 0.01438 Å，
邻居复用仍正确。真实输入和实际导入源码指纹见
[HotPP 本次验证](../benchmarks/fast/branch_hotpp_validation.json)，其它验收信息见
[分支验证记录](../benchmarks/fast/branch_validation.json)。

首轮测试出现两个测试整理失败：移除旧 `_verlet_kernels.py` 后，对应废弃 FP32
cutoff 单元测试也应移除（新服务由独立 FP64/ASE 测试覆盖）；新增默认属性回退测试
需要让 mock 显式声明 `implemented_properties`。修正后得到上述全通过结果，
未通过修改生产算法来迁就测试。还补充了 fresh 回退/分组/结果校验、共享 provider
batch 通知唯一性、batch 末端失败抛出等针对性测试。

通用命令（已配置 HotPP/CUDA 环境并让此 checkout 位于 PYTHONPATH 首位）：

```bash
CUDA_ARCHES=89 python setup.py build_ext --inplace
python -m pytest tests -q
DPA4C_TEST_MODEL=/absolute/path/compressed_model.pt2 python -m pytest dpa4c_tests -q
python tools/validate_fast_hotpp.py --model /absolute/path/eager_model.pt \
  --structure /absolute/path/structure.xyz --ensembles --output /absolute/path/validation.json
python examples/hotpp_optimized_nve.py --model /absolute/path/eager_model.pt \
  --structure /absolute/path/structure.xyz --steps 10000 --skin 1.0
```

DPA4C 测试与真实 HotPP 验证必须独立进程运行，`tests/conftest.py` 会 mock Torch。
本次测试验证软件回归与短轨迹 E/F/完整 virial；没有用这些检查宣称长期生产稳定性。
