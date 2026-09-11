# 单 GPU LAMMPS 式 Verlet 邻居服务

更新：2026-09-10。[English / 完整 API 契约](VERLET_NEIGHBOR_SERVICE.md)

## 已实现的范围

`VerletCudaNeighborList` 已从“旧 CUDA 搜索器外加 skin 缓存”升级为独立的 FP64
GPU 邻居服务。原有 `VerletCudaNeighborList(N, MN, cutoff, skin)` 调用继续可用。

- `cutoff + skin` 候选表，每次按当前几何严格执行 `r < cutoff`。
- 整数晶格镜像，支持正交/斜晶胞、混合 PBC、小周期胞和周期自镜像。
- 包裹或未包裹坐标，多次穿越周期边界；不修改输入 State 坐标。
- 固定盒半 skin 判据、变胞安全复用，以及“盒一变就重建”的可选策略。
- `every / delay / check` 调度、默认启用的安全检查、显式失效和重建原因统计。
- full/half 邻居表，以及主候选表下的较小 cutoff 视图。
- GPU 两遍计数/填充，按实际边数分配，不因初始 MN 小而截断邻居。
- 原子数、元素、PBC、设备改变时失效；步号回退和显式 restart 失效。

设计参考 [LAMMPS 邻居表开发文档](https://docs.lammps.org/Developer_par_neigh.html)
和 [neigh_modify](https://docs.lammps.org/neigh_modify.html)。这是当前单 GPU 架构下的
LAMMPS 式实现，尚不包含 MPI 域分解/ghost 通信、键拓扑 special-neighbor、rRESPA、
分子排除规则或多尺度 multi-bin。DPA4C 自己的 DeepMD 图缓存仍独立，未迁移。

## 使用方式

```python
neighbors = VerletCudaNeighborList(
    state.N, 64, cutoff=5.0, skin=1.0,
    every=1, delay=0, check=True, safety_check=True,
    cell_policy="deformation", list_type="full",
)
i, j, offset = neighbors.find_neighbor(state)

# 有多个消费者时，可传同一真实步号；省略则按查询次数计龄。
i, j, offset = neighbors.find_neighbor(state, step=100, cutoff=3.0)
neighbors.invalidate("restart")
```

cutoff/skin 单位为 Å，构造后只读；修改它们应建立新实例。视图 cutoff 不能超过主 cutoff。
索引输出为 CuPy int32，Cartesian offset 为 FP64，边向量是
`r[j] - r[i] + offset`。`last_image_shifts` 保存最近一次输出的 int64 整数镜像 `S`，
满足 `offset = S @ current_cell`。输出数组不随下一次查询被覆盖。

默认 full 表含 `(i,j,S)` 和 `(j,i,-S)`；只排除 `(i,i,0)`，保留非零周期自镜像。
half 表每组逆向边只保留一个；消费者必须自行正确累加两个端点。HotPP 要求 full
有向图，并明确拒绝 half 配置。其它势函数/CV 的输入契约仍需分别遵守。

MN 现在是初始容量统计值，不再表示预分配的固定 dense 邻居槽。`capacity` 为
MN 和历次最大候选邻居数的较大值；实际存储按实际边数分配。统计包括
`rebuild_count / reuse_count / candidate_edge_count / last_edge_count`，以及
`last_rebuild_reason / rebuild_reasons / safety_rebuild_count`。

## 重建判据为什么安全

固定盒中，若两原子的位移都小于 skin/2，两者之间距离的缩短量就小于 skin。
因此建表时在 `Rc + skin` 之外的原子对，不能在复用期间进入 `Rc`。
达到阈值便重建，并留有保守的 FP64 舍入余量。

对行矢量参考晶胞 H0 和当前晶胞 H，定义：

```text
F = inverse(H0) @ H
u_i = r_i - r_i0 @ F
sigma = F 的最小奇异值
下界 = sigma * (Rc + skin) - 2 * max_i |u_i|
```

任一镜像边满足 `v = v0 @ F + u_j - u_i`，而 `|v0 @ F| >= sigma * |v0|`。
只有上述下界严格大于 Rc 加舍入余量时才复用。剩余余量为零或负数时直接重建，
不会把负阈值平方后错误地得到正阈值。整数镜像每次用当前晶胞换算成 offset，
避免 NPT 复用旧 Cartesian offset。

这是适用于 PyDyn 任意行矢量晶胞的保守长度下界，替代 LAMMPS 的盒角位移修正；
两者不保证在同一步重建。小幅仿射形变可以复用，大压缩或非仿射位移会重建。
设置 `cell_policy="rebuild"` 可恢复“晶胞任一分量改变就重建”。

包裹坐标可能导致保守的额外重建；位移判断不会用 MIC 抹去跨盒位移。
原子数变化只保证邻居服务能重新分配，不代表模型或整个 MD 系统都支持增删原子。

## 调度语义

默认每次检查。以最近建表时刻为起点，`age >= delay` 且 `age % every == 0`
才满足计划重建条件；delay 必须为 every 的整数倍。`check=False` 时在这些时刻
强制重建；`check=True` 时进一步检查位移/形变。

默认 `safety_check=True` 在计划外时刻也检查有效性，必要时提前重建。
显式设为 False 才允许类似 LAMMPS 的未检查间隔；间隔选择不当会漏相互作用，
不能把这种配置当作有逐步安全保证的模式。`skin=0` 始终每次用新版 FP64 后端重建。

现有 force provider 没传显式 step，因而默认按查询计龄，推荐保持 every=1/delay=0。
重启可以调用 `invalidate("restart")`；缓存不写入 checkpoint。步号回退会自动失效。

## 精度、性能与适用限制

新后端按完整 fractional 跨度分箱，以倒易晶胞高度确定完整镜像搜索范围。它避开了旧
`floor(s * height / rc) % nbin` 在未包裹坐标及非整数 `height/rc` 下的分箱问题。
GPU bin 排序后建立区间，CUDA count/fill 两遍填充候选图；没有 N×N 距离矩阵。
当前排序步骤为 O(N log N)，局部搜索成本随密度和镜像数变化。真空盒会合并 bin，
避免空 bin 内存随真空体积爆涨。极端斜胞/小胞的镜像搜索仍可能很贵，超过一百万
stencil bin 会明确报错，不会返回截断表。

几何与物理 cutoff 筛选使用 FP64；候选半径向外留舍入余量，物理 cutoff 不扩大。
这有意改变了旧 FP32 的边界分类。HotPP 模型本身仍可能是 FP32，极大的未包裹坐标
在模型端单独转 FP32 后仍会损失相对位置精度；邻居表精度并不能解决模型端所有问题。

要求当前 CUDA device 上的非空、有限数组与右手非退化晶胞。晶胞条件数大于 1e12、
fractional 坐标绝对值达到 2**40、镜像枚举不可表示时会拒绝。非周期体系也需要非退化盒。
旧速度表只对应旧快照，本轮未进行新版性能验收，不能沿用旧加速倍数。

NVT/NPT 应使用标准积分器。`OptimizedVelocityVerlet` 仍限于单一 geometry-only
provider、无 hook/constraint 的 NVE；外部修改几何后仍需 `invalidate_forces()`。

## 邻居开发阶段验证（原工作区历史记录）

完整 `tests + sampling_tests`：361 passed，57.17 s，1433 个已有 ASE 弃用警告。
其中邻居专项 51 passed，包括新增的独立 ASE `(i,j,S)` 对照、随机变胞/位移、
混合 PBC、小胞多镜像、双原子相向运动、FP64 cutoff 边界、半/全表、调度安全触发、
失效/容量变化、非默认 stream 和解析势 E/F/完整 virial。

原工作区真实模型验证由 `tools/validate_verlet_hotpp.py` 在独立进程中进行，以 ASE 邻居表与
同 checkpoint eager FP64 为参考。碳64和 GaN1000覆盖初态、复用、triclinic 变胞、
重建、包裹及30步 NVE；GaN另测50步标准 NVT、50步标准 NPT。
GaN NPT晶胞最大分量变化约0.0155 Å，复用期间末态边集与E/F/virial验收通过。
这些是短轨迹回归，不等于长期动力学或性能验收。

验收阈值沿用 energy 1e-4 eV/atom、最大 force 1e-3 eV/Å、完整 virial
最大分量 1e-3 eV/atom。报告保留模型、结构、源码及验证脚本 SHA：
[fast 分支开发报告](FAST_DEVELOPMENT_REPORT_CN.md)。本分支新增可传模型和结构路径的
`tools/validate_fast_hotpp.py`，与训练/实验目录解耦；本次分支验证结果与历史记录分开列出。
