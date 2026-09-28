# RTUnit owner-state 分片与一 SM 一 Worker 验证任务（2026-09-28）

状态：已完成当前资格负载的实现与验证，保持默认关闭，尚未提升为稳定架构。本文是 Vulkan-Sim 默认关闭候选的任务合同，不是 RTcore architecture authority，
不授权 production/default 路径切换。

## 1. 问题

每个 `shader_core_ctx` 已拥有独立 `rt_unit`，完整 SM pipeline 也已绑定到固定 Worker。然而
`rt_unit::cycle()` 可达的 RT replay backend 仍把大量 per-SM 状态存入进程级
`std::map<owner_hw_sid, State>`。不同 Worker 即使访问不同 owner，也会在首次插入时共同修改同一
容器结构。4 Worker 扩展已实际捕获 handoff service 与 Private139 backing map 的并发插入崩溃。

当前临时实现把 handoff backend 和整个 RT function-unit cycle 放入 stable-owner section。这能
恢复正确性，但把每个周期的主要 RT 工作重新串行化，使 16 Worker 一 SM 一 Worker 虽然调度
正确，端到端时间仍比 1 Worker 慢 35.60%。

## 2. 目标 ownership 边界

从 RT 指令进入 RTUnit，到 RT/LSU 访问本 SM 的 L1、更新本地 tag/MSHR/fill/miss queue，均属于
该 SM Worker。L1 miss/writeback 离开本 SM 时，Worker 只产生 per-source outgoing descriptor；
coordinator 在 network `Advance()` 前导入 descriptor，并继续串行推进 ICNT、L2 和 DRAM。
response 在下一 Worker phase 前按 owner 导入对应 SM。

因此以下状态必须是固定 per-owner shard：

- RequestControl、ResultCommit 及 ready/result transaction 索引；
- target、node、stack、instance、primitive timing/live engine；
- Private352/Private139 backing、prefetch、bank latch、RR cursor、atomic SRAM；
- RT memory request queue、due/active queue、resident/completion/lifecycle 状态；
- 只用于观察的 per-owner PMU、统计和恢复 cursor。

以下状态不由本任务伪装成 SM-local：

- ICNT network、L2、DRAM 的内部容量与仲裁；
- 真正跨 SM 的功能内存和同地址 atomic 可见性；
- 全局守恒报告和跨 owner 汇总。

这些共享效果应位于 barrier 外由 coordinator 推进，或由 Worker 生成 proposal 后确定性提交；
它们不能成为串行整个 `rt_unit::cycle()` 的理由。

## 3. 实现方法

1. 引入初始化后定长的 owner-state table。每个槽包含独立 `State` 和显式 `active` 位；
   `operator[]` 只激活目标 owner，`find()` 依据 active 位保留旧 map-absence lifecycle 语义。
2. 把 RT cycle 可达的 `map<unsigned, State>` 逐组改为 owner-state table。运行阶段不 resize，
   不插入树节点，不让不同 Worker 修改同一容器结构。
3. 保持 operation/request identity 内层 map 位于对应 owner shard；一个 shard 只由 owner Worker
   修改。coordinator response 必须在 Worker barrier 外路由。
4. 全 owner 扫描只允许在 coordinator 阶段或模拟结束后进行。动态统计改为 per-owner 更新，
   barrier 后归并。
5. 移除 handoff backend 和 RT function-unit cycle 的 stable-owner wrapper。真正共享的
   `func_exec_inst()`/functional-memory effect 在完成独立 proposal/commit 前保留其现有仲裁。
6. 候选 gate 和串行路径保持默认关闭与可逆；不改变硬件字段、容量、延迟或 guest 同步语义。

## 4. 验证顺序

1. release build 与 `git diff --check`；
2. 1 Worker，确认 44,806 周期、参考图像、proposal/descriptor 数和资源终态；
3. 2/4/5 Worker，确认无容器竞争、错误计数为零并观察 RT body overlap；
4. 16 Worker，一 SM 一 Worker，每个 Worker 应执行 44,806 个 task，
   `parallel_max_active=16`；
5. 固定 5060 CPU topology，记录 1/2/4/5/16 Worker wall time，并与 RT stable-owner 基线比较；
6. 若 16 Worker 仍失败，用 GDB 定位下一项未分片共享写；不得用全局 mutex 掩盖 ownership
   缺口，也不得通过预建 lifecycle map 改变 inactive 语义。

所有成功运行必须保持 44,806 周期和图像 SHA-256
`04c521b4fb79611ed23c51a8c47664bf47d61bdbbf4ab710a270c8c3a455bf80`。当前测例不覆盖同地址
跨 SM atomic、Acquire/Release、`mbarrier` 或 perfect-memory response；这些仍是独立资格项。

## 5. 完成条件

- `rt_unit::cycle()` 不再进入 stable-owner section；
- RTUnit、LSU 和 L1 请求生成在 owner Worker 内并行；
- RT cycle 可达的 owner 状态不再依赖共享 `std::map` 的结构性插入；
- 1/2/4/5/16 Worker 全部功能正确；
- 16 Worker 证明一 SM 一 Worker，并报告端到端性能及剩余串行比例；
- 结果写入机器可读验证文档，候选继续默认关闭。

## 6. 实现结果

本任务移除了 handoff backend 与 `rt_unit::cycle()` 的 stable-owner wrapper。RTUnit、RT LSU 请求
生成、L1 事务和完整 SM pipeline body 现在由 owner Worker 执行；ICNT descriptor 在 barrier 后由
coordinator 导入，network `Advance()`、L2 与 DRAM 仍在共享层推进。`func_exec_inst()` 对功能内存
效果的 stable-owner 仲裁继续保留。

实现引入两种物理承载：固定 256 槽的 owner-state table，以及 key 自带 `owner_hw_sid` 时使用的
per-owner `std::map` shard。它们覆盖 RT replay lane request、resident/completion/continuation、
RequestControl/ResultCommit 周边 live operation、各 timing engine、Private352/Private139、memory
outstanding/merge、handoff acquire、PMU/cursor 和 release-gate 阻塞状态。UID 请求表也先按 owner
定位，再在该 owner 的内层 map 中按 UID 查找；不同 SM 不再共同修改一棵树。

压力测试额外暴露并修正了两项问题：一是 release-gate 阻塞周期表仍被 16 个 RTUnit 并发
`erase()`，GDB 栈顶为 `std::_Rb_tree_rebalance_for_erase()`；二是诊断性 lane-request occupancy
统计在每次 identity write 时扫描 256 个 shard，使单 Worker 从约 16.6 秒退化到 27.3 秒。前者
改成 owner shard，后者改成仅在 insert/erase 时更新的原子总数，最终单 Worker 恢复到
16.712 秒。

## 7. 最终实验

5060 主机上的 16-SM、32×16、2-sample RayTracer 资格负载全部保持 44,806 周期和图像
SHA-256 `04c521b4fb79611ed23c51a8c47664bf47d61bdbbf4ab710a270c8c3a455bf80`。最终 release
动态库 SHA-256 为 `c0305c3af01930f1a0da4159286a8477e1f16be137307eaa0cf4a98bc16a9b6a`。

| Worker | wall（秒） | 相对 1 Worker | 最大并发 | task 分配 |
| ---: | ---: | ---: | ---: | --- |
| 1 | 16.712 | 1.000× | 1 | 716,896 |
| 2 | 11.396 | 1.467× | 2 | 358,448 × 2 |
| 4 | 8.392 | 1.992× | 4 | 179,224 × 4 |
| 5 | **8.087** | **2.066×** | 5 | 179,224 + 134,418 × 4 |
| 16 | 9.331 | 1.791× | 16 | **44,806 × 16** |

16 Worker 明确实现一 SM 一 Worker。最终库又连续运行五次 16 Worker，耗时
9.781/9.280/9.481/9.131/9.231 秒，中位数 9.280 秒；五次均为 44,806 周期、相同图像，
`order_errors`、`instruction_context_errors`、`icnt_descriptor_errors` 和
`rt_lsu_pending_errors` 全为 0。5 Worker 最快，因为该主机只有 14 个物理核且还有 coordinator；
16 Worker 超过物理核数，并继续承担 barrier 与共享层提交成本。

与此前 RT stable-owner 版本相比，5 Worker 从 15.209 秒降到 8.087 秒（1.881×），16 Worker 从
23.245 秒降到 9.331 秒（2.491×）。机器可读结果见
[RT owner sharding validation](host_multi_sm_rt_owner_sharding_validation_20260928.json)。这些结论只
资格化当前无跨 SM 地址冲突的默认关闭候选；Acquire/Release、`mbarrier`、同地址 atomic 和
perfect-memory response 仍需独立测例。

## 8. 本机双路 EPYC 补充实验

为区分 5060 的 P/E 核拓扑、物理核不足和实现本身的扩展开销，又在本机双路 AMD EPYC 9475F
上复跑相同负载。本机共有 96 个物理核；实验把进程固定到 NUMA 4--5 的 24 个物理核
（CPU 48--71），内存也绑定到这两个节点。正序跑 1/2/4/5/8/12/16 Worker，随后反序复跑
16/12/8/5 Worker，并再次复跑 1 Worker，以降低测试顺序造成的偏差。

| Worker | 有效运行数 | wall 中位数（秒） | 相对 1 Worker | 备注 |
| ---: | ---: | ---: | ---: | --- |
| 1 | 2 | 23.555 | 1.000× | 716,896 tasks |
| 2 | 1 | 17.997 | 1.309× | 358,448 × 2 |
| 4 | 1 | 13.426 | 1.754× | 179,224 × 4 |
| 5 | 2 | 13.072 | 1.802× | 浅最优区间 |
| 8 | 2 | **13.054** | **1.804×** | 与 5W 仅差约 0.13%，低于本机噪声 |
| 12 | 2 | 13.816 | 1.705× | 开始回退 |
| 16 | 2 | 14.116 | 1.669× | 一 SM 一 Worker；比 5W 慢 7.99% |

全部 12 次有效运行都保持 44,806 周期、参考图像哈希和零错误计数；两次 16 Worker 运行都达到
`parallel_max_active=16`，每个 Worker 执行 44,806 个 task。结果说明更多同构物理核确实把
5060 上精确的 5-Worker 最优点扩展为本机的 5--8 Worker 浅平台，也把 16W 相对 5W 的回退从
约 15% 缩小到约 8%。但是 16 Worker 在不超卖候选核池时仍然没有获益，说明剩余瓶颈还包括
每模拟周期的 dispatch/barrier、coordinator 串行推进的 ICNT/L2/DRAM、保留的
`func_exec_inst()` 仲裁和共享主机缓存/内存/原子访问开销。

测试期间整机 1 分钟 load average 约为 101--118，已经高于 96 个物理核。因此这组数据只用于
判断拓扑和扩展趋势，不用于选择默认 Worker 数，也不替代低负载隔离机上的最终性能资格。
机器可读记录见
[local EPYC scaling validation](host_multi_sm_local_epyc_scaling_validation_20260928.json)。
