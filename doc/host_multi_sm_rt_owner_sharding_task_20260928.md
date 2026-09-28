# RTUnit owner-state 分片与一 SM 一 Worker 验证任务（2026-09-28）

状态：实施中。本文是 Vulkan-Sim 默认关闭候选的任务合同，不是 RTcore architecture authority，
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
