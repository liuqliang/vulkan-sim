# 多 SM owner-local 功能执行实验（2026-09-28）

状态：实验方案冻结，等待默认关闭候选实现和验证。本文是 Vulkan-Sim 实现候选，不改变生产默认路径，
也不构成 RTcore architecture authority。

## 1. 目的

当前 full-core Worker 路径已经让每个 SM 的 pipeline、RTUnit 和 L1 在固定 owner Worker 上执行，
并通过 descriptor/proposal 把 ICNT 注入和其他共享提交交给 coordinator。然而 `issue_warp()` 仍把
整个 `func_exec_inst()` 放入按 SM rank 排序的 stable-owner turn。`func_exec_inst()` 同时包含普通
寄存器计算、CTA shared/local memory、RT 指令功能效果和 global memory 功能效果，因此这个粗粒度
turn 把大量 owner-private 工作一并串行化。

本实验按以下边界移除该额外顺序：

- 寄存器、warp/CTA 状态、CTA shared/local memory、RTUnit 和每 SM L1 由 owner Worker 直接执行；
- L1 miss、uncached 请求和 RT LSU 请求继续生成有序 ICNT descriptor，由 coordinator 在 network
  `Advance()` 前导入；
- L2、DRAM 和 ICNT 仍是共享层，不在本实验中迁移到 Worker；
- `memory_space_impl` 的对象内 mutex 只保护宿主 C++ backing/container 安全，不定义模拟内存顺序；
- 无法证明的同地址 global read/write 和 atomic 顺序不由当前 RayTracer 测例资格化，保留为后续
  冲突测例门槛。

## 2. 当前实现事实

1. `issue_warp()` 在 full-core parallel task 中调用
   `run_in_stable_owner_section([&] { func_exec_inst(...); })`。
2. stable-owner turn 每 tick 从 rank 0 开始，Worker body 结束时才推进到下一 rank；即使某 rank 没有
   需要跨 SM 仲裁的操作，也必须参加同一条等待链。
3. 每个 CTA 的 shared memory 是按 `hw_cta_id * num_shader + sid` 创建的独立
   `memory_space_impl`；当前候选不支持 CTA 跨 SM 迁移。
4. 每个 SM 的 L1D 以 `sid` 创建独立 cache 实例。L1 内部访问留在 owner Worker；跨 SM 共享边界
   从既有 ICNT descriptor 开始。
5. E3 观测显示 stable-owner 聚合等待 CPU 从 8W 的 11.875 秒增长到 16W 的 25.530 秒，而
   coordinator commit 在 16W 仅消耗 0.111 CPU 秒。

## 3. 候选实现

新增默认关闭开关
`VULKAN_SIM_HOST_MULTI_SM_OWNER_LOCAL_EXECUTION_CANDIDATE=1`，并要求已有 parallel/full-core、
ICNT descriptor、RT LSU proposal 和 relaxed UID 依赖链全部打开。开关关闭时逐行保持当前
stable-owner 行为。

开关打开时：

1. `issue_warp()` 直接在 owner Worker 调用 `func_exec_inst()`，不进入 stable-owner turn；
2. Worker body 结束时不再等待或推进 `stable_owner_next_rank_`；
3. `parallel_task_active()` 保持为真，使已有 owner proposal/descriptor 路径继续生效；
4. 增加 owner-local functional execution 计数和残留 stable-owner wait 不变量；
5. 不修改 L1、ICNT、L2、DRAM 的推进位置，也不增加每条指令的 Worker/coordinator 往返。

本切片不尝试按 opcode 猜测跨 SM 独立性。硬件私有对象按 owner 归属直接访问；global functional
backing 继续使用已有对象锁保证宿主内存安全。当前候选只证明无冲突工作负载可以移除无意义的 SM
rank 顺序，不能据此宣称同地址操作具有新的确定顺序。

## 4. 实验阶段

| 实验 | 改动 | 目的 |
| --- | --- | --- |
| E0 | 同一新构建，owner-local 开关关闭 | 复现 stable-owner 基线和 oracle |
| E1 | owner-local 开关打开 | 验证无冲突 RayTracer 的正确性、并发和性能 |
| E2 | 打开 scheduler profiler | 验证 stable-owner wait 为零并定位新的主要开销 |
| E3 | 1/5/8/16 Worker profiler-off 交错矩阵 | 判断扩展曲线和最佳 Worker 数是否改善 |

E1 首先执行 1 Worker 和至少三次 16 Worker 压力运行，再进入性能矩阵。任一崩溃、死锁、oracle
变化、proposal/descriptor 错误或非零残留 owner wait 都回退候选。

## 5. 验证与保留门槛

固定工作负载继续使用 RayTracer scene 1、shader 18、32×16、2 samples、16 个模拟 SM、每 cluster
一个 core、Context480 + Private139。oracle 为 44,806 周期、716,896 个 logical task 和图像 SHA-256
`04c521b4fb79611ed23c51a8c47664bf47d61bdbbf4ab710a270c8c3a455bf80`。

每次运行检查：

- 进程返回 0，周期和图像精确一致；
- 16W 时每个 Worker 执行 44,806 个 task，`parallel_max_active=16`；
- instruction/context、ICNT descriptor、RT LSU pending 和 owner 计数错误全部为 0；
- E1 打开时 owner-local functional execution 非零且 stable-owner wait 为 0；
- E0 关闭时继续走旧 stable-owner 路径。

性能运行关闭 profiler，在同一二进制、CPU/NUMA 绑定和相近主机负载下交错运行 E0/E1。保留最低
门槛为 8W 或 16W wall median 改善不少于 3%，另一点不回退超过 2%；负收益候选提前终止并回退。
共享主机结果只作方向证据，正收益需要空闲主机确认。

## 6. 语义限制和后续门槛

RayTracer 当前负载没有故意制造跨 SM 同地址冲突，所以 E1 即使精确匹配也只证明非冲突路径。删除
stable-owner 的完整资格仍需要：

1. 两个 SM 对同一 global 地址的 read/read、read/write 和 write/write 定向测例；
2. 同地址 atomic 的返回值、最终值和一次性执行检查；
3. perfect-memory response 路径；
4. 若正式模型要求确定 tie-break，仲裁必须发生在共享 memory/ICNT/L2 边界，而不是恢复整个 SM
   `func_exec_inst()` 的 rank 串行。

候选在这些门槛完成前保持默认关闭，不进入 production/default，也不宣称改变 guest Acquire、Release、
`mbarrier` 或其他尚未支持的同步语义。
