# 多 SM window pre-phase DRAM channel 并行实验

状态：实验完成，行为候选因 Robot wall 回退 33.70% 被撤回；默认代码路径未改变。

日期：2026-10-03

## 1. 依据与目标

Robot 64×64、4 spp、16 SM/16 Worker、H=100 的 observation-only 运行显示，pre-DRAM wall 为
166.164 秒。12 个 DRAM channel 的 sampled item CPU CV 只有 3.85%，per-event critical/LPT 为
串行工作的 13.59%；理想可消除 143.590 秒，即 process wall 的 14.55%。全部 124,308 个 sampled
channel call 都有 queue/timing-visible work，因此本实验并行 channel，不做 idle skip。

第一步只并行 DRAM。pre-L2、ICNT reply/transfer、owner ingress、clock-domain 选择、atomic completion
和整个 post-phase 保持单一有序 leader。这样保留原来的“全部 DRAM channel 完成后才开始 L2”顺序，
先验证最大的独立 partition 边界；L2 channel-local 化属于后续独立增量。

## 2. 默认关闭的候选

新增：

```text
VULKAN_SIM_HOST_MULTI_SM_DRAM_CHANNEL_PARALLEL_CANDIDATE=1
```

只有现有 detailed non-perfect causal-window behavior 已启用、owner queue 为 16W 一 SM 一 Worker、DRAM
channel 数不超过 Worker 数时才允许打开。现有 causal-window gate 已排除 simple DRAM、Perfect Memory、
RT Perfect Memory、CDP、single-step 和 L2 flush。本候选继续 fail closed，不扩大资格面。

该 gate 是 default-off Simulator review candidate，不定义硬件 carrier，也不改变 DRAM channel 数、
bank/FR-FCFS、latency、ICNT credit、请求时间戳或 atomic 生效点。

## 3. 调度结构

复用现有持久 Worker 池，增加不创建 owner proposal、ICNT snapshot 或 instruction commit 的 auxiliary
dispatch。每个 accepted window 最多启动一次 auxiliary generation，12 个任务固定映射到 12 个 DRAM
channel；其余 4 个 Worker 不领取 channel task。

窗口第一个 DRAM event 由 Coordinator 准备后进入 auxiliary generation。每个 channel task 只调用自己
的 `memory_partition_unit::{dram_cycle,simple_dram_model_cycle}`；12 个任务通过 sense barrier 汇合。
最后到达的 Worker 成为本轮 leader，按原顺序执行：

1. 若当前 event 包含 L2，串行执行全部 sub-partition `cache_cycle()`；
2. 若包含 ICNT，串行执行 reply subnet transfer；
3. 保存原 `causal_window_event`；
4. 串行检查下一 event 的 atomic fence、owner ingress capacity 和 clock domain；
5. 串行执行下一 event 的 ICNT response pop/push；
6. 若下一 event 没有 DRAM，则继续完成其 L2/ICNT 并寻找下一个 DRAM event；若有 DRAM则发布给 12 个
   channel task；达到 horizon 或 fence 时结束 generation。

因此每个 DRAM event 恰好一次内部 barrier，而不是每 channel、每 L2/ICNT source 或每 CORE tick
dispatch。`gpu_sim_cycle` 只由 leader 在 barrier 的 release/acquire 边界更新，其他 Worker 在一次
channel call 中只读。

## 4. 状态所有权与 metadata

硬件模型状态按 channel 分离：每个 `memory_partition_unit` 独占一个 `dram_t`、FR-FCFS scheduler、
bank/group timing state、latency queue、credit state和两个所属 L2↔DRAM queue。首版保持 L2 cycle
串行，因此不会并发修改 L2 cache 或 ICNT。

下列为 Simulator validation/observation metadata，不是 DRAM channel 的硬件共享状态：

- RTcore L2/DRAM lifecycle、storage attribution 和 semantic histograms；
- `memory_stats_t` 的 shader memory logger 与 PTX source-line traffic；
- host scheduler/profile counters。

首版用一个窄 metadata commit section 保护只在请求进入/离开 DRAM 时调用的全局记录 hook；DRAM
bank/timing 主体不持锁。记录顺序不参与功能或 modeled timing，但输出的计数、histogram、PMU 和最终
pending-map 空状态必须与基线精确一致。若 mutex wait 达到新热点，再单独迁移为 per-channel proposal；
本实验不同时改统计布局。

## 5. 成本门槛

同机 12-thread sense-barrier 微基准为 0.963 微秒/次。按 Robot 的 42,429,753 个 DRAM event，内部
barrier 上限约 40.85 秒；按当前 211,631 个窗口的 dispatch、coordinator barrier residual 和 stage
residual，一次无 owner proposal 的 auxiliary dispatch 保守记 13.51 秒。相对 143.59 秒理想节省，
仍有约 89.23 秒、9.04% process wall 的实现筛选空间。

该计算没有计入 metadata section、false sharing 和真实 barrier 抖动，只授予实现资格。真实保留线
仍是 Robot profile-off wall 至少改善 3%。

## 6. 验证顺序

1. release build、diff/JSON 检查；非法 gate 组合明确失败；
2. WKND H=100 gate-off/on 保持 44,677 cycles、493,056 instructions、PPM、117,328 条 ICNT
   stream/content digest，并要求完整 ICNT commit 流哈希一致；
3. profile-on 保持 14 项 accounting closure，并新增 auxiliary windows、DRAM events/barriers、最大并行
   channel 数和 metadata section 计数；
4. 16-SM 同址 detailed global atomic 保持 5,542 cycles、240 instructions、counter=16、ticket
   permutation/digest、32 条 ICNT records 和一次 completion fence；
5. attribution、owner/target PMU、conflict PMU 与 storage/semantic summaries 和基线逐字节一致；
6. 至少三次 candidate WKND 重复验证 barrier/window 计数稳定；
7. 正确性通过后，Robot 相同配置做 profile-off 反向交错 A/B。若首个方向回退超过 3%，立即停止；否则
   以独立 wall 中位数和配对中位数判断，至少改善 3% 才保留。

## 7. 停止与回退

任何 oracle、PMU、atomic、pending-map、barrier 闭合或窗口计数失败都撤回行为实现。若正确但 Robot
收益不足 3%，撤回 behavior gate，保留 observation profiler 和实验结果；不通过增加 Worker、混入
L2/ICNT 并行或放宽时序来挽救本实验。

## 8. 实验结论

候选曾按第 3 节实现于未提交工作树，并在完成验证后撤回。实现使用一次 per-window auxiliary dispatch，
但仍需在每个 DRAM event 后汇合 12 个 channel。WKND 的 101,078 个 DRAM event 上，三次正确性运行
的聚合 barrier wait 分别为 11.397、10.979 和 8.403 秒；等待中位数折合每 event 108.62 微秒的
11-worker 聚合等待，近似 critical wait 为 9.87 微秒/event。纯 busy-spin 版本更差，因此未保留。

正确性方面，WKND 保持 44,677 cycles、493,056 instructions、PPM、117,328 条 ICNT records 及完整
stream/content digest；16-SM 同址 atomic 保持 5,542 cycles、240 instructions、counter=16、ticket
digest、32 条 ICNT records 与一次 completion fence。window profiler 的 14 项 accounting check 全部通过。

Robot 64×64×4 的同构 profile-off base→candidate 结果为 935.578 秒→1,250.901 秒，回退
33.7035%；PPM SHA-256 均为
`190962c961775a60b8df36b92dc340562cfcff005c1200b4e09410c65cd9262f`。candidate 的 child system
CPU 从 149.234 秒增长到 3,318.252 秒，总 child CPU 增长 113.36%。因此实验触发第 7 节停止条件，
没有执行其余反向交错重复，也没有保留 behavior gate、auxiliary Worker API 或 metadata mutex。

该结果排除“逐 DRAM event barrier”的分解方式。下一次 DRAM/channel 并行实验必须让一个 channel task
跨越多个 DRAM event，至少以完整配置派生窗口为 dispatch/同步单位；如果 L2→DRAM queue、credit、
atomic response 或 ICNT 可见性要求中途汇合，就应先建立 journal/proposal 协议，而不是重新引入逐事件
barrier。
