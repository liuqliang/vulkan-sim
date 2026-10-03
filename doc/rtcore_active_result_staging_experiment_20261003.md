# RTcore active-result staging copy 优化实验

状态：实验完成；target-capacity preflight 达到资格门槛，作为 default-off review candidate 保留；complex-capacity preflight 未达到门槛并已撤回。

日期：2026-10-03

## 1. 目标与边界

上一轮 active-result 路径剖析表明，ready vector、线性去重、排序和 RequestControl winner 搜索的绝对规模较小，ready-row 索引即使把条目检查量降低约 39 倍，端到端也只改善 1.98%。本轮继续分析 168,873 次真实 `result_apply`，重点检查事务式 staging 是否在必然 backpressure 的重试上复制了大块 owner-local 状态。

本实验不改变 RT ISA/ABI、硬件字段、target 容量、预约宽度、仲裁顺序、Private139、L1/L2/ICNT/DRAM 或 atomic 语义。新增 apply 计数属于 Simulator 观察元数据，只在 `VULKAN_SIM_RTCORE_V05_ACTIVE_RESULT_PATH_PROFILE=1` 时启用。行为候选由 `VULKAN_SIM_RTCORE_V05_ACTIVE_RESULT_TARGET_PREFLIGHT_CANDIDATE=1` 单独开启，默认关闭，并要求 Generation-2、bypass-bank fallback 和 Private139 address prefetch 候选已经开启。

## 2. 场景、oracle 与门槛

资格场景为 WKND scene 1、shader 18、32×16、2 samples、16 SM、16 Worker、H=100。精确 oracle 为：

- 44,677 modeled cycles；
- 493,056 instructions；
- PPM SHA-256 `04c521b4fb79611ed23c51a8c47664bf47d61bdbbf4ab710a270c8c3a455bf80`；
- ICNT 117,328 records，stream digest `0x629f96f70e9ac51d`，content digest `0xf6dfce5cdea4b445`。

行为候选必须同时通过 H=100、H=1 和 16-SM 同址 detailed global atomic 精确回归。性能采用关闭 profiler 的六组反向交错 A/B；至少 5/6 对为正，且候选与基线各自 wall 中位数之差至少改善 3%，才保留行为实现。

## 3. 热点与状态大小

基线 `perf record` 的 flat cycle samples 显示：

| 符号或操作 | flat cycles |
| --- | ---: |
| `rtcore_service_v05_ready_result_commits` | 7.63% |
| `__memmove_avx512_unaligned_erms` | 5.56% |
| `memset` | 3.53% |
| RequestControl `peek_bank_ranked` | 2.80% |

本配置涉及的 staging 状态为：

| 状态 | 大小或实际复制量 |
| --- | ---: |
| timing driver | 28,832 B |
| fetch-target engine C++ 完整对象 | 523,592 B |
| fetch-target active copy，node64/primitive32/instance16 | 263,624 B |
| RequestControl | 22,584 B |
| address model | 1,352 B |
| complex stack | 1,960 B |
| continuation warp | 6,480 B |

fetch-target active copy 虽不复制未配置的数组尾部，单次仍为约 263 KB，因此在 capacity retry 前复制会形成显著内存带宽开销。

## 4. Apply staging 归因

默认行为、profiler 开启的运行 `apply-staging-profile-h100-r1` 保持全部 oracle。计数结果为：

| 状态 | snapshots | commits | retry 前未提交副本 |
| --- | ---: | ---: | ---: |
| timing driver | 135,593 | 36,864 | 98,729 |
| fetch target | 50,828 | 24,576 | 26,252 |
| RequestControl | 33,280 | 33,280 | 0 |
| address | 24,576 | 24,576 | 0 |
| complex stack | 81,181 | 8,704 | 72,477 |
| continuation | 3,072 | 3,072 | 0 |

该运行共发生 98,729 次 reservation retry。snapshot 为 18,272,741,640 B，commit 为 8,363,474,944 B，合计 26,636,216,584 B。直接位于 retry 路径上的未提交副本约为：

- fetch target：6,920,657,248 B；
- timing driver：2,846,554,528 B；
- complex stack：142,054,920 B；
- 合计：9,909,266,696 B。

因此首要问题不是容器查找，而是 target reservation 已经注定因本周期预约宽度或槽容量失败时，代码仍先复制 timing 和大块 target 状态，再由 staged reservation 返回 retry。

## 5. Target-capacity preflight

候选在 fetch-target queue 增加只读 `preflight_reservation_capacity()`。它只读取与原 reservation 相同的：

1. 对应 target 的 per-cycle reservation budget；
2. 对应 target 是否存在空闲槽。

它只在原路径之后必然返回 `ReservationBudgetBackpressure` 或 `CapacityBackpressure` 时提前 retry。它不消耗预约宽度、不分配槽、不修改 RR/epoch/计数，也不替代原 reservation 的输入合法性、payload、owner、typed-node 或其他状态检查。预检被放在四类会创建后继 target 的 result-apply 路径中，并位于 timing/target snapshot 之前：node selected fetch、Instance→BLAS、primitive next target 和 post-pop next target。

最终 target-only profile `final-target-only-profile-h100-r1` 得到：

| 状态 | snapshots | commits |
| --- | ---: | ---: |
| timing driver | 109,341 | 36,864 |
| fetch target | 24,576 | 24,576 |
| RequestControl | 33,280 | 33,280 |
| address | 24,576 | 24,576 |
| complex stack | 81,181 | 8,704 |
| continuation | 3,072 | 3,072 |

snapshot 降至 10,595,186,728 B，减少 7,677,554,912 B，即 snapshot 减少 42.02%，全部事务复制量减少 28.82%。26,252 个无效 target snapshot 被完全消除；相应的 timing snapshot 也在复制前被挡住。

## 6. 精确性验证

最终代码状态通过：

- H=100 target+profiler：`final-target-only-profile-h100-r1`；
- H=1 target、profiler-off：`final-target-only-exact-h1-r1`；
- H=100 target/default-profiler 与更早的资格运行；
- target/default-profiler-off、候选关闭：`final-default-off-h100-r2`。

上述 WKND 运行均保持 44,677 cycles、493,056 instructions、相同 PPM 和相同 ICNT record/digest。默认关闭运行不输出新增 apply profiler summary，证明保留代码没有改变默认行为。

16-SM 同址 atomic 运行 `active-result-target-preflight-atomic-h100-r2` 保持：

- 5,542 cycles、240 instructions；
- counter=16，ticket permutation pass；
- ticket digest `0x14769caeea458ce3`；
- ICNT 32 records，stream digest `0xec353b3619799cd5`，content digest `0xece03b82d1b9b7f5`；
- H=100 七个窗口，`atomic_completion_fences=1`。

## 7. Target preflight 性能

关闭 profiler 后的六组反向交错 A/B 如下，单位为秒：

| pair | baseline | target preflight | reduction |
| ---: | ---: | ---: | ---: |
| 1 | 7.7587 | 8.1321 | -4.81% |
| 2 | 7.5698 | 7.4176 | +2.01% |
| 3 | 8.7281 | 7.7746 | +10.93% |
| 4 | 8.5778 | 8.3416 | +2.75% |
| 5 | 8.0609 | 7.6361 | +5.27% |
| 6 | 8.6454 | 7.7002 | +10.93% |

5/6 对为正，配对改善中位数为 4.01%。baseline 独立中位数为 8.3194 秒，候选为 7.7374 秒，缩短 7.00%。它同时满足正向组数和 3% 门槛，因此 target preflight 作为 default-off review candidate 保留。

## 8. Complex preflight 反证

在 target preflight 之上又实验了 complex-stack capacity preflight。它把 timing snapshots 从 109,341 降到 36,864，把 complex snapshots 从 81,181 降到 8,704，使所有 snapshot 次数与 commit 次数相等，snapshot bytes 也等于 commit bytes 8,363,474,944。

但六组 target-only/target+complex 的独立中位数只从 7.7744 秒降到 7.6851 秒，改善 1.15%；配对改善中位数为 1.38%，虽有 5/6 对为正，仍未达到 3% 门槛。complex preflight 的 API、gate 和调用点已经全部撤回，仅在本文和 JSON 中保留实验反证。

## 9. 结论与下一步

本轮首次在 active/due RTcore 工作上得到超过门槛的候选：只读 target capacity preflight 消除 7.68 GB 无效 staging copy，使资格场景独立中位数缩短 7.00%，并保持 H=1/H=100、默认关闭路径和同址 atomic 全部精确一致。

候选仍是待架构评审、default-off、可回退的 Simulator 优化，不能在本实现窗口中宣称为稳定合同或默认路径。下一轮不应继续扩展低收益的 complex preflight；应重新采样 target preflight 后的 active-result/RTcore 热点，并只选择预计端到端上限超过 3% 的 active-work 候选。
