# RTcore visible-target nominee 稀疏化实验计划

状态：实验完成；候选通过资格门槛，保留且默认关闭。

日期：2026-10-03

## 1. 新基线与停止项

本实验基线包含两个已通过资格门槛、仍默认关闭的候选：

- active-result target-capacity preflight；
- address-range registry address + owner 双索引。

新基线 flat perf 中，`__memmove_avx512_unaligned_erms` 为 6.62%，`rtcore_service_v05_ready_result_commits()` 为 4.87%，`__memset_avx512_unaligned_erms` 为 3.76%，`request_control::peek_bank_ranked()` 为 3.33%。其中复制路线已经完成独立实验：target preflight 被保留，complex preflight、target mutation journal 和大栈帧 scratch 因 wall 收益不足被撤回。RequestControl ready-row index 也已因独立 wall 中位数只缩短 1.98% 而撤回。本轮不重做这些候选。

## 2. 候选根因

`rtcore_v05_scheduler_cycle_state::visible_target_nominee` 当前是
`kTargetCount × kEntryCount = 4 × 256` 字节的布尔矩阵。每次 owner result service 都对四行分别 `memset()`，之后每个 target 最多写入每个 private bank 的一个 nominee。该矩阵只由 `rtcore_v05_private139_note_target_bypass()` 消费，用来累计 ready-age PMU 的 target-bypass 观察值；它不参与 target winner、资源占用、请求接受或 modeled timing。

现有 active-result profile 记录 610,877 次 service 和 33,280 次 reservation accept。按当前代码静态上界：

- 清零 `610,877 × 4 × 256 = 625,538,048 B`；
- 成功接受后最多扫描 `33,280 × 256 = 8,519,680` 个 entry；
- 一个 target 的真实 nominee 数量受 `kBankCount = 8` 限制。

因此矩阵的物理大小由 request table capacity 决定，但有效集合由 bank 数决定。把它改为每 target 的去重稀疏 entry-index 列表，可以消除大块清零，并把接受路径扫描从 256 项降到至多 8 项。

## 3. 实现约束

候选由 `VULKAN_SIM_RTCORE_V05_SPARSE_VISIBLE_NOMINEE_CANDIDATE=1` 显式启用，默认关闭。

1. gate-off 保留原 4×256 bool matrix 和原清零/扫描路径；
2. gate-on 为每个 target 维护 `count + kBankCount` 个 entry index；
3. 插入必须检查 entry index 范围并在不超过 8 项的小列表内去重，以保持原 bool matrix 对重复 nominee 的集合语义；
4. `note_target_bypass()` 只迭代稀疏列表，但继续执行原 winner 排除、live、lifecycle、target、mutation epoch 和 ready-age slot 检查；
5. 不改变 table selection、address prefetch、ready latch、bypass winner、RR、priority、resource 或 commit 状态；
6. 新字段属于 Simulator observation metadata，没有硬件 carrier，不增加 modeled PMU 字段。

## 4. 验证与门槛

1. release build 与 diff/JSON 检查；
2. H=100 gate-off/on 保持 44,677 cycles、493,056 instructions、PPM、117,328 条 ICNT stream/content digest；
3. H=1 保持相同 oracle；
4. 16-SM 同址 detailed global atomic 保持 counter、ticket permutation/digest、cycles、instructions、ICNT 和 atomic fence；
5. gate-off/on 的 Private139 ready-age/arb PMU 输出逐行一致；
6. candidate perf 中 `memset` 或 ready-result service flat samples 应下降；
7. 六组 profile-off、反向交错 A/B 固定 CPU 136-159。

保留门槛为至少 5/6 对正向，且 baseline/candidate 独立 wall 中位数至少缩短 3%。不满足门槛时撤回 gate、稀疏字段和行为代码，只保留否定实验文档。

## 5. 实现

候选保留原 `visible_target_nominee[4][256]` 作为 gate-off 路径，并新增每个 target 的 `count + 8 entry_index` 稀疏列表。三个 nominee 产生点统一通过 `rtcore_v05_record_visible_target_nominee()` 写入；写入时检查 target/entry 范围、在最多 8 项内去重，并在超出 bank 数上界时立即中止。每轮 service 在 gate-on 时只把四个 count 清零，`rtcore_v05_private139_note_target_bypass()` 也只遍历对应 target 的稀疏集合。

gate-on/off 继续执行相同的 winner 排除、entry live、lifecycle、selected target、mutation epoch 和 ready-age slot 检查。候选没有改变 winner、请求状态、时序推进或硬件建模字段。

## 6. 等价性验证

release 构建和 `git diff --check` 通过。WKND 32×16、2 spp、16 SM/16 Worker 的 H=100 gate-off/on，以及 H=1 gate-on 均保持：

- 44,677 cycles；
- 493,056 instructions；
- PPM SHA-256 `04c521b4fb79611ed23c51a8c47664bf47d61bdbbf4ab710a270c8c3a455bf80`；
- 117,328 条 ICNT commit；stream digest `0x629f96f70e9ac51d`；content digest `0xf6dfce5cdea4b445`。

H=100 gate-off/on 的完整 117,328 条 ICNT commit 逐行哈希均为 `b6d8296b888552a1295dd3f8d143d7bf9c176769b7b5fc39570ddddb2892ce32`。

使用正确的 `VULKAN_SIM_RTCORE_V05_PMU_ATTRIBUTION_CANDIDATE=1` 和 Private139 arb PMU gate 后，gate-off/on 各得到 16 条 attribution summary、16 条 owner PMU final、80 条 per-target PMU final 和 1 条 ICNT summary；113 行按原顺序拼接后的 SHA-256 均为 `e73b43f3f6e50f9940a98c340f009928c7b5ce2d0e66e926b468d3b8d699f319`，逐字节一致。

16-SM 同址 detailed global atomic gate-off/on 均保持 5,542 cycles、240 instructions、counter 16、ticket digest `0x14769caeea458ce3`、permutation pass、32 条 ICNT commit、stream digest `0xec353b3619799cd5`、content digest `0xece03b82d1b9b7f5`，并各有 1 次 atomic completion fence。

## 7. 热点与 wall 结果

在相同 target-preflight + address-range-index 基线上，candidate flat perf 的主要相关样本占比变化为：

| flat symbol | baseline | candidate |
| --- | ---: | ---: |
| `rtcore_service_v05_ready_result_commits()` | 4.87% | 3.88% |
| `__memset_avx512_unaligned_erms` | 3.76% | 3.20% |
| `request_control::peek_bank_ranked()` | 3.33% | 3.01% |
| `__memmove_avx512_unaligned_erms` | 6.62% | 5.23% |

固定 CPU 136–159，在实验前一秒采样中平均 busy 约 1.99%。六组 profile-off 反向交错 A/B 为：

| pair | order | baseline (s) | candidate (s) | reduction |
| ---: | --- | ---: | ---: | ---: |
| 1 | baseline, candidate | 8.048400449 | 7.815385558 | 2.8952% |
| 2 | candidate, baseline | 8.172984938 | 7.199454887 | 11.9116% |
| 3 | baseline, candidate | 7.660764549 | 7.927540809 | -3.4824% |
| 4 | candidate, baseline | 7.413605051 | 7.310408817 | 1.3920% |
| 5 | baseline, candidate | 7.821782726 | 7.410747517 | 5.2550% |
| 6 | candidate, baseline | 7.664541136 | 7.567337176 | 1.2682% |

结果为 5/6 对正向。baseline 独立中位数为 7.743161931 秒，candidate 独立中位数为 7.489042346 秒，缩短 3.2819%；paired reduction 中位数为 2.1436%。

## 8. 决策与边界

候选满足预先冻结的最低门槛，因此保留实现，但 gate 继续默认关闭。它消除了由 256-entry 表容量造成的 observation metadata 清零和扫描，不改变 RTcore 执行语义。

3.2819% 的独立中位数收益刚超过门槛，且一组出现反向结果；结论只覆盖当前 WKND 32×16、2 spp、16-SM/16-Worker、H=100 场景。后续若准备启用默认路径，需要在 robot 64×64、4 spp 等更大场景重新验证收益和 PMU 等价性。

## 9. 资格后热点重采样与停止条件

保留 target preflight、address/owner indexes 和本候选后，flat perf 的前四项为 `memmove` 5.23%、ready-result service 3.88%、`memset` 3.20% 和 `peek_bank_ranked()` 3.01%。对 release 二进制中 ready-result service 的 call site 做静态映射得到：

- 13 个 `memcpy` call site 都复制 0x70a0 = 28,832 B 的 `timing_driver::state_v0` 事务状态；
- 1 个 `memmove` call site来自 STL vector 元素移动；
- 该函数没有外部 `memset` call；剩余 3.20% 是全进程聚合，不能作为新的单一 RTcore 候选上限。

这些路径已经被前序实验覆盖：target-capacity preflight 已保留；额外 complex preflight 只带来 1.15% 独立中位数收益；mutation journal 只带来 0.71%；大栈帧 scratch 反而回退 3.58%；`peek_bank_ranked()` 的 ready-row index 只带来 1.98%。因此不再用相同 copy/scan 根因提出另一组容器或布局微调。

当前 RTcore active-result 内部微调到此停止。若要继续消除 28,832 B transaction copy，需要把 timing state 改为可证明安全的原地事务、细粒度 undo log，或重新划分状态所有权；这属于新的跨层实现方案，需要单独的架构候选与验证计划。下一轮性能工作应回到更高层的多 Worker 调度、负载均衡或其他尚未实验且端到端上限超过 3% 的路径。
