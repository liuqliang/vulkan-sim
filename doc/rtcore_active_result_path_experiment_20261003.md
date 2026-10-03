# RTcore active result path 优化实验

状态：完成；P0 observation-only profiler 保留，ready-row 行为候选未达门槛并已撤回。

日期：2026-10-03

## 1. 目标与边界

此前 Node core、ResultCommit/address idle gate 和 Private139 idle gate 都没有达到 3% 的端到端收益门槛，行为原型已经撤回。本实验不再按空闲调用数估算收益，而是对确实执行工作的 `result_address`、`result_collect`、`result_arbitrate` 和 `result_apply` 路径按真实请求、候选和 commit 数量归一化，确认容器复制、线性去重、排序和 RequestControl winner 扫描是否值得继续优化。

实验不改变 RT ISA/ABI、硬件字段、请求顺序、仲裁结果、Private139/L1/L2/ICNT/DRAM 或 atomic 语义。保留代码只有由 `VULKAN_SIM_RTCORE_V05_ACTIVE_RESULT_PATH_PROFILE=1` 显式开启的 Simulator 观察元数据；默认路径不执行这些计数。

## 2. 场景和资格标准

资格场景为 WKND scene 1、shader 18、32×16、2 samples、16 SM、16 Worker、H=100。行为候选首先必须保持 H=100 与 H=1 的 cycles、instructions、PPM SHA-256 和 ICNT stream/content digest 完全一致。

性能采用六组反向交错 A/B：至少 5/6 正向，并且候选与基线各自的 wall 中位数之差至少为 3%。未过线的行为候选必须撤回。Robot 64×64×4 只用于验证已经通过资格场景的候选，不能挽救小负载上不合格的修改。

## 3. P0 工作量剖析

最终 observation-only 运行位于：

`tmp/rtcore-active-result-20261003/final-profile-default-h100-r1`

它保持：

- 44,677 modeled cycles；
- 493,056 instructions；
- PPM SHA-256 `04c521b4fb79611ed23c51a8c47664bf47d61bdbbf4ab710a270c8c3a455bf80`；
- ICNT 117,328 records，digest `0x629f96f70e9ac51d`，content digest `0xf6dfce5cdea4b445`。

候选撤回并完成最终 release rebuild 后，又以 profiler=0 运行
`final-default-off-h100-r1`。该运行同样保持上述 cycles、instructions、PPM
和 ICNT 全部 oracle，确认保留的观测代码在默认路径上没有行为影响。

P0 共观察 610,877 次 result/address service：

| 项目 | 总数 | 归一化结果 |
| --- | ---: | ---: |
| 非空 ready 调用 | 150,959 | 24.71% service calls |
| ready entries | 1,703,148 | 2.788/call；11.282/non-empty call；max 24 |
| newly completed | 36,864 | 0.060/call；max 2 |
| apply enqueue/candidates | 168,873 | 0.276/call；max 4 |
| apply 线性去重比较 | 36,839 | 0.218/enqueue；duplicate 0 |
| sort comparisons | 51,310 | 0.084/call |
| table winner searches | 132,521 | 0.217/call |
| winner ready probes | 514,845 | 3.885/search |
| apply iterations | 168,873 | 0.276/call |
| retired transactions | 36,864 | 与 modeled completion 数一致 |
| address progress calls | 63,038 | 10.32% address calls |
| RequestControl live entries | 18,513,572 | 30.307/call；max 32 |
| READY current-target entries | 1,675,756 | 2.743/call；max 32 |
| address busy/ready banks | 各 24,576 | 各 0.040/call；max 3 |
| ready-latch fills | 33,792 | 已存在硬件模型计数 |
| ready-latch occupied cycles | 887,165 | 1.452 occupied slots/call |

因此 `apply_candidates` 通常只有 0–1 项，最大也只有 4；线性去重、排序和 winner 搜索的绝对规模太小，单独改成 hash/固定索引没有足够的端到端上限。ready vector 复制只有 170 万个 iterator，且后续 apply 会删除全局 ready index 元素，直接借用该 vector 还要额外处理 iterator 生命周期，风险与预计收益不相称。

## 4. Ready-row 索引候选

RequestControl 每个 owner 有 256 项，分成 8 个 bank、每 bank 32 row、4 类 target。现有 bank-ready latch 在 latch 为空时按 RR 起点扫描该 bank 的 32 个 row；绝大多数 bank/target 为空，所以 P0 中约有：

- `610,877 × 32 - 887,165 = 18,660,899` 次空 latch 查询；
- 每次最多检查 32 项，最坏约 597,148,768 次 READY 判定。

据此实现了 default-off、owner-local 的 8×4 ready-row bit mask。它只属于 Simulator 派生调度元数据，不是硬件字段；以 RequestControl `mutation_epoch` 作为失效条件。非空选择仍使用原 row RR 起点、原 warp priority 和原严格比较，latch 生命周期也不变。

候选运行中发生 610,877 次索引查询、59,083 次重建，共检查 15,125,248 个 RequestControl entry。相对上述空查询最坏扫描量，条目检查量约下降 39.48 倍。

### 4.1 精确性

H=100 与 H=1 都保持 44,677 cycles、493,056 instructions、相同 PPM、117,328 条 ICNT 记录和相同两个 digest。证据运行：

- `ready-index-exact-h100-r1`
- `ready-index-exact-h1-r1`
- `ready-index-profile-h100-r1`

### 4.2 端到端性能

六组反向交错 A/B（秒）：

| pair | baseline | ready-row index | reduction |
| ---: | ---: | ---: | ---: |
| 1 | 9.5704 | 9.2184 | +3.68% |
| 2 | 9.5142 | 9.4333 | +0.85% |
| 3 | 9.1065 | 9.0178 | +0.97% |
| 4 | 9.0767 | 9.0704 | +0.07% |
| 5 | 8.7942 | 8.8737 | -0.90% |
| 6 | 9.3478 | 9.0067 | +3.65% |

5/6 为正，配对改善中位数 0.91%。baseline 独立中位数为 9.2271 秒，候选为 9.0441 秒，缩短 1.98%。它没有达到预先规定的 3% 门槛，因此 ready-row gate、派生状态和 RequestControl 改动全部撤回；Robot 验证按停止规则不再执行。

## 5. 结论与下一步

这一轮证明了两个不同结论：RequestControl 空行扫描确实可以大幅减少，但它只占端到端时间的一小部分；扫描次数下降 39 倍仍只带来约 1.98% 的独立中位数收益。继续叠加 ready-vector、线性去重或 winner lookup 微调不符合当前收益门槛。

保留项只有 default-off active-result profiler。result/address 的容器与扫描微调到此停止。若继续优化 RTcore 内部路径，应针对 168,873 次真实 apply 中的大状态复制、实际 Private139 refresh、target reservation 和 commit 状态转换做阶段归因；只有能够消除真实语义处理或批量化状态提交的候选，才可能越过 3%。
