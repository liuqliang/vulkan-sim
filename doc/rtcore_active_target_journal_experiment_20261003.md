# RTcore active-result target mutation journal 实验

状态：实验完成；精确性验证通过，但端到端性能未达到资格门槛，行为实现、API、gate 和定向测试代码均已撤回。

日期：2026-10-03

## 1. 问题与边界

已保留的 target-capacity preflight 消除了 26,252 个确定 backpressure 的 fetch-target snapshot，但每个成功 reservation 仍先复制 263,624 B active engine，外层事务提交时再复制 263,624 B 回 live state。资格负载有 24,576 次成功 reservation，因此成功路径逻辑上复制约 12.96 GB fetch-target state。

本实验只尝试替换 Simulator host 的事务回滚机制，不改变 RT ISA/ABI、target 容量、预约宽度、slot/ready FIFO 行为、producer commit、RequestControl、Private139、L1/L2/ICNT/DRAM 或 atomic 语义。候选 gate 为 `VULKAN_SIM_RTCORE_V05_ACTIVE_RESULT_TARGET_JOURNAL_CANDIDATE=1`，依赖 target-capacity preflight，且始终 default-off。

资格场景仍为 WKND scene 1、shader 18、32×16、2 samples、16 SM、16 Worker、H=100。保留规则为六组反向交错 A/B 中至少 5/6 对正向，并且候选和基线各自 wall 中位数至少改善 3%。

## 2. 候选设计与真实写集合

一次 active-result selected transition 的 fetch-target 写集合为：

1. slots 之前的 engine 前缀，包括 reservation ID/age、对应 target reservation window 和 counters；
2. 按原 free-slot 规则选中的一个新 consumer target slot；
3. producer commit 存在时，该新 consumer slot 对应 target 的 ready FIFO。

最初原型错误地假定 producer commit 会修改旧 producer slot。诊断运行显示 `complete_producer_commit()` 实际按 producer identity 找到刚刚预约的新 consumer slot，并在该 slot 上完成 producer gate；修正后的日志因此只保存一个新 slot。当前对象大小为：engine 523,592 B、active copy 263,624 B、node/primitive slot 2,312 B、instance slot 2,376 B、ready FIFO 1,160 B、engine 前缀 176 B。单次日志上界约 3.8 KB。

日志在 live owner-local engine 上原位执行原 transition。外层 RequestControl 或后续步骤 retry 时恢复前缀、新 slot 和 FIFO；所有外层步骤成功后丢弃日志。日志只在同一 Worker 独占该 owner、且中间状态尚未发布 memory request 时存活。

## 3. Copy 归因

带 profiler 的 `target-journal-profile-h100-r3` 保持全部 oracle，并得到：

| 指标 | target-preflight 基线 | target journal |
| --- | ---: | ---: |
| target snapshots | 24,576 | 0 |
| target commits | 24,576 | 0 |
| journal snapshots | 0 | 24,576 |
| journal commits | 0 | 24,576 |
| journal rollbacks | 0 | 0 |
| snapshot bytes | 10,595,186,728 | 4,191,365,160 |
| commit bytes | 8,363,474,944 | 1,884,651,520 |
| snapshot + commit bytes | 18,958,661,672 | 6,076,016,680 |

日志自身累计保存 75,001,856 B，平均每次 3,051.8 B。候选把逻辑事务复制量减少 12,882,644,992 B，即 67.95%。资格 workload 没有自然发生后置 retry，因此另用定向测试覆盖 Node/Primitive/Instance × 有/无 producer commit 六种 rollback 组合，逐字节比较完整 engine，全部恢复到事务前状态；commit 后重复 rollback 也按预期被拒绝。

## 4. 精确性验证

下列运行全部通过：

- H=100、profiler-on：`target-journal-profile-h100-r3`；
- H=1、profiler-off：`target-journal-exact-h1-r1`；
- 候选关闭：`target-journal-default-off-h100-r1`；
- 16-SM 同址 detailed global atomic：`active-result-target-journal-atomic-h100-r2`。

WKND H=1/H=100 均保持 44,677 cycles、493,056 instructions、PPM SHA-256 `04c521b4fb79611ed23c51a8c47664bf47d61bdbbf4ab710a270c8c3a455bf80`、ICNT 117,328 records、stream digest `0x629f96f70e9ac51d` 和 content digest `0xf6dfce5cdea4b445`。

atomic 保持 5,542 cycles、240 instructions、counter=16、ticket permutation pass、ticket digest `0x14769caeea458ce3`、ICNT 32 records、stream digest `0xec353b3619799cd5`、content digest `0xece03b82d1b9b7f5`，并且 `atomic_completion_fences=1`。

## 5. 六组反向交错 A/B

profiler-off 的结果如下，单位为秒：

| pair | target-preflight 基线 | target journal | reduction |
| ---: | ---: | ---: | ---: |
| 1 | 7.9156 | 7.8797 | +0.45% |
| 2 | 7.8723 | 7.7316 | +1.79% |
| 3 | 7.7105 | 7.5940 | +1.51% |
| 4 | 7.4127 | 7.8886 | -6.42% |
| 5 | 7.8477 | 7.8769 | -0.37% |
| 6 | 7.8851 | 7.6290 | +3.25% |

仅 4/6 对为正，配对改善中位数为 0.98%。基线独立中位数为 7.8600 秒，候选为 7.8043 秒，只缩短 0.71%。正向组数和 3% 中位数门槛均未满足。

## 6. 决定

该候选证明大幅减少逻辑复制字节并不等于同量级的端到端收益；当前 host CPU/cache 可以较低成本完成这些连续 active-state copy，实际 wall 收益被其他 RTcore 与协调路径覆盖。继续增加 journal 复杂度不符合“只保留稳定且超过 3% 的优化”原则。

因此撤回以下全部内容：mutation journal 类型与 API、active-result journal transaction、环境 gate、profiler journal 字段和定向测试源码。已资格化的 target-capacity preflight 保持不变。下一步应在该保留基线上重新采样真实 CPU 热点，选择 active wall 占比明确超过 3% 的候选；不再继续扩展 target journal。
