# 多 SM 共享层 partition/source 观测实验

状态：observation-only 实现、短测和 Robot 资格完成；memory-channel 并行行为进入实现门槛。

日期：2026-10-03

## 1. 触发证据

Robot 64×64、4 spp、16 SM/16 Worker、H=100 的 accepted-window wall 为 879.511 秒。
Coordinator pre+post 为 362.805 秒，占 41.25%；其中 DRAM 158.566 秒，L2 cycle/ingress 合计
84.257 秒，reply/request ICNT transfer 合计 84.449 秒。七个共享子阶段的 Coordinator CPU 合计
341.556 秒，相当于 simulation-driver wall 的 38.72%。

Worker 调度协议本身只有 29.900 秒，占 window wall 的 3.40%，因此不再微调同一 barrier、通知或
Worker 数。下一层转向共享 ICNT/L2/DRAM。

## 2. 为什么先观测

当前 window pre-phase 按 modeled event 顺序交替执行 reply ICNT、DRAM channel、L2 sub-partition
和 reply transfer；post-phase 再重放 L2 ingress 与 request transfer。DRAM/L2 内不同 partition
物理上分离，但相邻 modeled cycle 之间会通过 L2↔DRAM queue 和 ICNT 可见性发生依赖。

不能为 16,676,112 个协议 tick 各启动一轮 host dispatch/barrier，也不能假定一个 channel 可以跨
完整窗口独立跑完。先量化每个 channel/sub-partition 的成本分布、活动比例与理想 critical lower
bound，才能判断是并行 partition、跳过空闲工作，还是改成事件驱动。

## 3. Observation-only 设计

新增默认关闭的：

```text
VULKAN_SIM_HOST_MULTI_SM_SHARED_LAYER_PROFILE=1
```

它只在 host profiler 的 `window` 模式和 causal-window candidate 中有效；否则 fail closed。该 gate
不改变请求、queue、scheduler、modeled cycle、PMU 或 functional memory。

为了避免每个 partition call 都读取时钟，使用固定 period 4096 的确定性 modeled-event 采样：

- 每个被采样的 DRAM event 对全部 DRAM channel 分别读取同线程 CPU time，记录 call duration；
- 每个被采样的 L2 event 对全部 L2 sub-partition 做同样记录；
- 每次样本同时记录只读的 queue-visible work predicate。该 predicate 仅用于归因，不能直接授权
  skip，因为 DRAM timing counter、bank state 或 cache pipeline 仍可能需要推进；
- 每个样本保存 item work sum、最大 item duration，以及 16 Worker greedy/LPT makespan；
- ICNT 继续按 reply/request direction 使用现有精确阶段计时，并补充 sampled pending-output/source
  计数。Local XBar 的 `AdvanceSubnet()` 是单一网络操作，本轮不把它伪装成 per-source 可并行任务。

记录按 channel/sub-partition 分片，只有 Coordinator 写，无锁。输出属于 Simulator observation
metadata，没有硬件 carrier、容量、credit 或 latency。

## 4. 需要回答的问题

1. 158.566 秒 DRAM 是否均匀分布到 channel，理想 per-event 并行 critical 占串行 work 的多少？
2. L2 sub-partition 是否均衡，16 Worker 对 24 个 sub-partition 的 LPT lower bound 是多少？
3. queue-visible idle 样本占比多少；它只能给事件驱动候选的上限，不能证明可直接跳过 cycle；
4. ICNT 时间主要来自有 packet 的推进还是空推进；其 monolithic Local XBar 是否值得单独重构？
5. 将 sampled ratio 乘以 Robot 精确父阶段后，最乐观端到端 ceiling 是否超过 3%。

## 5. 资格与停止条件

先用 WKND H=100 验证：

- 44,677 cycles、493,056 instructions、PPM 与 117,328 条 ICNT stream/content digest；
- host-profile 14 项 accounting check；
- profile gate 关闭时不输出新记录；
- gate 非法组合立即失败；
- 每个 DRAM/L2 item 有样本，sample calls 与 aggregate sample event 数闭合；
- sampled serial sum、critical 与 LPT 满足 `critical <= LPT <= serial`。

same-address atomic H=100 必须保持 5,542 cycles、240 instructions、counter=16、ticket/ICNT digest
和一次 atomic completion fence。WKND 通过后才运行 Robot；profile-on wall 只用于比例，不作为性能
A/B。

若 Robot 推导出的单一行为候选端到端 ceiling 不足 3%，停止该路线。若 partition 并行有空间，下一
行为设计必须使用持久 Worker 或每窗口一次的任务协议，并证明 L2↔DRAM/ICNT 的因果边界；若 idle
空间更大，则另建 next-event 跳跃设计，明确 PMU、DRAM counter 和 cache pipeline 的批量推进规则。

## 6. 回退

本轮只增加默认关闭的 counter、只读 predicate 和报告。任何 oracle、窗口闭合或采样不变量失败都
撤回实现，不进入共享层行为修改。

## 7. 实现与短测资格结果

实现按计划加入四组报告：12 个 DRAM channel、24 个 L2 sub-partition、24 个 reply ICNT source
和 16 个 request ICNT source。DRAM/L2 样本分别记录 item thread-CPU duration、只读 activity
predicate、串行和、单 item critical 与 16-Worker LPT 下界；ICNT 只记录 source input occupancy 和
完整 direction transfer 时间，不从 occupancy 构造虚假的 per-source 加速比。当前机器的一次
`thread CPU clock` 读取成本包含在样本内，因此这些比例只用于判断候选是否值得进入 Robot 和行为
设计，不能直接当作最终加速比。

release build 通过。WKND H=100 的 profile-off/on 都正常退出；profile-on 保持 44,677 cycles、
493,056 instructions、PPM SHA-256、117,328 条 ICNT records 以及 stream/content digest
`0x629f96f70e9ac51d`/`0xf6dfce5cdea4b445`，host profiler 14 项闭合检查全部通过。关闭 gate 时没有
新记录；只开 shared-layer gate 而未开 window profiler 时在约 1.90 秒内明确失败。

WKND profile-on 的结构结果为：

| group | modeled events | samples | item calls | active/item calls | serial CPU | critical | 16W LPT |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| DRAM | 101,078 | 25 | 300 | 300/300 | 123,633 ns | 13,779 ns (11.15%) | 13,779 ns (11.15%) |
| L2 | 39,705 | 10 | 240 | 157/240 | 70,947 ns | 9,859 ns (13.90%) | 9,920 ns (13.98%) |
| reply ICNT source | 39,705 | 10 | 240 | 76/240 | 不适用 | direction 26,579 ns | 不适用 |
| request ICNT source | 39,705 | 10 | 160 | 83/160 | 不适用 | direction 27,642 ns | 不适用 |

全部 group 都满足 `samples = ceil(events/4096)`、每个 item 的 calls 与 sample 数一致，以及
`critical <= LPT <= serial`。WKND 中 DRAM/L2 的理想 critical/LPT 比例明显低于串行工作，已超过
3% ceiling 的筛选要求，但该结果不能外推为 Robot 加速。

same-address detailed global atomic 使用允许应用程序完成 host copy 的完整运行重新核验：5,542
cycles、240 instructions、counter=16、ticket permutation pass、ticket digest
`0x14769caeea458ce3`、32/32 条双向 ICNT packet 和一次 atomic completion fence 全部保持；14 项
host-profile accounting 检查也通过。短测因此取得 Robot observation-only 运行资格。

## 8. Robot 正式结果

正式运行使用 Robot scene 10、shader 0、64×64、4 spp、16 SM/16 Worker、H=100 和 CPU
136–159。运行正常退出，用时 986.645 秒，峰值 RSS 39,706,848 KiB，PPM SHA-256 保持
`190962c961775a60b8df36b92dc340562cfcff005c1200b4e09410c65cd9262f`。211,631 个窗口、
16,671,104 个 window CORE tick、5,008 个 fallback tick 和总协议 tick 闭合；host profiler
14 项检查全部通过。

| group | modeled events | samples | active fraction | item CPU CV | critical/LPT ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| DRAM | 42,429,753 | 10,359 | 100.00% | 3.85% | 13.59% / 13.59% |
| L2 | 16,671,171 | 4,071 | 63.78% | 8.61% | 26.28% / 26.80% |
| reply ICNT source | 16,671,171 | 4,071 | 5.54% | 不适用 | 不适用 |
| request ICNT source | 16,671,171 | 4,071 | 43.19% | 不适用 | 不适用 |

DRAM 的 12 个 channel 在所有 124,308 个 sampled item call 中都有 queue/timing-visible work，
因此“按空闲 predicate 直接跳过 DRAM cycle”没有候选空间。L2 有 35,387/97,704 个 item call
未命中当前 activity predicate，但 cache pipeline 的安全批量推进尚未定义，不能从该比例直接实施
skip。ICNT source occupancy 只说明入口稀疏；网络内部仍可能有在途 packet，不能据此跳过
`AdvanceSubnet()`。

用本次精确父阶段 wall 乘 sampled LPT ratio，DRAM 的理想节省为 143.590 秒，pre-L2 为
32.575 秒，合计 176.164 秒，即 process wall 的 17.85%、window wall 的 19.65%。这是忽略同步、
共享 metadata 和 cache coherence 成本的上限。

为了判断上限能否覆盖同步，另在同机 CPU 96–119 上运行 12-thread/200,000-iteration sense-barrier
微基准：每次 barrier wall 约 0.963 微秒。最保守地把 DRAM、L2、ICNT 和 CORE tick 全部视为互不
重合，92,443,199 次 barrier 约为 89.0 秒；再按本次现有调度器的 dispatch、barrier residual 和
stage residual 估计一次额外 per-window auxiliary dispatch 约 13.5 秒，仍留下约 73.7 秒、7.47%
process wall 的筛选空间。该估算只是实现资格，不替代真实 A/B。

## 9. 路线决定

memory-channel 并行通过冻结的 3% 门槛。下一行为候选只并行 window pre-phase：12 个持久 Worker
分别推进一个 DRAM channel 及其两个 L2 sub-partition；ICNT reply、owner ingress、atomic completion
检查和 post-phase 仍保持单一有序 leader。整个 pre-phase 每窗口只做一次 auxiliary dispatch，
窗口内每个 clock event 最多一次轻量 barrier。

首版必须把跨 channel 的 RTcore/PMU/line-stat 更新隔离成有序 proposal 或显式串行 metadata
commit；这些是 Simulator validation/observation metadata，不允许反向串行化 partition-owned
hardware-model state。行为 gate 保持 default-off，并通过 WKND、same-address atomic、Robot 图像和
profile accounting 后，才进行 profile-off A/B。DRAM idle skip、L2 idle skip 和 ICNT event skip
当前停止，不与本候选混合。
