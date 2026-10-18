# 多 SM memory channel 外部事件前沿观测实验

状态：观测实验完成；Robot 的全局 reply frontier 频率超过冻结资格线，停止全局 frontier rendezvous
行为候选，保留 default-off observation profiler。

日期：2026-10-03

## 1. 问题与目标

逐 DRAM event 并行 12 个 channel 的候选在 Robot 64×64、4 spp 上保持了精确输出，但 wall time 从
935.578 秒增加到 1,250.901 秒。约 42,429,753 个 DRAM event 都执行一次 Worker barrier，使 child
system CPU 增长 2,123.52%。因此不能再把一个 modeled DRAM tick 当作 host 并行任务边界。

DRAM channel 及其两个 L2 sub-partition 的主要队列、bank、FR-FCFS 和 credit 状态由该 channel 独占，
理论上一个 channel task 可以连续推进多个 DRAM/L2 event。真正迫使它与 Coordinator 交互的是可在
channel 外部观察的事件，主要包括：

1. L2 response 准备注入 reply ICNT；
2. reply ICNT 无 credit 导致注入阻塞，并反压该 sub-partition；
3. atomic response 到达可注入点，必须在执行 functional atomic callback 前结束当前 causal window；
4. 网络返回到 owner 的 ingress capacity fence。

本实验先回答：这些外部事件相对 42.43M 个 DRAM event 是否足够稀疏，能够把 host 同步频率降低到有
资格获得净收益的范围。它只观察当前串行 pre-phase，不改变 modeled time、注入顺序、仲裁、atomic
生效点或输出。

## 2. 默认关闭的观测器

新增环境变量：

```text
VULKAN_SIM_HOST_MULTI_SM_CHANNEL_EVENT_FRONTIER_PROFILE=1
VULKAN_SIM_HOST_MULTI_SM_CHANNEL_EVENT_FRONTIER_PROFILE_OUTPUT=/path/report.log
```

第二项是可选的独立报告文件，支持同一进程的多次 kernel report 依次追加。观测器只允许在现有
detailed non-perfect causal-window 路径中启用。未满足 causal-window gate 时明确失败；关闭时不分配
per-channel 状态、不执行热路径统计，也不输出记录。

观测状态属于 Simulator validation metadata，不是硬件请求字段。不得向 `mem_fetch`、cache line、DRAM
command 或 ICNT packet 增加 tag，也不得用观测器结果改变仿真行为。

## 3. 精确统计口径

每个 accepted causal window 记录以下完整计数，不采样：

- `dram_events`、`l2_events`、`icnt_events`：当前 pre-phase 实际执行的 clock-domain event；
- `reply_ready_sources`：`memory_sub_partition::top()` 返回 response 的 source 次数；
- `reply_accepts`：reply ICNT 有 buffer 并实际 `push/pop` 的 source 次数；
- `reply_blocks`：response 已 ready 但 reply ICNT 无 buffer 的 source 次数；
- `reply_event_frontiers`：至少接受一个 response 的 ICNT event 数。未来即使同一 event 有多个 source，
  也只需要一次全局 merge/commit，因此这是同步次数的首要上界；
- `blocked_event_frontiers`：至少一个 source 被阻塞的 ICNT event 数；
- `atomic_frontiers`：因可注入 atomic response 而中断窗口的次数；
- 每个 channel 的 accepts、blocks，以及相邻 accepted response 之间跨过的 DRAM event 和全部 memory
  event（DRAM/L2/ICNT）间隔；
- 全局相邻 `reply_event_frontier` 之间的相同间隔；
- 每个 accepted window 内的 reply frontier 数、无 reply window 数和最大值。

间隔统计使用 sum、max 和 64-bin log2 histogram，报告 p50/p95/p99。实现只在每个 clock event 增加
O(1) ordinal；在真正 ready/accepted 的 source 上计算差值，不能在每个 DRAM event 扫描 12 个 channel。
source 到 channel 的映射由配置的 `sub_partitions / memory_channels` 导出并检查整除关系。

`reply_ready_sources` 与 `reply_accepts` 必须满足
`ready = accepts + blocks`；`reply_event_frontiers <= reply_accepts`。观测器自己的窗口、event 和映射闭合
条件在 report 前断言。现有 `gpu_stall_icnt2sh` 应与观测范围内的 `reply_blocks` 一致；若存在 causal
window 外的 fallback event，报告两者的 scope 差而不错误地要求全程相等。

## 4. 为什么同时统计 source 与 event

一次 ICNT tick 可能接受多个 sub-partition 的 response。按 source 数估计同步会重复计算同一时刻的
全局提交；只看网络 occupancy 又会把已经在 ICNT 中传输的旧 packet 误认为新 channel 边界。

因此：

- `reply_accepts` 衡量 per-channel descriptor/恢复操作量；
- `reply_event_frontiers` 衡量 Coordinator merge 的最低自然频率；
- gap histogram 衡量一个 channel task 在遇到外部事件前可连续执行多少本地工作；
- `reply_blocks` 衡量是否能把回复简单 journal 到窗口末尾。出现阻塞时，本地 L2 queue 状态会受 ICNT
  credit 影响，后续 coarse protocol 必须支持 accept/resume，不能无条件越过。

## 5. 验证与决策线

### S0：实现正确性

1. release build 与 diff/JSON 检查；非法 gate 组合明确失败；
2. profile-off WKND H=100 不输出新记录，并保持 44,677 cycles、493,056 instructions、PPM、117,328
   条 ICNT record、stream/content digest；
3. profile-on 保持相同 oracle，所有新计数满足闭合断言；
4. 16-SM 同址 atomic 保持 5,542 cycles、240 instructions、counter=16、ticket permutation/digest、
   32 条 ICNT record 和一次 completion fence；新观测器必须记录该 atomic frontier；
5. profiler 的 wall 开销只用于解释数据，不作为 behavior 收益。

### S1：Robot 资格观测

仅在 S0 通过后运行 Robot scene10、shader0、64×64、4 spp、16 SM/16 Worker、H=100，并保持 PPM
SHA-256 `190962c961775a60b8df36b92dc340562cfcff005c1200b4e09410c65cd9262f`。

逐 event 候选相对基线增加 315.323 秒。WKND 测得其近似 critical rendezvous 成本为 9.87 微秒/event；
即使假设其余成本为零，要追回原候选理论上可消除的 143.590 秒，同步次数也必须低于约 14.5M。为给
descriptor merge、resume 和 ICNT 串行推进保留空间，本实验采用更严格的行为实现资格线：

- `reply_event_frontiers <= 5,000,000`，即不超过 Robot DRAM event 的约 12%；且
- 按 9.87 微秒乘以 frontier 数得到的同步投影不超过 47.86 秒，即理想收益的三分之一；且
- blocked/atomic 数据足以定义有界 accept/resume 协议，不允许以忽略 backpressure 或延迟 atomic
  callback 的方式通过资格线。

任一条件失败，就停止 memory-channel coarse behavior 实现。通过只表示值得设计下一候选，不构成架构
接受或默认启用。

## 6. 通过后的行为方向

若数据通过，下一份独立 proposal 才定义 conservative event-frontier protocol：每个 channel Worker
推进自己的 DRAM 与两个 L2 sub-partition，直到下一个 outward response、atomic 或 credit-dependent
边界，发布带 modeled cycle/source 顺序的 descriptor；Coordinator 合并同一 frontier，推进 reply
ICNT，并将 accept/block 结果返回对应 channel 后继续。Worker 不得越过尚未决议且会改变其本地 queue
状态的外部事件。

该 proposal 必须说明安全时间、同周期 tie-break、atomic window break、ICNT credit 和终止条件；本次
观测实现不预先加入这些行为。

## 7. 短测结果

release build 通过。frontier gate 关闭时，WKND H=100 不输出新记录，并保持 44,677 cycles、
493,056 instructions、PPM SHA-256
`04c521b4fb79611ed23c51a8c47664bf47d61bdbbf4ab710a270c8c3a455bf80`、117,328 条 ICNT record、
stream digest `0x629f96f70e9ac51d` 与 content digest `0xf6dfce5cdea4b445`。gate 开启后全部 oracle
相同。最后一次成对回归的 gate-on/off wall 为 7.734/7.790 秒，没有可见的 profiler 成本。

WKND 完整统计为 101,078 个 DRAM event、117,328 次 reply accept、19,044 个全局 reply frontier，
没有 block 或 atomic frontier。每个全局 frontier 平均合并 6.16 个 source reply；全局相邻 frontier
的 DRAM event gap 均值为 5.27，p50/p95/p99 histogram 上界分别为 3/3/31。586 个窗口中有 79 个没有
reply frontier，其余窗口平均仍需处理较多 outward event。

same-address detailed global atomic 保持 5,542 cycles、240 instructions、counter=16、ticket permutation
pass、ticket digest `0x14769caeea458ce3`、32 条 ICNT record、stream/content digest
`0xec353b3619799cd5` / `0xece03b82d1b9b7f5` 和一次 completion fence。观测器也精确记录
`atomic_frontiers=1`。causal-window 未启用时单独开启 frontier profiler，在 0.48 秒内明确失败。

独立报告文件最初在 standalone atomic 的后续 simulator initialization 中被 probe 截断；实现已改为
进程内首次 configure 清空，后续 configure/report 追加。修复后的 atomic 报告完整保留。

## 8. Robot 正式结果

Robot scene10、shader0、64×64、4 spp、16 SM/16 Worker、H=100、CPU 136–159 正常退出，用时
943.972 秒，child user/system CPU 为 5,322.131/143.635 秒，峰值 RSS 39,722,300 KiB。PPM SHA-256
保持 `190962c961775a60b8df36b92dc340562cfcff005c1200b4e09410c65cd9262f`。观测器没有产生前一逐
DRAM-event 候选的 system CPU 膨胀。

完整结构结果为：

| metric | Robot value |
| --- | ---: |
| accepted windows | 211,631 |
| DRAM / L2 / ICNT events | 42,429,753 / 16,671,171 / 16,671,171 |
| reply accepts / blocks | 17,170,267 / 0 |
| global reply event frontiers | 8,152,397 |
| global frontier / DRAM event | 19.2139% |
| accepts / global frontier | 2.1062 |
| windows without reply frontier | 9,682 (4.5749%) |
| atomic frontiers | 0 |
| global DRAM gap mean / p50 / p95 / p99 upper | 5.204 / 3 / 15 / 63 |
| per-channel frontiers, sum | 16,435,674 |
| per-channel weighted DRAM gap | 30.979 |

`reply_ready_sources = reply_accepts + reply_blocks`、global/channel histogram sample 数和窗口 frontier sum
全部闭合。零 block 说明这个 Robot workload 没有触发 reply-ICNT credit backpressure；它不能证明一般
workload 永远无 block，因此不能成为省略 accept/resume 协议的语义依据。

## 9. 决策

8,152,397 个全局 frontier 超过 5,000,000 次冻结上限；按 9.87 微秒/次投影为 80.464 秒，也超过
47.863 秒上限。全局 p50 只有 3 个 DRAM event，意味着把所有 channel 在每个 outward event 上重新
汇合仍然过于频繁。因此停止全局 reply-frontier rendezvous behavior，不编写或保留该行为 gate。

default-off profiler 本身不改变语义，保留作为后续设计证据。数据同时指出一个更窄的可能方向：单个
channel 的 outward frontier 平均相隔约 31 个 DRAM event，而且本 workload 没有 block。后续若继续
memory-channel 并行，必须设计没有全局 barrier 的保守事件调度：Coordinator 保持每个 channel 的已
发布安全前沿，只恢复到达最早外部事件的 channel；成本模型必须按 16.44M 次 per-channel accept/resume
而不是假设 8.15M 次免费合并。该方向属于新的调度框架实验，需要单独文档和微基准，不能作为本实验
的补丁继续实现。

