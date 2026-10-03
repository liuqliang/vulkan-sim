# 多 SM 动态 owner 窗口队列实验计划

状态：WKND 资格完成；8W static 在小负载通过，但 Robot 64×64×4 回退 20.95%，只保留为 workload-specific default-off 实验配置。

日期：2026-10-03

## 1. 基线与问题

当前 H=100 因果窗口为 16 个 SM 各创建一个 owner-local 任务。一个任务按顺序推进该 SM 在本窗口内的全部 granted CORE ticks，因此同一 owner 的相邻周期存在真实状态依赖，不能由两个 Worker 同时执行。现有 `run_parallel()` 又要求 `task_count == worker_count`，所以 16 SM 固定使用 16 Worker；每个 Worker 在整个窗口中固定承载一个 owner。

窗口 profiler 已证明 Coordinator barrier residual 只有约 0.018 s，5.02 s 的 scheduler critical wall 主要是最长 Worker 仍在执行 owner-local 任务。Worker aggregate CPU 约 21.8 s，而 critical wall 约 5.02 s，说明窗口内 owner 工作量或宿主调度存在明显不均衡。历史本机 scaling 又显示 5–8 Worker 是较优区间，16 Worker 比该区间慢约 8%。

动态接管不能把一个 owner 的因果周期并行化。候选目标是允许较少的 Worker 在每个窗口中领取多个不同 owner 的完整窗口任务：一个 owner 始终只由一个 Worker 执行，完成后该 Worker 再领取另一个尚未开始的 owner。这样可以同时降低线程/唤醒成本并缓解固定 owner-to-Worker 映射的不均衡。

## 2. Phase A：只读调度上限观测

新增默认关闭的 `VULKAN_SIM_HOST_MULTI_SM_OWNER_QUEUE_PROFILE=1`，只在现有 scheduler/window profiler 已启用、16 Worker 与 16 owner 一一对应时生效。每次 dispatch 在所有 Worker 完成后读取既有 per-worker generation wall/CPU 数据，离线计算下列 W∈{1,2,4,5,8,16} 的 makespan：

1. `static_cyclic`：owner rank 按 `rank % W` 固定分配，同一 bucket 的 owner 时间相加，取最大 bucket；
2. `dynamic_fifo`：owner rank 仍按确定的 0..15 顺序，但下一个 owner 分给最早空闲的 Worker；
3. `ideal_lpt`：按本次实测 owner 时长降序做 list scheduling，只作为不可直接实现的负载均衡上界；
4. `work_lower_bound = max(sum/W, max_owner)`。

累计值必须按 accepted causal-window 与全程 scheduler 分开报告。它们是基于 profile-on wall 的估计，不能作为正式性能结果，也不改变 Worker、owner、proposal 或仿真状态。

Phase A 同时报告每个 owner 的累计 active wall/CPU、wall/CPU 比、窗口级最大/最小 owner、动态 FIFO 相对 16-owner critical wall 的理论缩短，以及 W=8 动态相对 W=8 static 的负载均衡收益。

只有同时满足以下条件才进入 Phase B：

- W=8 `dynamic_fifo` 相对当前 16-owner critical wall 的估计缩短至少 5%；
- W=8 `dynamic_fifo` 相对 W=8 `static_cyclic` 的估计缩短至少 3%，证明动态领取本身有价值；
- workload 的 owner task 没有跨 Worker thread-local 生命周期依赖，所有 proposal 继续按 owner rank 存储；
- profile-on/off 保持 H=100、H=1、PPM、ICNT、PMU 与 atomic oracle。

若第二项不足 3%，只考虑较少 Worker 的 static cyclic multiplex，不实现动态原子队列。

## 3. Phase B：行为候选

冻结计划原定在 Phase A 达标后区分两种显式模式：

```text
VULKAN_SIM_HOST_MULTI_SM_OWNER_QUEUE_CANDIDATE=static
VULKAN_SIM_HOST_MULTI_SM_OWNER_QUEUE_CANDIDATE=dynamic
```

- `static` 解除 `task_count == worker_count` 限制，复用现有 `rank = worker; rank += worker_count` 分配；
- `dynamic` 对 unordered parallel dispatch 使用原子 next-rank，每个 owner rank 只被领取一次；
- ordered phase、stable-owner/rank section 与非窗口路径保持原逻辑；
- `g_task_rank` 始终是 owner rank，不是 Worker id；owner proposal、ICNT source、RT LSU pending 与 instruction completion 仍按 rank 写入；
- 每个 owner 的完整 H-cycle loop 不可拆分，不允许两个 Worker 并发访问同一 owner；
- Worker 完成计数与 Coordinator commit 顺序不变；
- 不新增 owner generation/epoch 字段，不把宿主 Worker 身份写入 modeled state。

实际 Phase A 未达到 dynamic 的 3% 增量门槛，因此最终代码只接受 `off` 与 `static`；设置
`dynamic` 会直接报错。本节的 dynamic 条目保留为实验计划记录，不代表已经实现的功能。

首次行为实验选择 W=8，并与三类结果比较：保留栈的 16W 固定 owner 基线、8W static、8W dynamic。若 Phase A 显示 W=5 更优，再增加 W=5；不在没有上限证据时遍历所有 Worker 数。

## 4. 正确性与性能验证

1. release build、`git diff --check` 和 profile JSON 检查；
2. H=100/H=1 保持 44,677 cycles、493,056 instructions、PPM SHA-256、117,328 条 ICNT 及 stream/content digest；
3. H=100 的完整 ICNT commit stream 逐行哈希一致；
4. Private139 attribution/ready-age/arb PMU 输出逐行一致；
5. 16-SM 同址 detailed global atomic 保持 5,542 cycles、240 instructions、counter、ticket permutation/digest、ICNT 和一次 completion fence；
6. owner rank 必须恰好执行一次，proposal commit 仍按 0..15，错误计数为零；
7. 固定 CPU 136–159，profile-off 进行至少六组反向交错 A/B；
8. 单独报告 static 8W 与 dynamic 8W，不能把减少 Worker 数和动态领取的收益混为一项。

行为候选保留门槛为：相对 16W retained baseline 至少 5/6 正向且独立 wall 中位数缩短 3%；dynamic 相对 static 还必须独立缩短至少 3%，否则撤回动态队列，只保留通过门槛的 static multiplex。任何 oracle 差异都立即撤回行为代码。

## 5. 成本与停止条件

动态队列每个窗口最多进行 16 次原子 rank 领取，约 586 个 accepted window，数量远低于 owner 内部周期推进。主要风险是 owner 状态在不同 CPU core 间迁移导致 cache 冷启动；这个成本只能由 static/dynamic A/B 判断，不能从调度上限推断。

以下情况停止：

- Phase A 的 W=8 dynamic 相对 static 上限不足 3%；
- 较少 Worker 的 critical wall 改善被串行执行更多 owner 抵消；
- owner 的 thread-local 上下文跨任务残留，无法在不新增语义字段的情况下迁移；
- 任一功能、时序、ICNT、PMU 或 atomic oracle 改变；
- 六组 wall 结果未达到预设门槛。

本实验是 Simulator host 调度候选，不修改 RT ISA/ABI、硬件 SM 数量、cache/ICNT/DRAM 仲裁或内存一致性语义，也不获得架构接受。

## 6. Phase A 实施结果

实现了默认关闭的 observation-only profile。它只在 16 Worker/16 owner 一一对应且 scheduler/window profiler 开启时读取既有 generation wall/CPU 计时，并计算 1/2/4/5/8/16 Worker 的 static cyclic、dynamic FIFO、LPT 与 work lower bound。profile-off 不执行新计算。

WKND H=100 profile-on 保持 44,677 cycles、493,056 instructions、PPM SHA-256、117,328 条 ICNT record 及 stream/content digest。有效窗口数据为 586 次 dispatch：

| metric / schedule | 16W current | 8W static | 8W dynamic | 8W LPT | 8W lower bound |
| --- | ---: | ---: | ---: | ---: | ---: |
| measured wall-derived | 4.6758 s | 8.9601 s | 8.8609 s | 8.3362 s | 7.8786 s |
| thread-CPU-derived | 1.6518 s | 2.9895 s | 2.9312 s | 2.6980 s | 2.5679 s |

wall-derived 重排把 16 个并发线程已经发生的宿主抢占与资源争用时间直接相加，因此不能预测减少线程后的实际 wall；CPU-derived 数据则不包含 cache 冷启动和同步成本，只能作为乐观上限。二者一致说明 dynamic 相对 static 的附加收益很小：wall-derived 为 1.11%，CPU-derived 为 1.95%，均低于预设 3% 门槛。

W=5 的 CPU-derived static/dynamic 分别为 5.1120 s 和 4.7931 s，已经不优于当前 16W critical wall；因此行为实验只选择 W=8。W=8 static CPU makespan 2.9895 s 相对当前 4.6758 s critical wall 有约 36.06% 的理论空间，历史本机 scaling 也显示 5–8 Worker 优于 16 Worker，足以进入实测。

Phase A 决策：撤回 dynamic 行为方案，不实现原子 next-rank，不承担 owner 跨核迁移成本。Phase B 只实现 `static` 模式：8 个 Worker 各固定执行 owner `{worker, worker+8}`，每个窗口保持相同映射。static 候选仍需用 profile-off A/B 独立资格化；上述 profile 数字不算性能结果。

## 7. Phase B 实现动作

新增默认关闭的 `VULKAN_SIM_HOST_MULTI_SM_OWNER_QUEUE_CANDIDATE=static`。只有 parallel full-core
与 owner-local execution 已启用时才允许打开；其他字符串（包括未通过 Phase A 的 `dynamic`）
会直接失败。gate-off 继续要求 `task_count == worker_count`，因此现有 16W 行为不变；gate-on
允许完整 owner task 数多于 Worker 数。

实现没有增加新的任务队列。既有 Worker loop 原本就按
`rank = worker_id; rank < task_count; rank += worker_count` 取任务；8W gate 只让这条路径承载
16 个 owner rank。因此映射严格固定为：

| Worker | owner ranks |
| ---: | --- |
| 0 | 0, 8 |
| 1 | 1, 9 |
| 2 | 2, 10 |
| 3 | 3, 11 |
| 4 | 4, 12 |
| 5 | 5, 13 |
| 6 | 6, 14 |
| 7 | 7, 15 |

每个 rank 仍执行该 owner 在本窗口中的完整 H-cycle loop；`g_task_rank`、proposal slot、ICNT
source 和 commit key 仍使用 owner rank。相同 owner 在后续窗口始终回到相同 Worker，因此没有
动态接管和 CPU core 间的 owner 状态迁移。Coordinator 的 prephase、postphase、owner-rank
commit 次序和窗口 barrier 均未修改。

因果窗口资格 gate 同步接受“Worker 数等于 SM 数”或显式打开的 static owner multiplex；
仍要求窗口不超过 `min(ROP latency, DRAM latency)`、power 关闭，且 profiler 与窗口兼容。
这项放宽只对显式 static gate 生效，不能由单独减少 Worker 数绕过。

## 8. 精确正确性验证

WKND 32×16、2 spp、16 SM 的 H=100 与 H=1 都保持：

- 44,677 modeled cycles、493,056 instructions；
- PPM SHA-256 `04c521b4fb79611ed23c51a8c47664bf47d61bdbbf4ab710a270c8c3a455bf80`；
- 117,328 条 ICNT records，stream digest `0x629f96f70e9ac51d`，content digest
  `0xf6dfce5cdea4b445`；
- H=100 的全部 ICNT commit 行 SHA-256 均为
  `b6d8296b888552a1295dd3f8d143d7bf9c176769b7b5fc39570ddddb2892ce32`。

8W H=100 共执行 89,392 个 logical owner task；每个 Worker 恰好执行 11,174 个，
`parallel_max_active=8`，所有 order、instruction-context、ICNT descriptor 与 RT LSU pending
错误计数均为 0。

16-SM 同址 detailed global atomic 保持 5,542 cycles、240 instructions、counter=16、ticket
digest `0x14769caeea458ce3`、32 条 ICNT records、原 stream/content digest 和一次 atomic
completion fence。Private139 资格中，16 条 attribution、16 条 owner PMU、80 条 target PMU
与 ICNT summary 的 113 行合并 SHA-256 在 16W/8W 都是
`e73b43f3f6e50f9940a98c340f009928c7b5ce2d0e66e926b468d3b8d699f319`；另外 176 条 conflict
PMU 行的哈希也完全一致。

## 9. 运行时间与归因

固定 CPU 136–159、profile-off 做六组反向交错 A/B：

| pair | order | 16W baseline (s) | 8W static (s) | reduction |
| ---: | --- | ---: | ---: | ---: |
| 1 | baseline, candidate | 7.7212 | 6.6721 | 13.59% |
| 2 | candidate, baseline | 7.3406 | 6.6134 | 9.91% |
| 3 | baseline, candidate | 6.9746 | 6.6584 | 4.53% |
| 4 | candidate, baseline | 6.9834 | 6.7504 | 3.34% |
| 5 | baseline, candidate | 7.2069 | 6.6163 | 8.19% |
| 6 | candidate, baseline | 7.2065 | 6.5092 | 9.68% |

六组全部正向。16W 与 8W 的独立中位数分别为 7.2067 s 和 6.6373 s，缩短 7.90%；
配对改善中位数 8.94%，均值缩短 8.32%。结果超过预先冻结的 5/6 正向与 3% 独立中位数
门槛。

单独的 window-profiler 归因运行显示：

| scheduler metric | 16W | 8W static | reduction |
| --- | ---: | ---: | ---: |
| dispatch wall | 0.0667 s | 0.0289 s | 56.65% |
| Coordinator wait wall | 4.5960 s | 3.8261 s | 16.75% |
| commit wall | 0.1226 s | 0.1047 s | 14.60% |
| Worker aggregate CPU | 22.4316 s | 16.8578 s | 24.85% |
| Worker critical wall | 4.5265 s | 3.7829 s | 16.43% |
| profiled end-to-end wall | 7.9529 s | 7.0371 s | 11.52% |

这里 Coordinator wait 的下降代表最长 Worker 更早完成，并不是 Coordinator 少做了 0.77 秒
的 modeled commit。主要收益来自减少八个宿主线程后的调度、cache 和资源争用；它大于每个
Worker 顺序执行第二个 owner 所增加的局部工作。

## 10. 最终决策

保留 static 8W 实现作为默认关闭的实验配置并等待单独的架构审查；不实现 dynamic owner queue。
本节结果只资格化当前 WKND 小场景，不能据此默认选择 8W。Robot 64×64、4 spp 的后续结果见
下一节。

该候选只改变 Simulator host 对完整 owner task 的承载关系。硬件 SM 数、modeled cycle、
cache/ICNT/DRAM 仲裁、atomic 与内存一致性语义均未改变。机器可读结果见
`doc/host_multi_sm_dynamic_owner_queue_experiment_20261003.json`。

## 11. Robot 64×64×4 后续验证

在同一 retained stack、H=100、CPU 136–159 和相同 stdout sink 下运行 Robot scene 10、shader 0、
64×64、4 spp。首组 16W baseline 正常完成于 938.0107 s，8W static 正常完成于
1,134.5246 s，8W **回退 20.95%**。两轮 PPM SHA-256 都为
`190962c961775a60b8df36b92dc340562cfcff005c1200b4e09410c65cd9262f`。

8W 的 child user+system CPU 从 5,526.5351 s 降到 4,726.4860 s，减少 14.48%，峰值 RSS 都约
37.87 GiB。也就是说减少 Worker 确实降低了宿主 CPU 消耗，但固定 `{w,w+8}` 分组在 Robot 的
owner 长尾下丢失了更多并行度，最终增加 196.51 wall-seconds。该负向差已经超过预设 3%，因此
按停止规则不运行第二组反向长测。

Robot 结果撤销了“8W 可作为通用 Worker 数”的解释。当前 gate 只保留为 workload-specific、
default-off 实验配置和下一步调度研究基础，不作为新的性能基线或默认候选。后续需要先在 Robot
16W 上测量 per-window owner duration，再判断负载感知静态分组、长尾阶段重映射或 dynamic
takeover 相对最优 static 的新增上限。完整长测记录见
`doc/host_multi_sm_static_owner_robot_validation_20261003.md`。

## 12. Robot owner-duration 上限与路线停止

为了判断 8W 回退来自简单配对还是 Worker 数不足，owner profile 增加独立文件输出和 12W 估算点，
并在 Robot 16W 上观察 211,631 个 accepted windows。actual 16W critical 的 wall/CPU-derived
累计分别为 499.83/477.35 s；12W cyclic static 为 812.68/779.49 s，FIFO 为
716.50/690.96 s，per-window LPT 为 646.64/626.95 s，理论 lower bound 仍为
515.87/494.38 s。

FIFO 虽相对 12W cyclic 改善 11.83%/11.36%，但相对 actual 16W 仍慢 43.35%/44.75%；连任何
12W schedule 都无法低于的 lower bound 也慢 3.21%/3.57%。8W FIFO 相对 static 的增量仍只有
1.28%/1.13%。因此较少 Worker、固定配对优化和 dynamic FIFO 均停止，不进入新的行为实现。

多 SM 层在 Robot 规模下继续保持一 SM 一 Worker。后续若要进一步加速，必须减少 owner task
内部真实工作、减少 Coordinator/global phase，或提出能安全拆分单个长 owner 的新任务边界；不能
仅通过 Worker 数或 owner 领取策略获得更大并行度。完整数据见
`doc/host_multi_sm_robot_owner_schedule_profile_20261003.md` 及同名 JSON。
