# 多 SM Worker 调度开销优化任务（2026-09-28）

状态：实验方案已冻结，等待按 E1→E2→E3 顺序实现和验证。本文只定义 Vulkan-Sim 默认关闭候选的实现任务，
不改变生产默认路径，也不是 RTcore architecture authority。

## 1. 结论

RTUnit owner 分片后，当前扩展瓶颈首先来自宿主 Worker 调度协议，而不是 SM 数不足或共享
L2/DRAM 本身。当前 16-SM 负载有 44,806 个 CORE tick；每个 tick 都通过 condition variable
唤醒所有 Worker，并在 parallel body 结束时按照 `stable_owner_next_rank_` 顺序等待。等待循环调用
`std::this_thread::yield()`，使增加 Worker 产生大量没有推进模拟状态的宿主指令、系统调用和上下文
切换。

本机 8W/16W 的同负载 `perf stat` 对照如下。两组都保持 44,806 周期、相同图像和零错误：

| 指标 | 8 Worker | 16 Worker | 16W 相对 8W |
| --- | ---: | ---: | ---: |
| wall | 13.375 s | 13.617 s | +1.8% |
| task-clock | 51.650 s | 80.418 s | +55.7% |
| 宿主 instructions | 400.083 B | 688.340 B | +72.0% |
| 宿主 cycles | 236.150 B | 366.992 B | +55.4% |
| context switches | 1,362,575 | 2,056,121 | +50.9% |
| CPU migrations | 15,962 | 34,844 | +118.3% |
| cache misses | 3.091 B | 3.598 B | +16.4% |

8W 平均只使用约 3.86 个 host CPU，16W 约 5.91 个；`parallel_max_active` 虽分别达到 8 和 16，
但大量线程处于唤醒、等待和短任务切换状态。16W 同步系统调用跟踪又记录到 9,265,156 次
`sched_yield` 和 3,976,884 次 `futex`，相当于每个 CORE tick 约 207 次 yield 和 89 次 futex。
跟踪本身有很大扰动，因此只用调用次数定位原因，不使用其 wall time评价性能。

## 2. 源码原因

当前 `ordered_worker_pool` 每个 CORE tick 执行以下工作：

1. coordinator 初始化 16 个 owner proposal 和 ICNT 容量快照；
2. `start_cv_.notify_all()` 唤醒全部 Worker；
3. 每个 Worker 完成一个或多个 SM body；
4. 即使 dispatch 是 unordered parallel，Worker 在每个 rank 后仍进入一次公共 mutex；
5. full-core 路径在每个 rank 结尾等待 `stable_owner_next_rank_ == rank`，循环中持续 yield；
6. 每个 Worker 再通过公共 mutex 增加 `finished_workers_`，最后一个 Worker 唤醒 coordinator；
7. coordinator 顺序扫描全部 proposal，提交 instruction、RT LSU pending 和 ICNT descriptor。

`stable_owner_next_rank_` 当前服务于 `issue_warp()` 中的 `func_exec_inst()` 顺序。RTUnit 和
handoff 的 stable-owner wrapper 已经移除，所以不应再把完整 SM body 的退休时刻作为 owner turn
的释放边界。功能执行顺序仍需保持，特别是在同地址 memory/atomic 资格完成前，不能直接删除
这一仲裁。

## 3. 当前 CPU 时间分布

8 Worker 的 sampled host profile 显示，Worker 内主要有用计算仍在 RT 路径：

| Worker 内阶段 | 聚合 CPU 时间 |
| --- | ---: |
| RTUnit | 20.600 s |
| replay advance | 16.055 s |
| node stage | 8.328 s |
| Private139 | 2.711 s |
| replay consume | 3.108 s |
| L1D cache access（consume 子阶段） | 0.775 s |

这些嵌套计数不能相加。`node_result_commit` 等更深层计数也包含在上层阶段中。

coordinator 同线程的主要 sampled CPU 时间为：core ingress 0.858 s、CORE 协调 0.676 s、
DRAM 0.536 s、L2 0.404 s、ICNT transfer 0.240 s、ICNT reply 0.093 s。除 CORE 协调外，
共享 ingress/ICNT/L2/DRAM 合计约 2.13 s，说明它们是后续可见空间，但不是 16W 回退的第一原因。

现有 profiler 的 `SHADER_TOTAL`、writeback 和 frontend 在 full-core Worker 模式下跨线程保存和
相减 `CLOCK_THREAD_CPUTIME_ID` 时间戳，因此这些字段无效；同一 Worker 内开始和结束的 execute、
RTUnit 及其嵌套阶段仍可使用。下一代码切片应同时修正这一观测缺口。

## 4. 下一代码切片：scheduler synchronization

第一组修改保持模拟顺序和结果不变，只减少宿主协议开销：

1. 对 unordered parallel dispatch，删除每个 rank 结束后的无效公共 mutex 获取；只有 ordered
   或需要更新共享计数的路径才进入该临界区。
2. 把 Worker 完成计数改为原子到达计数；只有最后到达者通知 coordinator，避免每个 Worker
   为 barrier 竞争同一 mutex。
3. 把 stable-owner turn 的释放点从完整 body 结尾前移到 issue stage 完成后。此时该 rank 的
   `func_exec_inst()` 已全部结束，后续 frontend 可以与下一 rank 的功能执行重叠。
4. 用定向阻塞或低开销等待替换无界 `sched_yield` 循环；不得用忙等在共享服务器上换取延迟。
5. 增加只在候选 gate 下启用的 dispatch、stable-owner wait、coordinator commit 和 barrier
   wall/CPU 计时。所有时间戳必须在同一线程内成对采集。
6. 增加可选的 coordinator/Worker 固定 CPU 绑定实验，验证 16W 的 34,844 次 CPU migration
   是否能进一步下降；不改变默认 affinity 行为。

第一组不改变 `func_exec_inst()` 的操作内容、先后顺序、ICNT descriptor 顺序或共享内存语义。
若收益仍被 owner turn 限制，第二组再把功能执行的共享效果改成 owner proposal/coordinator
commit，从而完全删除 stable-owner turn。该步骤必须与同地址 atomic 和 perfect-memory 测例一起
资格化，不能只用当前无地址冲突的 RayTracer 负载放行。

### 4.1 本轮边界与基线

本轮代码基线是 RTUnit owner 分片实现提交
`f251feab5a3587ce08ee3d346eefb5c9d6bd0222`；文档和本机扩展证据可以位于后续提交，但不得把
后续文档提交误写成代码基线。基线动态库 SHA-256 为
`c0305c3af01930f1a0da4159286a8477e1f16be137307eaa0cf4a98bc16a9b6a`。

固定工作负载为 RayTracer scene 1、shader 18、32×16、2 samples、16 个模拟 SM、每 cluster 一个
core、Context480 + Private139。当前 oracle 是 44,806 个模拟周期和图像 SHA-256
`04c521b4fb79611ed23c51a8c47664bf47d61bdbbf4ab710a270c8c3a455bf80`。所有性能运行关闭
host profiler；只有 E3 的专门观测运行打开 scheduler profiler。

运行 full-core 候选时继续使用已经资格化的完整依赖链：parallel Worker、ICNT descriptor、RT LSU
pending proposal、frontend/full-frontend、writeback、execution、full-core overlap 和 relaxed UID。
本轮新增一个总开关 `VULKAN_SIM_HOST_MULTI_SM_SCHEDULER_SYNC_CANDIDATE`，未设置时必须逐行保持
当前调度协议；设置后才允许进入本轮实现。该开关仍依赖
`VULKAN_SIM_HOST_MULTI_SM_PARALLEL_CANDIDATE=1` 和 full-core overlap，不能单独改变串行默认路径。

### 4.2 假设与分阶段实验

| 实验 | 相对前一阶段的唯一新增改动 | 要回答的问题 | 失败后的动作 |
| --- | --- | --- | --- |
| E0 | 新构建、scheduler sync 开关关闭 | 新构建能否复现旧协议和 oracle | 不进入 E1，先修复回归 |
| E1 | unordered parallel rank 结束时跳过无效 mutex；完成 barrier 改为原子到达，只有最后一个 Worker 通知 | 公共 mutex 是否是 context switch/futex 增长的重要来源 | 回退原子 barrier，保留可独立证明安全的无效锁删除 |
| E2 | issue stage 结束即释放 owner turn；等待改为按下一 owner 定向唤醒的阻塞等待；异常路径保留 body-end 兜底释放 | 能否减少 yield 和延长的 owner 临界区，同时保持 `func_exec_inst()` 的 rank 顺序 | 回退到 E1；不得直接删除功能执行顺序 |
| E3 | 增加同线程成对的 dispatch publish、coordinator wait、stable-owner wait、commit 计时，并修复 full-core shader profile 的跨线程时间戳 | 剩余时间是否在 coordinator wait、owner wait 或 commit | 观测有明显扰动时只保留正确性计数，性能结论使用 profiler-off |
| E4（可选） | 在相同 E2 二进制上仅改变外部 affinity | migration 是否解释剩余 8W→16W 回退 | 不进入默认 affinity，不与 E1/E2 收益合并 |

E1 和 E2 是两个独立代码检查点。E2 必须通过显式的 owner-turn 状态检查：每个 parallel rank 每 tick
恰好释放一次；没有 issue 的 inactive rank 也必须推进 turn；异常路径不得让后继 Worker 永久等待。
`func_exec_inst()` 仍在 `stable_owner_next_rank_ == rank` 时执行；E2 只把释放点从 frontend 完成后
前移到本 rank 的整个 issue stage 完成后。因此本轮不改变同地址内存效果的相对 rank 顺序。

### 4.3 正确性实验

每个 E0/E1/E2 检查点先执行以下顺序，任一项失败就停止性能实验：

1. release build 和动态符号解析；
2. 1 Worker 功能运行；
3. 16 Worker 压力运行至少两次；
4. 1/5/8/16 Worker 各一次矩阵；
5. scheduler sync 开关关闭的同构建回归。

每次运行必须检查：进程返回 0、44,806 周期、图像哈希一致、716,896 个 logical task、16W 时每个
Worker 恰好 44,806 个 task、`parallel_max_active=16`，以及 order、instruction context、ICNT
descriptor、RT LSU pending、owner release/fallback error 全部为 0。独立 SM 日志允许交错；只有存在
因果依赖的 descriptor、proposal commit、功能内存和最终程序结果需要维持已有资格化顺序。

ThreadSanitizer 当前会在程序进入测例前因运行时 memory mapping 失败，因此不把它伪记为通过。
本轮仍保留该项为 `skipped_environment`，用重复 16W 压力、内部不变量和精确结果对照补充证据，但
这些证据不能替代未来可用环境中的 race detector。

### 4.4 性能实验与判据

正确性通过后，在同一构建、同一 CPU/NUMA 绑定下对 E0 和 E2 做交错顺序测量：

- Worker 数为 1/5/8/16；每点至少 3 次，报告 median，不使用最佳单次结果；
- 一半批次按 1→5→8→16，另一半按 16→8→5→1，以减小负载和温度漂移；
- profiler-off 的 wrapper wall 是端到端主指标；`perf stat` 的 task-clock、instructions、cycles、
  context-switches、cpu-migrations、cache-misses 是解释指标；
- `strace` 只统计 futex/yield 次数，不使用被跟踪运行的 wall time；
- 共享主机若 1-minute load 在对照和候选之间变化超过 10%，该批标记为 noisy，不参与最终 median；
  本机可用于方向验证，空闲的 `rtx5060` 用于最终性能结论。

保留 E2 的最低判据是：全部正确性门槛通过，并且 8W 或 16W 至少一个点的 wall median 改善不小于
3%，同时另一点不回退超过 2%；或者 wall 改善受噪声限制，但 16W 的 host instructions 与
context switches 都下降至少 20%，且随后在空闲主机复测确认 wall 改善。若不满足，E2 不并入后续
共享子系统工作，只保留剖析结论。E1 可在 E2 失败时独立按同一判据判断。

### 4.5 结果记录

实现后新增机器可读 JSON，至少记录：源码提交、动态库哈希、主机拓扑/负载、CPU/NUMA 绑定、每次
运行的完整候选开关、Worker 数、wall/perf/strace 指标、正确性字段和噪声分类。本文只追加最终结论
和指向 JSON 的链接，不用手工复制全部原始输出。

形式风险为 L2：修改只触及默认关闭候选的宿主调度协议，但错误可能表现为死锁、数据竞争或功能
顺序变化。回退方式是关闭新 scheduler sync 开关，恢复当前已验证的 full-core Worker 协议；不会
修改 RTcore 语义 authority、生产默认配置或串行执行路径。

## 5. 后续层级

scheduler 开销下降后，再进入共享子系统：

- ICNT/L2/DRAM 应按 partition/source 生成 proposal，在同一个持久线程协议内推进；不能为每个
  子系统再增加一轮每周期唤醒和 barrier。
- 当前共享层串行 CPU 时间给出的理想上限约占 8W wall 的 16%，实际收益会受依赖和提交顺序
  限制。
- RT replay advance/node 仍是最大有用计算。此前低收益单线程微优化不再重做；若 scheduler 和
  共享层完成后仍需提升，需要采用数据布局、批处理或算法级重构，并单独建立设计任务。

## 6. 验证条件

每组修改都必须保持：

- 44,806 周期和图像 SHA-256
  `04c521b4fb79611ed23c51a8c47664bf47d61bdbbf4ab710a270c8c3a455bf80`；
- instruction/order/context/ICNT descriptor/RT LSU pending 错误计数全部为 0；
- 1/5/8/16 Worker 结果一致，16 Worker 每个执行 44,806 个 task；
- 当前候选继续默认关闭，不进行 architecture-authority 或 production/default 提升；
- profiler-off 正反顺序性能矩阵，并报告 host instructions、task-clock、context switch、migration、
  futex/yield 数和端到端 wall。

机器可读剖析见
[remaining hotspot validation](host_multi_sm_remaining_hotspots_validation_20260928.json)。
