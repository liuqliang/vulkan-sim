# 多 SM Worker 调度开销优化任务（2026-09-28）

状态：剖析完成，下一代码切片已就绪。本文只定义 Vulkan-Sim 默认关闭候选的实现任务，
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
