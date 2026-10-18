# 多 SM 并行运行时间归因（2026-09-28）

状态：完成当前 owner-local full-core 候选的第一轮时间归因。本文是 Vulkan-Sim 的实验记录，
不改变生产默认路径，也不构成 RTcore architecture authority。

## 1. 结论

当前 16-SM RayTracer 测例中，8 Worker 的端到端 wall 为 9.237 s，16 Worker 为 9.721 s；
相邻两次 profile-on 诊断运行中，16 Worker 慢 0.483 s（5.23%）。关闭 profiler 后的相邻运行
为 8.317 s 和 9.206 s，16 Worker 慢 10.70%。增加 Worker 没有缩短每个 CORE tick
里最慢 Worker 的关键路径：8W 和 16W 分别为 4.586 s 和 4.574 s，差异只有 -0.25%。

16W 增加的 wall 主要来自每 tick 的线程协议：

- coordinator 派发全部 Worker 增加 0.246 s；
- Worker 完成后的 barrier 残差增加 0.156 s；
- simulation loop 中尚未细分的串行部分增加 0.067 s；
- coordinator commit 增加 0.015 s；
- 初始化、加载与输出增加 0.010 s；
- Worker 关键路径反而减少 0.012 s。

因此当前的第一优化对象仍是“每个模拟周期唤醒并汇合所有 Worker”的粒度，而不是增加到一个
SM 一个 Worker。共享 ICNT/L2/DRAM 的串行 CPU 工作在 8W/16W 间基本不变，当前也不是
16W 回退的来源。

## 2. 测量口径

固定负载为 RayTracer scene 1、shader 18、32×16、2 samples、16 个模拟 SM、每 cluster 一个
core、Context480 + Private139。候选启用 owner-local functional execution 和每 owner payload
allocator；1/8/16 Worker 都使用同一构建。正确性 oracle 为 44,677 个模拟周期、117,328 条
ICNT descriptor 和图像 SHA-256
`04c521b4fb79611ed23c51a8c47664bf47d61bdbbf4ab710a270c8c3a455bf80`。

归因使用三个互补口径：

1. sampling period 256 的 host profiler 记录端到端、simulation loop 和 scheduler 的低扰动 wall；
2. sampling period 4 的 host profiler 估算 Worker 内部和共享阶段的聚合 CPU 时间；
3. `perf stat` 记录整个进程的 task-clock、instructions、cycles 和 context switches。

wall 时间表示用户实际等待的时间，可以分解后相加。聚合 CPU 时间是所有线程消耗的 CPU 时间
之和，各嵌套阶段不能相加，也不能直接加到 wall 表里。当前机器 1-minute load 约为 27--30，
所以这组相邻运行适合定位时间组成和比较 8W/16W 的方向，不作为跨机器性能承诺。
精确分解需要在每个 Worker generation 读取时钟，因此表中的 profile-on wall 含观测扰动；最终
吞吐方向以 profiler-off 的 8.317/9.206 s 对照为准。

## 3. 端到端 wall 分解

| 非重叠阶段 | 8 Worker | 占 8W | 16 Worker | 占 16W | 16W - 8W |
| --- | ---: | ---: | ---: | ---: | ---: |
| 初始化、加载与输出 | 2.123 s | 22.99% | 2.134 s | 21.95% | +0.010 s |
| simulation loop 中 scheduler 之外 | 1.882 s | 20.38% | 1.950 s | 20.06% | +0.067 s |
| coordinator dispatch | 0.207 s | 2.24% | 0.453 s | 4.66% | +0.246 s |
| Worker 关键执行窗口 | 4.586 s | 49.65% | 4.574 s | 47.06% | -0.012 s |
| barrier 残差 | 0.333 s | 3.61% | 0.489 s | 5.04% | +0.156 s |
| coordinator commit | 0.105 s | 1.14% | 0.121 s | 1.24% | +0.015 s |
| **端到端** | **9.237 s** | **100%** | **9.721 s** | **100%** | **+0.483 s** |

这里的 `Worker 关键执行窗口` 是每个 tick 中最慢 Worker 的 active window，再对 44,677 个 tick
求和。它包含 owner task 和少量 Worker 端记账。`barrier 残差 = coordinator wait - Worker
关键执行窗口`，包含不同 Worker 的启动错位、完成通知和 coordinator 被重新调度的延迟。

每 tick 的协议成本更能说明 Worker 数增长的代价：

| 每 CORE tick | 8 Worker | 16 Worker |
| --- | ---: | ---: |
| dispatch | 4.64 us | 10.14 us |
| Worker 关键执行窗口 | 102.64 us | 102.38 us |
| barrier 残差 | 7.46 us | 10.96 us |
| commit | 2.36 us | 2.70 us |

原先约 5 秒的 `coordinator wait` 不能整体解释为“空等”。其中约 4.58 秒是最慢 Worker 正在推进
SM 的必要关键路径；真正能归入唤醒、错位和汇合的残差只有 0.33/0.49 秒。16W 的问题是没有
缩短必要关键路径，却提高了前后的固定协议成本。

## 4. 聚合 CPU 时间

scheduler 的同线程计时显示：

| 指标 | 8 Worker | 16 Worker | 变化 |
| --- | ---: | ---: | ---: |
| Worker active wall 总和 | 24.808 s | 39.416 s | +58.9% |
| Worker active CPU 总和 | 18.386 s | 24.254 s | +31.9% |
| Worker 关键 wall | 4.586 s | 4.574 s | -0.25% |

这说明 16W 使用了更多 CPU，但这些 CPU 没有转化为更短的关键路径。8W 时每个 Worker 顺序承担
两个 SM，可以用一次唤醒处理两个 owner task；16W 时每 tick 唤醒 16 个线程，每个线程只处理一个
SM，固定成本和共享缓存压力更高。

sampling period 4 的内部 CPU 归因如下。下层记录嵌套在上层中，表内各行不可相加：

| Worker 内阶段 | 8 Worker | 16 Worker | 变化 |
| --- | ---: | ---: | ---: |
| shader pipeline 总计 | 18.390 s | 24.813 s | +34.9% |
| execute | 15.733 s | 21.814 s | +38.7% |
| RT replay advance | 12.507 s | 16.198 s | +29.5% |
| node | 6.769 s | 7.552 s | +11.6% |
| node result commit | 5.448 s | 5.833 s | +7.1% |
| Private139 | 2.107 s | 4.677 s | +122.0% |
| RT replay consume | 2.166 s | 2.390 s | +10.3% |
| issue | 1.794 s | 2.105 s | +17.3% |

Private139 的增幅最异常，是下一轮 cache/false-sharing 定位的首要候选；当前数据只能证明它在
16W 下消耗更多 CPU，尚不能单凭计时断言具体原因为 false sharing。

共享 coordinator 阶段的 sampled CPU 在 8W/16W 间基本稳定：

| 共享阶段 | 8 Worker | 16 Worker |
| --- | ---: | ---: |
| core ingress | 0.649 s | 0.676 s |
| DRAM | 0.395 s | 0.399 s |
| L2 | 0.266 s | 0.270 s |
| ICNT transfer | 0.218 s | 0.218 s |
| ICNT reply | 0.054 s | 0.053 s |
| clock select | 0.017 s | 0.017 s |
| **以上合计** | **1.597 s** | **1.633 s** |

这些值证明共享层仍有约 1.6 CPU 秒的后续优化空间，但不能解释当前 8W 到 16W 的回退。

## 5. 整进程硬件计数器

| `perf stat` 指标 | 8 Worker | 16 Worker | 变化 |
| --- | ---: | ---: | ---: |
| task-clock | 26.165 s | 34.009 s | +30.0% |
| instructions | 162.637 B | 174.793 B | +7.5% |
| cycles | 118.615 B | 151.369 B | +27.6% |
| IPC | 1.371 | 1.155 | -15.8% |
| context switches | 1,224,549 | 1,915,795 | +56.5% |
| CPU migrations | 6,039 | 46,940 | +677.3% |

16W 的指令数只增加 7.5%，但 CPU cycles 增加 27.6%、IPC 下降 15.8%，同时 context switch 和
migration 大幅增加。这与短任务唤醒、调度和缓存/一致性停顿的解释一致。CPU migration 对单次
运行和系统负载敏感，只作为辅助信号。

## 6. 后续动作

下一步按以下顺序继续：

1. 保留 8 Worker 作为当前本机最合适的执行点；16 Worker 暂不作为默认实验配置。
2. 先降低每 tick 的全量 dispatch/join 次数。可行方案必须让 Worker 连续推进多个安全阶段，或
   使用持久 epoch 协议；不能跨过需要 ICNT/L2/DRAM 反馈的因果边界盲目批量执行多个模拟周期。
3. 用 cache-miss/共享 cache-line 剖析检查 Private139 在 16W 下翻倍的 CPU 成本，定位具体共享
   host 数据或 false sharing 后再修改布局。
4. 前两项完成后，再处理约 1.6 CPU 秒的 ICNT/L2/DRAM shared-layer 工作，并继续只对真正共享
   的请求做 coordinator 仲裁。

本轮新增的 scheduler active-window 和 simulation-loop wall 计时都由已有 profiler 环境变量控制，
默认关闭。关闭 profiler 的 owner-local 8W/16W 回归均保持 44,677 周期、图像哈希和 ICNT
stream 精确一致，日志中没有 profiler 记录。

机器可读记录见
[runtime attribution validation](host_multi_sm_runtime_attribution_validation_20260928.json)。
