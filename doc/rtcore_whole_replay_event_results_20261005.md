# 整体 replay advance 事件调度：最终实验结果（2026-10-05）

实现为默认关闭的候选，代码版本 `d30127de`，前序增量 `485b15c0`、`423cfea8`。真实对照为 `b5208737156b2ac9debd683336d69596ca31f312`，已包含此前多 SM / H=100 优化，不是原始 Vulkan-Sim。

本轮限定 Context480＋Private139 native Generation-2；Context192＋Shared352 保留原周期路径。CORE tick、阶段顺序、端口/带宽/仲裁、延迟、PMU 含义、ICNT 与 atomic 窗口协议不变。

## 正式计时

本地双路 AMD EPYC 9475F；16 SM、16 Worker、H=100，CPU affinity 136–159，GCC 13.3/CUDA 11.8 release。运行串行、没有并行编译。候选与真实基线的源码、库、配置冻结并逐轮核验 hash，记录实际映射库及主机负载。

| 场景 | 真基线 wall / CPU 秒 | 新版 off wall / CPU 秒 | 新版 on wall / CPU 秒 |
|---|---:|---:|---:|
| WKND（六次中位数） | 7.267 / 24.699 | 7.233 / 25.080 | 7.006 / 22.749 |
| Robot64×64 / 4spp（首对） | 969.004 / 5380.922 | 938.792 / 5511.255 | 915.385 / 5194.020 |

WKND on 相对 off 的配对中位收益：wall 3.12%，CPU 9.14%；6/6 组墙钟正向。
WKND on 相对 baseline 的配对中位收益：wall 2.81%，CPU 7.72%；6/6 组墙钟正向。

Robot on/off：wall 缩短 2.49%，CPU 减少 5.76%。on 相对真基线：wall 缩短 5.53%，CPU 减少 3.47%。这是单次真基线比较，不是统计显著性结论。

预设门槛为 WKND 六对至少 5/6 正向且中位≥3%；Robot 首对≥3%才反向复测。本次 Robot 首对未达3%，按原计划不做反向重复；不把较好的历史 P1 配对替换最终候选结果。候选不具备默认应用资格。

WKND scene1/shader18，32×16、2spp，正式六种排列顺序均保留 ICNT 跟踪以复核完整序列；Robot scene10/shader0，64×64、4spp，ICNT 跟踪和 stdout 日志关闭。两场景分别比较，不能把它们的 wall 构成视为相同。所有正式运行关闭 host/activity profiler；结束时的独立模型统计摘要开启。
新版 off 相对真基线：wall 变化 -3.12%，CPU 变化 +2.42%。两者方向相反，说明一次墙钟比较受到运行间波动影响；这不是新增索引维护成本的精确单独测量。

## 独立归因

以下另跑采样 profiler（period=256）。为各 owner CPU 时间的估计总和，不能当作墙钟，也不能与正式计时混用。advance inclusive 包含后续各项；分项使用 exclusive，避免 Node→result commit→address 嵌套重复计算。

| Robot advance 范围 | off CPU 秒（估计） | on CPU 秒（估计） | 缩短 |
|---|---:|---:|---:|
| advance 总计（独立 host 采样） | 3422.102 | 2909.928 | 14.97% |
| advance 总计（activity 外推，含观测成本） | 3828.742 | 3075.826 | 19.66% |
| advance 外层（exclusive） | 896.893 | 887.482 | 1.05% |
| base | 180.017 | 154.429 | 14.21% |
| private139 | 253.383 | 225.872 | 10.86% |
| root | 83.629 | 33.476 | 59.97% |
| node | 640.863 | 596.135 | 6.98% |
| result_commit | 492.230 | 471.503 | 4.21% |
| address | 662.230 | 256.899 | 61.21% |
| instance | 110.531 | 98.826 | 10.59% |
| primitive | 113.569 | 98.559 | 13.22% |
| complex | 190.108 | 89.806 | 52.76% |
| boundary | 117.364 | 75.978 | 35.26% |
| runtime_writes | 21.604 | 21.593 | 0.05% |
| sideband | 38.736 | 37.114 | 4.19% |
| pmu | 27.586 | 28.154 | -2.06% |

采样运行的墙钟与 Worker 统计如下。driver 包含 window，worker critical/CPU 属于 worker scheduler 的内部口径；各行不能整体相加。

| 诊断口径 | off 秒 | on 秒 |
|---|---:|---:|
| driver simulation_loop | 906.033 | 884.092 |
| window pre | 288.388 | 296.236 |
| window worker scheduler | 526.005 | 497.420 |
| window owner commit | 0.224 | 0.252 |
| window post | 88.186 | 86.967 |
| window tail | 0.290 | 0.298 |
| all-dispatch worker critical wall | 494.855 | 468.134 |
| all-dispatch worker aggregate CPU | 5020.540 | 4657.271 |

activity 与 host profiler 使用不同采样点；activity 在选中的周期内还执行逐访问计数和嵌套 clock_gettime，其外推时间包含观测成本。因此总 advance CPU 优先参考独立 host-profiler 估计，activity 分项用于趋势和访问次数；两者均单列，不合并成伪精确值。主性能判断使用 profiler-off 的墙钟与进程 CPU。分项差值还包含采样、CPU频率和缓存状态的影响，不能当作每项事件索引成本的独立消融。

## 收益与剩余成本

本次改变了到期事务、已知资源依赖、completion 和 address/root 的处理集合，而非仅优化 Node 某个 sink。独立 host 采样的整个 advance CPU 下降14.97%；Worker critical wall 下降5.40%，同时 pre/post 墙钟合计从376.574秒变为383.203秒。正式同版开关的端到端收益只有2.49%，低于预设门槛；真实基线单次对照虽有5.53%的墙钟收益，也不足以覆盖运行间波动和替代该门槛。

事件维护并非免费：新增 due_calendar 每个664 host bytes，metadata会随 staged state 拷贝；新版 off 与真基线的 CPU 差异约+2.42%，但单次比较不能把它全部归因给结构维护。当前 on 的主要残余成本仍包括 advance 周期外壳、Node 实际处理、统一 commit 和 Private139 实际访存/仲裁。表中分项是诊断趋势，不是独立消融。

Robot 相同采样周期里的循环访问数如下。循环包含实际工作、竞争和记账，不能把所有访问都算作可删除扫描；PMU及轻量依赖检查仍保留周期处理。

| 阶段 | off 采样访问数 | on 采样访问数 |
|---|---:|---:|
| node | 39,339,818 | 1,041,140 |
| instance | 3,818,680 | 460,463 |
| primitive | 10,576,918 | 156,439 |
| complex | 56,200,449 | 1,060,818 |
| address | 95,058,458 | 5,778,209 |
| root | 7,415,422 | 24,754 |
| private139 | 10,146,437 | 9,783,132 |
| result_commit | 8,534,325 | 6,907,904 |

Node、Instance、Primitive、Complex 的 future-check 采样值均降为0；这些未来事务由到期集合进入处理阶段。保留的周期外壳意味着这还不是整体 RTcore 的离散时间跳跃，也不能声称所有 blocked 对象完全不被轻量访问。

决定：保留可审查、可关闭的实验候选和证据，不合入 main 或生产默认路径。本轮限定主路径的候选改造与测试收尾；更大的周期外壳跳跃/区间统计或剩余真实处理成本优化属于后续任务，需要另立验证边界。

## 正确性和范围

- WKND shadow/on/off、1 Worker/H1、真实基线：44,677 cycles /493,056 instructions，117,328 条 ICNT 完整序列一致；312 条 RTCORE FINAL/SUMMARY 一致。
- 新版 off/shadow/on 的每 owner 399 个独立模型字段（398个 `pmu_` 字段＋`node_last_cycle`，不把owner身份算作PMU）一致；Robot off/on 也逐字段一致，图像一致。Robot 9,348,694 个 completion 登记、投递和退休各一次，所有新增集合排空。
- Robot 避免重复重试的记账次数：producer 3,894,769，frontier credit 160,604，target input credit 14,383,254；RequestControl 无变化周期直接记账 174,953,212 次。这些次数不是性能提升百分比。
- Complex/Private139 定向模型测试 shadow/on 各16项通过；mailbox/calendar/cancel/reuse/staged-copy 和 Node/Instance 同阶段唤醒、II/width、future duplicate-owner 等 O0/O3/ASan+UBSan 通过。
- detailed atomic：完整 host counter=16、ticket permutation 通过，32条ICNT及周期/指令相同；这是窗口回归，不是RT内部事件覆盖。第一次 final atomic 因 kernel-limit 提前退出的记录已由完整运行取代。
- Shared352 on/off 均禁用候选：44,282 cycles /401,920 instructions、图像及完整ICNT一致。

本次覆盖 completion、RequestControl/address、各计算组件到期、已知 credit/结果等待、Private139 prepared read、resident/root 与 terminal。bank/端口逐周期竞争与 PMU 仍执行；部分依赖的轻量检查仍逐周期发生。这是保留周期外壳的事务事件调度，不是整个 RTcore/SM 时钟跳跃。

非 READY completion、未知 sink 等待、非 elastic Primitive 及旧 compatibility continuation 保留显式回退；当前两场景不代表所有配置均已资格化。未跑 TSAN；多owner资格由现有 owner-exclusive 分片、staged-state审计及集成对照支持。没有修改同步语义、Perfect memory 或 RTcore 稳定 design/common。

## 原始证据

工作区 `tmp/whole-replay-events-20261004/`：`final-frozen.json`、`final-analysis.json`、`final-qualification.json`、`final-host-load.jsonl`、各运行目录的 `command.json` / `result.json` / `events.log`，以及 `final_performance.py`、`run.py`、`analyze_final.py`。

源码和实验路线见 [实施文档](rtcore_whole_replay_event_implementation_20261004.md)。最终数值摘要随本文保存为 `rtcore_whole_replay_event_results_20261005.json`。
