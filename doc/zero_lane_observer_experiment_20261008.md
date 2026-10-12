# 功耗关闭时的零值 lane 观察调用：热点与优化实验

状态：六组实验完成，2026-10-12 复核；功能一致，墙钟收益未过门槛，撤回运行时行为。
流程：main agent / l2_lite；不修改硬件模型、RTcore 合同、调度或默认路径。

## 选择依据与基线

前一轮 DRAM quiet 已通过六组 Robot 配对（wall 中位下降 9.720%），本轮所有实验
均启用该候选，不用早期 VulkanSim 基线。Simulator 起点 d07f0e43，库 SHA256
f07a4a29ae6294ca5eb5b48fbf92c4a2463625243883a0f6f5b3669998850344。
配置继续 Robot scene10/shader0，64×64、4spp，16SM/16Worker/H100，Context480+Private139，
replay event 路径、普通 detailed memory，power_simulation_enabled=0。

旧 native 画像的 sfu/int/sp/tensor active_lanes_in_pipeline 四个叶函数，分别为
3.2918/2.9869/2.9435/2.8280% 用户态 CPU cycle 权重，合计约12.05%。这是旧采样的
成本线索，不是当前基线 wall 加速预测。新基线与候选分别重新采样叶函数，不依赖失真的
大栈 DWARF 调用链。此前 power-off 优化04只省全局观察汇总，未省 execute 内这些调用。
结果提交大栈帧拆分和 preparation reuse 已被否决，本轮不重复。

## 变换与边界

原 execute 每个 CORE tick 对每个 FU 调用 active_lanes_in_pipeline。所有现有 FU 实现
调用公共 get_active_lanes_in_pipeline；该函数在功耗关闭时返回0，随后只对四类既有
lane 统计数组 +=0。这些数组不触发插入、通知、功能执行或仲裁。

候选在 core 构造时解析 gate，缓存“是否仍需调用”的不可变派生值：gate关闭或功耗开启
始终调用原函数；仅 gate开启且功耗关闭才省调用。FU cycle、发射、pipeline、结果总线、
RTcore advance/commit、计时、资源与其余统计全部保留。功耗配置是运行内不可变配置。
新 gate 为 VULKAN_SIM_HOST_ZERO_LANE_OBSERVER=off|on（缺失/空/0为off，1为on），
非法值启动时拒绝。没有每周期 getenv、额外扫描或计数；功耗开启仍走原观察函数。

新 core bool 是 M，复用已知配置而减少宿主调用；C++ bool 的存储不是硬件 carrier，
新增硬件字段/请求/tag/容量为0。lane数组仍是既有 O，资格结果是 V，均不成为功能依赖。

风险：遗漏某个FU特殊副作用、缓存可变配置、功耗开启时错误省观察、库/输入混用、
profiling污染性能。先核对全部派生实现和配置写点，再用真实仿真与原库比较。
不扩大 Perfect memory、Acquire/Release/mbarrier、其他存储配置或架构接受资格。

## 冻结验证与性能流程

1. Release构建，保存原库与新库、源/输入/脚本hash。确认原库与新库off小Robot精确一致；
   新库on小Robot精确一致。非法gate为有界预期失败。实际函数符号/调用覆盖审计记录到证据，
   功耗开启的原调用分支必须保留；若运行功耗测例，关闭不支持power的H100协议。
2. 同址 detailed global atomic H1/H100 的 off/on：counter/ticket、cycle、ICNT摘要、
   completion fence及DRAM事件/统计精确一致。保持既有非perfect const配置oracle6107cycle。
3. 新基线完整native与候选完整native均通过固定输入oracle：16676112cycle、
   16owner×398PMU、owner末周期、图像、shader/PTX统计、ICNT stream/content摘要、
   lifecycle和资源清空。采样单独诊断，不进入性能样本；若资格失败停止后续。
4. 六组新库off/on交错AB/BA，DRAM quiet始终on，所有profiler/check关闭；每次完整资格。
   收益门槛仍为至少5/6配对wall正向且中位下降≥3%，同时记录aggregate CPU、host load。
   不删除负样本；达不到则撤回候选行为，达到只保留default-off，不提升默认。
5. 独立串行service启动即限定CPU136–159与CPUQuota2400%，实际cpu.max验证，core=0。
   短测1800s/full3600s上界；失败停止依赖实验。遵守用户偏好，不主动监视后台、不设置自动唤醒；
   用户提醒时检查。证据位于 ../tmp/zero-lane-observer-20261008/。

本任务是已知无副作用的观察调用消除；不声称进一步改造 replay advance 事件驱动。

## 实现与有界预检查

shader.{cc,h} 仅增加一次性gate解析、core缓存bool、原虚调用的条件；构建通过。
候选库 SHA256 e419c1e98354cdf32d6d54aba3e9a9da812f80a9d33ed37c403aeb4b18fe34e6。
test-only interpose 记录并转发真实FU虚调用，不替代功能执行，也不加载到性能实验。
旧库、候选off/on、H1/H100、缺失/空/0/1别名与非法值共10项短测通过。
典型H100 off为四类各70304次、LDST/RT各17576次；on八类均为0；模型oracle不变。

额外的完整GPUWattch开启试跑在初始化阶段SIGSEGV，旧冻结库也复现，未进入FU观察。
原失败证据保留（preflight-attempt1-*、atomic-power-*）；功耗开启的运行兼容性未获得资格，
不把这次失败改记为通过。源代码与assembly保留power-on原调用条件；当前功能和性能资格
明确限定power=0。基线复现的一次短测仅有affinity、未在quota service内，不作性能证据。

## 第一次后台检查与恢复

2026-10-08 的首轮service于11:40:47启动、11:43:03退出。H1/H100 atomic与DRAM观察比较
通过；小Robot旧库基线为725172cycle，模型/16×398PMU/图像/PTX/ICNT/资源末态通过。
退出原因是runner错误读取上一轮 `smoke-on/dram-analysis.json`：该on测例未启用DRAM观察，
因此没有此文件。不是模型比较失败；完整native与六组性能均尚未开始。

对照改为有完整观察且已经合格的 `smoke-checked/dram-analysis.json`。保留首轮状态、runner、
manifest和quota证据为attempt1快照；新manifest只允许runner变更并补充实际对照文件hash，
Simulator/输入不变。原小Robot基线重新通过全部资格和DRAM事件比较，恢复时复用该运行，
不重复仿真。其余未完成测例按原顺序执行；不覆盖不完整或失败的仿真目录。

## 六组最终结果与撤回（2026-10-12 复核）

恢复后的串行任务于2026-10-08 13:37:07启动、17:29:13完成。10月12日检查时transient
service已卸载，没有本实验Renderer/runner残留；完整结果来自保存的状态与原始报告，
不把当前卸载unit的默认Result字段当作当时退出记录。

17份Robot报告从原始记录重新资格验证通过：三份小测、两份完整native、十二份性能运行。
完整模型仍为16676112cycle、16×398 owner PMU、原图像/PTX/ICNT摘要与清空资源。
H1/H100 atomic与DRAM观察一致；520个冻结路径在撤回前全部hash一致。

| 配对 | off wall秒 | on wall秒 | wall减少% | aggregate CPU减少% |
|---|---:|---:|---:|---:|
| 1 | 964.115 | 968.579 | -0.463 | 5.945 |
| 2 | 957.074 | 868.820 | 9.221 | 18.947 |
| 3 | 955.050 | 911.812 | 4.527 | 13.862 |
| 4 | 1047.706 | 1173.254 | -11.983 | 2.916 |
| 5 | 918.824 | 933.759 | -1.626 | 15.821 |
| 6 | 988.290 | 969.705 | 1.881 | 17.907 |

wall仅3/6正向，中位减少0.7088%；CPU六组都减少，中位14.8418%。没有通过预先冻结的
5/6正向且wall中位≥3%门槛。新native观察中的lane observer CPU cycle权重从11.655%降为0，
但CPU热点消失不等于端到端加速已获验证。性能组没有profiler、check或test interpose；
不删除第4组或其他负样本，不以CPU收益替代wall门槛。

按原计划移除gate解析、core缓存bool和条件调用，shader.cc/h精确恢复到DRAM quiet基线。
此前已确认的DRAM优化保留。候选patch与原source存到证据目录candidate-source，冻结
library、manifest、两次runner记录和所有实验数据保留；test-only interpose是历史计数夹具，
不进入运行时。活动source/library恢复后与原候选manifest有预期差异，撤回前hash审计单独保存。
机器可读结果见 zero_lane_observer_results_20261012.json。恢复release构建通过，活动库SHA256
3e3afbcac2a1c6216e9230190c6211cfc24ceaaa835a95dedae237faee5d4e1c。恢复小Robot通过725172cycle
及完整模型/PMU/PTX/图像/ICNT/资源资格；DRAM观察对照精确一致，quiet统计闭合。
该小测施加同一24CPU affinity与quota，耗时只作验证，不作为速度样本。

本轮没有采集off/on内部wall关键路径，因此不能证明波动由哪个Worker、共享阶段或外部负载
造成。后续window profiler归因应使用冻结候选库，仅解释现象，不推翻本轮性能否决或重新应用
该候选；不改调度、时序、模型或默认配置。
