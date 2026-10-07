# DRAM 内部事件驱动可行性实验（2026-10-07）

状态：观察实现、release build 与小场景资格通过；完整 Robot 观察结果待检查。过程模式 `l2_lite`，主 agent 串行执行。

## 目标与当前基线

用户同意先测 DRAM 的调用次数、实际命令次数、返回及等待区间，判断是否值得进行内部事件化。
工作树 `graphics-simulator-acceleration/vulkan-sim`，基线提交 `cf90c245`，实际模型代码
`d2fd75f7`；保留已验证的 Context480＋Private139、replay events=on、16 SM/16 Worker、H=100。
不使用 vendor 基线，不重新实现已否决的准备缓存、工作栈帧、逐 DRAM event barrier 或全局
reply-frontier rendezvous。观察实验不是性能行为候选，不改变任何硬件推进或默认配置。

旧 DRAM observation 中所有抽样 channel call 都被归为 queue/timing-visible work。
源码核实：`rwq` 的 FIFO 初始化及 `pop()` 会维持 CL 长度的 NULL 延迟占位，而旧
`host_profile_has_timing_work()` 首先检查 `!rwq->empty()`。因此该指标不能区分真实在途
数据与空占位；不得据此断言通道完全没有可合并的等待区间。原指标名称与历史数据不改写。

## 新观察的定义

观察完整 `memory_partition_unit::dram_cycle()`，保留真实调用顺序：旧返回交 L2 → DRAM
data beat / FR-FCFS / 命令 / 统计 / timer 递减 → L2 请求进入 latency queue → 到期请求进入 DRAM。

默认关闭的独立 `VULKAN_SIM_HOST_DRAM_EVENT_PROFILE`，独立文件由
`VULKAN_SIM_HOST_DRAM_EVENT_PROFILE_OUTPUT` 指定；启用时先检查可写，失败立即拒绝。
仅详细 DRAM 路径可用，不扩大 causal-window、Perfect memory 或 atomic 资格。

每个 channel 记录以下完整计数，不输出逐周期大日志：

1. 实际 partition/DRAM tick；L2→latency 接受；latency→DRAM 到达；FR-FCFS/FIFO 向 bank
   分配；ACT/PRE 与 RD/WR 发射；有效 data beat 返回；完整请求完成；DRAM→L2 返回排出。
2. 使用实际 RD/WR push 与非 NULL data pop 推导真实在途 beat 数；使用真实 DRAM ingress/
   完成推导 engine 请求数。NULL FIFO 占位不算请求，不依赖 `get_n_element()` 的历史空占位
   计数。所有数量只做观察，不参与模型决策。
3. 所有现有全局/bank/group timer 的 1→0 边界；递减本身不视为新的功能事件。
   新请求、资源释放、命令、beat/response、timer 到期都打断无事件区间。
4. 互斥 tick 分类：有事件；无事件且真实请求/latency/L2 队列/response 均空、timer 也空；
   无事件且只有余留 timer；无事件且仍有真实请求或外部队列等待。
   输出各类次数、连续区间数量/总长度/最大长度与 log2 histogram。
   这里的空闲只表示事务/计时条件；bank 可以仍保留打开的行，不等同于硬件 bank 已
   precharge、掉电，或原有 power/bank-active 统计为零。
5. 对整体 partition tick 做低频 thread-CPU 采样，按同一 tick 分类保存原始采样数及纳秒。
   采样相位按 channel 错开；零样本不当作零成本。观察与计时自身开销保留为限制。

这是一份原周期模型上的**事后事件密度统计**。连续无事件不等于已经证明可在线安全跳跃；
未来请求到达、L2 credit/ICNT 回压、FIFO 有效 beat 的 due、逐周期统计与竞争顺序必须另行
构建可预测边界。`max(区间长度−1,0)` 只用于给出理想减少调用数的上界，不是实际加速比。

## 字段分类和风险

H：原 DRAM 请求、bank/row、命令、timing、queue/credit、仲裁及模型统计不变；新增硬件
carrier/位宽为零。现有 timer 的 C++ `unsigned` 不自动定义硬件寄存器宽度，本轮不估 PPA。
O：channel-local 的计数、真实 request/beat 派生数量、event mask、连续区间及采样纳秒；
V：观察计数的闭合检查、输出 schema 与 gate 校验。派生状态不为模型提供 credit、时间或身份。
没有普通请求 generation/epoch/tag；memory 匹配接口不变。

主要风险为漏记 hook、空占位误分类、tick 首尾相位误解、dual-bus 同周期两条命令重复/遗漏、
writeback 无普通 reply 的完成遗漏、累积 kernel report 被截断，以及计时采样偏差。
所有新增写入限于观察对象；不能为了观察而 pop 队列、调用 scheduler 或 issue 命令。
观察 off 保留原周期实现；RTcore design/common 只读，无架构晋升。

## 实施、资格与停止条件

1. 实现实际事件的观察 hook 和独立分析器。对生产使用的区间/计数 helper 做有界 O0/O3/
   ASan+UBSan 验证：区间首尾、交替类别、最终区间、真实 beat/request 守恒、同 tick 多事件、
   NULL 占位、采样及缺失/重复/破坏计数的负向控制。
2. release build（CPU 136–159，最多 -j16）。冻结实际代码/库与固定 renderer/input/config。
   Robot16×16、1 spp：旧冻结基线库、新库 gate-off、新库 gate-on；完整比较 16-owner PMU/
   last-cycle、GPU cycles、图像、PTX/shader、ICNT stream/content digest、资源最终排空。
   不声称本轮新跑了 ICNT 完整字节 trace。非法 gate/output 做有界失败检查，禁用 core dump。
3. 小场景通过后，独立后台服务运行 Robot64×64、4 spp、16 SM/16W/H100，Context480＋Private139、
   detailed memory。复用 repaired isolated renderer；无自身并行 renderer/build；实际库映射和
   affinity 必须记录。最多 24 个选定 logical CPU，无 delegated quota 时明确只有 affinity。
   保留原 containment watcher/host-load 收集，但不安排 chat 监视或自动唤醒；用户提醒才检查。
4. 大场景模型 oracle：16676112 cycles；每 owner 398 PMU/last-cycle；模型 SHA
   `57476589c2cc813de666d5f1b7f669932b81bcabefcd8868f227a51bce7d7f10`；图像 SHA
   `190962c961775a60b8df36b92dc340562cfcff005c1200b4e09410c65cd9262f`；
   ICNT 17170267 records、stream `0xa4b96cbf177f1a41`、content `0x0d3d74ddc2e41c24`；
   PTX/reference 与当前固定输入一致。任何差异停止依赖本轮数据的行为改造。
5. 检查 observer closure：ticks 分类相加闭合；命令与原 n_act/n_pre/n_rd/n_wr/n_rd_L2_A/n_wr_WB
   一致；ingress=n_req；有效 beat 入/出与真实请求的最终未完成数一致；所有 hist 与区间数量/
   总长度闭合。明确 partition/DRAM clock ordinal 与 CORE 周期戳的不同单位。
6. 最终报告每 channel 与全局的事件密度、空占位比例、四类成本、区间分布与理想减少调用数。
   先判断充分条件/外部唤醒与统计积分工作是否值得单独设计。仅有低事件密度不授权实现跳跃，
   也不能把旧 158 秒 DRAM 预算乘任意比例当作已经测得的收益。
7. 观察实验完成后提交代码/文档/证据和 compact state；原历史 missing-offset validator 问题
   单独记录，新 append/checkpoint 另验。全局多 SM 任务不因这份观察完成而关闭。

后续行为候选若成立，另写时间前沿及统计积分方案，default-off；正式性能仍用六组交错
配对、至少 5/6 正向且配对墙钟收益中位数 ≥3%，不事后放宽或选择性删除负向结果。

原始 evidence 计划目录：`../tmp/dram-event-feasibility-20261007/`。

## 实现与复现入口

观察模块：`src/gpgpu-sim/host_dram_event_profile.{h,cc}`；原 DRAM/partition/FR-FCFS
路径只增加观察 hook。观察关闭时不分配对象、不读取 timer/额外队列、不采样 clock、不创建
输出文件；模型原有递减、queue push/pop、命令、请求状态戳与统计循环保留。

辅助验证使用真正的 `delayqueue.h`，而非仿制 FIFO：

```sh
python3 tests/host_dram_event_profile/run_checks.py --output /tmp/dram-observer-checks
python3 scripts/analyze_dram_events.py /path/to/dram-events.log --channels 12 --output /tmp/dram-analysis.json
```

有界验证涵盖 O0/O3、helper 的 ASan+UBSan、beat underflow 断言、启用/关闭/输出文件与
stdout fallback、累积多次报告只取最后一次，以及 11 个分析器破坏计数负向控制。
未做完整 Simulator 的 sanitizer 验证，不能由 helper 验证扩大宣称。

原始证据目录中的 `run.py` 使用原固定执行 sandbox 和 repaired isolated renderer；
`short_suite.py` 顺序执行三组模型对照及非法输出/不支持模型 gate；`qualify.py` 复用严格
fixed-input model / PMU / lifecycle / shader / ICNT / PTX 资格；`long_run.py` 只执行一次
完整观察并自动完成同一资格和计数闭合检查。自身不启动第二个 renderer 或 parallel build。
`observer-frozen.json` 冻结实际库、代码、执行/分析脚本；`source-audit.json` 核实旧基线
478 文件中，观察涉及的 6 个既有源码和 active library 以外的 **471 文件逐一未变**。

实际观察库 SHA256：`f04e1fcf08cf3e1520123124a2ce3a70012cf69810c3fd1eb25ef64de4d257f3`。
旧冻结基线库 SHA256：`45c9ae4ccebec70ea2291455ba23d2a30696453c03da2d69d4dbe8cc0d8f72f8`。
本轮没有调整 renderer/config、RTcore、队列/命令仲裁、时钟、atomic 或 causal window。

CPU 限制为 136–159 的 24 logical CPU；新服务也在启动前设置 affinity，runner 保留
对内部扩大 affinity 的 containment 修正记录。小场景记录的是 affinity 限制，没有宣称 quota。
完整后台服务核实当前用户 UID=1013 下的真实 service cgroup，`cpu.max` 可写；设置
`CPUQuota=2400%` 后核实 `cpu.max=2400000 100000`，具有 24 CPU 的硬聚合配额。
启动时的无 quota 检查误读了另一用户 UID=1000 的路径，已按实际服务路径纠正，不沿用
那份“无 delegated quota”判断。`service-startup.json` 保留实际 cgroup/affinity/quota。
host-load 原始数据保留用于解释 CPU 采样与墙钟，不从这一组诊断作 A/B 加速结论。

## 小场景结果与完整观察交接

`Robot16×16 / 1 spp` 的旧冻结基线、观察库 off、观察库 on 全部成功；三组 GPU cycles
均为 **725172**，模型 SHA 均为
`ae7cc60881862e2e8518ef12cd0722ff385b652d78c42fab0f261d2e9181c60f`；完整 16-owner
PMU/last-cycle、图像、shader、PTX、ICNT stream/content digest 和末态排空资格通过。
ICNT：188988 records / `0x99c79fef79fed89c` / `0x77b974548c991153`。
观察 off 不创建观察文件；非法输出与 simple-DRAM 配置均在启动阶段出现预期错误并退出，
core dump 禁用。release build 成功；已有项目编译警告保留，没有扩大为零 warning 声明。

on 组统计的 12 个通道累计 **22314072 partition ticks**；事件 tick **605539（2.714%）**、
quiet **16086706（72.092%）**、timer-only **133808（0.600%）**、live-wait
**5488019（24.594%）**。无有效 beat 的 NULL 占位 tick **21574004（96.683%）**。
请求 ingress/完成各 **62821**；RD **62774**、WR（含 WB）**119**、beat 返回 **62893**；
全部计数与模型原计数闭合，所有通道的 observer live-request 和 valid-beat 末态为零。
事后调用减少上界为 **21391851（95.867%）**，不是可实施的安全跳跃率或端到端收益。
这份小场景不能替代 Robot64×64×4 的统计，更不能据此推算完整场景的加速比。

本轮三组墙钟分别 133.676 / 128.602 / 133.002 秒，仅说明诊断成本范围。
没有多组性能对照、没有控制同时存在的其他 host workload，不将这些时间认定为增益或回归。
详细资格、helper checks、采样原始数及计数见
`dram_event_feasibility_smoke_qualification_20261007.json` 和原始 evidence 目录。

完整诊断入口：`../tmp/dram-event-feasibility-20261007/long_run.py`；服务名
`codex-dram-event-feasibility-20261007.service`。一份 Robot64×64 / 4 spp / 16 SM / 16 Worker /
H100 / Context480＋Private139 / replay events on 的详细内存仿真。服务按成功/失败写
`long-status.json`，完成时自动做模型与观察资格；聊天不安排轮询、自动监视或唤醒。
用户提醒后检查最终证据并补写完整结果与下一步设计结论。当前仍未实现 DRAM 跳跃，
全局 HOST-MULTI-SM 任务继续 running；RTcore architecture/design/common 没有变化。
