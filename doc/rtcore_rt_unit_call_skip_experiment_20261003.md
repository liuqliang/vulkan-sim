# RTcore RT-unit 调用级事件推进实验

状态：实验完成；P1 shadow 保留；P2/P3 行为候选拒绝并撤回；默认路径不变。

日期：2026-10-03

## 1. 问题与目标

现有 O(1) owner frontier 能在 633,328 次 replay 调用机会中跳过 271,971 次 replay service，
但 `shader_core_ctx::execute()` 仍在每个 CORE tick 调用 `rt_unit::cycle()`。已拒绝的 bounded
multi-cycle 原型只合并 frontier 查询和 replay/PMU 记账，仍逐周期执行 RT unit 外层，最终比单周期
候选慢 1.73%。

本实验把优化边界上移到 RT unit 调用层。目标是在已有 owner frontier 判定 replay 本周期无事件后，
进一步证明本地输入、cache/response、retire、completion 和统计也无必须逐周期执行的动作，从而用一个
轻量记账路径替代完整 `rt_unit::cycle()`；后续只有在所有状态都能给出明确的下一唤醒周期时，才允许
Worker 在多个周期内完全省略该 RT unit 调用。

本候选不改变 RT ISA/ABI、访存顺序、L1/L2/ICNT/DRAM 语义或窗口 coordinator 协议。它是新的
Simulator 调度候选，保持 default-off，可回退到当前逐周期实现。

## 2. 基线与判定门槛

基线为提交 `679f0f46`：保留 blocked-frontier carry 的 O(1) owner frontier 候选。资格负载仍使用
RayTracer WKND scene 1、shader 18、32×16、2 samples、16 SM、16 Worker、H=100；H=1、PMU 和
16-SM 同址 detailed global atomic 用于精确差分。

行为候选必须同时满足：

- 模拟 cycles、instructions、PPM SHA-256 完全一致；
- ICNT record/stream/content digest、L2 分类和 DRAM read/write 完全一致；
- PMU 摘要排序后逐行一致；
- 同址 atomic 的 counter、ticket permutation/digest、completion fence 与内存层次摘要完全一致；
- shadow 中不存在 false skip、漏本地 wake 或跨过 completion/atomic fence；
- 六组反向交错 A/B 的独立中位数 wall 缩短至少 3%，且至少 5/6 对为正，才保留行为实现。

Profiler 只用于归因，不用于最终端到端性能结论。性能 A/B 关闭 profiler。

## 3. RT unit 每周期职责审计

| 阶段 | 当前动作 | 类别 | 调用级省略条件或替代动作 |
| --- | --- | --- | --- |
| dispatch/occupied | 读取 dispatch register，推进 occupied 位图 | 功能状态 | dispatch 为空；occupied 的时间推进必须证明不影响 `can_issue()`，或由轻量路径推进 |
| replay prepare/advance | multiwarp 采样、frontier 查询、replay service | 功能状态 + 观测 | 复用已资格化的 O(1) frontier；due 周期必须走完整路径 |
| replay consumer | RT request offer、普通 LSU 压力、front-end credit、PMU | 功能状态 + 时间积分 + 观测 | RT sideband/private offer 为空；功能仲裁可省略；credit/PMU/统计需轻量逐周期采样或区间记账 |
| ingress/retire | 接收新 warp、retire transaction | 功能状态 | dispatch、retire queue 为空 |
| legacy request state | intersection delay、coherence、legacy queues、AerialVision | 功能状态 + 时间积分 | 只允许 replay-backed warp；legacy TRACE_RAY、coherence、memory/store queue 均为空；统计按区间补齐 |
| response/writeback | response FIFO、L0/L1 ready response、L0 cache `cycle()` | 功能状态 | response FIFO 为空；L0 miss/ready/port 状态可证明 idle；共享 L1 的 RT-ready response 不得被跳过 |
| memory schedule | legacy warp scheduling；replay-backed warp stalled-cycle 统计 | 功能状态 + 时间积分 | legacy path inactive；active-lane stalled 统计按驻留 warp 和区间长度累计 |
| completion | synthetic/retire readiness、scoreboard writeback、warp release | 功能状态 | synthetic completion/retire 条目为空，或 owner frontier 明确覆盖下一完成点；scoreboard/operand-collector wake 不得跨越 |
| assertions/stats | warp count、cacheline count、RT total cycles | 时间积分 + 观测 | 保持结构不变量；cycle-integral 统计由轻量路径或区间提交精确累计 |

硬件功能信息与 Simulator 元数据分开处理：请求、response、cache port、warp release 和 scoreboard 是
功能状态；`rt_total_cycles`、per-lane stalled cycle、occupancy PMU 是时间积分；host profiler、
AerialVision 瞬时值和调试计数是观测元数据。不能为了保留纯观测扫描而继续执行整段功能路径，但也不能
在没有显式记账规则时静默丢弃统计。

## 4. 分阶段实验

### P0：阶段归因

在基线候选上打开 window-aware host profiler，记录所有 `rt_stage` 和 `replay_consume_stage`，求 16 个
owner 的 estimated CPU time 总和及阶段占比。该运行保持 H=100，仅用于定位 replay bypass 后的成本。

### P1：shadow 资格与理论上限

增加默认关闭、只计数不改行为的调用级 shadow。在 `replay_idle_cycle_skipped` 周期记录：

- `n_warps`、current-warp 数和 active lane 数；
- dispatch、response FIFO、legacy memory/store、retire、synthetic completion、pending write；
- legacy TRACE_RAY/coherence；
- L0 ready/MSHR/miss queue/port 状态；
- shared L1 next-ready 是否属于 RT；
- consumer 是否只有空 request 的统计/PMU工作；
- completion 是否存在本周期或下一周期可见的 wake。

shadow 输出各 guard 单独阻塞次数、累积可省略周期、连续区间数量/最大长度，并在完整路径执行后检查
该周期是否实际产生 dispatch、request、response、retire、release 或 cache progress。出现任何预测
可省略但实际有功能进展的周期即判失败。

### P2：单周期轻量路径

只有 P1 显示足够覆盖率后才实现。首版仍每周期进入 `rt_unit::cycle()`，但在 frontier 与本地 guard
通过后走轻量路径：推进必要的 `occupied` 状态，按精确规则累计 RT cycle/per-lane stalled/PMU/credit，
随后返回。L0 cache 只有在显式 idle predicate 为真时才能省略 `cycle()`。该阶段用于隔离“完整 RT
body 省略”的收益与正确性。

### P3：Worker 级区间省略

P2 稳定越过门槛后，为每个 RT unit 暴露 `next_wakeup_cycle` 与 local-input generation。Worker 的窗口
循环只在当前周期早于该 wake、generation 未变且外部 response/scoreboard 没有到达时省略 RT unit
调用；区间结束先提交所有 cycle-integral 统计，再执行 wake 周期。窗口 coordinator 仍只处理离开 SM
的 L2/ICNT 请求。

## 5. 停止条件

满足任一条件即撤回相应行为代码并保留实验记录：

- 需要扫描全部 replay/warp/cache 状态才能判断可跳，判断成本接近原路径；
- consumer credit 或 cache/scoreboard 状态无法构造精确 wake；
- H=1/H=100、PMU、atomic 任一差分不一致；
- 小负载六组 A/B 低于 3% 门槛；
- 只有 Robot 等单一负载有效，且无法给出基于模型状态的适用条件。

Robot scene 10、shader 0、64×64、4 samples 只在小负载通过后执行，用来检查长区间覆盖率、owner
不均衡和动态接管交互，不参与掩盖小负载上的固定开销。

## 6. 实验结果

### 6.1 P0：完整调用内的成本分布

在 H=100、16 SM/16 Worker 的资格负载上，window-aware profiler 得到 driver CPU 1.219 秒、
driver wall 5.897 秒。RT unit 占各 shader stage 估算 CPU 总和的 24.48%。RT unit 内部主要为：

- replay advance 77.14%；
- replay consume 16.98%；
- request state 1.42%；
- response/writeback 1.02%；
- completion 0.94%；
- replay prepare 0.91%；
- memory schedule 0.85%；
- ingress/retire 0.75%。

该分布说明 RT unit 总体仍是热点，但不能据此假定每次空闲调用都同样昂贵；后续 P2/P3 正好验证了
空闲调用只占很小的实际 CPU 成本。

### 6.2 P1：调用级 shadow

P1 只观测、不改变行为，结果如下：

- RT unit 调用 633,328 次；
- replay 空闲周期 271,971；
- 外层 body 可省略 265,203 次，占 replay 空闲周期 97.51%；
- 连续可省略区间 1,335 个，最长 2,596 cycle；
- 唯一实际阻塞项为 shared L1 的 RT-ready response，共 6,768 次；
- warp、pending write、coherence、L0、occupied 阻塞均为 0；
- 完整路径执行后的功能状态变化为 0。

因此“存在很长的无功能进展区间”已被证明；P1 shadow 继续保留为较大负载的诊断工具。

### 6.3 P2：单周期轻量 body

P2 在每个 cycle 仍进入 `rt_unit::cycle()`，只把已证明为空的后半段替换为轻量记账。H=1/H=100、
PPM、272 条 PMU 输出和同址 atomic 全部精确一致，共跳过 265,203 次 body。

六组反向交错 A/B 的结果为：

- off 中位数 7.7166 秒，on 中位数 7.6373 秒；
- 独立中位数缩短 1.03%；
- 配对变化为 -0.50%、-0.61%、+0.23%、+3.07%、+1.14%、+1.59%；
- 4/6 对为正，配对中位数为 +0.69%。

结果低于 3% 且未达到 5/6 为正，P2 行为代码已撤回。

### 6.4 P3：完整 RT unit 调用区间省略

P3 用 O(1) owner frontier 预留最多 100 cycle 的安全区间；本地 dispatch/response、L0/L1 RT-ready、
ready-commit、sideband、timing mutation 或 generation 变化都会提前结束区间。区间内不提前写未来状态，
结束时才一次提交 Private139 atomic/address 时间状态和 PMU 积分。

资格运行实际省略 241,894 次完整 `rt_unit::cycle()`，形成 2,889 个已提交区间，最长 100 cycle。
正确性结果为：

- H=1/H=100 均为 44,677 cycles、493,056 instructions；
- PPM SHA-256 均为 `04c521b4fb79611ed23c51a8c47664bf47d61bdbbf4ab710a270c8c3a455bf80`；
- 272 条 PMU 输出排序后逐行一致；
- 同址 atomic 为 5,542 cycles、240 instructions、L2 access/miss 32/17；
- atomic completion fence 为 1；ICNT records 为 32，digest 为 `0xec353b3619799cd5`，
  content digest 为 `0xece03b82d1b9b7f5`；ticket permutation 通过。

仅依赖外部 generation 的快速 guard 被单独否定：它漏掉未表现为 generation 变化的 ready-commit/
sideband 唤醒，使周期数变成 45,505。恢复完整 owner-frontier guard 后才重新精确，说明这些 gate 是功能
边界，不能删除。

六组反向交错 A/B 的最终结果为：

- off：9.6758、9.6680、9.7352、9.9758、10.4711、9.5075 秒；
- on：9.8601、9.8099、10.7248、9.5993、9.9092、9.4834 秒；
- 独立中位数 9.7055 → 9.8350 秒，即 -1.33%；
- 配对变化为 -1.90%、-1.47%、-10.17%、+3.78%、+5.37%、+0.25%；
- 3/6 对为正，配对中位数为 -0.61%。

P3 没有达到性能门槛，行为实现和 interval fast-forward API 均已撤回。P0 的 24.48% RT unit 占比主要
来自 active/due replay advance 与 request consumer；P1 中数量很大的 idle call 实际非常轻，省略它们
不足以抵消每周期 wake guard 与区间提交成本。

## 7. 结论与下一步

当前保留基线 O(1) frontier 和 P1 observation-only shadow，不启用 P2/P3。Robot 64×64、4 samples
不再作为本候选的资格补救，因为小负载已触发预先定义的停止条件；后续若运行 Robot，只能用于判断
负载形态，不能改变本结论。

下一轮应优化实际昂贵的 active/due 路径：先把 replay advance 的 full refresh、ready component service
和 consumer offer 分开归因，再选择能减少真实 active work 的数据结构或批处理边界。继续压缩已证明很轻
的空闲调用没有应用价值。
