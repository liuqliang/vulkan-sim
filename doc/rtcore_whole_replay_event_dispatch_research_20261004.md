# 整体 replay advance 的事务事件调度研究

状态：源码研究完成，待实现的 Simulator 宿主调度方案；没有新行为代码或新性能结论。
后续实施记录见 [整体活动观测实验](rtcore_whole_replay_activity_experiment_20261004.md)；
观测补丁不等于 P1/P2 dispatcher 已完成，下面保留研究时的基线和路线。
基线：`de06e139`（源码与 `822d1aab` 一致，包含两项 owner-shard 并发修复）。
本轮过程：`exploration_only`；实施风险预分类为 `heavy_l2_l3`，默认关闭、可逆。
用户已明确要求回到整个 replay advance；scratch 清零与 Node prepare/wakeup 微调不再作为下一任务。

## 1. 目标、证据与边界

目标是减少每个 owner 内部对未发生变化事务的逐周期访问，而不改变模拟硬件的执行周期、
仲裁、容量、结果、PMU含义或SM间可见性。SM里一直有事务，不代表每个事务每周期都有工作。
该方案必须覆盖活跃 owner，不能只在整个 owner 或组件为空时省略一次函数调用。

最近一次 WKND baseline profile：Worker聚合CPU 20.195s，replay advance采样估计14.743s；
Node标签7.054s，其中统一result commit为4.785s、address为其嵌套的1.760s。
上一轮Node retry sink计时0.695s约占Worker CPU的3.44%，不代表整个advance。
上述是嵌套CPU口径，不能相加，也不是端到端wall比例。

Robot历史profile（2026-10-03，不是修复后新测）：replay advance约3256s，Node约1742s，
统一result commit约1369s，其中address约602s；process wall为966.689s，Worker critical
wall为485.942s。这只证明研究范围足够大，不证明其中多少能够省掉，更不能把CPU秒除以
process wall当作加速上限。最新Robot 928.66s是另一轮profiler-off基线，不能混用。

前序结论必须保留：

| 已试方法 | 已知限制 | 本研究的区别 |
|---|---|---|
| owner idle/frontier、区间跳过 | 仍有逐tick外层；维护前沿/统计成本；性能不合格 | 活跃owner中，仅变化事务进入处理集合 |
| 组件空闲gate | 空调用本身很轻；仍遍历活跃等待项 | 区分ready与blocked，不把所有live对象反复当候选 |
| Private139 due index | 已有四条到期队列；部分返回延迟仅1cycle | 复用现有队列，接上未闭合的资源与后续提交依赖 |
| prepare缓存/局部wakeup | 少进sink，但每周期仍扫描、排序与统一提交 | 改变谁被dispatch，而非只缩短某个callback |

不重跑已拒绝的空闲gate、排序/拷贝微调，也不在本任务并行化L2/DRAM/ICNT。
正式架构参照为RTcore Simulator profile及已有event-frontier review candidate；本地研究不
提升其为稳定合同，不改RTcore design/common。具体producer接线闭合后才启用任何行为gate。

## 2. 当前真实调用边界

`rt_unit::cycle()`在`shader.cc:25791`附近执行：

```text
每个SM的CORE tick
  replay prepare：本地输入、resident warp、多warp周期观察
  replay advance：rtcore_maybe_service_replay_cycle_from_rt_unit
    scheduler/PMU begin
    base tick：admission、shared ACK、memory issue/wake、unit wake、handoff
    Private139：write/read到期、ACK、target ready
    root publish
    Node：commit → capture → issue
      统一ResultCommit：address推进 → 收集完成 → 仲裁 → apply
    root fallback（启用bypass-bank-fallback时在此消费选择结果）
    Instance → Primitive → Complex
    terminal/publication、restore/recovery
    runtime write arbitration
    sideband输出、PMU finalize
  replay consume：将请求送入SM本地访存前端
  warp/response/retire等RT unit其余工作
```

精确入口：`vulkan_ray_tracing.cc:54090`的
`rtcore_service_replay_cycle_for_sm_with_identity_and_memory_unit`。
`node_result_commit`的profile标签实际包含通用的
`rtcore_service_v05_ready_result_commits`，不是仅Node结果写回。
因而不能把Node wrapper整体视为一个独立事件单元。

Node driver当前在同次service中先commit、再capture、再issue
（`rtcore_v05_node_timing_driver.cc:841`）。新dispatcher必须保留这个可见顺序。
本方案首版保留CORE tick、replay consume、L1/LSU和coordinator窗口；只对advance内部
选择性dispatch。省略整个SM或整个rt_unit调用是另外一个更大的边界，不混入首版。

## 3. 从live集合改为可执行集合

每个owner独立保存派生调度状态，权威事务仍在原来的owner存储中：

1. **到期集合**：流水结果、operand返回、unit initiation interval、bank下一可用周期、
   restore延迟、年龄阈值等已知时间事件。复用Private139已有due deque；不同延迟不能
   未经证明就合并为FIFO。优先利用固定容量slot/bitset，按需要使用有序队列，不为每项强制建heap。
2. **可执行集合**：新到期/新到达、具备竞争资格的事务。保留原仲裁key、带宽、端口与顺序。
3. **依赖等待集合**：明确挂在result slot、target queue、bank、unit或某个response/ACK上。
   资源或响应producer发生变化时通知相关仲裁域，不再每周期遍历全部blocked事务。

这里的“事件驱动”包含活跃周期：A正在执行，B等待memory response，C可发射时，只推进C；
A仅到期时进入capture，B仅在匹配response时进入wake。若每周期都有真正发射/返回，仍应
每周期执行这些工作，不能通过事件队列省掉真实硬件事件。

基线已有ready index和apply_candidates稀疏列表，并非所有地方都在全表扫描。
`rtcore_service_v05_ready_result_commits`仍每service复制并遍历ready index，而“completion ready”
不等于“下一target本周期可以接受”。应在这个区别上建立依赖，不重复发明已有索引。

## 4. 全链路唤醒图与实施切片

下表是源码定位后的设计责任表，不是“所有mutation callsite已接线”的声明。

| 消费者/状态 | 应由哪些事件驱动 | 定位与需要保持的行为 |
|---|---|---|
| admission/base replay | 新请求、owner/lane容量释放、shared ACK、memory返回、handoff | `rtcore_service_replay_tick_for_owner`；memory issue先于memory wake等内部顺序保留 |
| Node/Instance/Primitive计算 | target变ready、operand到期、unit II到期、pipeline/result slot释放 | 各timing driver；capture周期、issue width及有界结果容量不变 |
| Complex及恢复 | reservation/operand ready、前沿读到期、结果接收、恢复资源释放 | reservation生命周期不能靠“无progress”猜测 |
| Private139写回/读取 | write/operand提交、bank可用、四类due返回 | `rtcore_v05_step_private139_live_service`；保留到期周期相等检查，不能延迟收割 |
| 统一ResultCommit | 新completion、最后一个ACK、下游accept/credit、控制状态改变 | `rtcore_v05_index_result_commit_if_ready`与统一service；新完成的apply恰好一次 |
| address准备/target选择 | RequestControl进入READY、bank/latch释放、地址返回、优先级改变 | `rtcore_v05_prepare_private139_address_prefetch`；数据仍在原到期阶段读取 |
| terminal/continuation | 最后一个读返回、publication ACK、shader resubmit、scoreboard条件改变 | publication/retire不提前；空sideband不掩盖有待发送请求 |
| runtime writes/sideband | 入队、每cycle带宽恢复、前端credit变化 | 同周期init与runtime共享预算、bundle宽度、重试保留原语义 |

**第一个行为切片是完整的结果再发射链**：四类producer结果 → Private139 write/ACK →
统一commit → address → target admission/执行单元reservation。它横跨多个阶段，目的在于
让一个blocked事务离开整个反复尝试链，不能只在Node sink中加return。

随后把同一个dispatch协议接到Node/Instance/Primitive的issue/capture、Complex/recovery和
base admission/response。实施按可验证的链分段，观测范围从第一天就覆盖整个advance。
未迁移路径明确逐周期fallback，并计入成本；不得把“某个切片完成”称为“整个advance完成”。

## 5. 时间、阶段与仲裁约束

逻辑事件至少有`cycle + phase/subphase + existing object identity`。这决定何时可见；
同一资源上的胜者仍由旧仲裁规则选择，不能用heap出队顺序替代硬件仲裁。

- producer在本周期consumer阶段之前完成，才可能在本周期被consumer看到；已过的阶段
  通常等下一周期。必须逐边按当前代码核实，不自动循环到“没有事件”为止。
- Node的commit阶段已过后才capture的结果，不能倒回同周期commit；还要满足原
  `capture_cycle + return_restore_latency`条件。
- 同阶段内部原有循环可能在旧grant释放资源后再考虑后续项，必须保留当前循环语义；
  不能一律延期，也不能因再次唤醒获得第二份本周期issue预算。
- bank冲突或width耗尽需要在**下一可用周期**重新仲裁；不是所有等待都能睡到某个response。
- fewest-remaining等优先级随warp状态变化而变化，要唤醒受影响的整个竞争集合。
  age escape还需要`ready_since + threshold`的定时事件，即使期间没有资源释放。
- 仲裁失败者若只是本周期输给另一个winner，应保留ready并预约下次机会；只有证明
  具名条件不改变就不可能成功，才能进入blocked。多重阻塞必须采用重新检查/重新订阅
  或完整依赖集合，不能只唤醒最后登记的一项而丢失进展。
- 所有dispatcher及订阅表由该owner的Worker更新。外部返回沿现有有序输入路径通知，
  不增加worker共享map或新的每cycle coordinator往返。

## 6. 时间记账与PMU

跳过host调用不等于跳过模拟时间。目前address::step要求严格连续周期；atomic SRAM::step
还会结算上一周期fire histogram。这是明确的实现约束，不能直接改成接受任意大cycle。

实施要分别处理：

| 类别 | 区间处理 |
|---|---|
| 恒定占用/生命周期人口 | 在状态不变区间`[a,b)`累加`value × (b-a)` |
| 恒定阻塞原因 | 仅在完整依赖、仲裁条件不变时累计；任一变化先结算旧区间 |
| high-water | 记录真实状态变化时的max，不乘区间长度 |
| fire、issue、return、ACK、commit | 只在真实事件计数，不因跳跃复制 |
| ready age与阈值 | 保存进入时刻；阈值跨越是事件，直方图按区间分桶 |
| service_cycles等旧每调用计数 | 明确原模拟cycle含义并补计；与新host dispatch次数分开 |

旧`account_idle_interval`提供终态/特定不变快照的先例，不自动证明活跃blocked区间安全。
Q16归因的分母/取整、每bank fire0、残留未结算周期都要与逐cycle参考逐项核对。
若某类PMU目前只能逐cycle计算，首版保守执行该记账并单独测成本，不改变计数定义。
整个owner最后退出、窗口结束、异常/正常排空前均需结算已实际经历的区间；不得预计未来周期。

## 7. 字段合同

以下仅是host派生调度记录，不新增硬件包或资源。具体C++布局待实现时冻结，未估算硬件面积。

| 拟议字段 | 类型建议/分类 | 持有者与寿命 | 硬件承载 |
|---|---|---|---|
| `due_cycle`、`phase` | uint64_t、枚举，M | owner内事件；消费/取消后删除 | 模拟已有延迟；无新增同名硬件字段 |
| `ready_membership` | 固定容量bitset/slot集合，M | 权威对象存在期间，producer维护 | 原ready/valid的host索引；不增加credit |
| `wait_resource`、订阅成员 | 有界资源ID+已有对象key，M | 阻塞到唤醒/退休 | 原有资源依赖；不增加请求字段 |
| `last_accounted_cycle` | uint64_t，M/O | 每组件/owner统计区间 | host时间积分 |
| 失效token（若需要） | owner内token，M/V | 仅用于明确取消的host事件 | 不传入普通硬件请求；不替代真实memory tag |
| dispatch/skip/visit计数 | uint64_t，O | profiling运行 | 无功能消费者 |

禁止长期保存已释放map iterator；slot复用必须删除订阅并验证身份。
只可丢弃明确定义且合法取消的派生事件；找不到权威对象或真实返回tag不匹配仍报错，
不能把所有错误统称“stale”后吞掉。unknown producer或未覆盖配置走明确fallback。

## 8. 下一项可执行工作与验收

**P0：整体advance事务活动观测。**默认关闭、owner-local counters加抽样CPU，旧调度完全照常。
每个阶段记录：visited对象、真实状态转移、due等待、具名resource等待、仲裁失败、
新到达/返回/释放、订阅扇出、连续不变区间、estimated CPU。建立producer→consumer登记表，
列出每项依赖的创建/释放/取消函数；未闭合项显式标为unknown。
已有frontier shadow和active-result profiler复用，但不能只统计`progressed`布尔值。
reservation、顺序、失败原因或统计可能变化而函数仍返回false。

P0在WKND与Robot各做独立观察运行，报告所有阶段和长尾owner；profile-on不参与加速比。
输出必须能区分：活跃周期内的重复检查、真正计算/提交、现有索引成本和新事件维护成本。
不能再从“跳过多少次函数调用”推导节省多少wall。

**P1：只影子运行dispatcher。**producer维护候选事件集合，旧路径继续执行；在每个原phase
比较候选集合是否覆盖真实合法转移、是否选出同一winner、是否漏掉时序/资源变化。
同时监测订阅数、重复enqueue、孤立waiter、退休后残留、事件队列上界。
不依赖每个周期全图扫描重建前沿；全扫描仅作为shadow oracle。

**P2：结果再发射链行为版本。**默认off，先单Worker/H1，再16Worker/H100；未迁移组件保持
原路径。必须同时看到统一commit/address/Private139的访问工作减少，不能仅减少sink calls。

**P3：扩展所有advance阶段。**沿第4节矩阵迁移，保留单独stage回退开关；测量未迁移/PMU
fallback成本和event-density，高密度周期若事件维护更贵可使用预先确定且等价的批处理路径。
该路径不能以放宽精度换收益。所有完整性声明以覆盖矩阵闭合为准。

验证包含：

- directed：同周期前/后阶段唤醒、II/width、同bank竞争、旧grant释放、ACK乱序聚合、
  slot复用/取消、年龄阈值、外部response打断、排空、PMU区间拆分及溢出。
- shadow：不只检查PPM或progress，而是检查关键接受/阻塞、winner、到期、资源与统计。
- WKND：44677 cycles、493056 instructions、117328行完整ICNT、PPM，相关L2/DRAM及PMU一致。
- detailed atomic：5542 cycles、240 instructions、counter16、ticket/ICNT和completion fence一致。
  该用例没有RT工作，只能验证共享窗口边界，不能替代RT生命周期测试。
- Robot64×64/4spp：在源码/二进制冻结后做当前修复基线与候选的反向成对计时；图像一致。
  增加独立诊断运行验证资源/事件摘要；若stdout sink使这些证据不可见，须独立输出，不能把
  纯PPM计时臂说成全状态验证。Context192+Private352未覆盖前明确禁用候选/回退。
- 性能：同时报告整个advance CPU、关键owner wall、端到端wall和维护开销。WKND沿用6组
  至少5/6正向且中位缩短≥3%；Robot首对≥3%再反向确认。不同场景分开做适用性判断，
  WKND无收益不能单凭空调用比例推断Robot无收益，也不允许只选最好一次。

本轮只完成研究和任务重定向，未进行新的profile运行，未声明覆盖闭合、事件调度已实现或加速。

## 9. 可核查来源

- `src/gpgpu-sim/shader.cc`：rt_unit::cycle与advance/consume计时边界。
- `src/cuda-sim/vulkan_ray_tracing.cc`：外层服务、Private139 due/active队列、统一commit/address、
  ready-age优先级与scheduler cycle重置。
- `src/cuda-sim/rtcore_v05_node_timing_driver.cc`：commit/capture/issue与next_issue周期。
- `src/cuda-sim/rtcore_v05_private139_{atomic_sram,address_prefetch}.cc`：连续周期与到期处理。
- `src/cuda-sim/rtcore_v05_pmu_attribution.cc`：现有区间记账。
- [上轮重跑](rtcore_retry_wakeup_rerun_20261004.md)、
  [Robot历史归因](host_multi_sm_robot_runtime_attribution_20261003.md)、
  [owner idle实验](rtcore_owner_idle_cycle_skip_experiment_20260930.md)、
  [组件active/due实验](rtcore_active_due_replay_experiment_20261003.md)。
- RTcore：`docs/architecture/simulator/README.md`及
  `patch/proposal/rtcore-v05-event-frontier-host-scheduler-candidate-v0.1.md`，只读参考。
