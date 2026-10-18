# RTcore owner 空闲周期跳过与区间 PMU 实验（2026-09-30）

状态：`O(1) 查询前沿语义资格通过 / 净性能未达应用门槛 / 默认关闭 / producer 全量维护与多周期跳跃待实现`

Process mode：`heavy_l2_l3`。本实验修改 Simulator 的宿主执行调度与 PMU 记账方式，
不修改 RT ISA、ABI、功能结果、硬件延迟、资源容量或跨 SM 内存语义。对应材料仍是 RTcore
`docs/architecture/simulator/patch/proposal/rtcore-v05-event-frontier-host-scheduler-candidate-v0.1.md`
中的 review candidate，尚未获得架构接受，所有行为 gate 均默认关闭。

## 1. 目标与实现边界

`rt_unit::cycle()` 原来在每个 CORE tick 都进入完整 RTcore replay wrapper。wrapper 依次执行 base replay、
Private139、Root、Node/ResultCommit、Instance、Primitive、Complex、boundary/recovery、runtime writes 和
PMU finalize。许多周期没有任何 RTcore 状态变化，宿主仍执行函数分派、容器查询和固定数组扫描。

本轮保留了三层默认关闭的候选：

- `VULKAN_SIM_RTCORE_V05_IDLE_CYCLE_SKIP_CANDIDATE=1`：已经完全排空的 owner 跳过 replay wrapper；
- 再打开 `VULKAN_SIM_RTCORE_V05_ACTIVE_EVENT_FRONTIER_SKIP_CANDIDATE=1` 与
  `VULKAN_SIM_RTCORE_V05_EVENT_FRONTIER_SHADOW=1`：活跃 owner 在全 owner frontier 判定本周期没有
  ready、due 或外部 wake 时，也跳过 replay wrapper；这是历史全扫描行为 oracle；
- 改为 `VULKAN_SIM_RTCORE_V05_O1_EVENT_FRONTIER_CANDIDATE=1`：行为查询只读取 owner-local
  缓存、外部事件 generation、timing-driver mutation epoch、ready commit 和 sideband 状态，不再在
  `rt_unit::cycle()` 的查询点扫描全部活跃对象。`VULKAN_SIM_RTCORE_V05_O1_EVENT_FRONTIER_SHADOW=1`
  继续把同一查询与全扫描 oracle 做差分检查。

两个候选均继续逐周期执行 RT unit 外层和空 replay consumer，因此普通 LSU 压力、L1/LSU credit、
response FIFO、completion 和全局 CORE tick 不变。当前实现每次只绕过一个 owner 的一个 replay tick，
尚未直接把 modeled time 跳到下一事件。O(1) 行为查询已经实现，但服务完成后的 cache refresh 仍可能
扫描 owner-local 活跃对象；它是“常数时间查询 + 精确外部 producer 通知 + 必要时扫描刷新”，尚未达到
所有内部 producer 都直接维护 ready mask/最早到期点的最终形态。

## 2. whole-owner frontier 覆盖

frontier 在 replay wrapper 入口统一观察以下事件：

- ready ResultCommit、ready Node/Primitive/Instance target 和 Private139 address work；
- Node 内部最早到期点；
- Private139 active queues、ready targets 和四类 due queues；
- initial root publish、continuation resubmit、completion/scoreboard handoff；
- Primitive issue/capture/native-return、Instance/Primitive pipeline 与 Private139 reservation due；
- Complex reserved/issued/result-ready 状态；
- terminal boundary 新读请求或全部读返回；
- RT LSU sideband queue 与 private-shared offer。

base replay 还把 owner admission、private-shared、ACK、lane admission、memory issue/wake、unit wake、
ready issue、scoreboard 和 continuation 分别作为实际 progress 记录；Primitive 和 boundary/recovery 也
保留细分 progress，用于定位任何漏唤醒。

最终 shadow 对 633,328 次 owner 调用闭合分类，观测 114,200 个实际 owner-progress 周期，
`missed_owner_wakeup=0`。所有 base、Private139、Root、Node、Instance、Primitive、Complex、boundary、
runtime-write 分项以及更细的 miss-detail 均为 0。shadow 预测 290,961 次 replay 可跳（45.94%）；
RT unit 本地即时 wake 优先级更高，所以行为 gate 最终实际跳过 271,971 次。

## 3. 跳过周期的时间与 PMU 处理

跳过 replay wrapper 不等于冻结 owner-local 时间。两个 Private139 子模型即使没有业务事件也要求周期
连续：

- atomic SRAM 维护 `last_cycle`、每周期 fire histogram 和 observed-cycle 统计；
- address prefetch 维护 `last_cycle` 和寄存器占用周期统计。

active frontier 只在 address register 全空、且 atomic/Private139 没有本周期到期事件时允许 bypass。
跳过路径仍调用这两个子模型的无事件 step，只推进 cycle/counter 状态，不发请求、不返回数据、不改变
仲裁结果。若连续周期或模型状态不满足条件，候选 fail closed。

PMU 打开时，跳过路径执行该周期的 `begin_cycle`、Node/Instance/Primitive occupancy 观察和完整
`finalize`。已经完全排空的终态区间继续使用
`pmu_attribution::account_idle_interval(first_cycle, cycle_count, snapshot)`：时间积分、阻塞周期、
lifecycle/root-cause population 按 `delta_cycles` 累计，occupancy/capacity integral 乘区间长度，
high-water 只取最大值，issue/grant/return/completion 等离散事件不随时间复制。

单元测试比较 inactive、admission pending 和 live diagnostic 的 7 次逐周期 finalize 与一次 `delta=7`
区间记账，并覆盖零长度、周期回退和溢出。集成实验中，基线与 active gate 各产生 560 行
`RTCORE_V05_PMU_*`，排序后逐行完全一致。

## 4. 等价性资格结果

资格负载为 RayTracer WKND scene 1、shader 18、32×16、2 samples、16 SM、16 Worker、owner-local、
统一 Texture 路径。H=100 与 H=1 都保持：

- 44,677 cycles，493,056 instructions；
- ICNT 117,328 records，stream digest `0x629f96f70e9ac51d`，content digest
  `0xf6dfce5cdea4b445`；
- L2 accesses/misses/pending-hits/reservation-fails 为 `117328/38608/2261/3851`；
- DRAM reads/writes 为 `9104/0`；
- PPM SHA-256 为
  `04c521b4fb79611ed23c51a8c47664bf47d61bdbbf4ab710a270c8c3a455bf80`。

16-SM 同址 detailed global `atomicAdd` H=100 也保持 5,542 cycles、240 instructions、counter=16、
ticket permutation pass、ticket digest `0x14769caeea458ce3`、32 条 ICNT records、L2 `32/17/3/114`、
DRAM `1/0` 和一次 atomic completion fence。该负载没有 RTcore 工作，但 inactive RT units 可安全绕过
8,520 次 replay；atomic 的顺序、返回 ticket 和最终内存状态不变。

## 5. 实际跳过量

| 指标 | 数值 |
| --- | ---: |
| 总 replay 调用机会 | 633,328 |
| full replay calls | 361,357 |
| skipped replay calls | 271,971 |
| 实际跳过比例 | 42.9432% |
| active frontier queries | 278,979 |
| shadow predicted skip | 290,961 |
| terminal arm attempts / accepted | 320 / 16 |
| 未声明重新激活 | 0 |

predicted skip 与实际 skip 的差额来自 RT unit 本地即时 wake：pipe register、response FIFO、memory queue、
retire transaction 或 synthetic completion 一旦非空，本周期优先执行完整 wrapper，不使用 shadow 的
空闲预测。

## 6. 性能结果

先用同样开启全扫描 shadow 的 gate off/on 隔离 replay bypass 自身的收益：

| 模式 | 三次 wall（s） | 中位数（s） |
| --- | --- | ---: |
| shadow + behavior off | 9.0008 / 8.9416 / 8.9329 | 8.9416 |
| shadow + active bypass | 8.3001 / 8.4205 / 8.3050 | 8.3050 |
| 变化 | 7.78% / 5.83% / 7.03% | **缩短 7.12%（1.0766×）** |

这组对比证明：在 frontier 判定成本相同的条件下，绕过完整 replay wrapper 有稳定价值。但它不能作为
相对真实默认路径的净收益，因为默认路径不会执行全扫描 shadow。

随后做 6 次反向交错的“默认路径（shadow off）↔完整候选（shadow + active）”A/B：

| 模式 | 六次 wall（s） | 中位数（s） |
| --- | --- | ---: |
| 默认路径 | 8.0917 / 8.2260 / 8.3066 / 8.3698 / 8.0071 / 8.2183 | 8.2221 |
| 完整候选 | 8.1843 / 7.8006 / 7.7736 / 8.5246 / 8.3107 / 7.7563 | 7.9925 |
| 中位数变化 |  | **缩短 2.79%（1.0287×）** |

逐对变化为 `-1.14% / +5.17% / +6.42% / -1.85% / -3.79% / +5.62%`，只有 3/6 为正，且候选
标准差 0.327 s，高于默认路径的 0.134 s。净收益低于 3% 保留线并且不稳定，因此当前全扫描行为候选
不具备应用资格，继续默认关闭。

此前 fully-quiescent 终态切片只跳过 19,727/633,328（3.11%），稳定中位数从 8.7389 s 增至
8.8843 s（-1.66%），同样维持拒绝结论。当前 active-owner 扩展把实际 bypass 提高到 42.94%，而
同成本对比显示 replay bypass 本身可节省 7.12%；净收益被 full-scan frontier 吃掉。本结论是
O(1) 查询实现前的历史结果，后续结果见第 9 节。

## 7. Robot 与动态 Worker 接管

已有 Robot scene 10、shader 0、64×64、4 samples shadow 证据显示 197,628,226 次 owner 调用中旧前沿
预测 76.51% 空闲，owner calls 最忙/最闲相差 2.222×。本轮没有重新执行约 22 分钟的 Robot 行为 A/B；
应在 O(1) producer frontier 完成后再做一次更有代表性的重负载资格测试。

动态 Worker 接管仍是独立调度实验。它可能缓解 Robot owner 长尾，但会产生 cache-line 转移、NUMA
远端访问、调度同步和工作队列开销。后续应在窗口边界比较 static owner binding 与 dynamic takeover，
记录 wall、worker CPU、owner migrations、每次接管连续服务周期、context switches、CPU migrations、
cache misses 和 NUMA access；同一时刻一个 owner 只能由一个 Worker 服务，并设置最小任务粒度和
hysteresis。

## 8. 第一阶段后的计划（已执行）

1. 将当前全扫描 oracle 转为每个 producer 在入队、发射、返回、credit 释放和销毁时维护的 O(1)
   `ready_component_mask + next_due_cycle`；继续用本轮全扫描结果做 shadow 对照。
2. 在相同单周期 bypass 下先验证 producer frontier 仍为零漏唤醒并测量扫描成本消失后的收益。
3. 再实现真正的 multi-cycle owner-local jump，把 PMU、atomic SRAM、address prefetch 以及其他
   cycle-integral 状态按区间推进到最早事件，不能跨越外部 wake 或全局可见请求边界。
4. 用 WKND、Robot 和同址 atomic 重新完成 H=1/H=100、PMU、ICNT/L2/DRAM、图像与性能资格。

## 9. O(1) 查询前沿实现与差分资格

新的 owner-local cache 保存最近完成的 service cycle、当前 ready 位、最早内部到期周期、外部事件
generation 和 timing-driver mutation epoch。查询只有在 cache 有效、cycle 单调、generation/epoch 未变、
没有到期事件、ready ResultCommit 为空且 sideband 没有请求时才返回可跳过。functional resubmit、root
admit、terminal-state response 和 native resubmit producer 在状态提交后递增 owner-local generation；
timing driver 使用自身 mutation epoch 捕获内部状态变化。未知变化使条件失败并回到完整 service。

service 结束后，如果该周期没有 owner progress、上一 cache 没有 ready/到期项且 generation/epoch
不变，直接把 cache 携带到下一周期；否则扫描 owner-local 状态重建 cache。行为运行的 361,357 次完整
service 中，51,611 次使用 carry，309,746 次执行重建扫描。相对于旧行为路径每个 owner 调用都运行
full-scan oracle，扫描次数从 633,328 降到 309,746，减少 51.09%；查询点本身为常数时间。该设计仍
不是完全 producer-maintained，因为有 progress 的 service 通常需要一次刷新扫描。

最终 shadow 在真实查询点完成 278,979 次差分：O(1) 预测跳过 271,955 次，与 full-scan oracle 仅有
16 次分歧，全部为保守的 false wake；`oracle_false_skip=0`、`missed_owner_wakeup=0`。行为 gate 实际仍
跳过 271,971/633,328 次 replay，与旧 full-scan 行为候选相同，其中 252,244 次来自活跃 owner 前沿，
19,727 次来自终态 owner。

最终代码的 H=1/H=100、PMU 和 atomic 资格全部通过：两种 horizon 均保持第 4 节的 cycles、instructions、
PPM、ICNT、L2、DRAM；基线与候选各 560 行 PMU 摘要逐行相同；同址 atomic 保持 5,542 cycles、240
instructions、32 条 ICNT records 和一次 atomic completion fence。release build、`git diff --check`
与 `tests/rtcore_idle_interval/run.sh` 也通过。

6 组反向交错的真实默认路径与 O(1) 候选结果如下：

| 模式 | 六次 wall（s） | 中位数（s） | 标准差（s） |
| --- | --- | ---: | ---: |
| 默认路径 | 10.2013 / 10.1134 / 9.9161 / 9.6604 / 9.9849 / 9.6907 | 9.9505 | 0.2002 |
| O(1) 候选 | 9.8375 / 9.9268 / 9.5099 / 9.1326 / 9.1631 / 10.1366 | 9.6737 | 0.3801 |
| 中位数变化 |  | **缩短 2.78%（1.0286×）** |  |

逐对变化为 `+3.57% / +1.85% / +4.10% / +5.46% / +8.23% / -4.60%`，5/6 为正，成对降幅
中位数为 3.83%。相比旧全扫描候选的 3/6 正向，稳定性有所改善；但两组独立中位数的净改善仍只有
2.78%，低于既定 3% 保留线，且候选标准差更大。因此本实现保留为默认关闭的 review candidate 和下一
阶段脚手架，不获得应用或默认启用资格。

## 10. 下一步

1. 把剩余 refresh scan 中最常触发的内部状态改为 producer 直接更新 ready mask 与 next-due，避免每次
   有 progress 都重建整个 owner 前沿；用现有 full-scan shadow 保持 `false_skip=0`。
2. 对 refresh scan 和完整 RTcore service 重新做 host 时间归因，只有净收益稳定越过门槛后才执行约
   22 分钟的 Robot 行为 A/B。
3. 在当前单周期语义基础上实现 bounded multi-cycle owner-local jump；跳跃上界取最早内部到期、外部
   wake、全局可见请求和 atomic completion fence，并为 PMU、atomic SRAM、address prefetch 等状态做
   区间记账。

## 11. 组件级 refresh 实验与拒绝结论

按照第 10 节第 1 项，把 full-scan oracle 拆成 fast、Private139、boundary、owner-control、primitive、
instance、complex 和 node 八个缓存槽，并按本周期实际发生 progress 的组件增量刷新。shadow 首轮发现
218,485 次保守 false wake 全部来自 Node/Instance 路径同时消费 complex reservation 却没有刷新 complex
槽；补齐这两个跨组件依赖后，278,979 次查询恢复为 271,955 次预测跳过、0 次 false skip、16 次既有
timing-epoch 保守 false wake。

行为运行保持 PPM、44,677 cycles、493,056 instructions、117,328 次 L2/双向 ICNT、9,104 次 DRAM read
完全一致；full refresh 从 138,500 次降至 1,151 次，实际 bypass 仍为 271,971 owner-cycles。然而六组
反向交错计时没有形成净收益：默认中位数 7.7287 s，组件候选中位数 7.7003 s，独立中位数仅缩短
0.37%；逐对变化为 `-0.18% / -5.05% / -0.05% / +2.26% / -0.83% / +2.47%`，逐对中位数为
-0.11%，只有 2/6 为正。该实现增加约 600 行重复 observer 和 invalidation 维护，却没有越过 3% 保留线，
因此撤回代码，只保留实验记录。

## 12. bounded multi-cycle 实验与拒绝结论

下一候选不再压缩 refresh 的单次成本，而是合并连续空闲 owner-cycle：

1. O(1) frontier 返回从当前周期到最早内部 due 之前的安全 span，并设置有限的最大 span；due 周期本身
   必须执行完整 service。
2. span 期间每周期仍检查 RT unit 本地输入和 owner external-event generation；任一变化立即结束区间，
   先结算此前已经跳过的周期，再在当前周期执行完整 service。
3. PMU 在区间开始时冻结 diagnostic/resource occupancy 快照，在区间结束时按实际跳过周期数一次性累计；
   event counter 不乘周期数。
4. Private139 atomic SRAM 与 address-prefetch 增加只允许无可见事件区间使用的 fast-forward，保持
   `last_cycle`、atomic fire0 histogram 和 observed cycles 与逐周期 step 完全一致。
5. 候选保持 default-off；先用 shadow/行为、H=1/H=100、PMU、same-address atomic 做精确差分，再执行
   六组反向交错性能资格。任何跨越 due、外部 wake 或 atomic completion fence 的情况均 fail closed。

原型按上述计划实现并通过语义资格。H=100 行为运行仍为 44,677 cycles、493,056 instructions、
117,328 次 L2/双向 ICNT、9,104 次 DRAM read，PPM 摘要不变；H=1 结果也完全一致。单周期与多周期
候选各输出 560 行 `RTCORE_V05_PMU_*`，排序后逐项相同。Private139 atomic/address 的临时单元测试
验证了区间推进与逐周期 step 等价，并覆盖 due event、非空 address register、周期错误、溢出和失败不改
状态。

H=100 下，active frontier 查询从 278,979 次降到 29,479 次；2,744 个区间合并了 252,244 个 owner
空闲周期，352 次因本地输入或 generation/epoch 变化提前中断，最长区间 100 cycles。进程结束时会按实际
已经经历的最后周期结算未到期尾段。同址 global atomic 用例因此得到 96/96 区间提交、累计 8,520 个
跳过周期，同时保持 5,542 cycles、240 instructions、32 条 ICNT records、相同提交摘要、L2/DRAM 和
atomic completion fence。

但六组反向交错计时没有性能资格：

| 模式 | 六次 wall（s） | 中位数（s） |
| --- | --- | ---: |
| 单周期 O(1) frontier | 7.7582 / 7.3926 / 7.8394 / 7.6110 / 7.8692 / 7.4389 | 7.6846 |
| bounded multi-cycle | 7.7675 / 7.9441 / 7.7179 / 7.5727 / 7.8675 / 8.1350 | 7.8175 |
| 独立中位数变化 |  | **增加 1.73%** |

逐对变化为 `-0.12% / -7.46% / +1.55% / +0.50% / +0.02% / -9.36%`，逐对中位数为
`-0.05%`，仅 3/6 为正。原型只合并 replay 查询和区间记账；shader 仍逐周期调用 `rt_unit::cycle()`、
检查 reservation 并执行 consumer/本地维护，区间快照和提交又引入额外成本。因此代码已撤回，只保留
本实验记录。

## 13. 当前保留状态与下一步

blocked frontier carry 是本轮唯一保留的实现修正：当 service 没有 progress 且 generation 与 timing
epoch 都未变化时，即使旧 frontier 表示 ready 或 past-due，也可直接携带该阻塞结论，无需重复扫描。
行为路径 full refresh 从 309,746 次降到 138,500 次，其中 171,246 次为 blocked carry；等价性保持。
六组成对运行全部为正，独立中位数从 7.8190 s 降到 7.6849 s，缩短 1.71%，但仍低于 3% 门槛，
所以整个 O(1) frontier 候选继续 default-off，不获得生产启用资格。

下一项若继续事件驱动，应把边界提升到 RT unit 调用层：为每个 owner 维护明确的下一唤醒周期和本地输入
generation，使 Worker 在安全区间内不调用整个 `rt_unit::cycle()`，而不只是绕过其内部 replay wrapper。
这需要先列出 consumer、L0/L1、warp 接入、response FIFO、retire 和统计中哪些状态必须逐周期推进，形成
新的 default-off Simulator review candidate 后再实现。Robot 64×64×4 资格仍应等该候选在小场景稳定
超过 3% 后执行。
