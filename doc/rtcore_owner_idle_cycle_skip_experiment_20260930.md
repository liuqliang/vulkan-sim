# RTcore owner 空闲周期跳过与区间 PMU 实验（2026-09-30）

状态：`活跃 owner 单周期 replay bypass 语义资格通过 / 净性能未达应用门槛 / 默认关闭 / O(1) producer frontier 待实现`

Process mode：`heavy_l2_l3`。本实验修改 Simulator 的宿主执行调度与 PMU 记账方式，
不修改 RT ISA、ABI、功能结果、硬件延迟、资源容量或跨 SM 内存语义。对应材料仍是 RTcore
`docs/architecture/simulator/patch/proposal/rtcore-v05-event-frontier-host-scheduler-candidate-v0.1.md`
中的 review candidate，尚未获得架构接受，所有行为 gate 均默认关闭。

## 1. 目标与实现边界

`rt_unit::cycle()` 原来在每个 CORE tick 都进入完整 RTcore replay wrapper。wrapper 依次执行 base replay、
Private139、Root、Node/ResultCommit、Instance、Primitive、Complex、boundary/recovery、runtime writes 和
PMU finalize。许多周期没有任何 RTcore 状态变化，宿主仍执行函数分派、容器查询和固定数组扫描。

本轮保留了两层默认关闭的候选：

- `VULKAN_SIM_RTCORE_V05_IDLE_CYCLE_SKIP_CANDIDATE=1`：已经完全排空的 owner 跳过 replay wrapper；
- 再打开 `VULKAN_SIM_RTCORE_V05_ACTIVE_EVENT_FRONTIER_SKIP_CANDIDATE=1` 与
  `VULKAN_SIM_RTCORE_V05_EVENT_FRONTIER_SHADOW=1`：活跃 owner 在全 owner frontier 判定本周期没有
  ready、due 或外部 wake 时，也跳过 replay wrapper。

两个候选均继续逐周期执行 RT unit 外层和空 replay consumer，因此普通 LSU 压力、L1/LSU credit、
response FIFO、completion 和全局 CORE tick 不变。当前实现每次只绕过一个 owner 的一个 replay tick，
尚未直接把 modeled time 跳到下一事件，也尚未实现 producer-maintained O(1) frontier。行为 gate 目前
复用全扫描 shadow oracle，适合验证收益与语义，不是生产实现。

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
同成本对比显示 replay bypass 本身可节省 7.12%；净收益被 full-scan frontier 吃掉。下一步应把相同
事件集合改为 producer-maintained O(1) ready mask 与 next-due，再重新做默认路径净 A/B。完成前不能
声称已获得可应用加速，也不声称已经实现真正的多周期事件跳跃。

## 7. Robot 与动态 Worker 接管

已有 Robot scene 10、shader 0、64×64、4 samples shadow 证据显示 197,628,226 次 owner 调用中旧前沿
预测 76.51% 空闲，owner calls 最忙/最闲相差 2.222×。本轮没有重新执行约 22 分钟的 Robot 行为 A/B；
应在 O(1) producer frontier 完成后再做一次更有代表性的重负载资格测试。

动态 Worker 接管仍是独立调度实验。它可能缓解 Robot owner 长尾，但会产生 cache-line 转移、NUMA
远端访问、调度同步和工作队列开销。后续应在窗口边界比较 static owner binding 与 dynamic takeover，
记录 wall、worker CPU、owner migrations、每次接管连续服务周期、context switches、CPU migrations、
cache misses 和 NUMA access；同一时刻一个 owner 只能由一个 Worker 服务，并设置最小任务粒度和
hysteresis。

## 8. 下一步

1. 将当前全扫描 oracle 转为每个 producer 在入队、发射、返回、credit 释放和销毁时维护的 O(1)
   `ready_component_mask + next_due_cycle`；继续用本轮全扫描结果做 shadow 对照。
2. 在相同单周期 bypass 下先验证 producer frontier 仍为零漏唤醒并测量扫描成本消失后的收益。
3. 再实现真正的 multi-cycle owner-local jump，把 PMU、atomic SRAM、address prefetch 以及其他
   cycle-integral 状态按区间推进到最早事件，不能跨越外部 wake 或全局可见请求边界。
4. 用 WKND、Robot 和同址 atomic 重新完成 H=1/H=100、PMU、ICNT/L2/DRAM、图像与性能资格。
