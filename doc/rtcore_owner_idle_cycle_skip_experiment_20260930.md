# RTcore owner 空闲周期跳过与区间 PMU 实验（2026-09-30）

状态：`安全边界验证完成 / 终态切片无性能资格 / 活跃 owner 前沿待闭合 / 默认关闭`

Process mode：`heavy_l2_l3`。本实验修改 Simulator 的宿主执行调度与 PMU 记账方式，
不修改 RT ISA、ABI、功能结果、硬件延迟或资源容量。对应架构材料仍是 RTcore
`docs/architecture/simulator/patch/proposal/rtcore-v05-event-frontier-host-scheduler-candidate-v0.1.md`
中的 review candidate，尚未获得架构接受。

## 1. 目标与边界

当前 `rt_unit::cycle()` 在每个 CORE tick 进入一次完整 RTcore replay wrapper。wrapper 依次执行
base replay、Private139、Root、Node/ResultCommit、Instance、Primitive、Complex、boundary/recovery、
runtime writes 和 PMU finalize。许多周期没有任何 RTcore 状态变化，但宿主仍执行函数分派、容器查询和
固定数组扫描。

本轮首先建立以下保守切片：

- 只在 owner 已经执行过 RT 工作、RT unit 本地队列全部为空且 RTcore owner 的所有容器完全排空后
  跳过 replay wrapper；
- 仍执行 `rt_unit::cycle()` 和 replay consumer，以保留普通 LSU 压力、L1/LSU credit、response FIFO、
  completion 以及外层逐周期状态；
- owner 尚未开始工作时不跳过。实验表明初始化前的空周期仍会影响后续内部时间和仲裁状态；
- 一旦区间已经跳过至少一个周期，出现未声明的重新激活会 fail closed，而不是静默继续；
- gate 仅在 `VULKAN_SIM_RTCORE_V05_IDLE_CYCLE_SKIP_CANDIDATE=1` 时启用，默认路径完全不变。

这不是最终的活跃 owner next-event jump。当前行为切片只覆盖已经完全排空的 owner，用来验证区间
记账和外层边界。当前资格配置只运行一个 RT kernel；多 kernel 场景会在终态后的重新激活处明确失败，
尚未具备行为资格。

## 2. PMU 区间记账规则

新增 `pmu_attribution::account_idle_interval(first_cycle, cycle_count, snapshot)`。snapshot 只允许描述
整个区间内保持不变且没有 ready winner 的状态。

统计按语义分三类：

| 统计类型 | 区间处理 |
| --- | --- |
| `service_cycles`、no-ready、inactive、阻塞周期、diagnostic population | 加 `Δcycle`，population/权重按 `Δcycle` 缩放 |
| occupancy/capacity integral | 加 `occupancy × Δcycle` / `capacity × Δcycle` |
| high-water mark | 与区间 snapshot 取最大值一次 |
| issue、grant、return、completion 等事件计数 | 不因时间流逝而复制；空闲区间保持不变 |
| 周期游标 | 设为 `first_cycle + Δcycle - 1` |

下列情况直接拒绝区间记账：零长度、周期回退或溢出、PMU cycle 尚未关闭、occupancy 超过 capacity、
owner 未完全排空。未来活跃 owner 跳跃还必须证明每个组件的最早 due cycle 以及全部外部 producer wake；
在此之前不得把活跃状态当成常量 snapshot。

单元测试将 inactive、admission pending 和 live diagnostic 三类状态分别比较“7 次逐周期 finalize”与
“一次 `Δ=7` 区间记账”，同时覆盖非法参数、周期回退和溢出。集成实验打开 PMU 后，gate off/on
各产生 560 行 `RTCORE_V05_PMU_*`，逐行完全一致。

## 3. 被拒绝的第一版边界

第一版允许 owner 在尚未观察到 RT 工作时跳过 replay，并省略了部分外层 consumer 调用。虽然最终
图像和 instruction 数一致，但 H=100 的总周期从 44,677 变成 44,497，ICNT digest 与 L2 计数也发生
变化。重新执行 consumer 不能恢复差异，说明主要问题是初始化前 replay 时间被冻结。

因此第一版被拒绝。修正版只在 owner 完成工作并彻底排空后 arm，而且每个跳过周期仍执行空 consumer。

## 4. 等价性结果

资格负载为 RayTracer WKND scene 1、shader 18、32×16、2 samples、16 SM、16 Worker、owner-local、
统一 Texture 路径。H=100 与 H=1 均比较 gate off/on。

修正版 H=100 保持：

- 44,677 cycles，493,056 instructions；
- ICNT 117,328 records，stream digest `0x629f96f70e9ac51d`，content digest
  `0xf6dfce5cdea4b445`；
- L2 accesses/misses/pending-hits/reservation-fails 为 `117328/38608/2261/3851`；
- PPM SHA-256 为
  `04c521b4fb79611ed23c51a8c47664bf47d61bdbbf4ab710a270c8c3a455bf80`；
- PMU gate off/on 的 560 行摘要逐行一致；
- H=1 同样保持 cycles、instructions、ICNT、L2 和图像一致。

同址 detailed global atomic H=100 保持 5,542 cycles、240 instructions、32 条 ICNT commit records、
相同 ICNT digest、L2 `32/17/3/114`、DRAM reads/writes `1/0` 和 1 次 atomic completion fence。
该负载没有 RTcore replay 工作，所以安全 gate 跳过 0 个周期。

修正版统计为：

| 指标 | 数值 |
| --- | ---: |
| full replay calls | 613,601 |
| skipped replay calls | 19,727 |
| 总调用 | 633,328 |
| 跳过比例 | 3.1147% |
| arm attempts / accepted | 320 / 16 |
| 未声明重新激活 | 0 |

## 5. 性能判定

第一轮三次交错运行中，off 的一次 11.404 s 明显偏离其余样本，产生了表面上的 7.98% 改善，不能
作为资格结果。第二轮稳定交错结果为：

| 模式 | 三次 wall（s） | 中位数（s） |
| --- | --- | ---: |
| gate off | 8.8977 / 8.7389 / 8.7110 | 8.7389 |
| gate on | 8.9340 / 8.6876 / 8.8843 | 8.8843 |
| 变化 |  | **-1.66%** |

终态切片只省去 3.11% 的 replay wrapper，而且每个全局周期仍执行 RT unit 外层与 consumer，因此没有
端到端收益。按项目规则，它不具备应用资格，保持默认关闭，只作为活跃 owner 跳跃的验证脚手架。

## 6. owner 级 shadow 审计

旧 Node frontier 在 633,328 次调用中预测 475,314 次可跳，但它只覆盖 Node、ResultCommit 和
Private139 address-prefetch。新增 owner wrapper 审计把所有子模块的实际 progress 与同一预测比较，
得到：

| 指标 | 数值 |
| --- | ---: |
| owner progress cycles | 114,200 |
| 旧预测器漏掉的 owner wake cycles | 18,336 |
| base replay 漏报 | 3,161 |
| Private139 漏报 | 8,657 |
| Primitive 漏报 | 9,382 |
| Instance 漏报 | 67 |
| Complex 漏报 | 67 |
| Boundary/recovery 漏报 | 874 |
| Node / Root / runtime-write 漏报 | 0 / 0 / 0 |

分项会在同一周期重叠，不能相加成漏报总数。旧预测器剔除 18,336 个漏报周期后，最多仍有
456,978 次调用（总调用的 72.15%）是潜在空闲区间。这个比例说明 whole-owner 事件跳跃仍可能有价值，
但现有 Node frontier 不能直接成为行为 gate。

下一实现切片需要为 base replay、Private139、Primitive、Instance、Complex 和 boundary/recovery
分别登记 producer-maintained immediate-wake 与 next-due；owner frontier 取所有组件最早到期点。
shadow 必须达到 `missed_owner_wakeup=0`，才能启用活跃期行为 gate。正式路径不得为了决定是否跳过而
重复全量扫描容器。

## 7. 动态 Worker 接管另行验证

Robot 负载已经显示最忙/最闲 owner calls 相差 2.22×，因此窗口边界动态接管可能缓解长尾；但 owner
迁移会带来 cache-line 转移、NUMA 远端访问、调度同步和工作队列开销。该实验不得与事件跳跃混在一起。

后续以相同 Worker 数比较 static owner binding 与 dynamic takeover，至少记录 wall、worker CPU、
owner migrations、每次接管的连续服务周期、context switches、CPU migrations、cache misses 和 NUMA
访问。接管只允许发生在窗口边界，同一时刻一个 owner 只能由一个 Worker 服务，并设置最小任务粒度和
hysteresis；只有节省的 owner 长尾大于迁移成本时才保留。
