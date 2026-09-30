# RTcore 事件前沿调度实验（2026-09-29）

状态：`实验完成 / 仅保留默认关闭 shadow / 行为优化拒绝`

Process mode：`heavy_l2_l3`。本实验触及 Simulator 的 RTcore 调度和时间边界。架构候选见
RTcore `docs/architecture/simulator/patch/proposal/rtcore-v05-event-frontier-host-scheduler-candidate-v0.1.md`；
该候选未获得架构接受，也没有进入默认或生产路径。

## 1. 问题和基线

基线为 Vulkan-Sim `8fd7fe84`。资格负载使用 16 SM、16 Worker、H=100、RayTracer scene 1、
shader 18、32×16、2 samples、Context480 + Private139 和统一 Texture 路径。已有 profiler 将
Worker 聚合 CPU 时间中的 19.172 s 归到 RTUnit，其中 replay advance 15.175 s、Node 7.685 s、
Node 内 ResultCommit 5.602 s；这些是嵌套采样，不能相加为 wall 时间。

问题是 `rt_unit::cycle()` 每个 CORE tick 都进入完整 RTcore replay。即使 Node pipeline 中只有未来
事件，或 Node/ResultCommit/Private139 完全没有可推进工作，仍会扫描固定数组和容器。本实验检查把
它改为事件驱动是否能产生足够大的端到端收益。

## 2. E0：只读 shadow

保留的默认关闭开关为：

```text
VULKAN_SIM_RTCORE_V05_EVENT_FRONTIER_SHADOW=1
```

资格条件是 Gen2、Context480 + Private139 address-prefetch 和已有 event-index candidate。shadow
不改变调度或状态机，只在 Node/ResultCommit 调用前预测本周期是否可能推进，并在调用后以旧路径的
真实 progress 校验。

Node timing driver 的 `observe_event_frontier()` 扫描 Node pipeline/result 固定数组并返回下一个
内部到期周期。ResultCommit 外部唤醒使用已有 ready-commit index；Node target 使用 ready count。
第一次 shadow 只覆盖这三类事件，得到 448 次 `missed_result_wakeup`。逐项归因表明 448 次全部来自
Private139 地址预取，而不是 Node 或 ResultCommit completion。

随后加入具名的 `address_work_wake` shadow oracle，检查：

- Ready 且具有 current target 的 RequestControl；
- 非空的 Private139 address-prefetch bank register；
- 已选择 candidate 或已返回地址的 bank-ready latch。

这部分有意使用完整扫描，只作为 shadow oracle，不进入正式性能路径。

最终 H=100 shadow 统计为：

| 指标 | 结果 |
| --- | ---: |
| calls | 633,328 |
| first | 16 |
| ready commit wake | 150,447 |
| address work wake | 544 |
| ready Node target wake | 3,719 |
| internal due | 3,288 |
| predicted skip | 475,314（75.05%） |
| Node progress | 41,101 |
| ResultCommit progress | 83,463 |
| address-prefetch progress | 63,038 |
| missed Node / ResultCommit / address wakeup | 0 / 0 / 0 |
| 最大未来到期距离 | 7 cycles |
| 分类闭合 | 633,328 / 633,328 |

## 3. 行为实验

### 3.1 Node-only gate

第一版只在 shadow 预测空闲时跳过 Node `service_cycle()`，ResultCommit 仍逐周期执行；通过
`account_idle_cycle()` 保持 Node service-cycle 时间统计。H=1、H=100 和同址 atomic oracle 均完全
一致，H=100 跳过 475,858 次 Node 调用。

三次 profiler-off 交错运行的 wall 中位数：

| 模式 | wall 中位数 |
| --- | ---: |
| gate off | 7.2675 s |
| Node-only gate | 7.2047 s |
| 改善 | 0.86% |

收益低于 3% 保留线，因此 Node-only 行为门被拒绝。

### 3.2 Node + ResultCommit gate

为避免用扫描实现行为门，实验版由 producer 维护 RequestControl Ready 数、Private139 活跃地址寄存器
数和 latch 占用数；空闲周期只推进 Node/地址模型的周期游标，并继续调用常数时间的 Private139
atomic SRAM `step()`，以保留同周期 bank/fire 语义。该版本未改变 modeled cycle、仲裁顺序或 atomic
completion fence。

等价性结果：

- H=100 和 H=1 都保持 44,677 cycles、493,056 instructions；
- ICNT 保持 117,328 records，stream/content digest 分别为
  `0x629f96f70e9ac51d` / `0xf6dfce5cdea4b445`；
- L2 保持 `117328/38608/2261/3851`，DRAM 保持 `9104/0`；
- PPM SHA-256 保持
  `04c521b4fb79611ed23c51a8c47664bf47d61bdbbf4ab710a270c8c3a455bf80`；
- 同址 `atomicAdd` 保持 5,542 cycles、240 instructions、counter 16、ticket permutation `[0,15]`、
  ticket digest `0x14769caeea458ce3`、相同 ICNT/L2/DRAM，并保留 1 次 atomic completion fence。

性能进行了两轮三次交错 A/B：

| 版本 | off 三次（s） | gate 三次（s） | 中位数改善 |
| --- | --- | --- | ---: |
| 完整 shadow accounting | 7.5485 / 7.2752 / 7.4621 | 7.4319 / 7.1327 / 7.2679 | 2.60% |
| 跳过周期不重复扫描 frontier | 7.5075 / 7.3526 / 7.2844 | 7.2934 / 7.2944 / 7.2005 | 0.80% |

两轮均低于 3%，且收益没有稳定跨版本复现。正式 producer reduction、idle-accounting 和行为 gate
均已从工作树移除；它们没有作为待合入优化保留。

## 4. 最终保留内容

保留内容只有默认关闭的 E0 shadow：

- `observe_event_frontier()` 的只读内部到期观察；
- ready commit、address work、ready target 和 internal due 的原因归类；
- Node、ResultCommit、address-prefetch 分项 progress 与漏唤醒计数；
- owner 和 aggregate 闭合输出。

关闭 shadow 时不执行这些扫描，也不改变正式状态或输出。最终清理后的 release build、
`git diff --check` 和 H=100 shadow oracle 均通过。

## 5. 结论和下一步

当前负载有约 75% 的 Node/ResultCommit 调用在语义上可以跳过，但在每个 CORE tick 上做常数时间
判定、周期记账和函数分派，只能减少不足 3% 的端到端 wall。这说明优化颗粒度仍然过细。

后续若继续做 RTcore 事件驱动，应直接验证更大的 owner-local 时间跳跃：以所有 RTcore 子组件的
最小 `next_due_cycle` 和外部 producer wakeup 为边界，一次跨过多个没有状态变化的 CORE tick，并对
service-cycle/occupancy/PMU 做区间记账。该方案必须先覆盖 Node 之外的 Instance、Primitive、Complex、
boundary/recovery 和 memory frontend；否则顶层仍逐周期进入 replay，无法获得数量级更大的收益。

2026-09-30 的 Robot scene 10、64×64、4 samples 负载敏感性验证仍得到 76.51% predicted skip、
最大 7-cycle 内部事件距离和零漏唤醒，细粒度行为 gate 的拒绝结论不变。该负载更突出的问题是
owner calls 的最忙/最闲比达到 2.22×，并呈现初始化、中段和长尾不同的 host 并行度。完整数据见
`rtcore_event_frontier_robot_validation_20260930.md` 和同名 JSON。
