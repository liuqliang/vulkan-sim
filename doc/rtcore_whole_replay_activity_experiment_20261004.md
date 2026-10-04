# 整体 replay advance：活动观测与事件依赖核查

状态：P0 活动观测切片及 WKND/Robot 诊断完成。P1 影子 dispatcher、
P2 行为切换尚未实现；本报告不宣称事件调度加速。

承接 [整体调度研究](rtcore_whole_replay_event_dispatch_research_20261004.md)。
基线为 `1c0951a3`，包含 `8448d088`、`822d1aab` 两项 owner-shard 并发修复。
过程模式 `heavy_l2_l3`；本切片只增加宿主观测，不修改硬件规则或架构 authority。

## 实现和统计边界

新增 `rtcore_replay_activity.h`，通过 `VULKAN_SIM_RTCORE_REPLAY_ACTIVITY_OUTPUT`
指定独立输出文件才启用。`VULKAN_SIM_RTCORE_REPLAY_ACTIVITY_PERIOD` 默认 256，
设为 1 时观察每次实际 advance 调用；计数和 CPU 时间使用同一个采样条件。
存储按 owner 隔离并按 cache line 对齐，Worker 仅写自己的统计，线程局部栈负责嵌套归属。
这是 O 类 Simulator 观测信息，无新增硬件 carrier、位宽、包字段、资源或同步协议。

入口覆盖 `rtcore_maybe_service_replay_cycle_from_rt_unit`，包括其 sideband bundle 处理。
分为 base、Private139、root、Node、统一 ResultCommit、address、Instance、Primitive、
Complex、boundary、runtime writes、sideband、PMU，以及外层 advance 残余，共 14 项。
只将 **exclusive CPU** 相加；Node 的 inclusive 时间含统一提交和地址处理，不能再重复加。
外层残余不等于空转，它含尚未细分的入口、调度、返回包等工作。

统计涵盖实际插桩循环迭代、流水/result slot 探查及时间资格、issue/capture/commit、
sink backpressure、ready 列表访问、新 completion、apply、reservation、退休、
Private139 fire/ACK/due 返回，以及部分 SRAM 阻塞原因。

口径限制：

- `loop_iterations` 是选定循环体执行次数，包含验证、查找和有效工作，不是独立事务数，
  也没有声称枚举了被调函数中的每个循环。
- `empty/future/eligible` 严格分割已插桩 slot 探查。`eligible` 仅表示时间上不再等待，
  不表示 operand、下游资源或仲裁条件满足；Complex 的该项还含尚未 issued 的活跃项。
- `captured` 在 Complex 对应从执行态成熟为 result-ready；不等价于下游已接受。
- `ready_visits` 是统一提交每次取得的 ready 列表长度之和；`no_grant` 仅覆盖进入 apply
  后没有 grant 的项，不覆盖所有仲裁失败者。
- 入口外触发的 ACK/ready 插入不计入 advance CPU 或活动计数。不能用这里的索引插入、
  删除数量作全局生命周期守恒证明。事件 dispatcher 必须另行接入这些外部 producer。
- 这些数据不能区分所有 named resource wait，也未记录完整连续不变区间、订阅扇出或
  事件队列维护成本。它们是后续 shadow 的观测要求，不是本轮已完成项。
- CPU 是观测运行中的 owner 聚合线程 CPU，包含观测开销，也包含可能在 coordinator
  fallback 中执行的 advance。它不是端到端 wall，不能除以进程 wall 得出可实现加速比。

报告在现有完成入口和 `atexit` 输出。正常渲染路径使用 `_Exit`，不能只依赖 `atexit`；
普通 CUDA 进程又可能在完成入口后继续初始化下一 kernel，因此完成入口更新累计快照，
不结束观测器生命周期。报告固定规模，不逐事件打印，也不由 Worker 写文件。

## 冻结和验证

原始目录：`../tmp/replay-activity-20261004/`（相对 Simulator 根目录）。
`frozen-final.json` 记录源文件、测试、解析器及动态库 SHA-256；正式结果以 `final-*`、
`atomic-final-*`、`robot-final` 命名。`wknd-on` 曾与 build 重叠，早期 `qual-*` 使用前一版
观测器，`robot-activity` 因 atomic 回归发现报告生命周期问题而提前停止，均排除正式结论。

验证命令和完整配置由 raw 中的 `run.py`、`atomic.py`、`qualify.py` 保存。
构建 `release`、`make -j16`；CPU affinity 136–159，仿真子线程每 0.5 秒检查。
Embree 会重置 affinity，因此不是硬 quota 隔离；主机有其他负载。本轮不做性能 A/B。

已通过：

- 独立 O0/O3、ASan+UBSan：跨翻译单元 TLS、嵌套计时、两个 owner 并发、开关关闭、
  非法 period/输出路径、重复 kernel 初始化与重复报告，及损坏报告拒绝。
- Helgrind：双 owner fixture 无报错；这是定向证据，不声称整机仿真 race-free。
- WKND：同一版二进制的 off、on/256、on/1、1Worker/H1、PMU off/on 六组，均为
  44,677 cycles、493,056 instructions，完整 117,328 行 ICNT 顺序及 PPM SHA 一致。
- 两组 PMU 运行的 312 行 RTCORE FINAL/SUMMARY 排序后逐字节一致。
- detailed atomic：开关两组均正常退出，5,542 cycles、240 instructions、counter=16、
  ticket permutation=pass，ticket digest 和 32 行 ICNT 一致。该测试无 RT 工作，验证的是
  共享边界和多 kernel 生命周期，不替代 RT 事务验证。
- 活动解析器核对每 owner 的样本分母、14 阶段计时闭合、slot 分类闭合及重复/缺失记录。

WKND 固定周期抽样出现明显事件别名：例如先期 256 周期采样将 Instance issue 外推为
约 1,281，period=1 的实际计数为 3,072。因此事件数量以下使用全量诊断，不把稀疏事件
的单次周期抽样外推当作可靠全局数量。CPU 同样受采样和观测开销影响。

## WKND 全量观测

32×16、2 spp、16 SM/16 Worker、H100、Context480+Private139，已有优化栈开启，
被否决的 Node prepare/wakeup 关闭。全量观测的 advance 聚合 CPU 为 22.010 秒。

| 互不重叠的阶段 | CPU 秒 | advance 内占比 |
|---|---:|---:|
| Private139 | 4.762 | 21.64% |
| Node 自身 | 4.075 | 18.51% |
| 统一 ResultCommit，不含 address | 3.213 | 14.60% |
| 外层 advance 残余 | 2.856 | 12.98% |
| address | 2.548 | 11.58% |
| Primitive | 0.969 | 4.40% |
| Complex | 0.951 | 4.32% |
| base | 0.800 | 3.64% |
| boundary | 0.757 | 3.44% |
| Instance | 0.620 | 2.82% |
| sideband、root、PMU、runtime writes | 0.459 | 2.08% |

统一提交的 ready 列表共访问 **1,703,148** 项，产生 **36,864** 个新 completion，
每个 completion 平均对应约 **46.2** 次 ready 访问。已有稀疏 apply 只执行 168,873 次，
所以不能再用“让 apply 稀疏化”描述下一项改进：这项机制本来就存在。
132,009 次 reservation 尝试中 98,729 次重试、33,280 次接受。重试约占 74.8%，
说明值得把下一目标的资源依赖纳入调度；它本身不证明所有失败尝试均可跳过。

Node 的 3,254,032 次已插桩 slot 探查中，2,873,145 次为空、180,711 次尚未到期，
另外 200,176 次时间资格满足。真实 issue/capture/commit 各 18,944 次，sink wait
162,288 次。Private139 write fire/ACK 各 30,208 次，due 返回 61,440 次。
这些指标分别记录不同阶段事件，不能跨项相加当作唯一事务总数。

## Robot 全量观测

scene=10、shader=0、64×64、4 spp、16 SM/16 Worker、H100、Context480+Private139。
模型参数与前次修复后的 Robot baseline 相同，差异仅为观测开关和输出路径。
正常退出，PPM SHA-256 为
`190962c961775a60b8df36b92dc340562cfcff005c1200b4e09410c65cd9262f`，与该 baseline 一致。
运行前后源文件及动态库 hash 一致。活动和 host profiler 的独立输出均成功解析并通过闭合检查。
详细数值见 [机器可读结果](rtcore_whole_replay_activity_experiment_20261004.json)。

本次 runner 端到端耗时 **1129.148 秒**，聚合子进程 CPU **6412.919 秒**。
这是全量观测运行，不与历史 profiler-off 的 928.659 秒直接计算优化增益或观测开销。

按 host profiler 的 wall 边界：

| 顺序/包含关系 | wall 秒 |
|---|---:|
| 仿真 driver loop | 1040.099 |
| 其中：窗口外的 fallback 等工作 | 2.744 |
| 其中：窗口 prephase | 303.839 |
| 其中：窗口 Worker scheduler（包含下列等待/提交） | 643.057 |
| 其中：窗口 owner commit | 0.195 |
| 其中：窗口 postphase | 89.620 |
| 其中：窗口 tail | 0.303 |

窗口总计 1037.355 秒；上表阶段之和与窗口总计间约 0.341 秒为观测边界残余。
runner 与 driver loop 之差约 89.049 秒，包含 driver 外的准备/结束及 runner 边界，
本轮未继续细分。
Worker scheduler 内 coordinator wait 为 615.152 秒，Worker critical wall 为 605.701 秒；
这两项互相重叠，不相加。scheduler commit 19.760 秒也已包含在 scheduler 中，
与单独的 window owner commit 0.195 秒不是同一层标签。

**整个 advance 的聚合 CPU 为 3243.760 秒**，互不重叠的内部组成如下：

| 阶段 | CPU 秒 | advance 内占比 |
|---|---:|---:|
| 外层 advance 残余 | 718.413 | 22.15% |
| address | 621.430 | 19.16% |
| Node 自身 | 588.720 | 18.15% |
| 统一 ResultCommit，不含 address | 395.924 | 12.21% |
| Private139 | 221.522 | 6.83% |
| boundary | 165.162 | 5.09% |
| base | 145.471 | 4.48% |
| Complex | 104.711 | 3.23% |
| Primitive | 90.135 | 2.78% |
| Instance | 86.256 | 2.66% |
| sideband | 32.663 | 1.01% |
| root | 31.954 | 0.99% |
| PMU | 21.105 | 0.65% |
| runtime writes | 20.295 | 0.63% |

Private139 + 统一提交 + address 合计 **38.19%**；加上 Node 自身为 **56.34%**。
这些是观测运行中的 CPU 归属，不是可省略工作比例，也不是 wall 加速上限。
外层残余仍有 22.15%，不能将其忽略、记为 idle，或声称所有 CPU 已定位到事务类型。

统一提交 ready 访问 **162,947,268** 项、新 completion **9,348,694** 个，平均约
**17.43** 次访问/新 completion；apply 为 **21,210,742** 次。
reservation 尝试 **11,862,048** 次，接受 **9,281,525** 次，重试 **2,580,523** 次，
重试率 **21.75%**。因此 Robot 仍存在重复访问，但不能套用 WKND 的 74.8% 重试比例。

Node 的 slot 探查 **1,659,462,712** 次，其中 **1,604,785,359** 次为空，
**35,621,205** 次尚未到期；issue/capture/commit 各 **4,748,744** 次。
Complex 的 slot 探查 **1,581,025,808** 次，其中 **1,520,874,939** 次为空。
它们说明活跃 owner 内还存在大量空 slot/未到期检查，但不能据此重新推广已否决的
组件空调用 gate；需要在同一事务事件链中维护真正可处理的集合，并实测维护成本。
address 的 32,182,362,992 次插桩循环迭代并非同样数量的独立请求。

owner 分布也不同于均匀 WKND：

| owner | advance 调用 | advance CPU 秒 | 新 completion |
|---|---:|---:|---:|
| 15 | 16,671,111 | 256.866 | 650,697 |
| 12 | 15,729,582 | 248.562 | 664,981 |
| 2 | 15,436,076 | 242.792 | 644,829 |
| 5（CPU 最少） | 7,501,078 | 135.536 | 461,906 |

最多/最少 owner 的累计 advance CPU 相差约 1.90 倍。它们不是每个窗口的临界时长，
不能把最大的累计 owner CPU 当成整个仿真的 Worker critical wall。

## P1 的 producer 接线清单

下面是源码核查后的候选接线位置，**尚未接线，不是完整性通过声明**。
同一事务必须贯穿全链路；不再只对 Node sink 增加一个早退条件。

| 原有权威状态变化 | 已核查位置 | 应通知的消费者/约束 |
|---|---|---|
| producer 接受并建立 result transaction | 各 producer 的 `rtcore_v05_index_result_commit_if_ready` 调用；`result_commit::try_accept` | 有 write 的进入 Private139 active-write；无 ACK 的直接进入完成集合。必须在 staged 状态提交成功后发通知 |
| Private139 write 发射 | `rtcore_v05_step_private139_live_service` 中 `issue_write` 成功、state=2、加入 `result_writes` due deque | 保留现有 due queue，不能每周期重复构建等待项，也不能另造重复 tag |
| Private139 最后一个 ACK | 同函数 `complete_due_write`、payload-service ACK；`result_commit::accept_ack` | 只有 required mask 满足才将 commit 置为可处理；部分 ACK 不应误报完成 |
| Context/PDS/shared ACK | 外部 response 路径中的 `rtcore_v05_index_ready_result_commit` 调用 | 必须通知 owner 的下一合法 phase；仅在 advance 内装钩子会漏掉这些入口 |
| completion 首次消费 | `rtcore_service_v05_ready_result_commits` 的 `take_completion` + `replace_after_commit` | 一次性 refresh/apply 与反复争抢下一 target 分离；改变 RequestControl 后通知 address/仲裁域 |
| 地址到期 | `private139_address_prefetch::step`，bank state 转 AddressReady | 用原 due cycle 唤醒，不提前读取数据；目前 step 要求周期连续，不能直接跳过 |
| address 寄存器/latch 释放或失效 | `grant_ready`、`transfer_ready`、`release_bank_ready_latch`、`step_bank_ready_latches` | 唤醒同 bank/target 的合法竞争集合；身份与 mutation 校验保留 |
| target slot 释放 | `fetch_target::pop_from_queue_position`（各 unit issue 路径调用） | 唤醒目标队列容量等待者；注意 slot 真正清空的位置在成功 pop，而不是只看 peek |
| unit/pipeline/result 容量或 II 变化 | Node/Instance/Primitive capture、commit、issue；Complex issued/result-ready/commit；Private139 input cancel | 需要分别接实际成功提交的位置。仅监测 target queue 空位不足以证明后续 reserve 成功 |
| 每周期带宽、RR/优先级和 age escape | scheduler-cycle reset、ready-age observe/accept、warp 优先级构造 | width/II 到期和年龄阈值是 timer 事件；winner 改变可影响整个竞争域，不能只唤醒某个输家 |
| 退休或合法取消 | 统一提交的 remove-ready 与 transactions.erase；owner/lane 释放、Private139 reservation cancel | 删除派生订阅和 timer，保持已有身份校验；不能保留将被销毁的 map iterator |

特别需要保留的实现事实：大量 helper 对 `staged_*` 副本进行尝试，失败后丢弃。
若在这些 helper 的中间操作直接向真实 dispatcher 发“资源释放”，会制造不存在的事件。
shadow 应在权威赋值/成功提交处发通知，或使用随 staged 操作一同提交/丢弃的有界事件缓冲。
该缓冲仅为 host 派生状态，不加入硬件请求。

P1 必须先检查实际 winner、接受/拒绝、到期与状态变化是否都被候选事件集合覆盖；
再检查漏通知、重复 enqueue、退休残留和队列界限。未闭合的 producer 保持逐周期 fallback。
P2 才能在保留原 phase 顺序、PMU 和窗口边界的条件下真正省略工作。

## 风险和当前决定

本轮通过的开关等价性仅证明观测补丁在已测配置不改变结果。Context192+Private352、
完整资源依赖闭合、连续不变区间积分以及全状态 Robot 等价性没有新增验证。
不改变默认硬件模型，不推广任何事件行为开关，也不将这轮 profile 当作加速实验。

下一项仍是全链路事件调度：优先闭合 result transaction → ACK → RequestControl READY →
address → target reservation 的 shadow，而非重跑已否决的 Node prepare/wakeup 微优化。
