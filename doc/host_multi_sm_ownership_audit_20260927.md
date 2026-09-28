# 多 SM Host 并行共享状态审计（2026-09-27）

状态：P0/P1 审计和 P2 Worker bring-up 已闭合，Worker 数已扩展到 16。完整 SM pipeline body
进入 parallel phase，但扩展测试确认 RT replay 仍有生命周期相关的集中容器；当前 RT unit 和
handoff backend 暂由稳定 owner turn 串行保护，其他 function unit 继续并行。owner-local state
由其 Worker 修改；ICNT、共享统计和 CTA 退出采用 proposal/commit。尚未验证的跨 SM atomic、
同步语义和 perfect-memory 路径仍不属于当前正确性声明。

本文是 Vulkan-Sim 实施记录，不是 RTcore architecture authority。worker 上下文、排序键、
effect buffer 和摘要均为 Simulator 元数据；不增加硬件字段、端口、容量、credit 或延迟。

## 1. 当前串行边界

`gpgpu_sim::cycle()` 在 CORE 时钟域先按 cluster 顺序完成全部 `icnt_cycle()` ingress，随后再次
按 cluster 顺序调用 `simt_core_cluster::core_cycle()`。后者按 `m_core_sim_order` 逐个执行
`shader_core_ctx::cycle()`。因此 ingress 后天然存在一个可用的只读快照边界，但每个 SM 的
默认路径的 writeback、execute、issue、decode 和 fetch 仍按 cluster 串行。full-core candidate
打开时，这六个阶段进入同一个 Worker parallel phase；cluster loop 外的 memory/ICNT 时钟域
继续由 coordinator 串行推进。

首个 shadow 在每个 CORE tick 建立 `(cycle, cluster_order_rank, core_order_rank, sid)` 上下文，
并为 effect 分配 `local_sequence`。它保留实际调用和状态修改，只把观察到的 effect 放入当周期
buffer，在周期末验证旧顺序并累计摘要。

## 2. 首轮 ownership 清单

| 路径或状态 | 分类 | 当前结论 | P1 处理 |
| --- | --- | --- | --- |
| CORE ingress、memory reply、L2、DRAM、`icnt_transfer()` | coordinator-only | 都在 SM core loop 外执行 | 保持串行，形成周期快照 |
| pipeline register、scoreboard、warp、operand collector、per-core L1 | SM-local | 对象由一个 `shader_core_ctx` 拥有；完整 pipeline body 已在双 Worker 下运行 | owner worker 直接修改 |
| `shader_cycles[m_sid]` 等 per-SM array | SM-local storage / observation | 不同 SM 写不同元素，但底层 stats 对象共享 | 固定 owner 分片，结束时归并 |
| `n_rt_warps`、warp distribution 等 scalar stats | proposal | 多 SM 当前串行覆盖或累加共享 scalar | 记录 per-SM delta/样本，由 coordinator 归并 |
| `gpu_sim_insn` | coordinator commit | worker 按 task rank 累计 cache-line-aligned proposal；CORE tick 边界按旧 rank 归并 | 已完成 1/8/16 SM、两后端与 shadow 等价验证 |
| `gpu_sim_insn_last_update*` | coordinator commit | worker 记录每个 rank 的最后写入 SID；coordinator 按旧 rank 选择全局最后 SID，并以当前 CORE tick 写入周期 | 已完成迁移前 shadow 和迁移后严格等价验证 |
| RT `m_non_instruction_progress*` | coordinator commit | worker 按 rank 累计增量并记录最后 SID；deadlock 采样在 cluster loop 之后读取 | 已完成 proposal 守恒和 1/8/16 SM、两后端验证 |
| `icnt_has_buffer()` | owner-local snapshot-read | shader request input capacity 按 cluster/source 独占；逐周期镜像已精确重放 | tick snapshot 后由 owner 计算；竞争性 credit 另行仲裁 |
| `icnt_push()` 和 outgoing traffic stats | owner proposal / coordinator network import | source queue 可分片；BookSim 全局 flit/packet 与 in-flight map、network advance 仍共享 | worker 产出 per-source descriptor；网络推进前统一导入 |
| `mem_fetch` UID | identity-only | 非零唯一性和请求/响应对应属于语义；数值大小与分配全序不属于语义 | 默认关闭的 atomic + 双射扰动候选已在 Local-Xbar/BookSim/两存储后端通过 |
| shader continuation pending/suspended CCS | SM-local storage | 所有运行时访问都由 key 的 `owner_hw_sid` 选择 owner；已改为固定 per-SM shard | 已完成串行等价验证；未来每个 shard 只允许其 owner worker 写 |
| RTcore 活跃 owner-keyed state | SM-local shard / mixed | live operation、result commit、pause frontier、submit UID 和 warp completion 等已有部分 owner shard；扩展到 4 Worker 时仍发现 handoff/private backing 以及 RT cycle 内其他集中 lifecycle map | 始终可寻址行在 coordinator 阶段预建；其余表须用固定 owner shard 和显式 active 状态替代集中 map |
| RTcore conservation、lifecycle、PMU 和 compact log | coordinator-only / observation | 含全局守恒计数、遍历和输出 | worker 只产生日志/计数记录，按旧顺序归并 |
| functional memory、publication registry | stable-owner shared effect | 当前资格路径在 full-core gate 下受锁保护，`func_exec_inst()` 按稳定 owner rank执行 | 保持确定仲裁；跨 SM atomic/同步测例另行建立合同 |
| instruction fetch/data `mem_fetch` 对象 | mixed | L1 状态可为 SM-local，UID、ICNT 和部分语义表为共享 | 对象可在 worker 构造，离开 SM 前必须完成 UID/共享 effect 仲裁 |
| `perfect_memory_interface` response FIFO | unresolved | 与普通 ICNT 路径不同，首个 shadow 未覆盖 | 单独建立 response proposal；不静默回退到并发写 |
| CTA admission、cache flush/invalidate、device launch | coordinator-only | 在当前 core loop 之后或外部执行 | 初版保持串行 |
| host profiler | observation | per-SM counter 可分片，report 和 generation 为全局 | worker-local 累计，barrier 外归并 |

未解决路径不得静默进入 parallel body。已经证明为 owner-local、identity-only 或交换归并的
区域可以并发；会影响共享可见性或资源竞争的子操作必须经过 stable-owner、proposal/commit 或
明确的共享子系统仲裁。

## 3. Observe-only shadow 实现

默认关闭 gate 为 `VULKAN_SIM_HOST_MULTI_SM_SHADOW_CANDIDATE=1`。gate 关闭时不打开 tick、
不创建 effect buffer 内容，也不输出 shadow summary。gate 打开时当前覆盖六类 effect：

1. ICNT buffer-full 查询；
2. ICNT request push；
3. `mem_fetch` UID 分配；
4. `gpu_sim_insn` instruction delta；
5. `gpu_sim_insn` instruction last-update；
6. RT non-instruction progress。

独立 shadow 模式仍先执行旧代码。shadow buffer 不拥有 `mem_fetch`，不改变对象生命周期，也不
参与任何 accept/reject 决定。与 worker 同开时，instruction delta 同时进入 worker proposal 和
shadow oracle，用于交叉核对 proposal 数量；摘要继续使用完整排序键和 payload。

16-SM qualification 使用同一构建
`98ba775ca0221eb45ad8244df7f93f5739f27d34a1cfa6ede56e2caf617e7ac6`。一次 gate-off 和
两次 gate-on 都得到 43,248 周期、相同图像、159,232 条相同关键事件、197 项相同普通统计及
完全一致的资源终态。两次 gate-on 都得到：

| shadow 指标 | 结果 |
| --- | ---: |
| SM task | 691,672 |
| effect | 511,056 |
| ICNT full / push | 123,472 / 123,472 |
| `mem_fetch` UID | 244,976 |
| instruction delta | 19,136 |
| 单周期 buffer 高水位 | 112 |
| context / order error | 0 / 0 |
| digest | `0x47f0d0109b2cb6ab` |

本轮 gate-off wall 为 22.14 秒，两次 gate-on 为 21.69/22.06 秒。单次短跑的主机噪声已经
大于可见差异，因此这些时间只证明观察路径没有数量级开销，不用于宣称加速或零成本，也不进入
默认路径。机器可读结果见
[shadow validation](host_multi_sm_shadow_validation_20260927.json)。

## 4. 第一组 owner shard

shader continuation dispatcher 原先把 pending entry 和 suspended owner stack 分别存入两张全局
`std::map`。审计确认它们的所有查询、插入和删除都带 `(owner_hw_sid, warp_id)`，没有跨 SM
查询。现在初始化阶段按 shader 数量建立固定 vector，每个元素拥有本 SM 的 pending/suspended
map 及高水位；运行时先用 `owner_hw_sid` 选 shard，再保留原 key、容量、生命周期和调用顺序。
vector 在模拟开始前定长，运行阶段不 resize；最终高水位仍按所有 shard 的最大值归并。

验证同时比较旧构建 `98ba775ca0221eb45ad8244df7f93f5739f27d34a1cfa6ede56e2caf617e7ac6`
和分片后构建 `65845c1c0bd7dc4ce3c6bddd12c99503b88afbfa26c273681022a41250a06cc3`。
旧串行、新串行和两次新 shadow 运行都得到 43,248 周期、相同图像、关键事件、普通统计、PMU
及资源终态。四组 continuation/dispatcher 路径各覆盖 51,430 条事件，完整顺序摘要均为
`c22f77d06f82b2932e27b9483a3591c35bc5240abb744c66185347f4c4331a01`；其中 enqueue、
call-frame launch/return、resident entry/return 各 112 次，生命周期数量闭合。两次 shadow
仍有 511,056 个 effect、零 context/order error 和相同 digest。

这是 ownership 重构，不是性能候选；当前仍由同一个宿主线程串行执行，因此不从本轮 wall time
推导加速。机器可读结果和可重复检查见
[CCS owner-shard validation](host_multi_sm_ccs_owner_shard_validation_20260927.json) 与
[`validate_owner_shard.py`](../scripts/host_multi_sm/validate_owner_shard.py)。

## 5. P2 worker 与 effect 迁移

### 5.1 首个真实 worker bring-up

默认关闭的 `VULKAN_SIM_HOST_MULTI_SM_PARALLEL_CANDIDATE=1` 现在会建立 persistent worker
pool；`VULKAN_SIM_HOST_MULTI_SM_WORKERS` 指定 1--256 个 worker，缺省为 2。候选当前只支持
每 cluster 一个 SM，且 worker 数不能超过 cluster 数。每个 CORE tick 仍按稳定 rank 生成
cluster task，worker 以 round-robin 固定拥有 rank；全局 `next_rank` turn 覆盖整个 task body，
因此真正执行 `core_cycle()` 的是 worker thread，但任意时刻仍只有一个 task body 运行。
进程退出时 pool 会唤醒并 join 全部线程；worker 内异常会回传主线程。

资格构建 SHA-256 为
`5bb6a1f32c8ff59bd66d992109130dd6f11dc8e8c0b1d5761ae3b27fdaaf04e3`。验证覆盖：

| 配置 | serial / worker 周期 | worker task 分布 | 结果 |
| --- | ---: | ---: | --- |
| 1 SM，Context480 + Private139 | 233,238 / 233,238 | 233,238 | 完全一致 |
| 8 SM，Context480 + Private139 | 49,100 / 49,100 | 196,400 / 196,400 | 完全一致 |
| 16 SM，Context480 + Private139 | 43,248 / 43,248 | 345,984 / 345,984 | 两次 worker 重复一致 |
| 16 SM，Context192 + Private352 | 43,913 / 43,913 | 351,304 / 351,304 | 完全一致 |

全部对照的图像、关键语义、51,430 条 dispatcher 路径的完整顺序摘要和资源终态一致；task
守恒、worker 分布与 turn 顺序检查均通过。worker 与 shadow 同开时仍观察到 511,056 个 effect、
digest `0x47f0d0109b2cb6ab`、零 context/order error。机器可读证据见
[ordered worker validation](host_multi_sm_ordered_workers_validation_20260927.json)；检查器见
[`validate_ordered_workers.py`](../scripts/host_multi_sm/validate_ordered_workers.py)。

这一步证明了线程创建、固定 owner、调度 generation、异常传播和退出 join 的实现边界，不证明
多 SM 已经并行。summary 明确报告 `mode=ordered_turn` 和 `parallel_task_bodies=0`。最终 16-SM
Context480 + Private139 资格运行的 serial wall 为 27.89 秒，两次 worker wall 为 27.25/24.44
秒；由于完整 task body 仍串行且短跑波动明显，这些 wall time 不构成加速证据。当前模式不进入
默认路径。

### 5.2 第一种 coordinator commit：`gpu_sim_insn`

`warp_inst_complete()` 在 candidate 关闭时继续直接增加 `gpu_sim_insn`。candidate 打开时，它把
`(sid, active_count)` 累积到当前 task rank 独占的 proposal 槽；槽在 tick 开始前定长、按 cache
line 对齐，worker 运行时不 resize，也不需要共享原子增量。全部 cluster task 完成后，coordinator
按 rank 顺序求和，再一次性增加 `gpu_sim_insn`。源码审计确认该 scalar 在 cluster loop 内没有
读取者；终止条件、deadlock、功耗和统计均在 tick 边界之后读取，因此延迟归并不改变当前 tick
的调度或停止决定。

最终构建 SHA-256 为
`acdf353218f75ef79d3881494e3dbb128b7fed2f348410ce079c136753121e3c`。完整资格矩阵保持
1/8/16 SM 的 233,238 / 49,100 / 43,248 周期，以及 Context192 + Private352 的 43,913 周期；
所有 serial/worker A/B 的图像、159,232 条关键事件、197 项普通统计、51,430 条 dispatcher
事件全序和资源终态一致。主 16-SM 运行及重复运行都得到：

| instruction commit 指标 | 结果 |
| --- | ---: |
| proposal | 19,136 |
| active-lane instruction delta | 549,888 |
| 含 proposal 的 commit tick | 5,544 |
| proposal context error | 0 |
| worker task | 345,984 / 345,984 |

worker+shadow 联合运行仍得到 511,056 个 effect 和 digest
`0x47f0d0109b2cb6ab`；worker proposal 数 19,136 与 shadow 的 instruction-delta effect 数完全
一致。机器可读结果见
[instruction commit validation](host_multi_sm_instruction_commit_validation_20260927.json)。这一步
只移除了一个共享 scalar 的 worker 直写；全局 turn 仍覆盖完整 task body，故
`parallel_task_bodies=0`，不作为性能收益。

### 5.3 共享观测状态的 coordinator commit

第二批迁移覆盖 `gpu_sim_insn_last_update_sid/cycle` 和 RT
`m_non_instruction_progress` 及其 last-update SID/cycle。两组状态都只在 cluster loop 之后被
deadlock/诊断逻辑读取。candidate 关闭时仍由 worker 路径直接写旧状态；candidate 打开时，
每个 task rank 在自己的 cache-line-aligned proposal 中累计次数和最后 SID，coordinator 在全部
task 完成后按旧 rank 归并，并把 last-update cycle 设为当前 `gpu_sim_cycle`。因此同一 tick 内
的多个更新仍得到旧顺序下最后一个 SID，而所有计数增量均被保留。

迁移前先扩展 observe-only shadow。两次参考运行均得到 641,648 个 effect，其中 instruction
last-update 为 15,920 个、non-instruction progress 为 114,672 个，buffer 高水位为 144，digest
均为 `0xc6f62b96266f62c0`，context/order error 为 0。最终构建 SHA-256 为
`aac4f29873d30a4f8b290aa72b1d8284686532e22a097a91d4207cc1688bb164`。主 16-SM worker
运行报告：

| observation commit 指标 | 结果 |
| --- | ---: |
| instruction last-update proposal / commit tick | 15,920 / 4,630 |
| non-instruction proposal / delta | 114,672 / 114,672 |
| non-instruction commit tick | 13,707 |
| proposal context / order error | 0 / 0 |

worker+shadow 的 641,648 个 effect、各类型数量和 digest 与迁移前 shadow 逐项一致。1/8/16 SM、
Context480 + Private139、Context192 + Private352、16-SM 重复运行的周期、图像、159,232 条
关键事件、197 项普通统计、51,430 条 dispatcher 事件全序和资源终态也全部一致。机器可读
证据见 [observation shadow validation](host_multi_sm_observation_shadow_validation_20260927.json)
和 [observation commit validation](host_multi_sm_observation_commit_validation_20260927.json)。
独立 1,000 tick 压力测试产生 16,000 个 task 和三类各 16,000 个 proposal，归并值及最后 SID
逐 tick 正确；Helgrind 没有报告 possible data race，其非零退出只来自 C++ condition-variable
notify 不持锁的 dubious 警告。完整 task body 仍由全局 turn 串行，故不把 wall time 当作加速。

### 5.4 ICNT/UID 串行 coordinator 镜像

shadow 现在在每个 CORE tick 的 cluster loop 前后读取各 ICNT 输入口的剩余容量。tick 内部，
镜像按旧 SM 顺序检查每次 `icnt_has_buffer()` 结果，并按每次 `icnt_push()` 扣减镜像容量；tick
结束时把镜像余量与真实网络再次比较。Local-Xbar 以每个 packet 一个 unit 计量，BookSim 以
`ceil(packet_size / flit_size)` 计量。只读 snapshot API 不调用 `HasBuffer()`，所以不会增加
Local-Xbar 的 full counter，也不改变网络状态。UID 镜像同时检查 `mem_fetch` 的全局编号连续性。

最终构建 SHA-256 为
`edcbbf08bb627a59cc7ade12186a828f9ce6e5930dc42f8865c2735d551d87d0`。三组 gate-off/on/on
验证均保持图像、关键语义、统计和资源终态一致：

| 配置 | 周期 | ICNT query / push | `mem_fetch` UID | mirror / UID error | shadow digest |
| --- | ---: | ---: | ---: | ---: | ---: |
| Local-Xbar，Context480 + Private139 | 43,248 | 123,472 / 123,472 | 244,976 | 0 / 0 | `0xc6f62b96266f62c0` |
| Local-Xbar，Context192 + Private352 | 43,913 | 59,216 / 59,216 | 422,688 | 0 / 0 | `0x6e8076ca7e76e155` |
| BookSim，Context480 + Private139 | 44,633 | 123,472 / 123,472 | 244,976 | 0 / 0 | `0x281ce8a3603adf12` |

这里的 mirror error 同时要求每个容量决定正确、每次 push 不下溢且 tick 末真实/镜像余量相同。
主配置的 worker+shadow 联合运行也保持全部计数和 digest 一致。机器可读证据见
[Local-Xbar primary validation](host_multi_sm_icnt_uid_mirror_validation_20260927.json)、
[Local-Xbar alternate-storage validation](host_multi_sm_icnt_uid_mirror_shared_validation_20260927.json)
和 [BookSim validation](host_multi_sm_icnt_uid_mirror_booksim_validation_20260927.json)。镜像构建的
gate-off 路径也与上一提交的 gate-off 路径逐项一致，见
[serial regression validation](host_multi_sm_icnt_uid_mirror_serial_regression_20260927.json)。

本切片证明 coordinator 能从 tick 起始快照重放容量判断和注入占用。后续因果审计进一步证明
UID 数值顺序可以放宽：默认关闭的 atomic + 双射候选让主配置 244,976 个 UID 出现 151,403 次
相邻下降，仍保持模拟周期、图像、关键语义、统计与资源终态；另一存储后端和 BookSim 也通过。
详见 [因果等价审计](host_multi_sm_causal_equivalence_audit_20260927.md) 和
[机器可读验证](host_multi_sm_causal_uid_validation_20260927.json)。因此 UID 不再需要
coordinator accept/resume；真正需要暂停或仲裁的只剩会改变 stall、共享状态或网络竞争的动作。

### 5.5 ICNT descriptor 与 UID owner shard

默认关闭的 `VULKAN_SIM_HOST_MULTI_SM_ICNT_DESCRIPTORS_CANDIDATE=1` 依赖已有 worker candidate。
每个 CORE tick 开始时，coordinator 为每个 cluster/source 读取一次 input free-unit snapshot；
worker 只在本 source 的 proposal 中检查并预留容量，按本地调用顺序生成
`(source, destination, mem_fetch*, packet_size)` descriptor。所有 cluster task 返回后，coordinator
按稳定 source rank、再按 source-local sequence 调用 `icnt_push()`。提交发生在下一次
`icnt_transfer()` / network `Advance()` 之前；BookSim 的全局 packet/flit/in-flight 状态仍只有
coordinator 修改。

同一 gate 下，两个被当前负载实际覆盖的 UID-keyed RT LSU 容器也已按 `owner_hw_sid` 改为初始化
时定长的 16 个 shard：pending-memory transaction 和配套 read-payload 表。请求创建、ICNT
注入记录、response lookup、same-cycle merge 与删除都先选择 owner shard；结束时的守恒检查遍历
全部 shard。storage-attribution DRAM pending 表也具备 owner shard，cache-internal L2 writeback
因没有 shader owner 而保留 coordinator fallback；当前资格负载未开启该 attribution gate，因此
不把它计作动态覆盖。

资格矩阵结果如下；每组都与各自的旧路径保持周期、图像、关键语义事件、普通统计、PMU 和资源
终态一致，主配置两次重复的 worker、descriptor 和 shard 摘要也逐字段相同：

| 配置 | 周期 | capacity / descriptor / commit | pending / payload shard route | 终态 |
| --- | ---: | ---: | ---: | --- |
| Local-Xbar，Context480 + Private139 | 43,248 | 123,472 / 123,472 / 123,472 | 519,091 / 279,218 | 两表均空，error 0 |
| Local-Xbar，Context192 + Private352 | 43,913 | 59,216 / 59,216 / 59,216 | 1,025,822 / 815,012 | 两表均空，error 0 |
| BookSim，Context480 + Private139 | 44,633 | 123,472 / 123,472 / 123,472 | 519,103 / 279,226 | 两表均空，error 0 |

机器可读结果见
[ICNT descriptor validation](host_multi_sm_icnt_descriptor_validation_20260927.json)，检查器见
[`validate_icnt_descriptors.py`](../scripts/host_multi_sm/validate_icnt_descriptors.py)。本切片仍让
全局 turn 覆盖完整 cluster task，`parallel_task_bodies=0`；它迁移了共享 effect 的所有权边界，
不声称已经产生 wall-time 加速。

### 5.6 RT LSU pending-count owner update

原实现每次 pending 容器变化都扫描 legacy 表及全部 owner shard，只为刷新全局 current/max
pending 统计。这两个字段只被最终报告和 DSE 证据读取，不参与 cache/MSHR 容量、issue、stall
或 response 唤醒，因此属于 Simulator observation metadata。

候选打开时，每次变化只计算目标 owner shard 的 waiter 数。worker 内的变化写入 task-local
per-owner update，由 coordinator 按 task rank 合并；coordinator 自己处理 response 时直接更新
同一张 owner-latest vector。一个 task 可以处理其他 owner 的返回，因此 update 的 owner 必须取
真实 `owner_hw_sid`，不能假设等于 cluster rank。资格负载覆盖 189,409 次 update、87,730 次
commit，错误为 0，并与 current-main 的完整语义签名一致。

### 5.7 首个可重叠 SM-local body

`shader_core_ctx::cycle()` 的候选路径拆为 ordered prefix、parallel decode、ordered suffix。当前只
把每个 SM 每 tick 的第一次 `decode()` 放入 parallel body；它修改该 SM 私有 fetch/warp 状态和
SID-indexed 计数。`fetch()` 及其可能触发的共享动作、ICNT descriptor 提交、CTA completion、
functional memory、perfect-memory response 和剩余 observation 仍在稳定 rank 的 ordered 区。

16-SM、2-worker 两次运行分别有 1,455/1,843 个 tick 观察到至少两个并发 body，最大 active 为
2；全部 716,896 个逻辑 task 都进入过 parallel body。周期、图像、关键事件、普通统计、PMU、
资源终态和 worker 语义计数与 current-main oracle 一致，但两 worker 均值比同候选 1-worker 慢
约 13.1%。这证明 ownership 边界可执行，不证明当前粒度有性能收益。

### 5.8 完整 SM pipeline body

parallel phase 已继续纳入 writeback、execute、read-operands、issue、全部 decode/fetch。full-core
候选中，Worker 并行完成 issue 的本地选择、pipeline/scoreboard/warp 更新；遇到
`func_exec_inst()` 时等待稳定 owner turn，并在当前 Worker 上执行共享功能效果。turn 在整个
rank 结束时推进，因此同一 owner 的多个功能效果不会被后续 rank 插入，也没有逐条切到主线程
的 condition-variable 往返。

这次扩展同时把 qualification 中实际并发写到的 live operation、result commit transaction、
Private139 pause-checkpoint frontier、submit UID reservation 和 warp completion entry 分成固定
owner shard。pause frontier 是动态并发检查捕获的缺口：原集中 `std::map` 在约 3.3--3.8 万周期
出现容器竞争并触发 `abort()`；分片后重复运行不再失败。

最终构建的 1-worker 与两次 2-worker 都保持 44,806 周期、图像、普通统计和资源终态；关键
事件数量保持 159,232，独立 owner 日志允许交错。双 Worker 的全部 716,896 个 task 都进入
parallel body，分别有 6,908/7,230 个 tick 观察到真实重叠，最大 active 为 2，错误计数为 0。
同构建 gate-off 路径与 current-main oracle 的关键事件全序也完全一致。
机器可读证据见
[expanded overlap validation](host_multi_sm_expanded_overlap_validation_20260927.json)。

### 5.9 剩余边界

当前“完整”指 SM pipeline 的计算阶段，不包括本来就位于 cluster loop 外的 L2、DRAM、ICNT
network advance、kernel/CTA admission 和 device launch。perfect-memory response 以及依赖跨 SM
同地址 atomic、Acquire/Release 或 `mbarrier` 的程序也尚未纳入资格矩阵。4/8/16 Worker 扩展
结果见下一节；接下来先迁移 RT lifecycle 集中容器，再用专门冲突测例打开这些共享语义边界。
不能用当前无冲突图形负载替代它们的验证。

### 5.10 Worker 扩展暴露的 RT lifecycle 边界

负载可控的 5060 主机测试先确认 1/2 Worker 正确，随后 4 Worker 在约 2.62 秒后崩溃。GDB
显示两个不同 owner 的 Worker 同时向
`g_rtcore_v05_handoff_shared_service_by_sm` 和
`g_rtcore_v05_private_shared_backing_by_owner` 插入条目。它们虽然按 SID/owner 分键，物理承载
仍是一棵共享 `std::map` 红黑树；并发插入不同 key 仍会同时修改 root、parent、color 等结构。

将全部 owner map 在初始化时预建不是正确修复。RequestControl、live engine 等容器把条目缺失
作为“尚未激活”的生命周期状态；预建会改变仿真语义，本轮实际触发了 cycle-gap 断言。当前
实现仅预建 handoff service 与 Private139 backing 这两个始终可寻址的 owner row，并在 full-core
候选中把 handoff backend 和整个 RT unit 放入 stable-owner section。这样恢复了正确性，同时
保留其他 function unit 的真实重叠，也明确了下一步需要消除的串行热点。

1/2/3/4/5/6/8/16 Worker 均完成 44,806 周期并产生完全相同的图像。5 Worker 两次均值为
15.209 秒，相对 1 Worker 两次均值 17.143 秒加速 1.127×；16 Worker 每个 Worker 恰好承担
44,806 个 task，`parallel_max_active=16`，证明一 SM 一 Worker 的调度映射成立，但 wall 增至
23.245 秒。5060 只有 6 个 P-core 和 8 个 E-core；5 Worker 加 coordinator 恰好占满 P-core，
第 6 个 Worker 起进入 E-core。更关键的是，所有 Worker 到达 RT unit 时仍需按 rank 等待，因而
Worker 越多，stable-owner 等待和宿主调度成本越大。

下一轮分片不能只把 `std::map<owner,...>` 换成外层 vector；需要逐个确认 map absence 是否是
状态。如果是，应把每个 owner 的 storage 固定建立，并增加显式 `active`/lifecycle 字段，然后
保持原来的创建、推进、完成和销毁条件。优先审计 RequestControl/result commit、live timing
engine、Private139 service/array、resident/warp completion、memory request queue，以及其
lifecycle/PMU/global counter。每迁移一组就缩小 stable-owner section 并重跑 1/2/4/5 Worker；
RT unit 全部释放后才有意义重新评估 8/16 Worker。

完整数据和构建指纹见
[Worker scaling validation](host_multi_sm_worker_scaling_validation_20260928.json)。

### 5.11 RTUnit owner shard 与实际并行边界

RT stable-owner 临界区现已移除。实现没有通过预建所有 map 改写 absence lifecycle，而是使用两种
承载：始终有物理槽位且以 `active` 位表示存在性的 owner-state table，以及 key 自带 owner 时的
per-owner 内层 map。后一种结构让不同 SM 的 insert/erase 只重平衡各自的红黑树。

资格负载实际覆盖的 replay lane request、resident/completion/continuation、handoff acquire、
memory outstanding/merge、Private352/Private139、live operation/result commit、PMU/cursor 和
release-gate 阻塞状态都已迁移。最终遗漏的 release-gate map 由 GDB 在 16 Worker 下定位：两个
RTUnit 并发 erase 同一集中树，栈顶为 `std::_Rb_tree_rebalance_for_erase()`。分片后最终库连续五次
16 Worker 运行均通过。

新的 ownership 边界是：SM Worker 推进 RTUnit、RT LSU 请求生成、本 SM L1 与完整 pipeline；
coordinator 在 barrier 后导入 ICNT descriptor，并推进 network、L2、DRAM 与 proposal commit。
功能内存效果仍在 `func_exec_inst()` 的 stable-owner 仲裁内，因此当前结果没有宣称共享内存模型
已经并行化。

最终矩阵 1/2/4/5/16 Worker 分别为 16.712/11.396/8.392/8.087/9.331 秒。16 Worker 的
`worker_tasks` 是 `[44806 × 16]`、`parallel_max_active=16`，相对单 Worker 加速 1.791×；5 Worker
在此主机上达到 2.066×。周期、图像、descriptor/proposal 守恒和 error counter 均一致。机器可读
证据见 [RT owner sharding validation](host_multi_sm_rt_owner_sharding_validation_20260928.json)。

此审计只把当前 qualification profile 的 SM-local ownership 标为已验证。Acquire/Release、
`mbarrier`、同地址 atomic、perfect-memory response 以及共享 ICNT/L2/DRAM 的进一步并行仍保持
未资格化状态。
