# 单实例多 SM Host 并行计划（2026-09-27）

状态：第二层的全 SM pipeline Worker 候选已扩展到 1--16 Worker。writeback、read-operands、
issue、decode、fetch 以及非 RT function unit 可并行；本轮扩展暴露出 RT replay 仍有生命周期
相关的集中容器，因此 RT unit 和 handoff shared backend 暂由稳定 owner turn 串行保护。ICNT
descriptor、全局统计和 CTA 退出仍在 tick 边界提交。16-SM 资格负载在 1/2/3/4/5/6/8/16
Worker 下均保持 current-main 的 44,806 周期和图像；当前最佳是 5060 主机上的 5 Worker，
相对同代码 1 Worker 缩短 11.28%。全部路径继续默认关闭；本文是 Vulkan-Sim 实施探索记录，
不是 RTcore architecture authority，也不授权默认路径切换。

第一层收尾见
[单 SM Host 执行优化收尾](host_single_sm_optimization_closure_20260927.md)。
当前 ownership 清单和 shadow 结果见
[多 SM Host 并行共享状态审计](host_multi_sm_ownership_audit_20260927.md)。

## 1. 目标

第二层的目标是缩短一个仿真实例的端到端延时：同一个模拟周期内，多个 SM 的宿主工作由
多个 CPU worker 执行，同时保持串行 Simulator 的硬件时序和确定性结果。worker、barrier、
proposal buffer 和 merge rank 都是 Simulator 元数据，不增加硬件字段、credit、容量或延迟。

当前任务分类为 `heavy_l2_l3`：它会触及调度、并发、共享状态和时序可见性。所有原型必须
默认关闭，并保留当前串行路径作为同构建 oracle。

## 2. 已完成的 16 SM 基线

基线源码为优化后的 Vulkan-Sim `dd9f4eb1`，S6/S8/S9 实验代码已经移除。配置由原资格
负载只修改为 16 cluster × 1 core/cluster；仍使用 scene 1、shader 18、32×16、2 samples、
Context480 + Private139 和 event-index candidate。release 构建成功，库 SHA-256 为
`da91d7195e51e11509104d6c40b6daa0a07bd314e0dd00788b47de9e34a84d4b5`。

profiler 样本得到：

| 指标 | 结果 |
| --- | ---: |
| 模拟周期 | 43,248 |
| 图像 SHA-256 | `04c521b4fb79611ed23c51a8c47664bf47d61bdbbf4ab710a270c8c3a455bf80` |
| `gpgpu_sim::cycle()` CPU | 24.565 s |
| core 阶段占比 | 82.673% |
| core ingress 占比 | 6.555% |
| DRAM / L2 / ICNT transfer 占比 | 2.701% / 1.626% / 1.120% |
| 平均活动 SM | 14.143 / 16 |
| SM 活动占比 | 88.391% |
| per-SM sampled cost 变异系数 | 8.884% |
| 最重 SM / 平均 SM cost | 1.282× |

在累计 sampled SM cost 可任意分配、其余工作全部串行的乐观模型中，2/4/8/16 worker 的
上界分别是 1.71×/2.62×/3.56×/4.28×。这个估计忽略逐周期 barrier、proposal/commit、
线程调度、共享 cache 和 NUMA 开销，只说明 core 部分足够大，值得进入框架级设计。

两次 profiler-off 串行运行都得到 43,248 周期和相同图像；159,232 条关键事件的哈希均为
`db032c4d9d8caa658c32bda8189033026d52df5cd8ea118f38a536d3732f03c7`，197 行普通统计的
哈希均为 `8262c8ac7204f9d002d5d40c9971a8d9baa3ddb6c68ad7ad46a6ac5cfbbdd5c4`，资源终态完全
一致。第一次 profiler 启动在 PTXINFO 生成阶段遇到缺失 shader 文件，未进入模拟并被排除；
第二次使用新的胶囊成功。

机器可读结果：

- [16 SM 串行画像摘要](host_multi_sm_serial_baseline_20260927.json)
- [两次串行确定性 oracle](host_multi_sm_serial_oracle_20260927.json)

## 3. 为什么不能直接并行 `core_cycle()`

当前拓扑中每个 cluster 只有一个 SM，但 SM cycle 仍会直接访问共享对象：

1. `shader_memory_interface` 从 SM 内直接调用 cluster 的 `icnt_has_buffer` 和 `icnt_push`；
   BookSim 的容量判断和注入顺序属于模拟结果的一部分。
2. `mem_fetch` 构造使用非原子的全局 `sm_next_mf_request_uid++`。直接并行会产生 data race，
   即使改成 atomic 也会让 UID 与顺序依赖宿主调度。
3. `warp_inst_complete()` 等路径更新 `gpu_sim_insn` 和其他 GPU/global counters；部分 stats
   是 per-SM array，另一些是共享 scalar 或共享 traffic object。
4. RTcore 大量 state 虽按 `owner_hw_sid` 分键，却集中存放在全局 `std::map`、`std::set`、
   lifecycle/conservation counters 和日志结构中。不同 key 并不使同一个标准容器支持并发写。
5. cache/memory 请求会访问功能内存、共享可见性状态和全局 response/transaction tables。
6. 当前 host profiler 的 per-SM counter 可按 worker 分片，但 report、sampling generation 和
   top-level counters 仍需 coordinator 在 barrier 外维护。

在这些调用外加 mutex 不能证明等价，因为锁竞争获得的顺序可能不同于当前稳定的
cluster/core 顺序。

## 4. 目标执行结构

验收合同现已修正为因果等价，详见
[多 SM Host 并行因果等价审计](host_multi_sm_causal_equivalence_audit_20260927.md)。模拟周期、
功能结果、共享资源竞争、memory/atomic 可见性和请求生命周期必须保持；互不依赖的同周期事件
不再要求复现旧 host 循环的全局打印/执行顺序。

每个 CORE tick 需要建立四段协议：

1. **Read/snapshot**：coordinator 完成当前串行 ingress，冻结 cycle、response、共享 credit 和
   仲裁输入。
2. **Propose**：worker 只修改 SM 私有 shadow next-state，生成有界 side-effect proposals；
   不直接写 ICNT、共享 UID、功能内存、全局统计或集中容器。
3. **Arbitrate**：只对竞争同一 credit、cache/MSHR、bank、memory/atomic 或 registry 的请求建立
   确定性仲裁；UID 由非零唯一分配器直接产生，不要求旧全局编号顺序。
4. **Commit**：worker 应用裁决后的 SM next-state；coordinator 提交共享写入和网络 descriptor。
   owner-local 动作直接保留，可交换统计归并，独立日志只保证因果字段。所有 worker 到达 barrier
   后才能进入下一 clock-domain step。

不能先提交再 rollback：cache、功能内存、日志和生命周期动作可能不可逆。暂时无法拆分的
路径继续由 coordinator 串行执行。

### 4.1 当前 GPU 同步语义能力边界

本节记录当前源码能力，避免多 SM Worker bring-up 把“前端能够表示同步语义”误写成
“Simulator 已经完整执行同步语义”。这里讨论的是被仿真 GPU 程序的同步和内存模型；本文其余
位置使用的 host worker barrier、proposal、arbitrate 和 coordinator commit 是 Simulator
实现机制，仍然是当前并行框架的必要组成部分。

| 机制 | 当前实现状态 | 本阶段可依赖的范围 |
| --- | --- | --- |
| PTX `bar.sync`、`bar.arrive`、`bar.red` | parser、功能路径和 CTA barrier 管理已有实现 | 只沿用当前 CTA 内执行 barrier 行为，不扩展为新的跨 SM 内存模型合同 |
| PTX `membar.cta`、`membar.gl`、`membar.sys` | parser 接受三个 scope；timing 路径等待 warp 待完成写，并可按配置失效 L1 | 只保留现有粗粒度 drain/fence 行为；普通 timing 路径没有完整区分并验证现代 PTX/Vulkan scope 与可见性语义 |
| PTX `atom` | 基本原子读改写及 memory-system 回调已有实现 | 保持单次原子操作不可分割；当前指令表示没有 `.relaxed`、`.acquire`、`.release`、`.acq_rel` 等 memory-order 合同 |
| PTX `mbarrier.*` | 不支持；lexer、opcode 表和执行路径均无该指令族 | 当前资格负载不得据此声称 split-phase barrier 支持 |
| SPIR-V/Vulkan Acquire、Release、AcquireRelease | SPIR-V→NIR 前端能够识别并在 NIR 中保留 semantics/scope | 定制 NIR→PTX 输出端未把 `scoped_barrier` 降为可执行 PTX，而是落入 `Untranslated` 路径，因此不存在端到端支持 |

`membar` 与 `mbarrier` 不是同一机制：前者是 fence，后者是带状态、可分阶段 arrive/wait 的
barrier object。RTcore 路径中名为 publication release、handoff acquire 的协议也是 RTcore
专用生命周期/交权协议，不等价于通用 PTX 或 Vulkan Acquire/Release 内存模型。

本阶段不设计或补齐上述 guest synchronization semantics。多 SM Worker 继续保持当前已支持的
原子操作不可分割性、现有 `membar` drain 行为、共享 memory/atomic 请求仲裁和请求生命周期；
没有数据依赖的同周期操作不要求恢复旧 host SM 遍历全序。任何后续多 SM 测例一旦依赖
`mbarrier`、Acquire/Release、具体 memory scope 或跨 SM happens-before，必须先建立独立设计项，
明确以下合同后才能把该测例计入并行正确性证据：

1. shader/API 层允许的同步与数据竞争行为；
2. SPIR-V/NIR 到 Simulator ISA 的 lowering；
3. atomic/fence/barrier 的 scope、availability、visibility 和完成条件；
4. coordinator 与 memory partition 的仲裁/提交边界；
5. 对应的 litmus、功能和多 SM 并发回归。

在该设计项完成前，这些语义属于明确的未支持能力，不作为当前 Worker 候选的实现目标或验收
前提；遇到依赖它们的测例时应先停止资格判断并重新打开同步语义设计，不能用当前粗粒度
`membar` 或旧串行 SM 遍历顺序替代。

源码依据：

- [`bar`、`atom`、`membar` lexer，且无 `mbarrier`](../src/cuda-sim/ptx.l)
- [PTX opcode 表](../src/cuda-sim/opcodes.def)
- [`membar` scope 解析](../src/cuda-sim/ptx_ir.cc)
- [`membar` timing drain 与 L1 invalidate](../src/gpgpu-sim/shader.cc)
- [SPIR-V barrier/semantics 转换](../../mesa-vulkan-sim/src/compiler/spirv/spirv_to_nir.c)
- [定制 NIR→PTX intrinsic 输出与 `Untranslated` fallback](../../mesa-vulkan-sim/src/compiler/nir/nir_print.c)

## 5. 实施切片

### P0：基线与 ownership audit

基线提交完成画像、串行 oracle 和首轮共享状态清单。当前继续沿
`shader_core_ctx::cycle()` 的可达调用，把每个写入标记为 `SM-local`、`snapshot-read`、
`proposal`、`coordinator-only` 或 `unresolved`。存在 unresolved 写入时不启动真实并行。

### P1：串行 shadow proposal

默认关闭的 `VULKAN_SIM_HOST_MULTI_SM_SHADOW_CANDIDATE=1` 已建立稳定的 SM 排序上下文，
并观察 ICNT full/push、`mem_fetch` UID 与 global instruction delta。16-SM gate-off/on 功能结果
一致，两次 gate-on 的 511,056 个 effect 和 digest 完全一致，context/order error 均为 0。

第一组已把 shader continuation dispatcher 的 pending/suspended CCS map 改为初始化时定长的
per-SM owner shard，但仍由串行循环调用。它与改动前构建在 16-SM 下保持 43,248 周期及完整
语义签名一致；四组运行的 51,430 条 continuation/dispatcher 路径事件也逐序一致，且 112 组
enqueue、call-frame launch/return、resident entry/return 数量闭合。证据见
[CCS owner-shard validation](host_multi_sm_ccs_owner_shard_validation_20260927.json)。

在此基础上，ICNT input capacity 已改为每 source 的 tick-start snapshot，worker 生成有序
injection descriptor，coordinator 在下一次 network `Advance()` 前按 source rank 与本地顺序
导入。两个活跃的 UID-keyed RT LSU 容器（pending-memory transaction 与 read payload）也已按
`owner_hw_sid` 分成固定 shard。三组 Local-Xbar/BookSim 资格运行与旧路径语义完全一致；证据见
[ICNT descriptor validation](host_multi_sm_icnt_descriptor_validation_20260927.json)。这些结果用于
继续缩小 worker 当前持有的全局 turn。

### P2：两 worker 最小原型

首个真实 worker bring-up 已完成。候选 gate 为
`VULKAN_SIM_HOST_MULTI_SM_PARALLEL_CANDIDATE=1`，worker 数由 Simulator-only 环境变量
`VULKAN_SIM_HOST_MULTI_SM_WORKERS` 指定，缺省为 2。gate 关闭时不创建 worker；gate 打开时
建立 persistent pool，并由 worker thread 真正调用 cluster task。稳定 rank 以 round-robin
绑定 worker，但全局 turn 当前覆盖完整 task body，所以 `parallel_task_bodies=0`。

资格验证覆盖 1/8/16 SM、Context480 + Private139 和 Context192 + Private352。所有 serial /
worker A/B 的模拟周期、图像、关键语义、dispatcher 完整顺序、统计和资源终态一致；16-SM
双 worker 两次重复的 691,968 个 task 均各分配 345,984 个，零 order error。与 shadow 同开时
511,056 个 effect 及 digest 也保持一致。证据见
[ordered worker validation](host_multi_sm_ordered_workers_validation_20260927.json)。

第一个共享 effect 迁移也已完成：candidate 打开时，`warp_inst_complete()` 不再直接修改
`gpu_sim_insn`，而是写入当前 task rank 独占、按 cache line 对齐的 instruction proposal；全部
cluster task 完成后由 coordinator 按旧 rank 顺序归并。主 16-SM 运行产生 19,136 条 proposal、
549,888 条 active-lane instruction delta 和 5,544 个 commit tick，context error 为 0；两次
重复完全一致，proposal 数也与 shadow 的 instruction-delta effect 数相等。1/8/16 SM 和两种
寄存器后端的 serial/worker 语义仍完全一致。证据见
[instruction commit validation](host_multi_sm_instruction_commit_validation_20260927.json)。

第二批迁移处理只在 cluster loop 之后读取的共享观测状态：
`gpu_sim_insn_last_update_sid/cycle` 与 RT `m_non_instruction_progress` 及其 last-update
SID/cycle。迁移前的两次 shadow 参考运行都记录 15,920 次 instruction last-update 和
114,672 次 non-instruction progress，完整 641,648-effect digest 均为
`0xc6f62b96266f62c0`。迁移后的 16-SM worker 报告同样数量，non-instruction delta 也为
114,672，worker+shadow 的 effect 类型、顺序、payload 和 digest 全部相同。1/8/16 SM、两种
寄存器后端及 16-SM 重复运行保持周期、图像、关键语义、dispatcher 全序、统计和资源终态
一致。证据见
[observation shadow validation](host_multi_sm_observation_shadow_validation_20260927.json) 与
[observation commit validation](host_multi_sm_observation_commit_validation_20260927.json)。

当前模式只验证真实线程生命周期和确定性归属。最终 16-SM Context480 + Private139 资格运行的
serial wall 为 27.89 秒，worker 两次为 27.25/24.44 秒；完整 task body 没有重叠，短跑 wall
波动不能解释为多 SM 加速。P2 的下一切片是继续移除阻止 turn 缩小的共享直接访问，并建立
真正可重叠的 SM-local 区域，只在 proposal/arbitrate/commit 边界等待 coordinator。下一类
高风险 effect 原先是会影响流水线 stall 的 ICNT capacity/injection 和 `mem_fetch` UID；其容量
snapshot、descriptor commit 和 UID identity 合同现已完成验证。

该串行镜像现已完成。Local-Xbar 主配置两次运行均覆盖 123,472 次 query/push 和 244,976 个
UID；另一 RT 存储后端覆盖 59,216 次 query/push 和 422,688 个 UID；BookSim 覆盖 123,472
次 query/push 和 244,976 个 UID。三组的容量决策、tick 末网络余量和 UID 序列错误均为 0，
重复摘要完全一致，且 gate-off/on 的周期、图像、关键语义、统计和资源终态一致。证据见
[primary mirror validation](host_multi_sm_icnt_uid_mirror_validation_20260927.json)、
[alternate-storage mirror validation](host_multi_sm_icnt_uid_mirror_shared_validation_20260927.json)
和 [BookSim mirror validation](host_multi_sm_icnt_uid_mirror_booksim_validation_20260927.json)。新增只读
接口的 gate-off 构建也与上一提交保持完整串行语义一致，见
[serial regression validation](host_multi_sm_icnt_uid_mirror_serial_regression_20260927.json)。

随后完成的源码审计与 UID 扰动实验表明，UID 只承担非零唯一身份与生命周期关联，不参与
调度；其数值顺序无需 coordinator 分配。主配置 244,976 个 UID 中有 151,403 次相邻下降，
另一存储后端覆盖 422,688 个 UID，BookSim 也覆盖 244,976 个 UID；三组周期、图像、关键语义、
统计与资源终态均保持基线值。证据见
[UID 因果等价验证](host_multi_sm_causal_uid_validation_20260927.json)。下一边界因此缩小为：
owner-local 容量快照与 injection descriptor 可在 worker 产生，只有真正影响 stall、共享可见性
或网络仲裁的动作需要 coordinator；不再为 UID 安排 request-intent → accept → resume 往返。

descriptor candidate 在主 Local-Xbar 配置提交 123,472 个请求，另一存储后端提交 59,216 个，
BookSim 提交 123,472 个，全部与容量查询一一对应且错误为 0。活跃 pending/read-payload shard
在三组运行中分别覆盖 519,091/279,218、1,025,822/815,012、519,103/279,226 次 owner route，
结束时均为空。gate-off 新构建也保持 43,248 周期和完整语义签名。机器可读证据见
[ICNT descriptor validation](host_multi_sm_icnt_descriptor_validation_20260927.json)。全局 turn 仍
覆盖完整 task body，所以这一步不报告多 SM 加速；下一切片将选择一个不触达尚未解决共享状态
的有界 SM-local 区域，开始缩短 turn。

### P2.1：RT pending owner update 与首个真实重叠区

默认关闭的
`VULKAN_SIM_HOST_MULTI_SM_RT_LSU_PENDING_PROPOSALS_CANDIDATE=1` 先消除了 RT LSU
pending-count 更新对全部 owner shard 的反复扫描。该 count 是 Simulator 统计/诊断元数据，不是
硬件资源 carrier，也不参与 stall 或仲裁。每次容器变化现在只扫描发生变化的 owner shard：

- 在 cluster worker 内发生的变化写入当前 task 独占的 per-owner update，全部 task 完成后由
  coordinator 按稳定 task rank 合并；
- 在 coordinator 路径发生的 response 变化直接更新 coordinator 持有的 owner 最新值并求和；
- update 显式携带 `owner_hw_sid`。处理 response 的 cluster rank 不必等于请求 owner，因此一个
  task 可以提交多个 owner 的最新值，不能用 task rank 替代 owner identity。

主 16-SM 资格负载产生 189,409 次 owner update、87,730 次 coordinator/worker commit，错误为
0。gate-on 与当前 main 基线保持 44,806 周期、图像、关键事件、普通统计、PMU、资源终态和全部
worker 语义计数一致。该切片本身仍为有序 task body，但 1-worker wall 从 20.50 秒降到 18.49
秒；这是单次资格运行的约 9.8% 观察值，尚未按正式性能矩阵重复测量。

在此基础上，
`VULKAN_SIM_HOST_MULTI_SM_FRONTEND_OVERLAP_CANDIDATE=1` 把每个 CORE tick 切成三段：

1. 稳定 rank 的 ordered prefix 执行 writeback、execute、read-operands 与 issue；
2. worker 并行执行每个 SM 的第一次 `decode()`；
3. 稳定 rank 的 ordered suffix 执行第一次 `fetch()`、剩余三组 decode/fetch、共享 observation
   和 coordinator commit。

第一次 decode 只修改该 SM 的 fetch buffer、warp ibuffer 及按 SID 分开的 decode 计数。fetch、
ICNT、CTA completion、RT pending 汇总和共享统计继续留在有序区。gate-off 路径保留原始
`shader_core_ctx::cycle()` 实现，不经过拆分函数。

两次 2-worker 运行分别观察到 1,455 和 1,843 个实际重叠 tick，
`parallel_task_bodies=716896`、`parallel_max_active=2`；1-worker 对照为同样数量的 task body、
`parallel_max_active=1`。所有运行都保持 44,806 周期、图像 SHA-256
`04c521b4fb79611ed23c51a8c47664bf47d61bdbbf4ab710a270c8c3a455bf80`，以及关键事件、普通统计、
PMU、资源终态和 worker 语义计数完全一致。机器可读证据见
[frontend overlap validation](host_multi_sm_frontend_overlap_validation_20260927.json)，检查器见
[`validate_frontend_overlap.py`](../scripts/host_multi_sm/validate_frontend_overlap.py)。

这个最小区域证明真实 worker 可以在保持当前因果合同的前提下重叠执行，但还不构成加速：
2-worker 两次 wall 为 21.15/20.80 秒，均值 20.98 秒，比同一路径的 1-worker 18.54 秒慢约
13.1%，比 gate-off 的 20.50 秒慢约 2.3%。原因是一次很短的 decode 需要每 tick 三次 phase
dispatch/barrier。下一切片应扩大单次
并行工作的粒度，优先把更多已证明 owner-local 的 frontend 工作移入同一 parallel phase，或把
多个 rank 批量交给每个 worker，避免为一个 decode 支付完整 barrier 成本；在出现稳定净收益前
不扩展到 4/8/16 workers。

本轮严格从当前 main `18e6b8fd` 重新构建 oracle，得到 44,806 周期。此前文档中的 43,248
周期证据使用的动态库 build identity 是父提交 `94f381e6`，不是最终 current-main build；其功能
图像仍一致，但不能继续作为本切片的周期 oracle。本节的所有比较均使用 32×16、16-SM 的显式
输入，并把 `WIDTH=32` 写入运行胶囊，避免依赖旧启动环境的隐式变量。

### P2.2：扩展到完整 SM pipeline body

依次打开默认关闭的 `WRITEBACK_OVERLAP`、`EXECUTION_OVERLAP` 和 `FULL_CORE_OVERLAP`
候选后，parallel body 现已覆盖 writeback、execute、read-operands、issue、decode 和 fetch。
ordered prefix 只建立本 tick 的 SM 执行上下文，ordered suffix 只提交 CTA 退出、profile 和
coordinator proposals；共享 L2、DRAM、ICNT network advance 仍位于 cluster loop 外。

扩展过程中采用以下 ownership 修正：

- live operation、result-commit transaction、submit UID reservation、warp completion entry、
  Private139 pause-checkpoint frontier 等 owner-keyed 容器改为固定 owner shard；
- warp instruction UID 改成原子唯一分配，数值顺序继续按 identity-only 合同处理；
- functional memory 和 pre-submit publication registry 增加只在 full-core gate 下生效的并发保护；
- `func_exec_inst()` 保留稳定 owner 仲裁。worker 在自己的 rank 获得 turn 后原地执行共享效果，
  该 rank 完成后才把 turn 交给下一 rank，避免逐指令切换到主线程的 condition-variable 往返。

逐条提交共享效果的 coordinator 原型虽然恢复了 44,806 周期，但双 Worker 三次均值约
19.87 秒，低于已经验证的 execution-overlap 候选。改为 worker 原地 stable-owner 后，较低负载
批次的 1-worker 为 19.264 秒，2-worker 三次为 17.272/17.604/17.701 秒，均值 17.525 秒，
相对同代码 1-worker 缩短约 9.92%。最终清理构建同样通过，但机器当时 load average 超过 40，
1-worker 为 25.612 秒、2-worker 为 19.421/24.676 秒；这些 wall 数字只证明同构建双 Worker
仍有收益方向，不能作为稳定吞吐标定。

所有最终构建运行均为 44,806 周期、相同图像、197 行普通统计摘要、资源终态和 worker
proposal 数；159,232 个关键事件数量一致。关键事件的全局文本哈希会因独立 owner 的日志交错
而变化，符合因果等价合同，不作为失败。最终双 Worker 分别有 6,908/7,230 个 tick 观察到两个
并发 body，`parallel_task_bodies=716896`、`parallel_max_active=2`、所有 error counter 为 0。
同一最终构建关闭扩展 gate 后，与 current-main oracle 的周期、图像、关键事件全序、统计和
资源终态也完全一致。
机器可读证据见
[expanded overlap validation](host_multi_sm_expanded_overlap_validation_20260927.json)，检查器见
[`validate_expanded_overlap.py`](../scripts/host_multi_sm/validate_expanded_overlap.py)。

### P3：Worker 数扩展与共享子系统

本地主机为 96 个物理核、192 个逻辑核的双路 EPYC 9475F，但测试时 load average 已超过
176，随后超过 240，不能作为受控性能环境。测试因此迁移到 SSH alias `rtx5060`：该主机是
i5-14600KF，6 个带 SMT 的 P-core 加 8 个 E-core，共 14 个物理核、20 个逻辑 CPU；测试前约
99.7% idle。每组运行用 `taskset` 把 coordinator 和 Worker 先放到不同 P-core，6 Worker 起才
加入 E-core。工作负载仍为 16 SM、scene 1、shader 18、32×16、2 samples。

第一次直接扩展时，1/2 Worker 正确，而 4 Worker 在 2.62 秒后 `SIGSEGV`。GDB 捕获到不同
Worker 同时向 `g_rtcore_v05_handoff_shared_service_by_sm` 和
`g_rtcore_v05_private_shared_backing_by_owner` 插入不同 owner 的条目。key 不同并不允许并发改变
同一 `std::map` 的红黑树结构。把所有 RT owner 状态全部预建也不成立：部分 map 的“没有条目”
本身表示 engine 尚未 active，预建会提前推进 RequestControl 并触发周期断言。最终修正只在
coordinator 初始化阶段预建始终可寻址的 handoff service 和 Private139 backing row，并把
handoff backend 与 RT unit 暂放回 stable-owner section。其他 function unit 继续并行。

最终 release 动态库 SHA-256 为
`b5282426355fd6056605da414760d9b3400ae5bbd3fd528243af97d2a752a930`。所有成功运行均为
44,806 周期、图像 SHA-256
`04c521b4fb79611ed23c51a8c47664bf47d61bdbbf4ab710a270c8c3a455bf80`、716,896 个 task，
且 proposal、descriptor、RT LSU pending 和 order error 均为 0：

| Worker | CPU 集合 | wall（秒） | 相对 1 Worker | 最大并发 body | 结论 |
| ---: | --- | ---: | ---: | ---: | --- |
| 1 | `0,2` | 17.170 / 17.116，均值 17.143 | 1.000× | 1 | 同代码基准 |
| 2 | `0,2,4` | 16.262 | 1.054× | 2 | 正收益 |
| 3 | `0,2,4,6` | 15.760 | 1.088× | 3 | 正收益 |
| 4 | `0,2,4,6,8` | 15.403 / 15.360，均值 15.381 | 1.115× | 4 | 正收益 |
| 5 | `0,2,4,6,8,10` | 15.256 / 15.162，均值 15.209 | **1.127×** | 5 | 当前最佳，coordinator + Worker 恰好占满 6 个 P-core |
| 6 | `0,2,4,6,8,10,12` | 17.900 | 0.958× | 6 | 首次加入 E-core，开始回退 |
| 8 | `0,2,4,6,8,10,12,13,14` | 20.781 | 0.825× | 8 | 等待和异构核开销超过收益 |
| 16 | `0-19` | 23.245 | 0.737× | 16 | 每 Worker 恰好 44,806 个 task，即一 SM 一 Worker；超过 14 个物理核且 RT 仍串行 |

因此“一 SM 一 Worker”已经在调度和正确性层面成立，但目前不是有效性能配置。16 Worker 的
`parallel_max_active=16`、每个 Worker 都执行 44,806 个 task，证明映射确实发生；它比 1
Worker 慢 35.60%，主要原因是 RT unit 的 stable-owner 临界区让其余 Worker 自旋等待，其次是
P/E 核不对称与物理核超额使用。5 Worker 的 11.28% 端到端缩短是当前可复现收益，但还不能
用来切换默认路径。

下一切片应把 RT cycle 可达的生命周期容器改为固定 owner shard，并用显式 `active` 字段表达
原先由 map absence 表达的状态。优先覆盖 RequestControl/result commit、live timing engine、
Private139 service/array、resident/warp completion、memory request queue 及其 PMU/lifecycle
计数。每完成一组就缩小 RT stable-owner section，并按 1/2/4/5 Worker 回归；RT unit 完全释放
后再复测 8/16 Worker。跨 SM 同地址 atomic 和 perfect-memory response 仍需专门测例，不能由
当前无冲突图形负载代替。共享 L2、DRAM 和 interconnect 自身的并行化属于后续独立层级。

机器可读证据见
[Worker scaling validation](host_multi_sm_worker_scaling_validation_20260928.json)。

### P3.1：RTUnit owner-state 分片完成

后续实现用固定 owner-state table 和 owner-keyed shard 替换了 RT cycle 可达的共享容器结构，
并移除 handoff backend 与整个 RTUnit 的 stable-owner wrapper。RTUnit、RT LSU 请求生成和本 SM
L1 事务现与完整 shader-core pipeline 一起在 owner Worker 内运行；ICNT descriptor、network
advance、L2 和 DRAM 仍由 coordinator/shared layer 推进。`func_exec_inst()` 的功能内存效果继续
使用稳定 owner 仲裁。

16 Worker 压力测试先后定位了 UID/lifecycle 容器和 release-gate blocked-cycle map 的并发树结构
修改；最后一项由 GDB 捕获在 `std::_Rb_tree_rebalance_for_erase()`。完成分片后，最终库的五次
16 Worker 压力运行全部通过，周期、图像与全部 error counter 一致。最终 1/2/4/5/16 Worker
wall 为 16.712/11.396/8.392/8.087/9.331 秒，相对单 Worker 为
1.000/1.467/1.992/2.066/1.791×。16 Worker 每个恰好执行 44,806 个 task，证明一 SM 一 Worker；
5 Worker 是该 14 物理核异构主机上的最佳点。

相对 P3 的 RT stable-owner 结果，5 Worker 提升 1.881×，16 Worker 提升 2.491×。当前第二层的
SM-local RT 并行边界已经形成，但候选继续默认关闭；共享 ICNT/L2/DRAM、跨 SM 同地址同步语义
和 perfect-memory response 是后续独立资格项。任务合同与机器可读证据分别见
[RT owner sharding task](host_multi_sm_rt_owner_sharding_task_20260928.md) 和
[RT owner sharding validation](host_multi_sm_rt_owner_sharding_validation_20260928.json)。

## 6. 验收

同一构建的 serial/parallel A/B 至少覆盖 1/8/16 SM，以及 Context192 + Private352 和
Context480 + Private139。必须保持模拟周期、功能结果、共享资源仲裁、每个因果事件的提交周期、
shader/terminal 边界、普通统计及资源守恒。每个 owner 内和存在依赖的跨 owner 事件保持顺序；
同周期独立事件按 multiset 比较，UID 数值顺序和纯日志全序不作为失败条件。1 worker candidate
也必须与旧串行路径满足同一因果合同。

并发检查包括 ThreadSanitizer、proposal 守恒、barrier generation、异常退出 drain、重复/丢失
共享 effect 和 worker 数无关性。性能验收关闭 profiler/oracle，固定物理核集合，串行与并行
交错运行，分别报告 wall、user、system、barrier 与 proposal/commit 开销。

## 7. 当前架构门禁

Workspace 规则要求把这类调度/时序候选写入 RTcore 的 Simulator proposal，并由独立
architecture-authority 窗口审阅后才能声称稳定合同或切换 production/default。当前 RTcore
authority 工作树含一组尚未提交的 profile/historical 迁移，而其干净 HEAD 仍是旧目录状态；
在两者收敛前直接新增正式候选会建立在错误基点上。因此当前 worker 原型只存在于 Vulkan-Sim，
保持环境 gate 默认关闭，并明确记录为非权威、可逆的 ordered bring-up；不在旧 RTcore HEAD
上制造平行 authority，也不把它声称为稳定合同或 production/default 路径。
