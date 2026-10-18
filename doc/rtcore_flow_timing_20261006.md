# RTcore 全流程与细粒度时间归因（2026-10-06）

状态：现有实现的源码审计与离线统计；不是新架构合同，也不是优化收益实验。
本次保留真实执行顺序，将公共 ResultCommit 从旧的 Node 调用标签中分离。
新增可复用的 [分析脚本](../scripts/analyze_rtcore_flow.py) 与
[逐 owner 闭合结果](rtcore_flow_timing_20261006.json)，未修改运行时、硬件时序或默认配置。

## 1. 范围、输入与计时口径

复用 [2026-10-05 完整热点实验](rtcore_replay_advance_hotspots_20261005.md)
中已经通过资格检查的 activity/window 运行，不重新运行 renderer。
Robot（scene=10、shader=0），64×64、4 samples/pixel，16 SM / 16 Worker，H=100，
Context480 + Private139，replay events=on，work frames=off，详细 ICNT 输出关闭。
执行源码 `6fac956ba90394619e4e7b860e75b01ea0190993`；上轮报告提交 `37af897b`。
本次所审计的源码与该完整运行绑定；其他分支的新架构候选不纳入归因。

原始数据目录：`../tmp/replay-advance-hotspots-20261005/activity/`，其中
`host-profile.log` 是主时间树，`activity.log` 是独立的 advance 观察树。
主树以每个 owner 的 `logical_cycles / scope_samples` 展开 CPU 纳秒，再累加 16 个 owner。
所有父子包含关系先在原始采样纳秒上检查，不能先合并不同 owner 再判断闭合。

本运行墙钟 960.064 秒，进程树 CPU 5442.662 秒；仿真循环墙钟 874.771 秒。
下文的 4267.141 秒是 **16 个 owner 累加的采样推算 CPU 时间**，不是墙钟时间、
硬件延迟或周期数。不能把它加到 coordinator 墙钟上，也不能简单除以 16 推导性能。
Profiler 的固定周期采样存在相位偏差与观察开销；本次没有性能 A/B 或置信区间。

本次字段分类：计时、分组、闭合检查、残差均为 Simulator observation/validation（O/V）；
没有新增硬件功能字段（H）、位宽、存储开销、接口 tag 或请求一致性字段。
Shared352 周期路径、Perfect memory 延后计划及 atomic / ICNT 协议沿用当前基线。

## 2. 因果流程：单元执行、接受、完成是三个边界

```mermaid
flowchart TD
  I[shader 发出 RT 任务 / 入口数据 acquire] --> R[RequestControl admission / Root]
  R --> D[工作分流与 FetchTarget]
  D --> N[Node timing / 计算 / result capture]
  D --> E[Instance-enter timing / 计算 / result capture]
  D --> J[Instance restore-parent]
  J --> JR[独立 capture / write / recovery]
  JR --> D
  D --> P[Primitive timing / 计算 / result capture]
  D --> X[Complex stack / native resubmit 等专用路径]
  N --> A[producer-side 准备 transition offer / try_accept]
  E --> A
  P --> A
  X --> A
  A --> C[每 SM 的公共 ResultCommit / transaction state]
  C --> W[推进规定的 Private / Context / PDS 写操作]
  W --> S[Private139 本地 payload 服务]
  W --> M[访存描述符 → consume → SM-local L1D]
  M --> H[L1D hit 或 miss → ICNT / L2 / DRAM]
  S --> K[对应 ACK / completion-ready]
  H --> K
  K --> F[公共服务 take_completion / 更新 RequestControl / 发布后继]
  F --> D
  F --> B[终态或 shader continuation / boundary publication]
  B --> T[完成检查 / retire / 资源释放]
```

这是因果关系图，不是同一周期的调用栈，也不表示每个操作都要访问所有 write domain。
没有相应写需求的事务可满足零 ACK 条件；需要写入的事务按自己的 ACK 条件完成。
Node、Instance-enter、Primitive 都调用同一类 `result_commit::try_accept`，
使用同一 owner 的 engine/transaction 容器。Complex 与 native-resubmit 的相应结果路径
也有公共接受入口。**Instance restore-parent 使用独立的 capture/write/recovery 路径**，
不能为了画图方便归成完全相同的 enter 提交。

三个边界分别是：

1. **单元结果产生**：issue、等待输入/定时事件、执行算子并捕获结果。
2. **提交接受**：producer 准备 offer 与写计划，`try_accept` 成功后保存事务。
   它仍可能等待本地资源、访存和 ACK；接受不等于后继已可执行。
3. **提交完成及发布**：公共服务推进事务、消费满足条件的 completion，更新 request 状态，
   再发布继续遍历、暂停或终态结果。这部分服务处理不同 producer，不能全算给 Node。

现有 profiler 没有把所有 producer 的 offer 准备 / `try_accept` 单独计时。
这些 CPU 成本分别留在 Node、Instance、Primitive、Complex 或 native-return 所在区段。
下面的“公共 ResultCommit 完成服务”因此不是整个系统全部 commit 相关成本的总和。

## 3. 当前 owner tick 的实际调用顺序

`shader_core_ctx::execute()` 在执行 RT 功能单元时先调用 `rt_unit::cycle()`，随后执行
`active_lanes_in_pipeline()`、检查 issue port 并可能调用功能单元 `issue()`。
旧 `window_shader_stage/rt_unit` 计时包住上述整个区段，**不等于仅 RT cycle 函数体**。

`rt_unit::cycle()` 当前顺序：

```text
入口 / resident 准备
  → Replay advance
      调度准备 → base tick → Private139 服务 → Root 控制
      → Node 服务 → 公共 ResultCommit 完成服务（当前位于 Node helper 内）
      → 可能再次 Root admission → 栈 → Instance → Primitive（含 native return）
      → Complex → boundary / restore recovery → runtime write 仲裁
      → identity / 访存描述符导出 → PMU finalize / frontier 刷新
  → Replay consume：直接 offer → 队列策略 / 队列 offer → 记账
  → 新任务 ingress / retire transaction
  → request / warp 状态观察
  → legacy response FIFO / writeback / L0 cache tick
  → legacy memory schedule / replay stall
  → 完成判断 / scoreboard 与 warp 释放
  → cycle 尾部检查
返回 caller：active_lanes / issue
```

这是当前代码顺序，不是建议重新排序。公共服务在 Node 后、Instance/Primitive 前被调用：
后两者刚接受的结果通常要在后续 tick 的公共服务机会中继续推进；不能画成所有单元本周期
统一产出后再一起完成 commit。Root 前后两处的计时已合并到同一个 `root_control` 区段。
候选事件跳过会减少某些调用机会；顺序描述仅约束实际执行的 tick，不要求跳过的空闲周期
也执行一遍所有 helper。

响应 / ACK 是异步反馈：Private139 的本地 ACK 工作发生在本地服务区段；Context / PDS 等
外部访存返回由对应 memory response handler 处理，设置 completion-ready / 就绪索引，
公共服务再消费它。`response_writeback` 旧标签主要包住 legacy RT FIFO、writeback 和 L0 tick，
**不能把它的 47.878 秒当成 Generation-2 全部 ACK 处理时间**。外部 ACK handler 的 CPU 尚未
独立测量，一部分位于 LSU / memory response 的调用区段，不能强行塞进 RT 时间树。

L1D 是 owner 内接入边界：consume 不直接完整仿真 L2 / DRAM 请求的未来全路径。
L1D miss 发出的描述符才跨入 ICNT / L2 / DRAM 协调；其模拟等待周期与本节 host CPU
函数耗时是不同指标。PMU 的等待周期也不能当成 host 忙等 CPU 秒数。

## 4. 一级时间预算

| RT 调用区段 | 累计 CPU 秒 | 占 RT 调用 |
| --- | ---: | ---: |
| Replay advance | 2884.812 | 67.61% |
| Replay consume | 784.303 | 18.38% |
| request / warp 状态观察 | 133.576 | 3.13% |
| 完成检查 / 释放 | 109.666 | 2.57% |
| legacy memory schedule / stall | 59.382 | 1.39% |
| legacy response / writeback / L0 tick | 47.878 | 1.12% |
| 新任务 ingress / retire | 45.516 | 1.07% |
| 入口准备 | 39.385 | 0.92% |
| cycle 尾部 / caller 与未细分余项 | 162.623 | 3.81% |
| **总计** | **4267.141** | **100.00%** |

一级预算优先说明主线：advance 仍占 RT 调用约三分之二，consume 占约五分之一。
Node 自身与公共 commit 拆开以后，后者约占 RT 调用 25.36% / advance 37.52%，
Node 自身占 RT 调用 8.77% / advance 12.97%。这不是减少了时间，而是修正了归属。

## 5. 细粒度预算与闭合树

下表所有直接子项与明确余项相加等于父项；父项与子项不能再次相加。
`direct_offers` 428.237 秒、`queue_offers` 27.980 秒的调用顺序仍在源码里保持分开；
公共 offer 子计时跨两个 caller 累计，时间树将二者合成 456.217 秒以避免重复计入。
现有数据无法再把这 315.277 秒的 global offer 准确拆到直接 / 队列两个 caller。

L1D 的 `memfetch_prepare`、`cache_access`、`backend` 是连续分段：
`record_l1d_stage` 每次记录后都会重置起点。旧 header 的“nested within backend”注释
不符合这些计时边界。下表将 19.822 / 164.801 / 73.431 秒列为同级；
没有把 Cache access 164.801 秒减到 backend 73.431 秒中产生负数。

<!-- Generated by scripts/analyze_rtcore_flow.py; table appended below. -->

| 层级 / 阶段 | 累计 CPU 秒 | 占父阶段 | 占 RT 调用 |
| --- | ---: | ---: | ---: |
| RT 功能单元调用区段（cycle + caller/issue） | 4267.141 | 100.00% | 100.00% |
| 　周期入口 / resident 准备 | 39.385 | 0.92% | 0.92% |
| 　Replay advance | 2884.812 | 67.61% | 67.61% |
| 　　周期调度状态准备 | 75.239 | 2.61% | 1.76% |
| 　　基础 replay tick | 186.110 | 6.45% | 4.36% |
| 　　Private139 本地 payload 服务（含本地写 ACK） | 241.592 | 8.37% | 5.66% |
| 　　Root / RequestControl admission | 153.385 | 5.32% | 3.59% |
| 　　Node 自身及 producer-side 接受 | 374.245 | 12.97% | 8.77% |
| 　　　Node 顺序 / 候选准备 | 44.615 | 11.92% | 1.05% |
| 　　　Node timing service（含结果捕获 / try_accept） | 198.782 | 53.12% | 4.66% |
| 　　　Node PMU 更新 | 34.655 | 9.26% | 0.81% |
| 　　　Node 日志路径 | 29.919 | 7.99% | 0.70% |
| 　　　余项：Node 其余工作 / 公共服务调用前后的包装 | 66.275 | 17.71% | 1.55% |
| 　　公共 ResultCommit 完成服务 | 1082.280 | 37.52% | 25.36% |
| 　　　后继地址准备 / 预取 | 281.665 | 26.03% | 6.60% |
| 　　　收集可推进 / 可完成事务 | 81.948 | 7.57% | 1.92% |
| 　　　事务仲裁与 service_cycle | 156.141 | 14.43% | 3.66% |
| 　　　应用完成结果 / RequestControl 更新 / 后继发布 | 155.690 | 14.39% | 3.65% |
| 　　　余项：公共提交服务其余工作（含入口准备、检查及观察代码；未进一步分时） | 406.836 | 37.59% | 9.53% |
| 　　短栈 / 栈服务路径 | 24.025 | 0.83% | 0.56% |
| 　　Instance（含 enter 接受；restore 使用独立路径） | 94.538 | 3.28% | 2.22% |
| 　　Primitive（含结果接受及 native return ingress） | 240.865 | 8.35% | 5.64% |
| 　　Complex stack 操作与结果接受 | 118.438 | 4.11% | 2.78% |
| 　　终态 / native boundary / restore recovery | 45.170 | 1.57% | 1.06% |
| 　　运行期写仲裁 | 38.524 | 1.34% | 0.90% |
| 　　identity / 访存描述符导出及事件检查 | 51.783 | 1.80% | 1.21% |
| 　　PMU finalize / frontier 刷新 | 40.402 | 1.40% | 0.95% |
| 　　余项：advance 包装及未细分工作（不能据此判为空闲） | 118.214 | 4.10% | 2.77% |
| 　Replay consume：向 SM-local memory 接入请求 | 784.303 | 18.38% | 18.38% |
| 　　consume 准备 | 62.305 | 7.94% | 1.46% |
| 　　就绪 / backlog 记账 | 43.430 | 5.54% | 1.02% |
| 　　直接及队列 offer（合并以容纳公共子计时） | 456.217 | 58.17% | 10.69% |
| 　　　Shared memory offer | 0.000 | 0.00% | 0.00% |
| 　　　Global / L1D memory offer | 315.277 | 69.11% | 7.39% |
| 　　　　L1D 请求基础准备 | 4.605 | 1.46% | 0.11% |
| 　　　　地址空间 / storage 路由 | 5.912 | 1.88% | 0.14% |
| 　　　　L1D 前端仲裁与拒绝路径 | 11.218 | 3.56% | 0.26% |
| 　　　　mem_fetch 分配与请求元数据 | 19.822 | 6.29% | 0.46% |
| 　　　　Cache access 及访问观察 | 164.801 | 52.27% | 3.86% |
| 　　　　Cache 返回后的状态 / 接受处理 | 73.431 | 23.29% | 1.72% |
| 　　　　余项：Global offer 外层分流及未细分工作 | 35.488 | 11.26% | 0.83% |
| 　　　接受 / 拒绝结果记账 | 26.471 | 5.80% | 0.62% |
| 　　　余项：offer 循环、快照构造与未细分工作 | 114.469 | 25.09% | 2.68% |
| 　　队列 drain / scan 策略 | 32.945 | 4.20% | 0.77% |
| 　　延期请求记账 | 48.278 | 6.16% | 1.13% |
| 　　consume PMU | 70.973 | 9.05% | 1.66% |
| 　　余项：consume 尾部、包装及未细分工作 | 70.156 | 8.95% | 1.64% |
| 　新任务接入及 retire transaction | 45.516 | 1.07% | 1.07% |
| 　request / warp / MSHR 状态观察 | 133.576 | 3.13% | 3.13% |
| 　legacy RT FIFO / writeback / L0 cache tick | 47.878 | 1.12% | 1.12% |
| 　legacy memory schedule / replay stall | 59.382 | 1.39% | 1.39% |
| 　完成检查、scoreboard / warp 释放 | 109.666 | 2.57% | 2.57% |
| 　余项：RT cycle 尾部与 caller active_lanes / issue 等未单独计时工作 | 162.623 | 3.81% | 3.81% |

## 6. 与旧 activity 百分比、窗口墙钟的关系

activity observer 的 advance 全部 exclusive 区段累加为 3065.160 CPU 秒，
其中 result_commit 为 486.975 秒，address 为 250.427 秒，Node 为 597.465 秒，
最外层余项为 696.250 秒。它们属于另一套计时起止点：子 scope 在进入函数后开始，
大栈帧入口、调用包装、索引检查等可以留在父项；公共 commit 的 address 子项又被单独扣除。
所以此前“result_commit 占 advance 15.9%”与本次 host 树的“公共服务占 37.52%”
**不能相互替换，也不能用相减计算新开销**。本次两棵树分别闭合、保留原始名称和口径，
不把 activity 的细项比例拼到 host 树中。最新结果并不推翻 advance 是主热点的结论。

窗口的墙钟顺序是另一层：

| 窗口阶段（调用顺序） | 墙钟秒 | 与 RT 时间树的关系 |
| --- | ---: | --- |
| coordinator prephase | 285.723 | coordinator 侧推进；不在 RT owner 树里 |
| worker scheduler | 498.134 | 多 owner 的执行与调度等待；RT 树位于 worker 的执行部分 |
| owner_commit | 0.244 | owner proposal 等窗口结果归并；不是 RT ResultCommit |
| coordinator postphase | 87.697 | coordinator 后处理；不在 RT owner 树里 |
| tail | 0.289 | 窗口尾部 |
| 未单独覆盖的窗口余项 | 0.309 | 明确保留 |
| **全部窗口** | **872.396** | 上述墙钟区段相加 |

仿真循环 874.771 秒还含窗口外的周期路径与循环开销；完整进程 960.064 秒又含 setup、
renderer 等区段。窗口外 5008 次 fallback cycle 的 RT 子计时此次采样为零；这是“没有采到
耗时”，不能声称它们的真实成本精确为零。shader 总体 / execute 使用另一采样流，不能据其
与 `rt_unit` 的差值构造严格闭合树。

## 7. 本次离线验证与复现

任务过程模式为 `compact_l0_l1`：增加真实日志上的计时验证，不修改 production 行为。
验证范围在开始前限定为：同一已合格输入、逐 owner 分母、包含关系、时间闭合与污染负例。
不需要重编译 renderer 或开展新的性能 A/B。

```bash
cd /home/liuql/projects/graphics-simulator-acceleration/vulkan-sim
python3 scripts/analyze_rtcore_flow.py \
  ../tmp/replay-advance-hotspots-20261005/activity/host-profile.log \
  --activity-log ../tmp/replay-advance-hotspots-20261005/activity/activity.log \
  --output doc/rtcore_flow_timing_20261006.json \
  --table ../tmp/replay-advance-hotspots-20261005/activity/rtcore-flow-table.md
```

检查内容与结果：

- 16 owner、112 项父子包含检查通过；所有被连接的区段使用相同 owner 采样分母，
  原始余项均非负；展开值与输出的 `estimated_cpu_ns` 在每记录 2ns 容差内一致。
- 每级 children + residual 等于 parent；独立 activity 的 16-owner exclusive 闭合通过。
- 对真实日志注入缺失 owner/stage、重复记录、错误采样分母及子项越过父项，分析器应拒绝。
  四项污染检查均被正确拒绝；将 Cache access 错当成 backend 子项的第五项也被拒绝。
- JSON 在独立 Python 进程重新生成后逐字节一致，报告内的细粒度表与脚本生成表一致。
  离线验证证据见 `../tmp/rtcore-flow-timing-20261006/validation.json`；该目录的 `verify.py`
  绑定本轮实际原始数据，执行污染检查、输入资格哈希与报告复现检查。
- 478 个绑定源码、配置、输入及二进制文件哈希复核不变。原运行的 16-owner PMU/last-cycle、
  16,676,112 GPU cycles、图像、PTX、ICNT hash、资源守恒和最终 quiescence 资格沿用原报告；
  本次没有新运行，也没有新增 ICNT 完整逐行对比。

## 8. 仍待单独观测的细节与下一步

本次能够可靠拆出公共服务，但还有边界缺口：

| 未单独计时部分 | 当前落点 | 补测方式 |
| --- | --- | --- |
| 各 producer 的 offer/写计划构造、engine 拷贝、try_accept | Node/Instance/Primitive/Complex/native return | 在 producer 接受入口增加一层独立、可嵌套的观察 scope，保留来源 |
| Private139 各 payload 阶段与本地 ACK | Private139 241.592 秒 | 在现有本地服务内细分 ready preparation、仲裁、服务、ACK |
| 外部 memory response/Context/PDS ACK handler | LSU / response 路径；未独立归因 | 在实际 response handler 计时，关联 owner，避免复用 legacy response_writeback 名称 |
| 公共提交服务剩余 406.836 秒 | 公共服务计时区段内的余项 | 区分入口帧/容器准备、检查、工作推进与观察成本；先做源码/低频采样，再扩展 observer |
| native return 的入口/大帧及纯操作成本 | Primitive / advance 父项，随 scope 起点不同而变化 | 外层 timer 与内部 body timer 成对观测 |
| 直接 / 队列 caller 各自的 Cache 子项 | 现有公共 offer 计时跨 caller 合并 | 用 caller×phase 两维观察标签补齐，不推算历史分摊 |

优先继续上轮的 Private139 / Address 候选准备复用主线：本地 Private139 241.592 秒，
公共服务中 Address 281.665 秒，合计约占 RT 调用 12.26%；这些是整个区段成本，
不是可以全部消除的预算。公共服务其余 406.836 秒也值得进一步归因。
上述缺口没有证据支持“全是空闲检查”或“都可事件跳过”。观测细分不改周期顺序、
资源授权、ACK 生效点、PMU 或跨 SM 语义；优化仍需要 default-off 对照与完整模型资格验证。

## 9. 源码定位与名称映射

源码定位均指本实验绑定的 worktree，行号来自冻结源码。

| 边界 | 源码入口 |
| --- | --- |
| RT caller 计时含 cycle / active_lanes / issue | [shader.cc:19317](../src/gpgpu-sim/shader.cc#L19317) |
| RT cycle 分段 | [shader.cc:25796](../src/gpgpu-sim/shader.cc#L25796) 到各 `record_rt_stage` 点 |
| advance wrapper | [shader.cc:12807](../src/gpgpu-sim/shader.cc#L12807) |
| advance 实际顺序 | [vulkan_ray_tracing.cc:54757](../src/cuda-sim/vulkan_ray_tracing.cc#L54757) |
| Node try_accept | [vulkan_ray_tracing.cc:41704](../src/cuda-sim/vulkan_ray_tracing.cc#L41704) |
| Instance-enter try_accept | [vulkan_ray_tracing.cc:47525](../src/cuda-sim/vulkan_ray_tracing.cc#L47525) |
| Primitive try_accept | [vulkan_ray_tracing.cc:48819](../src/cuda-sim/vulkan_ray_tracing.cc#L48819) |
| 公共事务服务与 completion apply | [vulkan_ray_tracing.cc:41860](../src/cuda-sim/vulkan_ray_tracing.cc#L41860)、[42505](../src/cuda-sim/vulkan_ray_tracing.cc#L42505) |
| 公共服务的旧 Node profiler 标签 | [vulkan_ray_tracing.cc:43838](../src/cuda-sim/vulkan_ray_tracing.cc#L43838)、[43868](../src/cuda-sim/vulkan_ray_tracing.cc#L43868) |
| Instance restore 专用 capture | [vulkan_ray_tracing.cc:47354](../src/cuda-sim/vulkan_ray_tracing.cc#L47354) |
| Context 写 ACK / PDS publication ACK | [vulkan_ray_tracing.cc:15098](../src/cuda-sim/vulkan_ray_tracing.cc#L15098)、[19403](../src/cuda-sim/vulkan_ray_tracing.cc#L19403) |
| Private139 写 ACK | [vulkan_ray_tracing.cc:37549](../src/cuda-sim/vulkan_ray_tracing.cc#L37549) |
| consume 顶层与 offer 子计时 | [shader.cc:12936](../src/gpgpu-sim/shader.cc#L12936)、[13284](../src/gpgpu-sim/shader.cc#L13284) |
| L1D 分段计时重置起点 | [shader.cc:11650](../src/gpgpu-sim/shader.cc#L11650)、[12030](../src/gpgpu-sim/shader.cc#L12030)、[12089](../src/gpgpu-sim/shader.cc#L12089) |

JSON 的 `legacy_refs` 保留真实 profiler kind/name 与正负系数；Node 自身为 `node -
node_result_commit`，公共服务单独显示。原始日志、模型行为和原计时名称均未被改写。
