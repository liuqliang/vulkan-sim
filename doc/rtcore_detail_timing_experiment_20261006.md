# RTcore 缺失边界补测实验（2026-10-06）

状态：实现、小场景对照及完整 Robot 补测均已完成并通过资格验证。绑定现有 acceleration worktree，源码基线
`6fac956b`（报告 HEAD `a2c3acf3`），不引入其他分支的架构修改。

## 问题与测量边界

上一轮 [全流程预算](rtcore_flow_timing_20261006.md)留下三类缺口：producer 接受结果的
成本未单列；外部 Context/PDS ACK handler 未单列；公共 ResultCommit 1082.280 CPU 秒
中有 406.836 秒未被内部四个计时覆盖。不能把它们直接视为空闲或 Node 自身工作。

新增默认关闭的 `VULKAN_SIM_HOST_RT_DETAIL=1` 观察项，依赖现有 host profiler 的
FUNCTION_UNIT 采样机会与 owner 归属；不新建采样流，不引入硬件字段或功能 tags。
所有计时数据为 Simulator O/V，不改变 M/H、请求次序、周期、带宽、资源授权或 ACK 生效点。

测量区段：

- Node、Instance-enter、Primitive 的接受 helper 在调用点计时，覆盖被调用函数的入口帧。
  Instance restore 单列，保持独立路径；Complex 结果处理与 native resubmit 单列。
  native resubmit 可以由公共 apply 路径触发，先报告其 inclusive 成本，不全部归到 Primitive。
- 外部 Context runtime-write 与 PDS publication ACK 在实际 response-handler 调用点计时，
  计入响应路径，不能挂到 legacy RT response_writeback 下。测量整个 handler，不将其名称
  误称为仅 `accept_ack` 操作或硬件访存延迟。
- 公共提交服务既在外层 wrapper 计时，也在 impl 函数体入口计时，并分离 impl 初始化。
  外层减 body 包含函数入口帧、返回与计时边界开销；不能声称是精确 stack-probe 时间。
  body 减初始化与现有 Address/Collect/Arbitrate/Apply，保留真实的尾部/未覆盖余项。
  旧 Node-tag 的公共服务时间减外层调用，保留调用前后 gate/观察与包装余项。

## 修改与验证顺序

过程模式 `l2_lite`：少量跨文件纯观察修改，已具备完整固定输入资格工具。
主要风险是错接父子计时、重复相加、遗漏早退、改变编译布局及误判观察成本。
用 RAII 保留早退计时，在调用点覆盖 callee 入口，不移动功能语句或增加共享写。
默认 gate=off；开关不得驱动任何功能决定。计时 counter 保持 owner-local。

1. 扩展独立的 RT detail counter 家族，沿用 owner/window 的分母和输出方式；新增起止点。
2. 编译 ≤16 jobs、24 CPU affinity；对小场景做 detail off/on 完整对照，核对模型证据。
3. 完整 Robot 64×64、4 spp、16 SM/16W/H100、Context480+Private139、events on、
   work frames off、详细 ICNT trace off。新 detail on，host profiler period=256，
   原 activity observer 同样保持 period=256。
   复用修复后的 renderer/input/config；不与外部任务同时写相同 run 目录。
4. 核对 16-owner PMU+last-cycle、GPU cycles、图像、PTX、ICNT summary digest、
   资源守恒及最终 quiescence。新增观察输出不纳入模型语义签名。
5. 在每个 owner 的原始采样纳秒上检查同分母与包含关系，再展开 CPU 秒；
   非包含子项单列，不能强行相减。既有 frozen 文件仅允许本任务列明的 profiler/source/library
   改变，renderer、模型输入、配置及其他源码必须保持绑定。
6. 新报告保留总树、细项、明确余项、样本数、观察成本与未测限制；提交代码和结果。

本实验不宣称加速；新旧 profiler 起点与时钟读取数量不同，不能从两次绝对时间差推导优化收益。
Shared352 不改执行路径；Perfect-memory 并行优化、同步语义及硬件架构均不在本次范围。

## 已完成的局部验证

新增 `rt_detail_stage` / `window_rt_detail_stage` 共 13 个区段；source edit 仅限
host_sim_profile.{h,cc}、shader.cc 与 vulkan_ray_tracing.cc。
初次编译缺少 Embree include 路径；补齐与原依赖相同的 CPATH 后完整 release 构建通过。
独立 profiler probe 检查 owner guard、早退析构、嵌套包含、嵌套 offer context 恢复、关闭输出，均通过。

Robot 16×16、1 spp、16SM/16W/H100 的 detail off、初版 detail on、最终 detail on 三次完整运行：
725,172 cycles、16-owner PMU/last-cycle、image、PTX、ICNT digest、shader、renderer 与
资源 quiescence 均一致。最终版本时间树 224 项逐 owner 闭合/分母检查通过。
三次墙钟 106.566 / 107.130 / 104.375 秒；这是观察开关资格检查，不能据此声称加速或量化扰动。
证据：`../tmp/rtcore-detail-timing-20261006/smoke-qualification.json`。

## 完整 Robot 结果

完整运行墙钟 **952.658 秒**，进程树 CPU **5436.879 秒**；模型资格通过：
16,676,112 GPU cycles、16 个 owner 各 398 PMU 字段与 last-cycle 的签名
`57476589c2cc813de666d5f1b7f669932b81bcabefcd8868f227a51bce7d7f10`，
图像 `190962c961775a60b8df36b92dc340562cfcff005c1200b4e09410c65cd9262f`，
1653 行 PTX 执行统计与各列合计均同原完整运行。
ICNT 17,170,267 records，digest `0xa4b96cbf177f1a41`、content `0x0d3d74ddc2e41c24`
相同。资源守恒、队列 drain、completion mailbox、终态 quiescence 通过。
本轮没有 ICNT 全日志逐字节对比，也没有新优化的 A/B 收益测试。

完整数据与方法见 [细粒度时间树 JSON](rtcore_detail_timing_20261006.json) 和
[资格/帧大小/校准证据](rtcore_detail_timing_evidence_20261006.json)。
原始数据：`../tmp/rtcore-detail-timing-20261006/detail/`。
运行中及结束后 478 个冻结文件均未改变；相对原基线仅四个列明的观察源码文件与
Simulator library 改变。renderer、输入、配置、其余源码维持原资格绑定。

### 总预算：不可混用两次 profiler 的绝对值

本次 window host observer 推算 RT 调用 **4450.234 CPU 秒**，其中 advance
**3070.855 秒（69.00%）**、consume **787.822 秒（17.70%）**。
这是 16 owner 累加，不是墙钟；新的时钟读取、counter 记录与编译布局也在诊断预算中。
上轮 RT 4267.141 / advance 2884.812 秒不能直接与它相减计算变化。
独立 activity observer 的 advance 为 3038.994 秒，单独闭合；不拼入 host 树。

### Producer 接受与结果处理

| 区段 | 推算 CPU 秒 | 占 RT 调用 | 原始采样调用数 | 说明 |
| --- | ---: | ---: | ---: | --- |
| Node 接受 helper | 40.864 | 0.918% | 48,120 | 在调用点计时，包含 callee 入口帧 |
| Instance-enter 接受 helper | 7.082 | 0.159% | 18,315 | 未拆开 offer / engine copy / try_accept 内部步骤 |
| Primitive 接受 helper | 7.250 | 0.163% | 5,104 | 包含 callee 入口帧 |
| Complex ready-result 处理 | 20.262 | 0.455% | 10,658 | 比纯 try_accept 范围更宽，含结果准备与该区段的工作 |
| Instance restore 接受 | 0.000 | 0.000% | 0 | 本次未采到；不能说明其他 workload 没有成本 |
| Native resubmit 接受 | 0.000 | 0.000% | 0 | 不覆盖每周期 native-return ingress 的入口与无工作检查 |

前四项合计 **75.458 CPU 秒，约相当于 RT 调用的 1.70%**。
计时调用包含 backpressure/rejected 尝试，不是 unique successful commit 数。
Node 自身总区段仍为 374.764 秒、Instance 96.791 秒、Primitive 236.534 秒、
Complex 120.322 秒；接受只是它们的一部分，不能因此推断整个单元已无优化空间。
Native 接受可以嵌套于公共 apply；分析器单列 inclusive 数值，不重复加入 Primitive/RT 总量。

### ACK：区分立即调用和后续响应

| 区段 | 推算 CPU 秒 | 原始采样调用数 | 归属 |
| --- | ---: | ---: | --- |
| Context ACK，L1D offer 内 | 0.000 | 0 | 已在 L1D backend 内；本次未采到 |
| PDS ACK，L1D offer 内 | 0.000 | 0 | 已在 L1D backend 内；本次未采到 |
| Context ACK，后续 response | 0.489 | 659 | 独立响应区段，不加到 RT 根计时 |
| PDS ACK，后续 response | 0.409 | 639 | 独立响应区段，不加到 RT 根计时 |

后两项合计 **0.898 CPU 秒**；它们是整个对应 handler 的 host 成本，包含数据写入/校验/
accept_ack/就绪索引等，不是纯 ACK 算法时间，更不是 L2/DRAM 延迟。
两类响应每 owner 最少 30 / 26 个采样调用，精度有限；零样本不能当成路径不存在。
Private139 本地写 ACK 仍计入原 Private139 服务，不属于本表的外部 handler。
未为全部输入 read-response/fill handler 增加新 timer；本表也不能冒充整个 memory response 总成本。

### 公共 ResultCommit 原余项的拆分

本次旧 Node-tag 公共服务预算 **1279.756 秒**。其直接闭合拆分如下：

| 互不重叠的区段 | 推算 CPU 秒 | 占公共服务 |
| --- | ---: | ---: |
| 调用前后 gate / 检查 / 包装与观察工作 | 65.058 | 5.08% |
| callee 入口帧、返回及计时边界成本 | **398.910** | **31.17%** |
| impl 初始化 / 检查 / 观察准备 | 33.313 | 2.60% |
| Address | 286.853 | 22.41% |
| Collect | 82.751 | 6.47% |
| Arbitrate | 161.348 | 12.61% |
| Apply | 152.781 | 11.94% |
| body 尾部及未覆盖 / 观察边界成本 | 98.741 | 7.72% |
| **总计** | **1279.756** | **100%** |

嵌套关系为：旧公共服务 1279.756 → 外层调用 1214.698 → body 815.788。
每级残差对应上表，不重复相加。Common call/body/setup 均有 **771,556 个原始采样调用**，
每 owner 至少 29,463 个。owner-wise 展开约 **197,588,479 次调用**，不是 unique transaction 数。

**当前最明确的新归因是入口边界：398.910 秒约占 advance 12.99% / RT 调用 8.96%。**
这是本次新诊断的边界差值，不能将它等同于此前 406.836 秒余项的逐字节“还原”，
也不能声称全部可省掉。旧余项没有覆盖新的观察调用，各项起止点与采样噪声不同。

### 栈帧与观察边界校准

冻结原 library 的 common impl<false> 栈分配为 **788,056B**；新诊断版本 **788,088B**，
仅多 32B；两者都先逐页触碰 **192 × 4096B**，然后进入函数体计时。
这说明大帧并不是本轮 timer 新造的；该帧是宿主 C++ 临时状态，**不是 RTcore 硬件存储容量**。
汇编证据：原始目录 `baseline-common-entry-assembly.txt` 与 `detail-common-entry-assembly.txt`。

完整运行的原始 call-minus-body 平均为 **2018.9ns/采样调用**。
独立 shared observer DSO + 空 noinline callee 的重复校准约 **199.5–200.6ns/采样调用**。
后者只说明计时边界开销的量级，不能直接从工作负载总量中扣除；调用环境、cache 与
编译代码不完全相同。两者差距与 192 页入口循环、上一轮 native profiling 的入口热点相符，
支持把大帧入口列为优先优化对象；不构成“精确纯 stack-probe 时间”证明。

### 验证、限制与下一步

- 新分析器在原始纳秒上通过 **224 项逐 owner 包含/闭合/同分母检查**；所有差值非负。
- 四项新 detail 污染输入（缺记录、重复、错分母、body 超过 caller）均被拒绝。
  新 JSON 可逐字节复现；旧合格数据通过扩展后的分析器，旧 JSON 也逐字节相同。
- `scripts/test_host_rt_detail.py` 编译实际 observer，验证 early return、无效观察 owner、
  nested offer context 恢复、nested CPU 包含和 gate-off 输出；无需 CUDA workload。
- window 外的新 detail 本次采样调用数为零，不能声称其真实成本精确为零。
- 本次是纯观察与固定场景验证；周期采样含相位偏差，timer 自身成本在预算中。
  完整新旧墙钟 952.658 / 960.064 秒不是受控性能 A/B。

下一步优先研究**减少每周期公共提交入口的大帧预留/逐页触碰**：保留轻量周期调度、
准备与 PMU 的原有语义，将大型临时状态的进入时机与确实要处理的事件/事务关联。
它与已否定的“仅凭 no-progress 跳过整组件”不同，不能关闭必要准备或统计。
本次未重新开启旧 work-frame/component-skip 优化，也未给新方案发放收益资格。
Private139 / Address 准备复用仍是原主线的候选方向。
生产者的 offer/engine copy/try_accept 更细拆分、公共 gate/尾部余项的纯功能/观察分离仍未闭合；
当前证据足以先判断接受与 ACK 不是这里的主热点，而不是宣布 RTcore 已没有优化空间。

## 完整细粒度树

下表由分析器生成；同级子项加余项等于父项。外部 response 和 native 接受为单列 inclusive
区段，未加到根；父/子预算不得重复累计。

| 层级 / 阶段 | 累计 CPU 秒 | 占父阶段 | 占 RT 调用 |
| --- | ---: | ---: | ---: |
| RT 功能单元调用区段（cycle + caller/issue） | 4450.234 | 100.00% | 100.00% |
| 　周期入口 / resident 准备 | 36.224 | 0.81% | 0.81% |
| 　Replay advance | 3070.855 | 69.00% | 69.00% |
| 　　周期调度状态准备 | 77.647 | 2.53% | 1.74% |
| 　　基础 replay tick | 177.254 | 5.77% | 3.98% |
| 　　Private139 本地 payload 服务（含本地写 ACK） | 239.011 | 7.78% | 5.37% |
| 　　Root / RequestControl admission | 149.044 | 4.85% | 3.35% |
| 　　Node 自身及 producer-side 接受 | 374.764 | 12.20% | 8.42% |
| 　　　Node 顺序 / 候选准备 | 43.116 | 11.50% | 0.97% |
| 　　　Node timing service（含结果捕获 / try_accept） | 200.987 | 53.63% | 4.52% |
| 　　　　Node 结果接受 helper（含入口帧） | 40.864 | 20.33% | 0.92% |
| 　　　　余项：未单独计时的工作 | 160.123 | 79.67% | 3.60% |
| 　　　Node PMU 更新 | 33.486 | 8.94% | 0.75% |
| 　　　Node 日志路径 | 29.093 | 7.76% | 0.65% |
| 　　　余项：Node 其余工作 / 公共服务调用前后的包装 | 68.082 | 18.17% | 1.53% |
| 　　公共 ResultCommit 完成服务 | 1279.756 | 41.67% | 28.76% |
| 　　　公共提交外层调用 | 1214.698 | 94.92% | 27.30% |
| 　　　　公共提交 impl 函数体 | 815.788 | 67.16% | 18.33% |
| 　　　　　impl 初始化 / 检查 / 观察准备 | 33.313 | 4.08% | 0.75% |
| 　　　　　后继地址准备 / 预取 | 286.853 | 35.16% | 6.45% |
| 　　　　　收集可推进 / 可完成事务 | 82.751 | 10.14% | 1.86% |
| 　　　　　事务仲裁与 service_cycle | 161.348 | 19.78% | 3.63% |
| 　　　　　应用完成结果 / RequestControl 更新 / 后继发布 | 152.781 | 18.73% | 3.43% |
| 　　　　　余项：body 尾部与未覆盖工作 / 观察边界成本 | 98.741 | 12.10% | 2.22% |
| 　　　　余项：callee 入口帧、返回及观察边界成本（不能精确等同 stack probe） | 398.910 | 32.84% | 8.96% |
| 　　　余项：公共服务调用前后 gate / 检查 / 包装与观察工作 | 65.058 | 5.08% | 1.46% |
| 　　短栈 / 栈服务路径 | 24.042 | 0.78% | 0.54% |
| 　　Instance（含 enter 接受；restore 使用独立路径） | 96.791 | 3.15% | 2.17% |
| 　　　Instance-enter 结果接受 helper | 7.082 | 7.32% | 0.16% |
| 　　　Instance restore 结果捕获 helper | 0.000 | 0.00% | 0.00% |
| 　　　余项：未单独计时的工作 | 89.709 | 92.68% | 2.02% |
| 　　Primitive（含结果接受及 native return ingress） | 236.534 | 7.70% | 5.32% |
| 　　　Primitive 结果接受 helper（含入口帧） | 7.250 | 3.06% | 0.16% |
| 　　　余项：未单独计时的工作 | 229.284 | 96.94% | 5.15% |
| 　　Complex stack 操作与结果接受 | 120.322 | 3.92% | 2.70% |
| 　　　Complex ready-result 处理 | 20.262 | 16.84% | 0.46% |
| 　　　余项：未单独计时的工作 | 100.061 | 83.16% | 2.25% |
| 　　终态 / native boundary / restore recovery | 47.091 | 1.53% | 1.06% |
| 　　运行期写仲裁 | 42.577 | 1.39% | 0.96% |
| 　　identity / 访存描述符导出及事件检查 | 53.715 | 1.75% | 1.21% |
| 　　PMU finalize / frontier 刷新 | 38.421 | 1.25% | 0.86% |
| 　　余项：advance 包装及未细分工作（不能据此判为空闲） | 113.887 | 3.71% | 2.56% |
| 　Replay consume：向 SM-local memory 接入请求 | 787.822 | 17.70% | 17.70% |
| 　　consume 准备 | 58.228 | 7.39% | 1.31% |
| 　　就绪 / backlog 记账 | 44.893 | 5.70% | 1.01% |
| 　　直接及队列 offer（合并以容纳公共子计时） | 464.031 | 58.90% | 10.43% |
| 　　　Shared memory offer | 0.000 | 0.00% | 0.00% |
| 　　　Global / L1D memory offer | 327.384 | 70.55% | 7.36% |
| 　　　　L1D 请求基础准备 | 4.554 | 1.39% | 0.10% |
| 　　　　地址空间 / storage 路由 | 6.145 | 1.88% | 0.14% |
| 　　　　L1D 前端仲裁与拒绝路径 | 11.575 | 3.54% | 0.26% |
| 　　　　mem_fetch 分配与请求元数据 | 19.423 | 5.93% | 0.44% |
| 　　　　Cache access 及访问观察 | 166.317 | 50.80% | 3.74% |
| 　　　　Cache 返回后的状态 / 接受处理 | 71.015 | 21.69% | 1.60% |
| 　　　　　L1D offer 内 Context ACK handler | 0.000 | 0.00% | 0.00% |
| 　　　　　L1D offer 内 PDS ACK handler | 0.000 | 0.00% | 0.00% |
| 　　　　　余项：未单独计时的工作 | 71.015 | 100.00% | 1.60% |
| 　　　　余项：Global offer 外层分流及未细分工作 | 48.354 | 14.77% | 1.09% |
| 　　　接受 / 拒绝结果记账 | 26.845 | 5.79% | 0.60% |
| 　　　余项：offer 循环、快照构造与未细分工作 | 109.802 | 23.66% | 2.47% |
| 　　队列 drain / scan 策略 | 31.640 | 4.02% | 0.71% |
| 　　延期请求记账 | 46.882 | 5.95% | 1.05% |
| 　　consume PMU | 74.681 | 9.48% | 1.68% |
| 　　余项：consume 尾部、包装及未细分工作 | 67.467 | 8.56% | 1.52% |
| 　新任务接入及 retire transaction | 44.096 | 0.99% | 0.99% |
| 　request / warp / MSHR 状态观察 | 137.116 | 3.08% | 3.08% |
| 　legacy RT FIFO / writeback / L0 cache tick | 46.447 | 1.04% | 1.04% |
| 　legacy memory schedule / replay stall | 52.703 | 1.18% | 1.18% |
| 　完成检查、scoreboard / warp 释放 | 108.496 | 2.44% | 2.44% |
| 　余项：RT cycle 尾部与 caller active_lanes / issue 等未单独计时工作 | 166.476 | 3.74% | 3.74% |
