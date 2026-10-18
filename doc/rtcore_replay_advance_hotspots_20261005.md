# 修复Robot输入后的replay advance热点归因

状态：本轮有界热点分析完成；2026-10-05。过程模式exploration_only，主agent串行执行。
用户授权继续replay advance热点分析。本轮不修改生产源码、模型参数、默认开关或语义合同。

## 固定范围和基线

使用当前优化工作树Simulator代码6fac956b（文档HEAD c76bf60a），修复后的独立renderer
ece73307a6e5dea9e72034928f2bfa1840c54eb2fae7a3ba272a4b28e3cbd101。
保持已资格化的固定Mesa/execution/config路径，Robot scene10/shader0，64×64、4spp，
Context480＋Private139、16SM/16Worker/H100、affinity136–159。replay events=on，
work frames=off作为当前分析基线；不以vendor基线对照，不重跑已否决的低收益微优化。

输入修复后的四臂完整等价证据见[Robot复现修复](rtcore_robot_timing_reproducibility_20261005.md)。
模型oracle为每owner398PMU＋末周期hash57476589c2cc813de666d5f1b7f669932b81bcabefcd8868f227a51bce7d7f10，
全局16676112cycle，图像hash190962c961775a60b8df36b92dc340562cfcff005c1200b4e09410c65cd9262f。

## 归因步骤

1. 冻结并记录实际源码、库、renderer、运行脚本和配置hash；核对实际映射库。
2. 在完整Robot的模拟阶段采集低频native cycles:user样本。保存样本量、阶段分布、
   leaf IP及调用链缺失率；大型frame超出DWARF采集窗口时，按符号/反汇编/行号定位，
   不伪造完整inclusive调用树。启动、BVH构建与仿真样本分开。
3. 优先核实native return的真正工作边界、Private139复制/排序/校验、阻塞候选维护、
   事务复制/栈探测；区分有效硬件转移和不变状态上的重复host准备。
4. 如native样本不足以连接整个advance预算，另跑已有window host profiler及activity observer，
   保留同一固定输入，period256。独立observer的inclusive/exclusive和外推CPU不能当作wall，
   native主采样不打开这些内部计时器。根据结果停止扩展，而非反复盲跑。
5. 完整运行必须退出0、模型PMU/周期/图像及PTX执行统计与修复oracle一致，并检查实际资源
   quiescent/lifecycle_conserved及事件集合排空。关闭逐条ICNT日志时保留stream/content digest
   及数量对照，明确不声称该臂额外完成逐字节日志比较。
6. 交付有界结果、热点的可归因重复工作、成本/风险、按收益排序的下一项实验；
   不从采样比例直接声称优化速度，不直接实现未评审的whole-owner跳跃。

## 观察边界和风险

perf地址、调用链、host CPU时间、activity计数和采样周期均为O/V观测元数据，不新增
硬件carrier/位宽、请求generation/epoch或硬件PMU。已有硬件周期、带宽、age/width、
资源寿命、ACK、atomic和ICNT窗口边界不变。稳定RTcore design/common只读；无架构晋升。
Shared352保留周期回退、Perfect memory并行化仍延期。

本轮不并行运行自身renderer或编译，不终止外部用户进程。检查affinity与delegated CPU quota；
无可写quota则明确仅使用24逻辑CPU affinity及watcher，不宣称硬quota。采样丢失、未知栈、
频率变化、周期采样偏差、observer自身成本和外部主机负载均需记录，不能用来事后校正收益。
历史compact缺offset和3项陈旧索引保留；新事件偏移、当前必要hash及checkpoint另验。

原始证据目录：workspace `tmp/replay-advance-hotspots-20261005/`。

## 原生采样结果

完整native运行退出0。16个owner全部398项PMU＋末周期、PTX执行统计、20个shader文件、
图像、ICNT stream/content digest和实际资源quiescence均匹配修复后的oracle。
本臂关闭逐条ICNT文件，不能声称又进行了完整日志逐字节比较。

perf使用`cycles:u -F19 --clockid mono --timestamp --call-graph dwarf,8192`，
捕获100264个样本，报告lost=0；按每个样本的period加权，而非直接按样本数量计算百分比。
第一条可识别CORE执行样本至最终gpu_sim_cycle打印之间为推断的仿真区间：
monotonic 4676960.173055193–4677802.512425089，842.339s、96775个样本，
period权重23956127087449。没有捕获到准确kernel enqueue标记，不能把这个推断边界当作
精确启动/仿真分段计时。前段3333样本、权重619122059033；后段156样本、权重37396215445。
它们从以下仿真区间排名中排除。

| 物理函数的leaf样本 | 仿真区间用户CPU周期权重占比 | 解释 |
|---|---:|---|
| ResultCommit `<false>` | 6.740% | 当前frames=off入口及其函数体 |
| memset | 5.282% | 大部分调用者未恢复，不能全部算作RTcore |
| memmove | 4.927% | 同上，不能把全部成本等同于事务复制 |
| RTUnit::cycle | 3.410% | 包含advance外的RTUnit工作，不能直接加到advance预算 |
| native return ingress | 1.782% | 每次Primitive service仍调用的resubmit入口 |
| Private139 address prepare | 1.462% | 不含其被调函数和入口上级frame成本 |
| Private139 service | 0.936% | 不能据此精确分出复制/排序的成本 |
| Private139 ready-age observe | 0.904% | age观察和排名准备，不能省略硬件age/PMU语义 |
| Private139 address select | 0.899% | 选择工作，包括有效候选与无进展检查 |

百分比分母是该区间进程的用户CPU周期采样权重；不是GPU仿真cycle、静态指令数、
wall份额或可直接实现的加速比。advance之外也有SIMT流水线热点，本轮不据此转移优化主线。

### 入口栈探测

用冻结ELF的物理符号、leaf offset和实际反汇编核对，限定到入口stack-clash probe的IP区间：

| 入口 | frame bytes，不含push | probe相对IP半开区间 | probe/该函数权重 | probe/仿真区间权重 |
|---|---:|---|---:|---:|
| ResultCommit `<false>` | 788056 | [0x15,0x26) | 83.119% | 5.602% |
| ResultCommit `<true>` | 17912 | [0x12,0x23) | 本基线无样本 | 本基线无样本 |
| native return ingress | 355392 | [0x24,0x35) | 86.401% | 1.540% |
| Private139 service | 125080 | [0x15,0x26) | 8.118% | 0.076% |

这些是C++宿主临时栈帧及安全探测，不是硬件存储容量。四个按时间等宽区间中，
ResultCommit probe占比分别4.713/5.152/5.812/7.291%，native probe为
1.347/1.456/1.574/1.906%；热点存在于全程，但占比随尾部活跃SM减少而变化。
该观察确认重复入口成本仍在，不能追认旧WKND 16W work-frame实验为成功，也不能从其
CPU占比推导Robot wall收益。此前1W有收益、16W没有稳定收益的判断不变。

### 回溯覆盖限制与内存操作来源

保留原始完整解码、单独仿真区间解码及29个至多30s区间解码。不同解码起点会改变DWARF
恢复覆盖，原始第一种解码严重漏掉worker调用链；过滤诊断可恢复部分同一事件的栈。
最终分析使用分段结果，leaf IP/period始终来自独立`-G`导出并按PID/TID/time/period逐条连接，
全部100264事件一一对应，ELF load base与所选四个实际函数一致。未靠重跑负载替换样本。

分段解码后93.339%的仿真采样权重没有恢复栈，1.288%仅有一个frame，
未知leaf权重0.406%。大frame超过8KiB窗口是已知限制；本轮没有证明所有解码缺失均由它
造成。不能构造可信的完整inclusive调用树，也不能以有限回溯样本按比例外推未恢复的调用者。

memset/memmove及其他memcpy变体合计10.233%的用户周期权重；其中93.735%无法恢复
直接调用者。已确认来源包括fetch_target::copy_active_state、Private139 address prepare、
Node/Primitive/Instance的service及事务处理；只构成局部来源证据。
copy_active_state已经按配置容量复制active slot数组，并非无条件拷贝整个固定容量数组。
大事务副本负责失败时回滚，不能直接换成原位修改。**大事务复制尚未完成可信的成本归因，
不能把10.233%全部列为可消除的advance成本。**

## 源码中的重复工作与边界

1. `vulkan_ray_tracing.cc:50133`的native return入口，先建立约347KiB frame，再扫描owner的
   resident records、resubmit_pending与pending lane mask。实际选中后保留原map/lane顺序，
   在约50700行成功提交一次后返回。它不是每次调用都完成一个返回事务。此前Primitive
   work-frame尝试只是把大frame移入仍然每周期调用的callee，没有消除该入口开销。
2. `vulkan_ray_tracing.cc:36963`起的Private139候选准备每次复制并校验ready vector，
   随后按reservation age或所选策略排序；约37058行才检查既有input_wait证书。
   完整native运行累计14383254次input-wait、3894769次producer-wait、160604次frontier-wait
   记账。它们说明重复等待检查存在，不能等同于相同数量的独立排序，也不能全部删除。
   当前exec继承策略、RR=off；其他策略可能依赖本周期age、cursor、端口、PMU和动态优先级。
3. `vulkan_ray_tracing.cc:54757`的整个driver仍顺序调用base/Private139/root/Node/Instance/
   Primitive/Complex/boundary等组件。events=on已替换许多事务扫描，但没有让整个组件调用
   自动消失。此前否决的Node prepare/wakeup跳过候选不能直接恢复启用。
4. activity timer位于callee函数体内，入口probe发生在scope构造之前；ResultCommit probe会
   记到其上级Node，native return probe会记到Primitive。advance exclusive同样包含driver
   外壳、scratch初始化、计时边界间隙及尚未单独覆盖的工作，不能叫作“空闲时间”。

## 整个advance的阶段预算

独立activity＋window host profiler完整运行退出0，同一套模型、PMU、PTX、图像、shader、
ICNT digest和实际资源排空资格全部通过。初次资格脚本只从run.log读取ICNT stream，
因此失败；开启host profiler后该报告写入host-profile.log。保留原失败，修正报告来源后
严格要求恰好一条、数量及两个digest全部相等；没有放宽或跳过ICNT对照。

activity为16owner×14stage、period256。先按各owner的opportunities/samples外推，再聚合，
没有把所有owner简单乘统一常数。16个owner的采样原始时间均满足：
**全部stage的exclusive之和＝advance的inclusive**；slot_checks也逐stage满足
empty＋future＋eligible闭合。各阶段外推calls约1.976亿，boundary为每周期三次调用，
不应误认为多完成了三倍硬件事务。

| 阶段，exclusive | 外推聚合CPU秒 | 占advance |
|---|---:|---:|
| advance外层及未单列工作 | 696.250 | 22.715% |
| Node | 597.465 | 19.492% |
| ResultCommit | 486.975 | 15.887% |
| Address | 250.427 | 8.170% |
| Private139 | 237.866 | 7.760% |
| Primitive，含native return | 228.953 | 7.470% |
| base | 171.270 | 5.588% |
| Complex | 99.281 | 3.239% |
| Instance | 97.348 | 3.176% |
| boundary | 75.809 | 2.473% |
| sideband | 38.305 | 1.250% |
| root | 35.203 | 1.149% |
| PMU | 28.260 | 0.922% |
| runtime writes | 21.747 | 0.709% |
| 合计 | **3065.160** | **100%** |

这是所有worker累计的宿主CPU估计，不是960秒wall的互斥分段，也不等于GPU时间。
周期采样的相位、observer时钟开销、调用边界和周期变化会影响外推精度。独立host observer
估计advance为2884.812 CPU秒；两套观察相差6.25%，不是置信区间，不能跨observer相减
来“精确”补未计时成本。表内闭合提供非重叠预算，但不使估计自动变成真实wall。

既有host子阶段还能提供局部线索：Node inclusive估计1456.525 CPU秒，其中
node_result_commit inclusive为1082.280秒；其下result_address/collect/arbitrate/apply分别为
281.665/81.948/156.141/155.690秒。大frame入口在内层timer之前，跨层差值还含边界工作；
这些inclusive行不能与上表exclusive行相加。Node service子段约198.782秒，scheduler begin
75.239秒、root_control的阶段范围153.385秒，也说明外层696秒不全是空循环。

### 没有报告progress的调用

host采样中Private139有93.507%的调用未报告progress，但这些调用仅占该组件CPU的
61.941%；Primitive为98.699%调用、93.770%组件CPU；Node为78.392%调用、63.103%组件CPU。
Node行含嵌套ResultCommit与Address，不能重复求和。no_progress不是“完全没有副作用”：
这些调用仍可能推进age、stall/PMU、检查依赖和带宽、发布当周期可见的状态。
只按bool返回false跳过整个service，不能保证模型等价。

activity外推loop_iterations为Private139约25.044亿、Address约14.792亿、ResultCommit约
17.684亿，而Node/Primitive/Instance被probe的槽均为eligible，empty/future probe计数为0。
这支持“事务事件索引已经消除了这批空槽扫描，但组件入口与候选准备仍按周期运行”的判断。
loop_iterations是不同插桩位置的累计访问数，不是硬件操作或同一排序重复次数。

## 与完整仿真流程的关系

window profiler记录211631个窗口、16671104个窗口CORE ticks、5008次fallback cycle，
恰好合计16676112；窗口闭合检查通过，所有worker order/context/ICNT descriptor/RT LSU
pending错误计数为0。窗口total wall为872.396秒：

| 非重叠窗口阶段 | wall秒 | 占窗口wall |
|---|---:|---:|
| coordinator prephase | 285.723 | 32.751% |
| worker scheduler，含worker执行与等待 | 498.134 | 57.100% |
| owner commit | 0.244 | 0.028% |
| coordinator postphase | 87.697 | 10.052% |
| tail | 0.289 | 0.033% |
| 未归入上述子阶段的闭合余量 | 0.309 | 0.035% |

完整simulation_loop为874.771秒，本臂进程树wall为960.064秒、CPU5442.662秒；
循环外还有启动、scene/BVH准备及退出/文件转换。native臂wall933.076秒、CPU5393.917秒，
包含perf子进程成本。两者开了不同观察工具且各仅一次，**不能用这个差值声称优化收益或
精确observer开销**。worker active CPU实测4822.131秒；advance是其内部大项，尚不能认为
整个advance只占3.4%，也不能把aggregate CPU预算与窗口wall直接加减。

pre＋post约占窗口wall42.8%，因此继续降低advance CPU也不能自动消除共享层的串行时间。
这只限定未来端到端收益的评估范围，本轮不转做coordinator优化。

## 下一轮的有界优先级

1. **优先研究Private139与Address候选准备去重。** 两个exclusive阶段合计488.293 CPU秒、
   15.930% advance，并存在大量重复访问；这是值得先拆出的预算，不是可全部消除的收益。
   从现有producer的ready增删/依赖revision与已资格化等待证书出发，区分不变成员列表、
   当周期动态排名和硬件逐周期记账。先shadow验证同一周期的候选、tie-break、grant、PMU，
   再实现default-off host视图缓存/blocked准备分离。不能直接复用已否决的Node跳过逻辑，
   也不能把软件缓存revision当作新的硬件generation字段。
2. **native return入口保持小范围实验。** 先在轻量frame中判定/选择原先同一warp与lane，
   有真正事务时才进入大工作frame；保持最多一次成功提交及原校验/回滚/错误行为。
   当前可归因probe仅为全进程仿真用户周期权重1.540%，自身leaf1.782%，单独收益有限，
   不以此承诺超过既有3%wall门槛；也不重复此前仅移动frame的Primitive候选。
3. **大事务复制暂不改。** 需要先补可信调用者和copy/clear次数/字节观测，才判断哪些是
   不变状态的重复复制，哪些是必要的事务隔离。当前10.233% bulk权重不足以支持原位改造。
4. 既有ResultCommit/Complex work-frame候选保持默认off；旧16W不稳定收益不追认。
   此次固定Robot正确性证明解决了输入资格，不构成新的候选配对性能结论。

未来性能验证继续使用修复后的同一输入与冻结路径，正式计时关闭perf/host/activity observer，
至少六组交错配对，模型资格先行；按既有至少5/6正向且wall收益中位≥3%的门槛判断应用资格。
Shared352、atomic、ACK、内存延迟、bank/width/age、ICNT仲裁和硬件PMU保持当前合同。
不能从本轮有界分析得出RTcore或单Worker Simulator已经没有优化空间。

## 证据、版本与收尾

478项源码/头文件/库/renderer/固定输入/运行包装hash在两组运行前后完全一致。
本轮只有文档、诊断包装和compact控制状态变化，没有编译或生产代码修改。
无可写delegated quota，affinity136–159及watcher生效；native/activity分别有456/327条
affinity修正记录，允许CPU的busy中位约28.92%/31.09%，外部负载没有用于校正收益。
解码/分析在同一CPU范围低优先级串行执行，没有并行自身renderer或终止外部进程。

完整字段、原始数据索引及关键文件hash见[结构化结果](rtcore_replay_advance_hotspots_20261005.json)。
两个qualifier均通过；16owner stage时间闭合及probe分类闭合通过。
compact全量validator仍在历史缺offset处失败；旧日志前缀保留、新事件offset及最新checkpoint
hash单独验证，不声称整个控制档案validator通过，也没有重写历史3项陈旧索引。
