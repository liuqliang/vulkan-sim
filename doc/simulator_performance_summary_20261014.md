# Simulator累计速度、CPU效率与当前时间拆分

2026-10-14整理；首次归因补测于11:02:10（UTC+8）完成，已纳入随后完成的准备阶段四步实现与验证。
本次汇总更新由主agent按compact_l0_l1执行；仅整合已有结果。
覆盖此前有可追溯证据的连续单SM优化、S1–S9、01–08、多SM Worker/owner分片、窗口协议、
RTcore事件调度及共享存储层实验，不只记录最近lane/work-frame复测。
48项证据分组与逐项出处见[结构化报告](simulator_performance_summary_20261014.json)：原46组历史记录，
另加准备阶段四步优化和buffer地址区间索引两组。这些分组包含基础设施、保留修改和否决实验，不代表48项独立优化。

最新结果：5060上的WKND小场景完成准备优化后，三对同模型计时的平均墙钟
**55.112→6.547秒（约8.42×）**，累计CPU **108.135→10.059秒（下降90.70%）**。
诊断样本中准备 **52.354→1.937秒**，simulation_loop **4.834→4.733秒**，收益主要来自循环前。
四项host实现已保留；历史Robot64×64正式计时尚未用这版补测。
后续[地址索引内存修复](simulator_prepare_memory_mapping_20261014.md)已解决CAR准备OOM，
完整CAR/ROBOT在小分辨率验证中峰值RSS约5.4/6.8GiB；保留原6.547秒的正式计时版本与口径。
详见[准备阶段工作报告](startup_prepare_optimization_20261014.md)。本页分别记录各轮实现和实验。

## 1. 口径与实际使用状态

速度指端到端墙钟；效率指进程树累计user＋system CPU。模拟GPU周期、宿主动态指令数、
native perf用户cycle权重、采样外推CPU和真实墙钟分别报告，不混称加速比。

准备四步正式计时的Simulator库为616c6f2b，Mesa库为72a3eb26；旧3e3a／f4eb库保留为该实验
冻结基线（完整SHA256在JSON）。主性能配置为Context480＋Private139、detailed memory、
power0；显式启用已保留的owner-local Worker、配置派生窗口、replay events、DRAM quiet以及既有
索引候选，lane／work frames／preparation reuse关闭。默认storage仍为Context192＋Shared352。
多SM和多数事件/索引候选代码保持默认关闭；“保留且在本实验启用”不等于生产默认或独立架构接受。
用户已暂停的旧Robot Worker矩阵没有恢复。此前没有系统完成第三层——多个独立仿真实例的吞吐优化。
准备阶段四项host修改已直接应用，不新增实验开关；默认storage、硬件时序及Guest语义保持。
随后已验证并保留buffer区间索引的Simulator库为b66e2a08；未将单次诊断替换正式计时均值。

## 2. 已完成并保留的优化

### 第一层：单SM内减少宿主重复工作

| 轮次／修改 | 具体减少的工作 | 原实验效果与边界 |
|---|---|---|
| 早期连续序列：事务复制 | selected route直接提交，只复制活跃slot/ready FIFO，减少第二份完整target engine副本 | 与以下缓存统计／分配／gate等同一序列合计，40.36→19.69秒；不能把51.2%单独归给复制 |
| ready/result scratch、map iterator和固定winner slot | 复用临时集合，避免反复分配、树查找和第二次RequestControl扫描 | ready collection局部估计下降24.3%；总墙钟最后一片约0.53% |
| cache统计固定数组／直接聚合 | 去掉高频checked accessor、嵌套vector构造和清零 | 同属40.36→19.69秒序列 |
| 不可变PMU/scheduler gate启动缓存 | 去掉每周期／每RT指令getenv、解析和字符串比较 | getenv从热点消失；连续序列25秒附近降到后续约20秒 |
| 空旧式RT队列不预分配 | 空deque改为不分配的表示，真正插入后才承载数据 | 对应两类分配位置次数约减少96.8% |
| 已注册Private139 read排除；只构造所选timing state | 不重复发现已进入pending表的请求，不初始化另外两类互斥单元状态 | Private139局部CPU下降；周期／图像保持 |
| S1–S3 | 跳过不适用旧路径，ready-result及Private139活跃/返回状态索引 | 累计采样Private139 CPU下降24.94%，不是独立端到端收益 |
| S4–S5 | warp优先级派生缓存；owner到resident lane直接绑定 | 原选择／tie顺序与完整重算oracle一致 |
| S6第一步、S7 | 移除只读完整warp复制；队列自身维护Global请求数 | completion累计采样CPU下降35.08%；S6后续资格索引不应用 |
| 02a／02b | 比较器引用优先级数组，仲裁直接借用缓存表 | 02a六对墙钟均值下降8.21%；02b十二对user CPU均值下降4.16% |
| 03 | 等待completion时只查轻量状态，完成后才构造完整返回包 | 六对user CPU均值下降5.17%；completion局部估计下降67% |
| 04 | power-off时跳过未消费的功耗观察汇总 | 六对user CPU／墙钟均值下降2.85%／3.11%，普通统计保持 |
| 05 | Address/apply重试去除重复读及第二次全表扫描 | 六对user CPU／墙钟均值下降3.39%／3.48% |
| 06 | V0.5跳过空旧式warp扫描和调度 | 六对user CPU／墙钟均值下降4.08%／4.46% |
| 07 | compact模式只输出每owner最终累计记录 | 输出减少10.50%，system CPU下降4.68%；墙钟收益未获得可靠资格 |
| 08 | 空Root复用已有选择；空Instance/Primitive快速返回 | 对应六对墙钟均值约下降1.65%／3.13%；多余wrapper前置扫描撤回 |

早期资格负载为WKND32×16/2spp、1SM、Context480＋Private139，233238模拟周期、
36864次commit、图像和对应统计保持。40.36→19.69秒是历史连续实验序列，
不是2026-10-14冻结版本与原生Vulkan-Sim的最新受控A/B。
出处：[单SM收尾](host_single_sm_optimization_closure_20260927.md)、
[连续序列](host_sim_optimization.md)、[S1–S9](host_sim_scan_elimination_plan.md)、
[01–08](host_sim_redundant_work_plan.md)。

### 第二层：真实多SM并行与共享边界

| 修改 | 当前完成内容 | 效果／限制 |
|---|---|---|
| 持久真实Worker | 从有序bring-up逐步放开frontend、writeback、执行和full-core task body | 不再把所有SM实际计算留在一个线程；没有线性Worker加速保证 |
| 按owner分片 | RTUnit/UID、continuation、functional warp、adapter completion等状态分片 | 每owner独占写；修复跨SM同号warp和红黑树并发修改问题 |
| per-owner proposal | 指令／PTX行／共享观察统计在owner累加，coordinator合并 | 避免只为统计重新串行化功能执行 |
| per-source ICNT描述符 | Worker生成有序、带origin cycle的注入描述，coordinator在网络推进前提交 | L1内部事务留在SM；L2/DRAM/ICNT保持共享边界 |
| 完整owner-local功能执行 | 寄存器、warp/CTA、shared/local、RTUnit、L1由Worker处理 | 移除过宽stable-owner functional turn |
| per-owner确定地址分配 | coordinator预留地址区间，owner本地分配；移除最后的allocator/completion顺序链 | 同16SM candidate oracle下1/5/8/16W约17.404/9.179/8.334/9.034秒；8W约2.09×，单轮趋势 |
| 配置派生因果窗口 | ingress/egress journal、virtual local cycle、reply ready-cycle、共享层按原时序replay | 最终atomic-fence代码H1/H100三次交错墙钟中位10.165/7.837秒，下降22.90%，同模型 |
| atomic completion fence | 在atomic callback生效边界打断窗口，完整event回原周期路径执行 | 维持ticket/RMW/最终值；属于正确性基础，不单列为速度收益 |
| 静态多SM/Worker | owner按固定映射分配给较少Worker | WKND有收益；Robot8W CPU下降14.48%但墙钟增加20.95%，没有通用最优Worker数 |

窗口由配置与反馈边界决定；不能因为DRAM典型服务慢就任意放大H。
最近5060测试使用8SM、2/4SM-Worker，额外1个coordinator，总执行线程3/5，符合最多6个要求。
辅助线程也限制在六个P-core和600% quota内。没有实现动态owner接管／迁移。
出处：[owner-local](host_multi_sm_owner_local_execution_task_20260928.md)、
[allocator](host_multi_sm_owner_allocator_validation_20260928.json)、
[窗口与atomic](host_multi_sm_causal_window_task_20260929.md)、
[多SM/Worker及Robot反例](host_multi_sm_dynamic_owner_queue_experiment_20261003.md)。

### 活跃RTcore事务与共享存储层

| 修改 | 完成内容 | 已测效果 |
|---|---|---|
| Target reservation preflight | 先检查预算／空slot，再建立大型事务副本；保留原提交与回滚 | WKND六对5/6正向，配对墙钟中位下降4.01%，独立臂中位下降7.00%；Complex扩展未保留 |
| 地址范围registry索引 | 减少地址到owner/slot的反复线性查找，生命周期更新保持 | WKND六对6/6正向，配对中位9.46%，独立臂中位9.78% |
| 稀疏visible-target nominees | 小索引集合替代4×256可见矩阵的清零与扫描 | WKND六对5/6正向，配对中位2.14%，独立臂中位3.28%；当时接受门槛使用独立臂中位 |
| O1 frontier与blocked carry | 常数时间查询；无progress且依赖不变时携带阻塞结论；保留区间PMU基础 | 保留候选／观察脚手架，整体净收益不足，近期基线没有启用被否决的跳过行为 |
| 整体replay事务事件调度 | completion mailbox、producer due calendar、依赖唤醒、Address/Root更新、prepared read | Robot advance采样CPU约下降14.97%；正式on/off总CPU下降5.76%、墙钟2.49%（单对）；WKND六对CPU9.14%、墙钟3.12% |
| DRAM internal quiet | 内部无请求/零timer时省bank/调度扫描，bank-idle等价延迟累加 | Robot六对墙钟均改善，中位9.72%；CPU中位几乎不变；快路径覆盖79.47%内部tick |

replay仍保留CORE周期和组件入口、端口／bank竞争、轻量检查与必要PMU；它不是整个RTcore的
离散时间跳跃。DRAM quiet仍保留全局clock、partition调用、queue pop及请求次序。
上述事件/quiet在最近实验中显式on，代码仍default-off，不从实验接受推导稳定架构接受。
出处：[preflight](rtcore_active_result_staging_experiment_20261003.md)、
[registry](rtcore_address_range_registry_index_experiment_20261003.md)、
[稀疏表](rtcore_visible_target_nominee_sparse_experiment_20261003.md)、
[replay events](rtcore_whole_replay_event_results_20261005.md)、
[DRAM quiet](dram_quiet_fastpath_experiment_20261007.md)。

Texture统一L1D/L2路径及48/38 completion offset是另一个模型校准候选，也使窗口具有当前公共边界；
它不是保持同模型的host加速，不能计入以上百分比。OBJ缺失索引guard、owner erase跨shard修复、
atomic窗口边界、window-aware profiler和独立统计输出提高正确性／证据质量，也不算独立速度收益。

### 循环前准备与空闲host线程

| 已保留修改 | 减少的工作与行为边界 |
|---|---|
| 准备工具直接spawn与独立子环境 | PTXINFO／PTX lowering使用posix_spawnp＋argv，只从子envp移除LD_PRELOAD；避免工具及后代重复装载Simulator，父环境不变 |
| Shader目录本地操作 | 用dirfd/openat/mkdirat/unlinkat完成同一目录清理／创建，省去shell及工具启动；不跟随目录树symlink，失败明确退出 |
| 空stream阻塞等待 | 同一queue mutex保护predicate与唤醒，替换空闲仿真线程的持续轮询；验证退出／重启／self-exit，活跃GPU推进保持 |
| 256owner状态按需构造 | 保持固定索引、owner顺序及稳定引用，首次使用才构造大型状态；find/count不分配，clear仍重置已构造槽 |

三对Profiler-off正式计时全部正向，整体墙钟下降88.12%、累计CPU下降90.70%；不把整体收益
分摊给每项。每步只有一份累积筛查样本，空闲等待步骤单次墙钟未改善，CPU及可靠退出是其主要证据。
ELF `.bss`由1,036,228,224降至1,054,336字节；这是host存储变化，模拟GPU资源与容量不变。
实现提交：Simulator `8bf8cc9d`／`1afb845c`／`0f7d57cc`，Mesa `ddef15bd3d8`／`5fd78e436c2`。
出处：[工作报告](startup_prepare_optimization_20261014.md)、
[实验计划](startup_prepare_optimization_experiment_20261014.md)、
[前置归因](startup_prepare_investigation_20261014.md)。

随后解决了完整CAR准备的24GiB OOM：原Simulator为每16字节建立一个native地址映射节点，
4.59GB绑定对应约2.87亿节点，node payload本身约19.225GiB。buffer区间索引保留原覆盖、
边界、16字节复制次序、backing优先级和锁，记录数由buffer/区间数量决定。
真实memory.cc接口与旧map差分检查通过，12次模型运行和五对完整签名通过；
完整CAR/ROBOT峰值RSS为5.403/6.820GiB，16×16/2spp筛查69.604/151.081秒。
这是容量恢复和具名功能证据，尚无完整旧版大场景基线或正式配对加速比。
出处：[准备内存修复](simulator_prepare_memory_mapping_20261014.md)。

## 3. 已实验但未应用的方向

| 实验家族 | 最终结果／状态 |
|---|---|
| warp scheduler列表复用、mem_fetch复制、额外production gate缓存 | 小、零或负收益，撤回 |
| Private139临时vector容量、INHERIT waiting顺序缓存 | 墙钟没有可用收益；后者system CPU增加6.24%，撤回 |
| S6 completion资格索引 | 优化后main对照三个墙钟配对均慢，平均收益-2.612%，不应用 |
| S8 occupancy、S9 active mask | 动态用户指令数+0.785%／-0.065%，没有墙钟资格 |
| Worker通知、stable-turn等待／spin调优 | 整体通知约慢3.94%，targeted约慢5.79%，spin probe不足门槛 |
| owner组件refresh、wrapper多周期合并、整个RTUnit call omission | 原型已经测过；维护开销或残余逐周期调用抵消收益，行为撤回 |
| 活跃Node/Address due-skip、ready-row memo | 六对墙钟信号约0.3–1%，未获应用资格 |
| Complex preflight、target mutation journal | 增量墙钟约1.38%／0.98%，低于门槛 |
| TLS transaction scratch | 六对配对墙钟中位-2.40%，撤回 |
| 早期replay projection、Node准备／retry wakeup | 最终未达收益门槛；部分Robot未完成，不能作性能证据；随后走整体events路线 |
| 公共提交分支frame | Robot单对CPU下降1.32%、墙钟0.19%，未过首对门槛 |
| Private139 preparation snapshot | Robot六对CPU中位下降0.59%，墙钟增加1.58%，撤回 |
| 按需整体work frames | 历史WKND1W CPU5.97%／墙钟6.47%且6/6正向；16W未稳定，Robot原失败配对无资格；本轮5060复测仍未过门槛 |
| 零值lane观察调用 | Robot六对CPU中位下降14.84%，墙钟0.71%且仅3/6改善；5060WKND复测仍未过门槛 |
| DRAM每event channel并行 | Robot墙钟增加33.70%、CPU增加113.36%，撤回 |
| 全局reply-frontier rendezvous | 815万frontier超过成本门槛，观察后停止行为实现 |
| 减少Worker／动态迁移 | 静态映射负载相关；动态迁移未实现，不把WKND结果推广为Robot规则 |

最近lane／work-frame六轮36次复测的完整数据在
[5060结果](cpu_efficiency_5060_results_20261014.md)。负结果保留，不重启同一弱候选。
“扫描次数减少”或“热点消失”不能单独证明墙钟／CPU净收益。
此处否决的Worker通知实验针对仿真中的Worker协作；本次已应用的等待针对没有kernel工作的空stream线程。

## 4. 当前耗时量级与跨版本比较

| 口径 | 墙钟 | 累计CPU | 注意 |
|---|---:|---:|---|
| 早期单SM连续优化序列 | 40.36→19.69秒 | 无统一累计CPU数 | 历史序列，51.2%墙钟下降 |
| 最近Robot16SM/16W/H100，两次无内部profiler | 均值957.575秒 | 均值4685.400秒 | 准备四步优化前；约976.524／938.625秒，主机共享负载 |
| 原生Vulkan-Sim同Robot参数，两次完整运行 | 均值5808.663秒 | 均值5918.305秒 | 观察到约6.066×端到端、CPU下降20.83%，不是同工作量证明 |
| 5060 WKND8SM/2SM-Worker，六轮旧基线 | 中位55.956秒 | 中位109.859秒 | 准备优化前，lane／frames均off |
| 5060 WKND8SM/4SM-Worker，六轮旧基线 | 中位54.568秒 | 中位110.590秒 | 准备优化前，lane／frames均off |
| 5060 WKND8SM/2SM-Worker，准备四步前→后 | **均值55.112→6.547秒** | **均值108.135→10.059秒** | 三对交错、Profiler off、同模型；约8.42× |

原生与当前版本的模拟周期、指令数量和1798/4096像素不同：9.236M／31.112M与
16.676M／47.986M，不能把6.066×全部归为host优化。残余像素问题已登记后续调查，未在本轮展开。
不同表行的负载、版本、gate、CPU和统计方法不同，不能相乘得到“累计加速比”。

## 5. 5060时间拆分：准备优化前后

### 最新已实现版本

WKND scene1/shader18、32×16、2spp、8SM、2SM-Worker＋1coordinator、H100，
Context480＋Private139、detailed memory、power0、events／DRAM quiet on。
在5060服务器六个P-core（0,2,4,6,8,10）、600% CPU quota下顺序交错运行；完整stdout，无过滤器。
正式三对均值使用Profiler off；以下两份Profiler-on样本仅用于阶段归因，不能与6.547秒均值相加。

| 非重叠墙钟区段 | 准备优化前 | 最新实现 |
|---|---:|---:|
| 循环前准备 | 52.354秒 | **1.937秒** |
| 仿真循环 | 4.834秒 | **4.733秒** |
| 循环后收尾 | 0.108秒 | 0.064秒 |
| **诊断端到端总计** | **57.296秒** | **6.735秒** |

最新循环4.733秒中，Worker关键执行包络3.968秒、prephase0.411秒、postphase0.146秒、
coordinator barrier residual0.097秒、scheduler commit0.028秒、fallback／窗口外0.072秒，
其余分发／owner commit／tail／闭合余量约0.012秒。这些区段互不重叠；循环是它们的父区段。
Worker-window累计CPU为7.526秒（基线7.668秒），两份window／RT时间树闭合。
准备目前约占诊断墙钟29%，循环约70%；没有据单对诊断声称循环内部获得稳定加速。

正式三对的user CPU由69.993降到9.293秒，system CPU由38.141降到0.766秒；
minor faults由35,204,445降到206,549，major faults均为0，peak RSS均值由1,527,732降到540,996 KiB。
剩余约1.94秒准备尚未逐函数拆分，不能将其全部归到PTX或宣称缓存已无价值。

### 原始归因补测（准备优化前，3e3a库）

7次成功运行：初始过滤输出plain2、完整输出plain2、window2/window4、plain4、native perf2及
选定syscall trace2。全部非ICNT模型字段一致；6份完整输出／独立profile文件严格核对完整
ICNT及8owner摘要；旧过滤plain2只核对可靠的全流三字段。109项本轮冻结输入和106项来源输入
保持hash，affinity／quota／memory／swap约束通过，无后台进程残留。

下面是两个profile-on诊断样本，所有墙钟区段互不重叠：

| 墙钟区段 | 2SM-Worker，每Worker4SM | 4SM-Worker，每Worker2SM |
|---|---:|---:|
| 循环前准备 | **49.875秒** | **50.457秒** |
| Coordinator prephase | 0.467秒 | 0.373秒 |
| Worker真实关键执行包络 | 3.662秒 | 2.286秒 |
| Worker分发／同步／proposal合并及余项 | 0.155秒 | 0.065秒 |
| Owner commit | 0.000357秒 | 0.000276秒 |
| Coordinator postphase | 0.163秒 | 0.139秒 |
| 窗口外／tail／闭合余量 | 0.072秒 | 0.078秒 |
| 循环后收尾 | 0.068秒 | 0.054秒 |
| **端到端总计** | **54.463秒** | **53.452秒** |
| **simulation_loop，包含上述中间行** | **4.520秒** | **2.941秒** |

时间顺序是：应用／场景／Shader／PTX／Simulator准备 → 窗口pre → Worker本地推进 → proposal合并
与owner commit → 窗口post → 下一窗口或fallback → 统计／图像／退出。
该历史循环前区间未完全拆成BVH、PTX和库初始化各自的墙钟，不能把50秒全部称为PTX编译。

循环前占这两次总墙钟91.58%／94.40%。因此在此小场景单独优化RTcore，端到端收益会被
初始化掩盖。window2使用旧stdout过滤器、window4使用完整stdout且约208MB输出，
两次仅各一份诊断，不用它们认证Worker扩展比、日志代价或Profiler扰动。
此前六轮正式基线已单独报告；本次循环边界仍能明确区分准备与仿真。

2/4W精确Worker-window累计CPU为7.006／7.882秒，coordinator driver CPU约0.75／0.61秒。
RT内部是period256采样外推；2W RT预算7.838秒，advance5.600秒（71.45%），consume1.612秒
（20.57%）；4W分别8.292、6.120（73.81%）、1.558（18.79%）。
采样根预算可以因相位／观察开销高于实测Worker CPU，不把它与精确父预算直接相减。

| RT内部预算，子项不与父项相加 | 2W，占RT调用 | 4W，占RT调用 |
|---|---:|---:|
| 公共ResultCommit（advance子项） | 26.86% | 26.69% |
| Replay consume | 20.57% | 18.79% |
| Node自身，排除公共提交 | 11.56% | 11.85% |
| Private139 | 10.98% | 13.94% |
| Primitive/native return | 3.54% | 3.68% |

### 原始进程树CPU归因（准备优化前）

无内部profiler的完整输出2/4W运行约55.854／55.029秒，累计CPU109.590／111.815秒。
此前六轮基线user CPU约71秒、system约39秒；这不是110秒都花在SM仿真。

- 100ms线程采样中，循环前主进程线程累计约49.5／50.0 user CPU秒；单一轮询线程约49.6／50.0秒。
  主进程近退出快照约58.0／59.3 CPU秒，而进程树总量约106.7／108.6秒，差额约48.7／49.3秒。
  差额包含子进程及采样遗漏；主进程system快照约1.0／1.66秒，不能把全部37–39秒system归到Worker。
- native perf的5262个user-cycle样本，lost0。主要轮询线程占全树用户cycle权重66.14%；
  lock/unlock叶函数合计57.92%，empty_protected/stream empty等叶函数约5.25%。
  当时的gpgpu_sim_thread_concurrent在空流时持续调用带锁的empty_protected，没有阻塞等待，
  与采样及循环前CPU高度吻合。后续已改为同mutex下阻塞唤醒，但本条历史采样不能直接作为
  单项节省57.92%的证明。未解析leaf权重约11.27%。
- 当时plain运行约3520万minor faults、major faults为0；主进程近退出约63万minor faults，
  大部分fault足迹来自进程树其他部分。perf还观察到python3/ptxas等工具子进程；memset叶函数
  合计约13.18%用户cycle权重。当时据此优先调查工具启动／重复加载／清零；后续通过独立
  子环境消融确认重复preload成本，再完成上述四步实现。此处保留原采样，不改写为新库数据。
- syscall trace记录998083次futex及36.287秒累计调用时间。trace改变线程交错，调用时间含阻塞，
  不能把它当作正常运行kernel CPU或39秒system的直接解释；trace本身也不作正式速度样本。

perf_paranoid=2拒绝kernel采样，已保留失败探测；没有修改安全配置。内核函数级归因仍缺。
208MB完整日志与历史过滤输出的正式时间严格区分；未声称日志I/O是主因。

## 6. Robot大场景最近完整时间树（准备四步优化前）

采用DRAM quiet on、events on、lane/frames/preparation off的最近合格完整诊断：
Robot64×64/4spp、16SM/16W/H100、本地EPYC，profile-on墙钟1162.342秒、CPU5532.699秒。
它比正式无Profiler样本慢，不能拿来更新约957.6秒的正式量级。
四步准备优化后尚未重测Robot，因此本节保留原始版本的量级与占比。

| 非重叠墙钟区段 | 秒 | 占总墙钟 |
|---|---:|---:|
| 循环前准备 | 127.521 | 10.97% |
| Coordinator prephase | 245.979 | 21.16% |
| Worker真实关键执行包络 | 597.022 | 51.36% |
| Worker分发／同步／proposal合并及余项 | 74.456 | 6.41% |
| Coordinator postphase | 100.702 | 8.66% |
| 循环后收尾 | 12.740 | 1.10% |
| Owner commit／fallback／tail／其他余量 | 3.922 | 0.34% |
| **总计** | **1162.342** | **100%** |

Worker总阶段671.478秒；pre＋post346.682秒。共享子阶段DRAM97.319秒、L2 cycle＋ingress
109.655秒、ICNT请求／回复推进约106.013秒，其余为owner ingress、窗口准备等。
Coordinator等待Worker的主要部分是最慢Worker实际执行，不是纯协议空等。

Worker-window实际累计CPU4800.788秒，占进程树总CPU86.77%；RT调用采样树中advance69.64%、
consume18.43%，公共ResultCommit28.44%（已包含于advance）、Node自身9.05%、Primitive5.43%、
Private1395.31%。ResultCommit内还有地址准备、收集、仲裁、结果应用和入口／临时状态成本。
这是事件优化后的数据；父／子不能重复相加，采样秒不与进程树实测秒强行闭合。
原始树：[wall](../../tmp/zero-lane-wall-attribution-20261012/full-off/wall-attribution.json)、
[RT](../../tmp/zero-lane-wall-attribution-20261012/full-off/rt-flow.json)。

## 7. 值得继续优化的空间

1. **完成六场景合并验收，再评估准备与循环收益。** 四项实现与地址索引内存修复均已保留。
   CAR/ROBOT小档恢复验证完成；下一项按[六场景计划](simulator_merge_validation_plan_20261014.md)
   补四项加载/视角、16×16参考资格与正式配对。原Robot64×64尚无新版正式结果；WKND的8.42×不能直接外推。
   WKND剩余约1.94秒还包含场景／Shader／PTX解析与模型初始化；先细分，再判断PTXINFO等
   缓存的净收益与输入失效规则。本次没有新增缓存或恢复已暂停的Worker矩阵。
2. **大Robot继续查实际事务成本。** 对复制/初始化/回滚及native-return入口补可信调用者归因，
   判断是否能减少实际处理次数或缩小事务状态。整体frames、TLS scratch、journal和Private139
   排序缓存都已否决；后续需要不同的明确变换，不能直接重复。
3. **共享层仍有约30%墙钟预算。** 研究L2／ICNT／剩余DRAM内部的重复推进、安全quiet条件或
   更粗的任务边界；必须保持queue/credit、column-command反馈与统计。每event barrier和全局
   reply-frontier方案已否决，不恢复。
4. **整个owner／RTUnit推进粒度仍有设计空间，但不是未试过的简单跳过。** wrapper多周期和
   call omission原型曾负收益；更完整方案要同时处理consumer、cache/response、reservation、
   PMU区间及跨组件唤醒，并留默认关闭的可逆候选。需要重新建立收益与架构review边界。
5. **Worker映射与第三层吞吐按负载处理。** CPU节省与critical wall分别评估；动态迁移还要计
   cache/data迁移代价。多个独立实例可独立调度，但应先确认CPU/内存预算，不能在共享主机
   用并跑噪声替代单次延迟证据。

Perfect memory并行、Acquire/Release/mbarrier以及剩余图像差异继续保留原延期范围。
是否需要同步语义由后续workload决定；它们不是本次性能优化的隐含前置任务。
不能宣称replay advance、RTcore或整个Simulator已到极限；目前已排除的是有记录的具体候选。

## 8. 证据与验证限制

新实验计划：[计划与bring-up记录](simulator_performance_summary_experiment_20261014.md)。
完整JSON保留46个原始历史证据分组及hash、7次准备优化前的测量、两份闭合window/RT树、
线程／native perf、原始trace、资源与资格；另增准备优化与内存索引两组及其独立来源。
原始目录为workspace-root `tmp/simulator-performance-summary-20261014/raw/`，
最终证据归档SHA256在JSON，可重复执行`analyze.py`及已有parser。

bring-up失败保留：16owner-only profiler gate、profile报告来源遗漏、旧过滤ICNT字段拼接、
RT分析器依赖未打包。该首次补测没有Simulator功能代码修复；成功renderer输出只在严格重新资格化后复用。
新完整stdout oracle补齐每owner ICNT，旧正式5060计时／全流三字段／其他模型检查仍有效，
但不声称其被截断每owner字段曾完整独立验证。

准备实现的[独立完整结果](startup_prepare_optimization_20261014.json)保存三对正式计时、四步筛查、
两份新诊断及全部验证。共16次成功模型运行：12次主WKND（50517周期／493056指令、图像／
22个PTX／统计／8owner各398PMU及完整ICNT一致），2次默认Shared原周期路径
（4×4、1SM-Worker／H1／events off，4个活跃owner各81PMU），2次detailed global atomic
（6109周期／240指令、counter16及ticket／ICNT一致）。Shared和atomic辅助对照不计入正式加速比。
工具、目录、通知／生产退出及lazy owner的具名host fixture通过；相关Helgrind零错误，owner
ASan／UBSan通过，不视为整个Simulator的race认证。新库实际CUDA无kernel退出通过；冻结旧库
同测例60秒超时保留为失败。Shared字段模板／atomic maps白名单两项观察脚本失败及重跑均保留。
准备结果原始目录为workspace-root `tmp/startup-prepare-optimization-20261014/raw/`，另有独立归档，
SHA256为`f61e5663decd24e9390c32858354673eb0a5f91cd6df8449ced2d98f5b89828f`；原cem14／cem15证据不变。

另保留[地址索引修复完整结果](simulator_prepare_memory_mapping_20261014.json)：326466组legacy差分、
实际memory API/ASan/UBSan（GPU未实例化的fixture排除vptr）/Helgrind及完整release构建，
旧/新WKND、Shared、atomic三对与新CAR/ROBOT Worker/window两对，另有两次16×16排空筛查。
原OOM失败未改写，16×16尚未补serial oracle；单次测量不接受为正式速度收益。当前无后台任务。

全部检查限于登记负载／配置；没有新Robot性能、Shared窗口／事件、Perfect／synchronization或TSAN资格。
准备host修改新增硬件carrier/width/tag/资源为0。RTcore design/common只读，候选不接受为稳定架构。
compact新offset／checkpoint另验；全量validator仍受继承旧事件缺offset阻断，不声明全量通过。
