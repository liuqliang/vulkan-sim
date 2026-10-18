# replay advance 残余工作与阻塞候选实验

状态：本轮有界实验收尾；2026-10-05。结果见 [实验报告](rtcore_replay_work_frames_results_20261005.md)。WKND单Worker达到收益门槛；多Worker未达到，Robot时序资格未通过，候选保持默认关闭。

## 范围与假设

上一轮候选 `d30127de`（文档 HEAD `329b3689`）为本轮增量对照，
保留旧 `b5208737` 的历史基线证据。Context480＋Private139；Shared352 保持周期路径。
仅改变 host 工作组织，不能改变硬件周期、带宽、age/width 仲裁、PMU、ICNT、atomic 或 ABI。
候选默认关闭，独立架构审阅前不提升为 main/default。

目前已知：Private139 在依赖证书命中前仍复制/排序/校验 ready targets；Node/Instance
blocked result 仍进入候选枚举。另一方面，上一轮 activity 的 advance exclusive 约887 CPU秒
只是未归因的外层残余，不能全部视为空转。先用低频 native perf 采样定位，避免把嵌套计时器
和逐访问 observer 开销外推成真实成本。采样只用于归因，正式收益关闭 profiler。

## 执行步骤

1. 冻结当前源码、库、配置；在现有16W/H100 Robot64×64/4spp及WKND获取符号/调用栈样本，
   分清外层初始化/数据搬运、调度 bookkeeping、实际转移与等待。保存样本量与未知栈比例。
2. 根据归因选择一个收益足够的阻塞域，让具名资源/计时变化恢复候选资格；若主要成本位于
   同一语义对象的重复构建/校验，则优先消除该重复工作。不得为了跳过而扫描所有对象。
3. 独立 gate；shadow 对照、定向生命周期和同phase唤醒测试，再跑整条 replay 正确性。
   其余低收益旧微优化不重做。本轮不直接引入 whole-owner 多周期跳跃。
4. 正式交错 off/on：WKND各1W与16W，均尝试H100（若配置拒绝则同组统一H1并明确）；
   每组至少六对。Robot16W首对若wall改善≥3%，追加反向一对。首对不足门槛则关闭候选，
   不把单对结果或只降CPU当作已确认的端到端收益。1W Robot不列为必需长测，不能用WKND
   推断Robot单Worker上限。保留真实模型数值和候选维护成本。

## 风险、字段与校验

过程模式 heavy_l2_l3；主agent串行写入。写范围为 replay/driver/host profiling相关源码、
定向测试、本实验文档和compact control；稳定RTcore design/common只读。
新索引/依赖/计数为M/V/O类host metadata，硬件carrier/位宽均不新增；原硬件资源与顺序信息
仍由现有模型拥有，不新增请求generation/epoch。新订阅须随成功提交更新，失败staged copy
不能发送通知，退休先取消再释放，不能跨生命周期缓存map iterator。

风险：漏唤醒、同phase早winner释放后晚waiter未恢复、width耗尽后多算blocked PMU、
slot复用、字段/配置变化使缓存陈旧，以及维护成本超过省去的工作。定向验证覆盖这些边界；
未知依赖保留旧路径。Shadow与行为路径分别验证，不能用同一索引自证。

整机资格：WKND周期/指令/完整ICNT/图像及312行FINAL/SUMMARY逐字比较；每owner398项PMU
加node_last_cycle一致，队列最终排空。Shared352回退、detailed atomic窗口协议回归。
Robot图像和模型数值一致。性能前冻结源码/库/配置；不并行跑renderer或编译。
本地affinity136–159，build≤16 jobs；遵守最多34逻辑CPU，检查delegated quota可用性，
无硬quota时明确记录affinity watcher不能等价于硬quota。

原始证据：workspace `tmp/replay-blocked-dispatch-20261005/`。
完成报告须包括源版本/hash、正式wall/CPU、诊断分项、负结果、适用边界和orchestrator diff review。

## 归因后的选项与正式对照（在正式计时前确定）

19 Hz native perf及独立35秒稳态采样发现入口stack-clash probe是可归因重复工作。
旧result commit入口约786 KB栈探测区，Primitive约377 KB，Complex约197 KB。
稳态窗口中result commit占进程用户cycles样本6.23%，其中入口探测84.38%；Primitive占1.25%，
其中入口探测87.70%。Complex样本较少，不单独给出精确收益预测。Private139只占1.16%，
其入口探测也较少。完整调用栈大多因巨大frame超出采集深度而缺失；函数自身IP和入口汇编
仍可定位，不能据此伪造完整advance的精确百分比分解。887秒旧外层残余含这些入口及observer
成本，不再作为全部可优化预算。原生Robot诊断在获得稳态样本后有意SIGTERM终止，明确不作为
完整正确性或wall资格运行；初始源码/库hash在修改前全部核验一致。

据此先实现三个入口的按需工作frame，将阻塞队列全迁移推迟，不宣称本轮完成阻塞队列事件化。
ResultCommit仅在已有apply list非空时调用独立工作函数；Complex仅在已有ready事件集合非空时
调用；Primitive把Generation-2不会使用的旧ready暂存路径隔离。大型局部事务副本、校验、
回滚和成功提交代码保持不变，没有增加heap/TLS缓存，也没有关闭栈保护。
gate `VULKAN_SIM_RTCORE_REPLAY_WORK_FRAMES=off|on` 默认off；仅已有Private139 replay event
资格生效时可启用。模板保留off路径；新helper只同步借用当前调用的局部引用。

编译后的反汇编显示GCC也改变了off臂Primitive/Complex的内联布局，因此同二进制off不是完全
相同的旧host成本基线。正式判断采用**独立冻结的329b旧库，replay events=on**对比新版on；
同二进制off作为消融信息，不能代替真实旧库。WKND 1W/16W各六轮三臂排列；三臂均保留完整
ICNT。Robot以旧库/on首对≥3%触发反向重复，并额外测新版off定位编译布局影响。
门槛仍为六对至少5/6正向且中位≥3%，Robot反向两对均≥3%。测试过程中不得事后更换基线。
CPU比例是辅助证据；不把采样cycles占比当作wall收益。

### 冻结后的归因复核

`generation2::enabled()`已经是inline恒true，旧Primitive ready分支原本就被消除。
新Primitive入口的24 KB并不证明省掉了原377 KB：反汇编显示native continuation return ingress
被GCC从调用者移出，仍在每周期调用的callee中建立约352 KB探测区。因此Primitive尝试不是已证实
的按需工作优化，只是组合中的编译布局变化；不能给它单独归因收益。ResultCommit和Complex的
新callee则明确受非空apply/ready集合保护。性能冻结期间不修改源码，保留该组合及旧库/off消融
供复现；本轮结论须明确这一失败项。后续若处理native return，应按实际producer/生命周期建立
工作边界，不能只把每周期大栈从caller搬到callee。
