# replay advance 按需工作栈帧实验结果（2026-10-05）

本轮有界实现与实验收尾；候选默认关闭，未合入 main/default。WKND单Worker通过预设收益门槛，多Worker未通过；Robot各运行组的时序/PMU不一致，未获得整体正确性及性能资格。不能据此宣称RTcore或Simulator已无优化空间。

## 实际改动

范围为Context480＋Private139，在上一轮replay events已启用的329b旧库上做增量对照。Shared352保留原路径。实现意图仅调整host工作组织，没有主动修改硬件延迟参数、端口、仲裁规则、PMU接口、ICNT、atomic或ABI；周期/统计等价是验收要求，Robot的实际资格差异见后文。

原生perf采样发现，无事务可提交时，ResultCommit入口仍为大型临时事务副本执行栈安全探测。旧入口约786 KB；独立35秒Robot稳态采样中，该函数占进程用户cycles样本6.23%，其自身84.38%落在入口探测。这不是wall收益，也不能据此精确拆分旧activity外层的887 CPU秒。巨大frame导致大多数调用栈超出采样深度，归因依赖可解析的leaf IP和反汇编。

新增 `VULKAN_SIM_RTCORE_REPLAY_WORK_FRAMES=off|on`，默认off且要求已有Private139事件资格。ResultCommit只在apply list非空时建立大工作frame；Complex只在ready集合非空时进入结果处理frame。实际ResultCommit候选入口降至约16 KB；原事务复制、校验、回滚和提交保留在同步调用的helper中。保留stack-clash保护，不为大型事务新增持久heap/TLS scratch；新增的是host执行组织，不新增硬件carrier或位宽。

Primitive尝试未成功：generation2::enabled已被编译器折叠为true，旧ready分支原本就是死代码。新版入口变小，但约352 KB的native return ingress frame只是移到每周期仍调用的callee。它是编译布局变化，不能归因为省掉重复工作。冻结期间保留组合原样，未把这项宣称为独立成功优化。

本轮没有实现blocked队列全面迁移，也没有whole-owner周期跳跃。按原先“依据归因选择重复工作”的计划，先处理更明确的入口成本。

## WKND正式结果

本地双路EPYC9475F，16SM，affinity136–159，GCC13.3/CUDA11.8 release。WKND为32×16、2spp、scene1/shader18。所有正式计时关闭host/activity profiler，保留完整ICNT。每组执行旧库/新版off/新版on的六种排列。模板调整改变了新版off的编译布局，所以主要对照是独立冻结的329b旧库；不是vendor基线。

| 配置 | 旧库wall中位(s) | 新off(s) | 新on(s) | on对旧库配对wall收益中位 | CPU收益中位 | 正向对数 |
|---|---:|---:|---:|---:|---:|---:|
| 1W / H1 | 14.351 | 14.722 | 13.617 | 6.47% | 5.97% | 6/6 |
| 16W / H100 | 9.183 | 8.795 | 9.017 | -1.51% | -1.14% | 3/6 |

配对收益先逐轮计算再取中位，不能用表中各臂中位数相除来复算。1W满足六对至少5/6正向且中位≥3%；16W未满足。既有资格gate拒绝1W H100，所以1W三臂统一H1；不能用两组绝对时间直接计算Worker扩展效率。

独立WKND host profiler估计advance CPU从13.346s变为12.721s（约减少4.68%）；这是带观测的估计，不替代正式端到端计时。

## Robot异常及追加诊断

Robot为64×64、4spp、scene10/shader0，16W/H100，ICNT详细日志和stdout关闭。以下保留原始时间，但**不是有效的优化速度对照**。

| 运行 | wall(s) | CPU(s) | 最大owner末周期 | 与历史399字段/owner一致 |
|---|---:|---:|---:|---|
| perf-robot-prior-1 | 933.081 | 5129.144 | 16647729 | 否 |
| perf-robot-on-1 | 1114.294 | 5530.682 | 16676111 | 是 |
| diagnose-robot-prior-repeat | 970.892 | 5195.857 | 16647729 | 否 |
| iso-robot-off | 964.736 | 5704.576 | 16703490 | 否 |
| same-root-robot-prior | 962.504 | 5454.855 | 16665639 | 否 |

首次旧库与新版on差2169项时序/PMU数值，图像相同；隔离目录后的新版off又产生第三套时序统计，不能简单归为旧库单方面异常。新版on与上一轮三次完整Robot记录的全部399字段/owner完全一致。自动比较在差异处停止，原失败对照没有删除，也没有事后替换为更有利的历史基线。旧库二进制SHA与历史冻结库完全一致；本轮源码/库/配置747个文件hash一直未变。

旧库独立复跑再次得到相同的20bd模型hash，证明该差异可复现，不能解释为一次性运行波动。另以独立Mesa capsule运行WKND prior/on及Robot新版off；capsule只隔离可写gpgpusimShaders，src/build指向原只读依赖。WKND隔离后模型一致。旧Mesa代码在创建首个pipeline时会删除并重写共享shader目录，这是已确认的隔离缺口；首次监视到外部renderer重叠约在旧库启动300秒后，尚未证明该隔离缺口是首次Robot差异的根因。所有追加运行及模型hash见JSON。

原Robot旧库期间观察到外部renderer重叠，新版on期间主机负载也显著变化。二进制依赖hash/build-ID已核对，不能把wall差异归于候选，也不能按负载数字“校正”它。原首对未取得模型资格，不能触发或宣称预注册的反向性能确认。另增加保持当前GPGPUSIM_ROOT、通过LD_PRELOAD载入精确旧库的运行位置对照，并验证进程仅映射该旧库。隔离的新off与同root旧库生成的20个PTX/PTXINFO文件在归一化目录后全部一致。该预加载诊断也增加子进程库加载成本，wall不作为正式收益比较。结果见表及JSON。同一个旧二进制在该对照中得到9120模型hash，与旧归档目录的20bd不同，说明运行方式变化也会影响当前时序证据；不能将差异单独归因于新优化，也不能认为新候选已通过验收。候选不得据未资格化的Robot配对启用。

## 验证与复核

- WKND prior/off/on/shadow/1W H1：44677cycles、493056instructions、117328条完整ICNT、图像、312条FINAL/SUMMARY及每owner398PMU＋末周期一致，事件集合排空。
- Shared352 on/off实际enabled=0，44282cycles/401920instructions，ICNT/图像/模型一致；detailed atomic counter16、tickets及32条ICNT一致。
- 按需frame定向O0/O3/ASan＋UBSan测试通过，覆盖空调用、副作用、借用引用和异常退出；保留栈保护，没有TSAN声明。
- 主agent diff review：lambda只同步借用当前栈上的引用；不缓存迭代器跨周期，不改continue/return及提交顺序。空集合仅省略零迭代工作及入口frame。大frame隔离由反汇编与fstack-usage检查。
- 初次archive缺git元数据及1W H100资格失败记录均保留，修正实验设置后复跑，不计入性能。原native Robot诊断主动SIGTERM，只作采样证据。
- 无可写delegated quota，使用24逻辑CPU affinity及watcher，不声称硬quota。没有启动并行renderer或构建；外部会话的renderer没有终止。
- compact validator仍受历史EVT-3353缺offset阻断；旧日志前缀、新offset及checkpoint hash另行核验，未改旧日志。

## 后续方向

单Worker仍有可消除的host重复准备工作，已测6.47%证明尚未到上限；不能从WKND推断Robot单Worker收益。当前组合不具备统一默认应用资格，保持off。进一步工作应先固定Robot运行输入与路径、定位首个不同的ICNT/RT事件，建立可复现的时序对照，再研究native return实际工作边界、Private139重复候选准备与blocked集合维护成本；大事务复制仍需要单独归因。更大幅度收益还可能来自周期外壳与区间记账、coordinator pre/post，但都不属于本轮已完成改动。

代码版本 `6fac956b`。设计见 [实验文档](rtcore_replay_blocked_dispatch_experiment_20261005.md)，数值及hash见 [结构化结果](rtcore_replay_work_frames_results_20261005.json)。原始数据：workspace `tmp/replay-blocked-dispatch-20261005/`。

后续输入修复已完成：OBJ加载器误读缺失corner属性的-1索引，改变顶点去重与地址布局。
修复后Robot当前events off/on、frames off/on及冻结旧库四组完整对照的ICNT、PMU、周期、
PTX统计、图像与实际资源排空一致。见[根因、修复及完整验证](rtcore_robot_timing_reproducibility_20261005.md)。
本文原失配表及JSON保留为原始失败证据；新的单次资格运行不追认这些时间为有效配对，
也不新增Robot稳定性能收益或候选默认启用资格。
