# RTcore Node 依赖唤醒与一次准备实验

状态：两项候选及组合完成小场景实验；Robot候选发生推进异常，资格失败；行为代码已撤回，原基线重建与恢复验证通过。基线93f2f624（行为等同9b7773f2）；沿用现有三个已保留host优化。
运行明确选择rtcore_sram，即Context480 + Private139；不是默认shared placement。
用户授权完成归因后直接实施两项候选，以最终wall收益决定保留，不要求中途再次批准。

## 范围与风险

过程heavy_l2_l3；本切片L2，属于原L3多SM实验。只修改host M/V/O表示，不修改RTcore
硬件功能、容量、时序、提交顺序或默认配置。design/common只读；不提升架构候选。
新增缓存是既有不可变结果的host派生物，不承载新的硬件语义。等待订阅与到期时间同为M；
观察次数/CPU为O；shadow比较为V。无新增硬件carrier或协议epoch。

主要风险：等待解除同周期被漏掉、slot复用留下旧缓存、把动态TimingDriver状态误当不可变、
改变PMU尝试/周期计数或冻结仲裁集合。每项在实现审阅与定向测试中显式覆盖；验证失败先修复，
无法保持现有合同则停止对应候选。default-off，独立开关及shadow，保留off原路径。

## P0 具体归因

分owner统计Node提交尝试、首次Complex预约/容量阻塞、已预约但未完成、ResultCommit反压、
成功次数以及sink CPU。先WKND，再依据结果选择有证据的等待源。计数与计时不得进入性能臂。
当前读代码表明：候选校验、typed-result物化、receipt构造在每周期重复；Complex操作已存在时
其完成事件可以作为重试条件。Node交叉计算早已只执行一次，不能计入被省略的重复工作。

## P1 按依赖变化唤醒

首选Complex已预约后的结果等待：首次提交保留原预约；等待事件发生前，省略重复candidate
校验/构造与sink事务，但保留原仲裁位置、宽度与逐周期stall观察。issue确定due后，到原可见
周期恢复原提交。容量未预约、故障、未证明路径继续原重试，不预测未知资源释放。
先实现一个完整、可验证的等待源，不把这一步描述为全RTcore离散事件改造。

## P2 准备一次，多次等待

缓存immutable Node semantic materialization与receipt固定字段；commit_cycle每次刷新，
可变资源、TimingDriver合法性及仲裁每次实际提交仍重新验证。不缓存最终可提交结论。
缓存绑定owner state、result slot及issue_age，slot释放/复用失效；禁止跨worker TLS共享。
若归因显示更有效的准备边界，先补充读写集与失效条件，再实施该边界。

## 验证与保留门槛

- 定向测试覆盖待发/已发未到期/到期、阻塞老结果与可提交年轻结果、slot复用、PMU、off/on/shadow。
- Release构建；WKND scene1 shader18 32×16 spp2，16SM/16W/H100；检查44677 cycles、493056
  instructions、PPM04c521b4...、117328行完整ICNT与基线逐字节一致。H1及1W/H1补充。
- PMU全部RTCORE_V05 PMU FINAL/SUMMARY逐行比较；detailed global atomic票据/计数/ICNT比较。
- 六组四臂交错base/P1/P2/both，profiler off；至少5/6正向且独立wall中位数缩短≥3%才保留。
- Robot scene10 shader0 64×64 spp4：使用acceleration wrapper和既有stdout sink，同配置
  两对反向AB验证值得保留的组合，均正向且中位数≥3%；WKND失败时最多一次大场景筛查。
- CPU affinity136–159（24逻辑CPU），build≤16 jobs；实验不并发。核实quota委派状况及线程
  affinity；不可控制的初始化线程记录限制，不声称严格隔离主机。
- 失败候选撤回并归档补丁；有收益候选合入既有组合（仍为明确选择的候选，默认不变）。
- 保存命令、源码hash、wall/CPU、raw功能差分、风险审阅和结论；最终报告真实收益，包括零收益。

原始目录：../tmp/replay-wakeup-20261004/。原实验：rtcore_replay_advance_commit_experiment_20261003.md。

## 分析与实现细化

WKND baseline真实计数：181232次sink尝试；new_wait103572（首次预约与容量失败的合并桶），
existing_wait58716；RC反压0；成功18944；sink聚合CPU0.693061s（含逐次计时开销）。
不能把new_wait全部解释成容量拒绝。唤醒shadow后真实sink调用降至40216，其余141016次
由host依赖判定保留stall记账；其中包含容量未释放和已预约未到期。

容量依赖保存Complex engine的total_retired快照；当前唯一释放operation的方法是accept_result，
它同时增加total_retired。快照不变则仍满，变化则重试原预约。已预约依赖直接引用既有固定
operation slot，比较reservation_id后观察phase/result_ready_cycle。producer正常推进更新这些
字段即解除依赖；不增加另一套硬件timer/队列。每周期仍有轻量依赖观察，消除的是重复
prepare/validate副本/sink执行，不声称owner可跨cycle跳跃或已实现全局事件队列。

容量阻塞原路径会先分配reservation_id再拒绝；快速等待路径保留这次host id分配和原PMU
函数。已预约等待沿用同一PMU helper。shadow核对容量满及promote_result_ready在副本上的
结果。Node动态合法性检查提取为read-only validate_result_commit，原complete共用完全相同
的条件，睡眠期间仍逐cycle检查owner/epoch/memory count；实际提交仍使用原完整staging。

缓存位于owner table中的独立host sidecar，不扩大模拟Node pipeline/commit entry。每slot绑定
issue_age/reservation_id；无效/复用/成功清空；receipt只缓存不可变字段，commit_cycle刷新。
shadow重新materialize整份receipt并比较。仲裁ready集合保留睡眠条目，轮到它时再检查依赖，
保证前一grant本周期释放的容量仍可利用。每周期stall mask/attempt/priority排名照旧。

初始验证：O0/O3/ASan+UBSan三种构建，9组prepare/wakeup模式；覆盖老结果阻塞、年轻结果
提交、10周期等待计数、同周期释放、slot复用、睡眠epoch错误、重复owner、RR。全部通过。
WKND combined shadow保持44677 cycles、493056 instructions、PPM以及117328行ICNT hash。
shadow准备18944次，复用162288次，跳过141016次sink尝试。

## R1与R2

R1六组四臂结果全部保留在ab-results/summary.json：base中位7.007933s；prepare7.393374s
（-5.5001%，2/6正向），wakeup7.315914s（-4.3947%，1/6），both7.347510s（-4.8456%，3/6）。
全部不合格。审阅发现缓存失效逻辑对每个空slot逐cycle执行大对象清零，即使其缓存已为空。
R2只删除这项无效写入，并合并prepare阶段重复的依赖检查；不是选择性删除R1样本。
R2使用独立六组矩阵，原R1源码保留tmp/replay-wakeup-20261004/r1.patch。

R1补充验证：H1 off/on、1W/H1、288行PMU FINAL/SUMMARY逐字节一致。
atomic 5542 cycles/240 instructions，counter16、ticket14769caeea458ce3、permutation pass，
ICNT32与stream ec353b3619799cd5/content ece03b82d1b9b7f5、一次atomic completion fence全部一致。
普通on计数：prepared18944、reused21272、slept141016，sink实际进入40216次；sink聚合CPU
0.549327s。它是计时开销存在时的局部CPU证据，不是端到端加速比，未含唤醒检查本身。

## R2性能矩阵

全部24次WKND均通过图像/cycles/instructions/完整ICNT流差分。

| 模式 | wall中位(s) | 相对base缩短 | 正向组数 |
| --- | ---: | ---: | ---: |
| base | 6.970079 | — | — |
| prepare | 7.096966 | -1.8205% | 1/6 |
| wakeup | 7.080382 | -1.5825% | 2/6 |
| both | 7.039347 | -0.9938% | 3/6 |

三项均失败，不继续第三轮局部调整。按已冻结停止规则，只做一次Robot完整base/both筛查，
不把大场景单对微小差异当成稳定加速，不因减少重试数直接批准合入。

R2的全部312行RTCORE FINAL/SUMMARY（含288行PMU）逐字节一致；进一步避免只比较PMU标签
漏掉Complex队列满、等待、资源回收计数。O0/O3/ASan+UBSan和combined shadow重新通过。
原始成功预约日志与Node accepted日志按owner/request_identity/operation_seq关联后：
首次Complex预约成功10240次；容量失败93332次；已预约未ready58716次；Node最终成功18944次。
合计181232，与观察计数一致。容量失败并非“第一次看见Node”，只是尚未成功预约。

R2聚合CPU独立中位数：base24.776121s、prepare25.625362s、wakeup24.722765s、both24.817038s。
局部少执行约77.81%的sink调用，没有转化为全进程CPU或wall的稳定下降。可能原因包括剩余
仲裁/记账/其他replay工作占比、缓存/依赖维护成本；这是解释方向，不是已测定的逐项wall归因。

### 实现审阅与边界

- 新sidecar使用原固定owner table，engine及其operation数组地址稳定；Worker只访问自身owner，
  结束汇总在coordinator阶段。跨owner没有新共享写路径。
- Result entry只在capture填充、成功commit清零，等待中不修改semantic payload；缓存不可变
  材料成立。真正动态TimingDriver条件每周期仍验证，RR每周期重新排序。
- capacity依赖来自当前始终更新的生命周期total_retired；若未来将其变成可关闭的纯观察计数，
  必须换独立host释放版本，不得默默关闭唤醒。initialize/取消/动态config未新增支持；未来增加
  非accept_result释放路径必须同步失效，不可假定本原型自动覆盖。
- 依赖解除不直接授予硬件credit，必须回到原reserve/accept；同周期前序grant导致解除已定向验证。
- host依赖指针/uint64快照、receipt sidecar均为M，无硬件位宽。ID相等检查复用现有Simulator
  reservation_id，未增加packet字段。O计数与V shadow不成为新的硬件资源或功能数据来源。
- shadow对照的是Complex等待条件与immutable materialization、TimingDriver验证，不会调用
  有副作用的live sink两遍；完整端到端差分是独立验证，不能把shadow说成任意协议的形式证明。

可重现实现在[归档补丁](rtcore_retry_wakeup_candidate_20261004.patch.gz)，应用于93f2f624；
包括O0/O3/ASan+UBSan测试。tmp目录另保留R1及R2源hash、二进制hash、配置、脚本与全部原始数据。

Robot两臂由robot_run.py执行相同的进程树affinity监测（0.5s采样、仅约束自己启动的进程），
防止Mesa/Embree初始化线程扩大亲和性。原cpu.max为root拥有的max 100000，无delegated quota。
因此仍记录短暂采样盲区，不声称硬quota隔离。启动主进程前taskset为136–159；初始化后的
实际68个线程均在该集合。监测成本同施于两臂，计入端到端wall。

Robot本轮base完成：wall938.305703s，user5465.688488s，system148.068179s，合计CPU5613.756667s；exit0，PPM190962c...。

## Robot未完成与最终决策

组合候选在运行约8分钟后长时间只有一个Worker持续占用CPU。超过938.3s基线耗时后，
转为诊断样本：两秒perf采样100/100个样本位于libstdc++的
`std::_Rb_tree_increment(std::_Rb_tree_node_base const*)`；两次DWARF重采样同一热点约99%。
其他线程主要在futex等待。它不是可用于wall比较的正常完成运行。

附加GDB被当前ptrace条件拒绝；perf的16KB和4KB用户栈均返回0字节，LBR不可用。
故目前无法确定调用者、具体map或根因；不能断言是缓存/唤醒直接损坏map，也不能断言只是
已有竞态。保持“candidate大场景验证失败、根因未定位”的准确结论。
保存perf数据/报告、进程maps、线程样本、GDB错误以及原candidate libcudart.so，随后只对
本任务RayTracer PID1157860发SIGTERM（不产生几十GB core、不停止其他任务）。
退出143、记录wall1179.529517s、无PPM；该wall包含停滞与诊断，**不得用来计算减速比**。
`robot-r2-1-both/invalid.json`显式排除该样本。未将未完成的CPU3573.582017s与完整基线相减。

| Robot 64×64 / 4 spp | wall | 完成与图像 | 性能结论 |
| --- | ---: | --- | --- |
| 本轮base | 938.305703s | exit0，PPM符合预期 | 有效基线 |
| prepare+wakeup | 无有效完成时间 | 推进异常，诊断后终止，无PPM | 无可报告收益 |

本轮不合入任何新性能行为：R2三个WKND配置均未满足≥5/6正向及中位缩短≥3%；
Robot组合资格也未通过。保留之前已确认的优化栈，撤回所有本轮src/tests修改，归档原型。
小场景功能差分、PMU、atomic通过只覆盖登记范围，不能掩盖Robot失败。

此结果不证明更完整的事件调度不可行，也没有交付全RTcore事件驱动。本候选只省略部分
阻塞事务的重复工作，owner/Node外层仍逐cycle调用。下一次若继续该方向，首先需要在可获取
栈的受控运行中复现Robot迭代停滞，定位具体容器及owner/iterator生命周期；在此之前不应
继续堆叠微优化或推广这两项候选。

当前控制日志校验仍因历史EVT-3353缺少offset失败（本轮开始前已有）；本轮新事件offset
及JSON独立校验，不重写历史记录。这与候选Robot失败是两个不同问题。

## 撤回验证与交付

src/及tests/相对93f2f624没有差分；归档补丁逆向检查及恢复后正向apply --check均通过。
原retained stack release重建成功，恢复后H100冒烟exit0，44677 cycles、493056 instructions、
原PPM以及117328行ICNT SHA全部一致。6.929476s只作为恢复冒烟，不追加到A/B矩阵。
最终仅提交本文、[机器可读数据](rtcore_retry_wakeup_experiment_20261004.json)与归档补丁。
没有新的优化被合入运行路径，没有扩大Perfect Memory或同步语义的支持范围。


## Robot异常后续定位（2026-10-04）

见[独立诊断报告](robot_map_iteration_diagnosis_20261004.md)：确认旧boundary evidence
helper在Worker中遍历其他SM的resident shard，与insert/erase竞争，已修正owner范围。
原始map停滞缺少完整caller，本轮guarded原候选重跑完成，因此仍保留唯一根因归属限制。
修正后的完整Robot图像校验通过；不改变本报告的性能否决与候选撤回结论。

## 修正并发基线后的复测

本次历史结果保留。用户随后重新开放实验，修正owner evidence全shard扫描和iterator erase
隐式后继访问后，已完成新六组WKND矩阵及Robot组合候选。详见
[复测报告](rtcore_retry_wakeup_rerun_20261004.md)；该报告包含有效Robot完成时间和最终撤回决定。
