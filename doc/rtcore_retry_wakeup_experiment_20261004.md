# RTcore Node 依赖唤醒与一次准备实验

状态：分析和原型实施中。基线93f2f624（行为等同9b7773f2）；沿用现有三个已保留host优化。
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
