# 零值lane候选的wall关键路径归因（2026-10-12）

状态：独立observation-only实验；复用现有window profiler，主代理compact_l0_l1。
问题：六组CPU中位减少14.842%，wall中位仅0.709%、3/6正向。性能候选已按原门槛撤回。
本轮只解释哪些阶段抵消了CPU节省，不重新接受候选，不用profile-on wall替代六组性能结果。

## 固定实验与边界

使用保留的e96a27b7候选库e419c1e98354cdf32d6d54aba3e9a9da812f80a9d33ed37c403aeb4b18fe34e6，
在隔离lib路径中分别设置lane gate off/on；两臂都开已确认DRAM quiet。活动库和当前源代码
恢复到无lane候选的DRAM quiet基线，不为了诊断恢复运行时代码。
Robot scene10/shader0、64×64/4spp、16SM/16Worker/H100、Context480+Private139、power=0，
renderer、PTX/输入/配置延用前一轮冻结文件，不改硬件功能、clock、容量、仲裁、UID或请求次序。
原候选source快照与冻结库提供精确来源；已撤回的source/活动库路径不再假称原manifest原位一致。

启用现有HOST_PROFILE=1/MODE=window/PERIOD=256、RT_DETAIL=1、SHARED_LAYER_PROFILE=1、
SCHEDULER_PROFILE=1及OWNER_QUEUE_PROFILE=1，各输出独立文件。所有新数据是O/V，无硬件carrier。
记录launcher和driver的同CLOCK_MONOTONIC边界，拆分loop前、loop、loop后。
CPU是累计线程成本，wall是串行包络；不能把worker aggregate CPU或重叠worker wall加到总wall。

## 所需归因

1. wall非重叠树：loop前；driver中的accepted windows与fallback/其他；loop后。
   每个窗口pre/worker scheduler/owner commit/post/tail与残差闭合；scheduler再拆dispatch、
   wait、commit与自身残差，wait再拆最慢Worker active wall和wait减critical的残差。
2. 共享pre/post：ICNT reply、DRAM、L2、reply transfer、L2 ingress和request transfer。
   各子项只在父项内比较，保留未覆盖残差；不用共享item采样值替代精确父阶段。
3. per-owner CPU/wall、按窗口max的critical wall与critical thread CPU；wall-CPU差值只标为
   包含抢占/阻塞/计时等的gap，不能直接命名为某个具体等待原因。启动不均衡与join残差另列。
4. RTcore advance/consume、公共ResultCommit/producer/Private服务的采样CPU树使用现有分析器。
   CPU百分比变化与critical变化分开；host load只作为干扰证据，不声称确切解释历史某一组。

## 有界执行与验证

恢复release构建与小Robot资格通过后启动。独立串行service启动即限定CPU136–159、quota2400%，
实际cgroup验证、core=0；不与性能矩阵、build或恢复小测同时运行。
先各跑一份16×16/1spp off/on：原725172cycle、模型/PMU/图像/PTX/ICNT/资源资格，
host parser --require-valid全部闭合、owner四条记录16owner且CPU<=wall、RT细粒度树闭合。
小测通过才跑完整off/on各一份：16676112cycle与既有全模型oracle一致；相同的闭合检查。
冻结来源/库/脚本/输入/分析器；每次前后核hash。小测1800s/full3600s，上一步失败不运行后续。
profile-on所有wall/CPU仅用于成本归因，不作为新的性能接受样本；一组对照不能证明普适原因。

现有用户偏好保持：独立脚本自动串行完成资格、归因与报告；不主动监视、不自动唤醒，用户提醒
才检查。证据目录 ../tmp/zero-lane-wall-attribution-20261012/。
