# 多SM共用Worker时的CPU效率候选复评

状态：2026-10-13用户重新授权；main agent / l2_lite，既有host候选的隔离实验。
本轮以当前已确认DRAM quiet＋replay events基线为参照，不使用原始Vulkan-Sim做优化基线。
不开启新的调度算法，不改生产代码、默认值、硬件语义或模型参数。

## 历史筛选

|候选|已完成证据|本轮动作|
|---|---|---|
|功耗关闭时省略零值lane观察调用|Robot16W六对CPU全部下降，中位14.8418%；wall中位改善0.7088%，3/6正向|主要候选，复评多SM/Worker|
|replay按需工作栈帧|WKND1W/H1六对CPU中位下降5.97%、wall下降6.47%；16W CPU退化1.14%、wall退化1.51%；OBJ修复后Robot四组完整功能对照一致|次要候选，只先筛查，不能把WKND1W收益外推成Robot收益|
|Private139准备结果复用|Robot六对CPU中位仅0.5871%，wall退化1.5793%；两对CPU退化|不重测，没有稳定的明显CPU节省|
|ResultCommit分支工作栈帧|Robot一对CPU下降1.3189%，wall下降0.1886%|不重测，单对幅度小且不稳定|
|旧thread-local事务scratch|消除4.6个百分点采样热点，缺乏实测aggregate CPU节省；六对wall中位退化2.40%|不把采样权重当CPU秒，先不恢复旧代码|
|旧component skip-call/due/ready与早期advance/commit微优化|不同旧基线、未获得有意义CPU时间净收益或已被whole-replay事件方案覆盖|不恢复已被替代的候选|

性能gate调整来自本轮用户要求。旧16W墙钟否决保留，不能用新CPU资格改写旧结论。
原暂停的16/8/4×lane六条件36次矩阵保持历史暂停，不直接重启或覆盖；另建此次4/8W实验。

## 配置、功能边界与来源

16个SM固定；4W每Worker4SM，8W每Worker2SM，使用现有owner_rank modulo Worker映射及
`OWNER_QUEUE_CANDIDATE=static`资格开关。scene10/shader0，Robot64×64/4spp/bounces16，
Context480＋Private139、H100、detailed memory、power=0、replay events on、DRAM quiet on。
L1TEX、ROP160、DRAM100、时钟、cache、硬件资源、请求/UID/仲裁均不改。

三臂均使用同一已归档候选库e419c1e98354cdf32d6d54aba3e9a9da812f80a9d33ed37c403aeb4b18fe34e6：
off/off；lane on/frames off；lane off/frames on。不先组合，以便解释各自效果。
另用当前库3e3afbcac2a1c6216e9230190c6211cfc24ceaaa835a95dedae237faee5d4e1c做4/8W小测，
确认归档候选off仍是当前模型对照；归档库除lane观察候选外包含已确认的DRAM quiet代码。
reuse、分支frame新补丁、所有Profiler/check/interpose在正式计时中关闭。
renderer为已修复OBJ索引的ece73307a6e5dea9e72034928f2bfa1840c54eb2fae7a3ba272a4b28e3cbd101；
shader、资产、配置使用已冻结的pristine-vs-latest实验当前臂来源。每run独立capsule，
私有gpgpusimShaders、日志、输入/output，不能写共享fixed目录或另一会话工作树。

Worker分配/gate/目录是M；负载与计时为O；hash/oracle为V。新增硬件carrier、width、tag、
容量为0。Perfect memory、同步新语义、另一storage profile、功耗开启均不扩大资格。

## 资源和有界推进

选定24个同socket、不同物理core的logical CPUs；选择时同时检查其SMT sibling负载，
不能仅以某个空闲logical CPU判断物理core空闲。CPUAffinity固定整轮不变，quota2400%，
core=0；子进程继承拒绝sched_setaffinity扩大的seccomp guard，并实际检查cgroup/maps。
host负载记录只作干扰证据，不按运行后的正负结果删除样本或修正wall。

本机首轮8秒采样看似空闲；随后6秒物理core/sibling采样揭示明显guest/其他负载变化。
5060为20logicalCPU、32GB RAM、8GB swap；CPU空闲，但不适合本轮约38GB峰值的Robot
做无swap性能对照。因此完整Robot留本机，不混用另一主机的wall。

进入每组正式测试前采样整组physical cores及siblings：平均busy总和<=20%，且最多2个core
总和>50%，连续3次3秒采样才开始。每次等待上界30分钟，超时记录waiting_for_resources并
退出，不无界占用进程，不自动唤醒聊天。组开始后不因结果正负更换核组或删样本。
短测1800秒/full3600秒/atomic120秒；任何功能、hash、资源或控制资格失败停止依赖测试。
Python只串行编排一个Renderer。运行时记录每5秒进度和host负载；不主动监视聊天。

## 资格与预注册筛查

1. source/DSO、shader、renderer、场景、GPU配置、guard、脚本、oracle冻结。旧三种来源的
   shader.cc/h结构差分审计；候选off和当前库对照，避免把不同功能代码当成优化基线。
2. 4/8W各off/lane/frames×H1/H100共12份同址detailed global atomic，固定6107cycle、
   counter16、ticket permutation/digest、ICNT和atomic completion fence；观察DRAM事件闭合。
3. 4/8W各当前库off＋候选off/lane/frames共8份Robot16×16/1spp小测。725172cycle、
   16owner×398PMU、owner末周期、图像、20shader/PTX执行统计、ICNTstream/content与真实资源
   排空必须精确一致。小测DRAM事件/check打开并与既有checked参考一致，不作为性能样本。
4. 完整Robot初筛：每Worker配置两轮三臂，round1顺序off→lane→frames，round2逆序
   frames→lane→off；4W/8W的配置顺序也正反交替，共12份完整运行。每run完整资格为
   16676112cycle、16×398PMU、原图像、PTX、ICNT摘要、mailbox和实际资源排空一致。
5. 同Worker初筛各候选两对：CPU中位节省>=5%，两对CPU均正向，wall退化中位<=3%，
   才补该配置余下4对；AB/BA交替，到总计6对。未通过筛查者保留两对，不再扩大。
   两项候选都通过时分别补测，不直接推算组合收益。
6. CPU效率资格：6对中至少5对CPU下降，中位CPU节省>=5%；wall退化中位<=3%，
   至少5对wall退化不超过5%。记录最大退化和所有样本。若CPU好但wall不合格，标记
   CPU-efficient-but-wall-unqualified，不自动应用。只有同时达到旧5/6 wall正向且中位
   wall改善>=3%才另称有稳定墙钟收益；不把CPU降低百分比叫作加速比。
7. 8W与4W绝对wall/CPU分列，主比较是相同Worker候选与off。16W的旧数据只作历史背景，
   不当本轮配对样本；不据未知最长owner开销直接宣称性能差的原因。

## 跟踪和后续事项

证据为workspace-root `tmp/cpu-efficiency-owner-multiplex-20261013/`。先完成资格再按资源gate
推进正式计时；用户提醒时查看状态，不主动后台聊天监视。源码/default始终不改，
任何通过结果只为后续明确限定配置的候选保留/整合提供依据。

像素问题另登记`ROBOT-NATIVE-FIRST-RAY-DIVERGENCE-20261013`为后续调查：当前/native剩余
121像素、5个差>50，逐sample/bounce记录第一次ray/hit/bary/normal/UV分叉，区分旧nearest-hit
保存缺陷、浮点数值和纹理/属性路径；本轮不继续该项正确性调查。
