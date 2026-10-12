# 16 SM 的16/8/4 Worker与lane优化交叉实验

状态：用户于2026-10-12明确要求重新评估较少Worker；独立default-off实验，main agent / l2_lite。
本轮重开宿主资源配置，16W旧实验的功能通过/稳定wall门槛失败结论保持；CPU效率单独报告。

## 问题与历史范围

旧六组16W实验CPU中位减少14.842%，wall中位仅0.709%、3/6正向。用户提出多SM共用Worker时，
CPU节省可能缩短串行owner工作。本轮直接对比16SM固定、16/8/4 Worker的off/on六个条件。
历史WKND上8W比16W快约7.90%；旧Robot首组8W却慢20.95%。它们不是当前DRAM quiet基线，
也不能代替本轮新输入/新库的对照。不重复实现已否决的dynamic FIFO或新调度算法。

Robot仍为scene10/shader0、64×64、4spp、Context480+Private139、H100、16SM、power=0，
详细memory与现有replay events路径。两臂均开DRAM quiet，使用同一保留的e96a27b7候选库：
e419c1e98354cdf32d6d54aba3e9a9da812f80a9d33ed37c403aeb4b18fe34e6。
当前活动源/库不重新启用已撤回候选；通过隔离library与原gate off/on实验，保留新作用范围的证据。

## Worker映射和不变量

原worker_loop本来就是owner_rank mod worker_count映射。因此16/8/4 Worker分别每线程1/2/4 SM。
8/4使用既有OWNER_QUEUE_CANDIDATE=static资格开关，使H100允许多owner共用Worker；16保留
该开关off。static开关除启动/任务数量检查、报告及H100资格外，不替换当前mod映射循环。
不改GPU的SM数量、延迟、时钟、资源、仲裁、packet/order或硬件carrier。新运行设置是M，
计时/host load是O，模型对照和manifest是V；新增硬件字段/tag/容量为0。
风险主要是TLS owner切换、per-worker proposals合并和测试路径混用；不改变现有实现解决它们，
先用原始模型、PMU和atomic oracle检查，任何差异停止依赖性能测试。

## 执行顺序与固定接受口径

1. 现有wall-attribution service完成并退出后，新的独立service才开始仿真。用pidfd等待原主进程
   退出，不启动第二份仿真、轮询聊天或自动唤醒；确认原cgroup无进程、fixed工作目录无残留。
   原diagnostic即使在离线分析阶段失败也保存状态；新性能实验独立通过自己的资格。
2. 同一24CPU affinity136–159、CPUQuota2400%、core=0，启动时实际验证cgroup。库/renderer/
   配置/输入/脚本/分析器冻结；每次前后核hash。现有Profiler脚本不修改。
3. 16/8/4 × lane off/on × H1/H100：12份同址detailed global atomic，保持6107cycle、counter16、
   ticket/ICNT摘要与completion fence。实际Worker数与zero-lane gate写入每份设置并核对。
4. 16/8/4 × off/on：六份16×16/1spp Robot小测，725172cycle、16owner×398PMU、图像/PTX/
   ICNT/资源末态一致；DRAM观察事件和类别/hist与已合格checked参考完全一致。
5. 六轮完整矩阵，36份64×64/4spp。每轮各条件一次，预先固定六处理Williams平衡次序：
   基础索引[0,1,5,2,4,3]，各轮整体加r modulo6，条件索引为
   [16off,16on,8off,8on,4off,4on]。每条件占据每位置一次，保留每个正/负样本。
   所有profiler/check/interpose关闭；每次完整模型16676112cycle及原16owner PMU、图像、shader/
   PTX、ICNT摘要和资源末态资格。第一轮先提供完整条件的探索结果，最终判断仍使用全部六轮。
6. 分开输出：同Worker的on相对off；同gate的8/4相对16；8on/4on相对16off；wall和累计CPU
   都给配对中位数及正向次数，不把CPU降幅称为墙钟加速。稳定wall证据继续采用≥5/6正向且
   中位≥3%的旧口径；CPU效率另列，不据此自动改默认。即使8on快于8off但慢于16off也如实报告。
7. 小测最长1800s、完整单次最长3600s、atomic/解析120s；失败停止后续，原始数据保留。
   完成后根据实际CPU预算/墙钟tradeoff推荐配置，再决定新范围的default-off候选是否值得保留。

证据目录 ../tmp/zero-lane-worker-scaling-20261012/。不主动监视后台，用户提醒时检查。
源码、硬件模型和production/default均不改变；其他workload、Perfect与同步语义不扩大资格。

## 用户暂停记录（2026-10-12）

用户因后台负载波动明显要求暂停。本实验 service 及全部子进程已停止，释放运行资源；
不会自动恢复。保留12份atomic、6份小场景和7份完整性能运行，已完成的模型资格全部通过。
六轮性能矩阵未完成，现有墙钟差异只作为受宿主负载影响的探索数据，不用于稳定收益判断。
中断的是第二轮8 Worker、lane off；其日志保留，但不计入完整性能样本。
暂停现场见证据目录的 `pause-request.json`、`status.json`。用户明确恢复后，
须重跑中断条件；不得把暂停时间计入性能，也不得直接重启现有 pipeline 覆盖已完成证据。
