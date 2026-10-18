# 当前Simulator性能总结与补充归因实验

2026-10-14用户请求累计优化清单、剩余机会和细粒度时间拆分，并授权补测。
main agent / l2_lite；只整理证据并运行已有观察工具，不改生产源、模型或默认开关。
状态：7次成功运行与独立审计完成；两份时间树闭合，后台无残留。
最终见[累计优化与当前细拆分报告](simulator_performance_summary_20261014.md)。

## 总结范围

从单SM宿主优化收尾、真实多SM Worker、owner-local容器与proposal、窗口推进和atomic边界，
到RTcore事务事件调度与DRAM quiet，逐项区分保留代码、实验显式启用、已撤回和未完成。
历史数字保留负载、基线、CPU/墙钟口径及样本数；不累计不同实验的百分比。
Texture路径校准属于硬件模型调整，不能归为保持同模型的host加速。
原生Vulkan-Sim比较包含模型/指令/图像差异，不能声称同等工作量加速。

## 新补测配置与冻结

复用5060主机已验证的WKND scene1/shader18、32×16、2spp、8SM、Context480＋Private139、
detailed memory、power0、H100，replay events和DRAM quiet显式on，所有已拒绝候选off。
仅加载当前3e3a库；renderer ece73307、Mesa f4ebf904、GPU配置及资产来自已冻结cem13。
独立cem14目录及各run私有shader/output目录；cem13输入只读复用，旧结果不覆盖。

2/4个SM Worker分别承载4/2SM，额外1个coordinator，总模拟执行线程3/5，不超过6。
affinity=0,2,4,6,8,10，CPUQuota600%，MemoryMax24GiB，MemorySwapMax0，core0。
辅助采样/perf也受同一限制，不更改主机安全配置、CPU频率或其他用户进程。

## 补测与判定

1. 先核对冻结来源，探测已有perf权限和strace可用性；失败留证，不绕过系统权限。
2. 串行运行current2W plain、current2W window profile、current4W window profile、
   current4W plain；每run900秒上界。窗口观察period256，RT detail/shared/scheduler/owner观察开启。
   非profile臂的所有内部观察关闭。Profiler-on只用于归因，不证明优化收益。
3. 全部对cem13当前1W/H1新8SM oracle精确：50517cycles、493056instructions、图像、
   8owner×398PMU＋末周期、22个shader文件、389条PTX source各9列、ICNT和资源排空。
   非profile输出和独立profile文件合并解析；观察开关不得改变模型或漏掉失败检查。
4. window parser全部闭合，RT树按owner相同采样分母展开。准确记录程序monotonic启动/退出，
   结合driver边界拆循环前/循环/循环后。区分Worker累计CPU、关键执行包络和coordinator串行时间。
   若多SM/Worker使owner critical不等于worker critical，保留worker envelope口径，不能套用1SM/Worker的公式。
5. 所有run以100ms周期只读/proc进程及线程CPU、minor/major faults、context switches和wchan。
   该采样是O/V，记录出生/退出遗漏及采样扰动，不能把thread-sum缺口分摊为确定成本。
   Process-tree rusage给user/system精确总量；/proc用于线程/阶段归因，不从wait-channel直接推CPU耗时。
6. 有权限时另跑current2W低频native perf，关闭内部profile，采样49Hz user cycles；
   请求kernel采样若被系统拒绝，明确缺口，使用/proc及可用的有界syscall计数辅助诊断。
   strace若可用，只选择futex/sched_yield计数，最多120秒；不把带trace时间当正式性能。
7. 每run前连续三份物理P-core+sibling负载样本合格（均值<=20%、max<=50%），
   最多等待10分钟，资源不足有界退出。资格失败停止依赖诊断，不删除负样本。
8. 补测完成后独立审计输入hash/库maps、模型签名、原始计时及闭合，写总结MD和JSON并提交。
   实验脚本不添加自动唤醒或持续后台监视；不恢复用户暂停的旧Robot矩阵。

## 风险与边界

主要风险为profile-on扰动、period256在短负载下采样不足、不同host/负载数据误混，
多SM/Worker的critical定义误用，以及外部thread采样遗漏。保留所有原始量并单列限制。
使用现有profile/gate与模型carrier；新增硬件字段/位宽/资源/tag为0。
任务目录/线程采样控制为M，时间和计数为O，hash/差分与闭合为V，不提供功能依赖。
不新增Perfect-memory或Acquire/Release/mbarrier、另一storage资格，不提升RTcore架构权限。
新结果只代表WKND8SM；Robot的最新细拆分复用已合格DRAM-quiet-on诊断，不在32GB主机强跑Robot。

本地证据 `tmp/simulator-performance-summary-20261014/`；远端独立
`/home/qianliang-liu/projects/graphics/.build/cem14/`。

## 首次bring-up与观察范围修正

当前库plain2资格通过。window2首次被已有owner-queue profiler资格gate拒绝：该观察器只支持
16owner且1SM/Worker。本轮是8SM、2/4Worker，因此关闭这一项，保留支持该配置的window、
RT detail、shared和scheduler观察；不修改生产gate以绕过资格。
失败源码/manifest/status/输出和进程退出记录保存于attempt1-owner-profiler-gate。
只更新runner/pipeline冻结hash，复核并复用已完成plain2；另修正RT分析器CLI使用既有--output参数。
per-owner的RT计时保留；关键包络使用scheduler的实际Worker generation计时。

5060已有perf_paranoid=2拒绝kernel sampling；失败探测保留，不改安全配置。
user sampling可用，另有/proc线程数据及strace辅助。可选strace若120秒上界触发，保留不完整诊断，
不把它计作模型资格或完整性能样本，也不阻止已合格的核心时间拆分收尾。

随后原runner遗漏了profile模式独立文件里的Worker报告，成功renderer输出按原样归档于
attempt2-profile-report-routing，修正报告来源后重新执行window2。该次renderer完整退出，
周期/PMU/图像/PTX全一致，但ICNT signature与旧过滤输出oracle不一致。
逐字段诊断确认旧stdout过滤器只保留多段打印的部分格式：`owner_records`被下一条allocator
报告拼接覆盖，并混入allocator字段。records/digest/content_digest完整且相等。
该17字段差异属于观测解析，不是模型执行差分；attempt3-filtered-icnt-oracle保留失败证据。

补充一份当前库2W完整stdout参考，严格核对所有非ICNT模型字段及旧oracle的三个完整全流字段，
再用其完整ICNT各owner记录数/content摘要资格化window2及后续2/4W运行。后续不用stdout过滤器。
window2的成功renderer原始输出可重新资格化，不伪造缺失摘要、不按性能符号选择复跑。
旧5060正式样本的全流records/digest/content比较仍有效，但不能声称其被截断的每owner字段
曾完整独立核验；总结会明确这项历史观察限制。本轮没有修改Simulator或旧过滤器冻结库。

完整输出参考与成功window2重新资格化后，window parser闭合通过。RT树分析器因缺少同仓库
parse_replay_activity.py依赖退出（attempt4-analyzer-dependency）；补齐该原脚本并记录hash，
先离线分析已有window2成功，再继续尚未运行的window4/plain4/perf2/可选trace2，不重跑已合格仿真。
