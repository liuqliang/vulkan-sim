# 准备阶段四步实现与验证

用户授权按归因报告的顺序实施。2026-10-14，main agent，分阶段串行写入。
采用同一隔离worktree，cem13/14/15保持只读；新远端capsule为cem16。
当前3e3a Simulator/f4eb Mesa为冻结对照。每步保留库、源码diff与hash，不覆盖原工作区构建。

1. Simulator PTXINFO和Mesa PTX lowering使用直接posix_spawnp、argv和不含LD_PRELOAD的子envp；
   保留父环境、PATH、工具参数及encoded wait status。其他非准备工具路径保持原样。
2. Mesa清理Shader根目录及创建pipeline目录使用本地文件操作；路径、清理时机、输出不变。
   仅清理具名gpgpusimShaders目录；目录树不跟随symlink，错误有明确处理。
3. 空任务流用同一queue mutex上的condition通知等待；push发布后通知，exit通知停机，
   reset支持重启；active simulation不等待，OpenCL已有semaphore路径保留。
   协议必须覆盖先enqueue/后wait、spurious wake、重复idle/wake、empty exit及restart。
4. 固定256owner索引槽保留，大型T首次使用时构造；find不构造，clear仅重置构造过的槽。
   保留引用地址、owner顺序、absence、erase后默认值、原子size和owner独写。

步骤1/2按l2_lite：内部host启动/文件操作，Guest合同无变化。
步骤3/4预先限定为可有界验证的host并发安全局部修改；l2_lite、正式风险记录和main/orchestrator
diff审阅。已有manager→stream锁顺序、一个idle waiter和owner独写不变，无新GPU调度/架构决定。
若实现超出这些边界或验证无法闭合，则升级heavy_l2_l3。不修改RTcore design/common。
新增字段为M/V/O宿主实现元数据；硬件carrier、width、tag、资源新增0。

每步先执行实际生产helper/header的定向检查，再build冻结库并运行一份WKND完整oracle资格：
50517cycle、493056instructions、图像、22个PTX/PTXINFO、389条9列计数、
8owner各398PMU＋末周期、完整ICNT/每owner摘要、资源排空和Worker错误为0。
final另跑两种storage的baseline/final小场景配对、CUDA atomic/退出检查、两份window/RT闭合诊断。
不扩展Perfect/synchronization资格，也不自动恢复Robot大矩阵。

性能使用5060六P-core=0,2,4,6,8,10、quota600%、memory24GiB、swap0、core0，
8SM、2SM-Worker＋1coordinator、H100、Context480＋Private139、detailed/power0，
WKND32×16/2spp、events和DRAM quiet on，Profiler off，无system拦截DSO或stdout过滤。
每步筛查后final做3对交错baseline/final；各run900秒界限，资源gate沿用cem15。
若收益/正确性不合格，修复或撤回相应步骤，保留负样本；不把profile-on速度作正式收益。
独立source diff、命令输出、校验数据与归档保存到
`tmp/startup-prepare-optimization-20261014/`；阶段收益与final总收益分别报告。
