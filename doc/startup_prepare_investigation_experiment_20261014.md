# 循环前准备：子进程继承与忙等归因实验

2026-10-14用户要求检查准备时间如何优化。main agent / l2_lite。
先做有界、test-only执行环境消融；不修改生产Simulator/Mesa、默认路径、Guest语义或架构合同。

## 已知证据与问题

现有WKND8SM2/4SM-Worker的循环前准备约49.9/50.5秒，循环仅4.5/2.9秒。
native采样和线程CPU支持空stream循环在准备期间消耗约50CPU秒；进程树另有大量工具子进程
CPU和minor faults，尚不能把其精确归因为某个kernel函数。

源码中Mesa使用system执行rm/mkdir；Simulator为每个shader system启动generate_rt_ptxinfo.py；
该脚本再通过shell启动ptxas两次及rm两次。当前父进程LD_PRELOAD加载Simulator，默认继承到
每个动态子进程。readelf确认远端ptxas/cuobjdump没有libcudart依赖。
需要验证重复runtime装载是否主导准备，不能仅凭3520万minor faults预测收益。

## 候选消融与冻结边界

在独立cem15中使用当前3e3a冻结库、同renderer/Mesa/资产/8SM配置，WKND32×16/2spp。
固定2SM-Worker＋1coordinator、H100、Context480＋Private139、detailed、power0，events和quiet on。
六个P-core affinity=0,2,4,6,8,10，CPUQuota600%，MemoryMax24GiB、swap0、core0。
每run私有输出与shader目录；来源cem13/cem14只读，旧结果不覆盖。

test-only DSO拦截system并转发真实libc system；off完全转发原命令；strip仅给已知准备命令
加shell内置unset LD_PRELOAD前缀，影响该子shell后续exec及其后代，不修改父进程全局环境。
命令白名单为生成PTXINFO的python3调用及mkdir/rm；其他命令和system(NULL)原样保留。
首个/bin/sh仍继承runtime，所以这不是全部子进程装载的消除，不据此夸大上限。
该DSO只在本实验显式预加载，无生产代码/gate变化；它不是最终生产实现。

每个真实system调用记录PID、命令类别、起止monotonic、等待墙钟、父进程CPU和子进程rusage。
多次调用不可与同时运行的busy thread CPU重复相加；并发调用若出现则单列重叠。
所有新增字段为M/O/V，新增硬件carrier、width、tag、资源为0。

## 流程与接受范围

1. 编译小DSO并用fixture检查system(NULL)、父env不变、子env off/strip、返回状态保持。
2. 首对off→strip，所有内部Profiler关闭；每run900秒上界，对新完整输出oracle严格验证。
   对照50517cycle、493056instructions、图像、8owner×398PMU＋末周期、22个shader文件、
   389条PTX source各9列、完整ICNT/8owner摘要及实际资源排空。任何差异停止依赖实验。
3. 首对墙钟收益若>=3%，完成三对AB/BA/AB，共6次计时；否则停止额外计时，保留诊断。
   三对不足以接受生产/default，只用于确认准备瓶颈与选择下一项实现。保留所有负样本。
4. 首对通过后另跑off/strip各一份window profiler，period256、RT detail/shared/scheduler on，
   owner-queue profile关闭（仅支持16owner1:1）。模型仍严格同oracle，window/RT闭合；
   profile-on仅用于拆准备/loop/收尾，不作为正式速度收益。
5. 与原无DSO plain计时仅作量级参照，同DSO off/strip才是配对。核查选定current库maps/hash。
   每次前连续三份P-core及sibling背景负载合格才启动，最多等待10分钟；不改安全/CPU频率设置。
6. 保存源码/脚本/hash及raw失败，独立审计结果后写归因和建议。忙等的阻塞唤醒、PTXINFO缓存、
   去掉system shell/native文件操作等后续实现不在本轮自动应用，先由数据判断必要性。

风险为环境消融影响编译器、脚本输出、未知system命令或调试库继承；fixture＋完整shader/model
oracle限定本轮资格。PTXINFO缓存仍需编译器/flags/ABI/输入完整key，不直接复用不明旧缓存。
最终生产方案若改变stream唤醒/退出接口，另行设计并验证生命周期，不直接用sleep替代忙等。
不扩大atomic/Perfect/synchronization/storage资格，不恢复旧Robot矩阵；不设置监视或自动唤醒。

本地证据 `tmp/startup-prepare-investigation-20261014/`；远端
`/home/qianliang-liu/projects/graphics/.build/cem15/`。

## 补充诊断（计时配对之后）

在相同CPU/内存限制下，额外做3对独立`/bin/true`进程的无preload/current库preload探针，
只测纯动态装载/全局构造的rusage；不创建GPU上下文或运行Workload，不进入正式端到端收益。
保留ELF size与最大静态符号证据。这用来区分静态容器初始化与Shader编译本身，
不修改当前的off/strip白名单、正式配对输入或仿真模型。
