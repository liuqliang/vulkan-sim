# 准备阶段四步优化结果（2026-10-14）

用户要求按已验证的优先级实施，四步现已完成并提交。相同当前模型的三对正式计时，
平均端到端墙钟 **55.112→6.547秒，下降88.12%，约8.42×**；
进程树累计CPU **108.135→10.059秒，下降90.70%**。
两份诊断中准备阶段 **52.354→1.937秒**，实际仿真循环 **4.834→4.733秒**，基本保持。
这是当前3e3a基线到新host实现的相同模型比较，不是原生Vulkan-Sim比较。

[实验计划](startup_prepare_optimization_experiment_20261014.md)、
[完整结果JSON](startup_prepare_optimization_20261014.json)、
[前置归因实验](startup_prepare_investigation_20261014.md)。

## 修改了什么

1. **准备工具直接启动、隔离子环境。**
   Simulator的PTXINFO和Mesa的PTX lowering改用`posix_spawnp`＋argv，envp只移除
   `LD_PRELOAD`，不修改多线程父进程的环境。PATH、工具参数和encoded child status保留；
   waitpid被EINTR打断后继续等待。Python及其ptxas/rm后代不再反复装载整个Simulator。
   两repo的C/C++ helper保持相同并由定向检查核对。
2. **目录准备使用本地文件操作。**
   Mesa只清理MESA_ROOT下具名`gpgpusimShaders`，再创建相同pipeline目录。
   通过dirfd/openat/mkdirat/unlinkat操作，不跟随目录树symlink；命令启动、shell与其库装载
   全部消除。清理时机和文件内容保持；文件操作或fopen失败会明确报错退出。
3. **空闲仿真线程阻塞等待。**
   queue predicate和condition wait使用同一manager mutex，push在发布之后、仍持锁时通知。
   外部退出设置atomic host shutdown flag并通知停止，重启在旧线程join后reset。
   仿真线程自身的atexit不重复获取可能已持有的queue锁。活跃GPU推进和OpenCL已有semaphore
   路径保留；kernel完成后重新检查队列，可接续已到达工作或进入等待。
   `g_sim_done`的C++ atomic只用于host线程停止，不新增GPU atomic/acquire/release语义。
4. **owner状态按需构造。**
   固定256索引槽保持，每个大型T首次operator[]使用时构造。
   find/count不分配；已构造的地址在erase/clear后保留，重新使用不改变引用地址。
   clear重置所有构造过的槽，包括inactive槽，未构造槽不初始化T。
   owner迭代顺序、absence、默认值和atomic size保持；每owner仍由其Worker独写，整表操作
   在coordinator/报告阶段。C++11下用aligned allocation＋placement construction满足已有
   32/64字节类型对齐，析构配套释放，构造抛异常也释放原始内存。

新增pointer、condition/stop、子进程参数均为host M/V元数据；测量为O。
硬件carrier/width/tag/资源新增0。被建模的RTcore/L1/L2/ICNT/DRAM容量、时序、UID及Guest
同步语义未改变；RTcore design/common只读，无架构合同/default storage promotion。

实现commit：Simulator `8bf8cc9d`（工具）、`1afb845c`（等待）、`0f7d57cc`（owner）；
Mesa `ddef15bd3d8`（工具）、`5fd78e436c2`（目录）。
最终库SHA：Simulator `616c6f2bf5c029466038cc3dc60332b4002d856609d4d85bc99bd1f82fd4b76d`；
各阶段Mesa/Simulator完整hash在JSON。

## 正式计时和逐步筛查

5060六P-core affinity=0,2,4,6,8,10，quota600%、memory24GiB、swap0、core0。
WKND scene1/shader18、32×16、2spp、8SM、2SM-Worker＋1coordinator、H100、
Context480＋Private139、detailed memory、power0、events和DRAM quiet on。
每次之前连续三份背景负载合格，实际thread affinity/maps与库hash检查通过。
Profiler off，完整stdout，无system观察DSO或输出过滤器；baseline3e3a＋Mesa f4eb冻结不变。

| 对照顺序 | 基线墙钟秒 | 最终墙钟秒 | 墙钟下降 | 累计CPU下降 |
|---|---:|---:|---:|---:|
| baseline→final | 52.679 | 6.633 | 87.41% | 90.16% |
| final→baseline | 56.475 | 6.533 | 88.43% | 90.92% |
| baseline→final | 56.184 | 6.476 | 88.47% | 90.98% |
| **三次平均** | **55.112** | **6.547** | **88.12%** | **90.70%** |

| 进程树实测均值 | 基线 | 最终 |
|---|---:|---:|
| user CPU秒 | 69.993 | 9.293 |
| system CPU秒 | 38.141 | 0.766 |
| user＋system CPU秒 | 108.135 | 10.059 |
| minor faults | 35,204,445 | 206,549 |
| major faults | 0 | 0 |
| peak RSS KiB | 1,527,732 | 540,996 |

四个逐步筛查样本均通过同一完整模型oracle：

| 累积已实现步骤 | 墙钟秒 | 累计CPU秒 |
|---|---:|---:|
| 工具直接spawn | 15.705 | 29.327 |
| 再加本地目录操作 | 6.785 | 11.554 |
| 再加空闲阻塞等待 | 7.184 | 10.659 |
| 再加owner按需构造 | 6.374 | 9.831 |

每步只有一个筛查样本，不据此接受单项稳定百分比。特别是阻塞步骤的单次墙钟没有下降，
它的目标和证据主要为减少CPU空等及可靠退出；最终整体收益由三对正式样本支持。
ELF `.bss`从1,036,228,224字节降到1,054,336字节（约988MiB→1MiB），
是host端存储变化，不将其解释为被仿真GPU SRAM容量变化。

## 最终时间由哪些部分组成

这两次启用window/RT detail/shared/scheduler诊断，period256；不参与正式速度收益。

| 非重叠墙钟区段 | 基线秒 | 最终秒 |
|---|---:|---:|
| 循环前准备 | 52.354 | 1.937 |
| 仿真循环 | 4.834 | 4.733 |
| 循环后收尾 | 0.108 | 0.064 |
| **总计** | **57.296** | **6.735** |

最终循环4.733秒进一步分为Worker关键执行包络3.968秒、pre0.411秒、post0.146秒、
coordinator barrier residual0.097秒、scheduler commit0.028秒、fallback/outside-window
0.072秒，其余分发、owner commit、tail和余量约0.012秒。
Worker-window累计CPU7.526秒，基线为7.668秒；两份window时间树及RT细树闭合。
准备当前约占29%的诊断墙钟，循环约70%；剩余准备仍包含场景/Shader/PTX解析与模型初始化。
没有把这剩余1.94秒继续逐函数归因，也不声明编译缓存已无价值。

## 功能、线程与存储验证

- **12次主模型运行**：四次步骤资格、六次正式计时、两次诊断，全部与完整oracle严格相同：
  50517cycle、493056instructions、图像、22个PTX/PTXINFO、389行各9列计数、
  8owner各398PMU＋node末周期、完整ICNT及每owner摘要、资源排空；Worker错误均为0。
- **默认Shared周期路径**：WKND4×4/2spp、8SM、1SM-Worker＋coordinator、H1、
  Context192＋Shared Private352、events off。基线/最终均32909cycle、12560instructions，
  图像、Shader、PTX计数、4个活跃owner各81PMU＋末周期及完整ICNT严格相同。
  这保持原周期路径，未增加Shared的窗口/事件资格；该对照只用于功能，不作为正式加速比。
- **detailed global atomic**：16blocks×1thread、8SM、2SM-Worker＋coordinator、H100。
  基线/最终均6109cycle、240instructions、counter16、ticket permutation pass，
  ticket digest和完整ICNT相同；atomic completion fence仍为1。
- **工具fixture**：实际helper验证literal argv/空格、父环境不变、子preload移除、保留其他环境、
  正常/错误/信号status、spawn失败、EINTR等待、并发调用及无未回收子进程。
- **目录fixture**：实际helper验证missing/nested tree、重复创建、空格、symlink、路径边界、
  permission error及FD不泄漏。
- **通知与退出fixture**：实际notification class及抽取的生产exit函数验证先enqueue后wait、
  spurious wake、6000工作、3次restart、empty/repeated/self exit；Helgrind0 errors。
- **owner fixture**：实际header验证首次构造/不构造、reference稳定、inactive clear、顺序/size、
  默认值、构造异常、64byte alignment和8owner/2400次并发生命周期。
  ASan/UBSan通过，Helgrind0 errors；这是具名host fixture，不是整个Simulator的race认证。
- **实际CUDA无kernel退出**：步骤3与最终库分别0.517/0.032秒exit0，确认device count与
  simulation thread signaled exit。原冻结库在同场景60秒超时，输出停在exit_simulation called；
  保留为失败，不声称其退出检查通过。本轮没有对旧库超时逐指令定位。

两个aux bring-up问题保留：Shared程序exit0后观察脚本误用Private139的398字段模板，
实际Shared是81字段；CUDA atomic程序exit0后maps观察白名单遗漏其executable。
修正测试脚本并使用新run名重跑，保留所有原始输出。没有为这些问题修改生产模型。

## 证据、边界与后续

源码已做main/orchestrator差分审阅：子envp不写父env、原manager→stream锁序保持、
self-exit避免重复锁、owner整表读取保留coordinator阶段；定向安全检查及模型oracle闭合。
cem13/14/15只读的106/109/17项输入、新capsule14项输入、五个阶段库和aux-v3输入最终hash通过。
primary/Shared/atomic共16个完整成功模型运行；旧no-work退出超时和观察脚本失败另列。

本地`tmp/startup-prepare-optimization-20261014/raw/`；远端
`/home/qianliang-liu/projects/graphics/.build/cem16/`。
完整归档341,486,640字节，SHA256
`f61e5663decd24e9390c32858354673eb0a5f91cd6df8449ced2d98f5b89828f`。
保存源码diff、库、定向检查、完整stdout、失败、source/hash和结果；profile-input串联可重建。
`analyze.py window-baseline/window-step4`及`summarize.py`可重建统计。

8.42×仅适用于本场景/主机/配置，不能外推到大Robot。四步已落地，后续可独立测Robot的
绝对准备节省与循环是否有回归，再归因剩余准备；单独PTXINFO缓存、应用侧同步等待和
active GPU执行/共享层仍不属于本轮新增实现。Perfect/acquire/release/mbarrier资格保持延期。
