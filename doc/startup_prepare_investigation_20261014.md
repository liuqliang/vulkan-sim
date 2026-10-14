# 循环前准备归因与优化方向（2026-10-14）

结论：当前小场景准备时间的主要成本来自无关工具子进程继承`LD_PRELOAD`，
反复装载、初始化整个Simulator库。test-only环境隔离使三对计时的平均端到端墙钟
**54.488→15.939秒（下降70.75%，3.42×）**，进程树累计CPU
**106.851→29.769秒（下降72.14%）**。所有八次仿真与当前完整输出oracle相同。
生产Simulator/Mesa源码、默认配置和Guest执行语义均未修改；本轮是瓶颈验证，未应用生产优化。

## 实验边界

[实验计划](startup_prepare_investigation_experiment_20261014.md)、
[结构化结果](startup_prepare_investigation_20261014.json)。

5060服务器，WKND scene1/shader18、32×16、2spp，8SM、2SM-Worker＋1coordinator，
Context480＋Private139、detailed memory、power0、H100、events与DRAM quiet on。
当前Simulator库SHA256 `3e3afbcac2a1c6216e9230190c6211cfc24ceaaa835a95dedae237faee5d4e1c`。
与此前cem14使用同renderer/Mesa/资产/config；cem13/cem14保持只读。
六个P-core affinity=0,2,4,6,8,10；quota600%、memory24GiB、swap0、core0。
每次启动前连续三份P-core与sibling背景负载合格，所有实际线程affinity检查通过。

两组均预加载相同的[小型观察DSO](../scripts/startup_prepare_probe/README.md)：
off原样转发`system()`；strip只给已知的PTXINFO Python、mkdir和rm命令加
shell内置`unset LD_PRELOAD;`，后续exec不再继承仿真库，父进程环境不变。
`system(NULL)`、未知命令、返回状态均保留；fixture通过。第一层shell仍会装载Simulator。
这是有界诊断的白名单，不是生产启动器。

## 六次Profiler-off计时

| 对照顺序 | off墙钟秒 | strip墙钟秒 | 墙钟下降 | 累计CPU下降 |
|---|---:|---:|---:|---:|
| off→strip | 52.224 | 15.852 | 69.65% | 71.08% |
| strip→off | 57.035 | 16.407 | 71.23% | 72.57% |
| off→strip | 54.206 | 15.558 | 71.30% | 72.71% |
| **三次均值** | **54.488** | **15.939** | **70.75%** | **72.14%** |

| 进程树实测 | off均值 | strip均值 |
|---|---:|---:|
| user CPU秒 | 69.282 | 21.441 |
| system CPU秒 | 37.569 | 8.328 |
| user＋system CPU秒 | 106.851 | 29.769 |
| minor faults | 35,205,008 | 7,050,251 |
| major faults | 0 | 0 |
| Renderer的system调用等待墙钟秒 | 48.464 | 9.888 |
| 同时段Renderer自身累计CPU秒 | 48.463 | 9.890 |
| 这些调用的子进程树CPU秒 | 48.457 | 9.885 |
| system调用者线程CPU秒 | 0.00261 | 0.00219 |

每次Renderer有24个system调用：11次PTXINFO、11次mkdir、1次rm、1次PTX lowering。
其调用区间不重叠。off还记录了Python内22次rm；这22次已包含在其祖先的child rusage内，
不再次累计。PTX lowering未进入本轮白名单，两组保持原样。

CPU为什么减少得比墙钟更多：工具执行时，Renderer的仿真线程仍在空stream上轮询；
调用者主线程实际几乎不消耗CPU，另一个仿真线程却持续消耗一个CPU。
原本约48.46秒工具工作伴随约48.46秒自身忙等，两者在墙钟上重叠，在累计CPU上相加。
隔离后两者都缩到约9.89秒，解释了大部分77.08CPU秒的减少。
minor fault主要反映页映射/按需分配等内存活动，本次正式样本没有磁盘major fault，
不能把它描述为读取3520万次磁盘。

## 两份window诊断：变化发生在哪里

这两次启用window period256、RT detail/shared/scheduler；owner-queue profiler关闭。
它们只用于分解时间，不参与上表速度收益。

| 非重叠墙钟区段 | off秒 | strip秒 |
|---|---:|---:|
| **循环前准备** | **48.774** | **10.817** |
| 仿真循环全部 | 4.724 | 4.786 |
| 循环后收尾 | 0.076 | 0.109 |
| **端到端** | **53.574** | **15.711** |

循环内部的Worker关键执行包络3.962/3.986秒、pre＋post0.551/0.639秒，
其余为分发、barrier residual、commit及fallback等。时间树闭合；
Worker-window累计CPU7.511/7.561秒。循环执行没有出现可归因的加速。
RT细树两组均通过8owner、112项边检查；完整window accounting通过。

## 根因的源码与纯装载证据

- Mesa `src/gallium/frontends/lavapipe/lvp_pipeline_rt.c`用system清理Shader目录并为每个Shader mkdir。
  Simulator `src/cuda-sim/vulkan_ray_tracing.cc`的`registerShaders`用system运行
  `scripts/generate_rt_ptxinfo.py`；脚本再起两次shell/ptxas和两次shell/rm。
  实际ptxas/cuobjdump ELF不依赖libcudart，继承Simulator没有编译功能上的必要。
- `src/abstract_hardware_model/rtcore_owner_state_table.h`固定容量256，slot构造的`entry()`
  会构造/初始化每个T，`clear()`还会重置所有256个槽。多个大型全局表在当前只用8SM时
  仍预留、初始化全部槽，包括不同storage profile的backing。
  这里的容量和字节数是host端C++存储信息，不是硬件成本估计。
- `size`报告当前libcudart `.bss`为1,036,228,224字节（约988MiB）。最大静态符号
  `g_rtcore_v05_private_shared_backing_by_owner`约544MiB，
  target engine约128MiB、short stack timing约102MiB；全部ELF证据保存在raw目录。
- 同一六P-core/quota内，三对`/bin/true`装载探针没有调用GPU API：
  无preload平均墙钟0.00100秒、CPU0.00050秒、约53 minor faults；
  preload当前Simulator平均墙钟**0.44709秒**、CPU0.44665秒、**253,710 minor faults**。
  两组程序均exit0且无输出。这验证了“仅装载库就有大成本”；不进入Workload性能样本。
  无preload首个探针有1次major fault，主仿真八次样本均为0。
- `src/gpgpusim_entrypoint.cc`的`gpgpu_sim_thread_concurrent`在empty stream时持续调用
  `empty_protected()`；`src/stream_manager.cc`中该调用每次lock/unlock。
  window线程快照显示主要仿真线程CPU约48.51→10.68秒，与本轮隔离结果吻合。

## 下一步的优先级

1. **直接启动准备工具，并为子进程单独构建不含Simulator preload的环境。**
   覆盖PTXINFO和PTX lowering；保留工具需要的PATH、compiler flags和返回状态。
   应用`posix_spawn`/等价直接exec的envp，不在多线程父进程中unsetenv。
   这会进一步消除本次仍存在的第一层shell库装载。生产版本需要再次通过完整oracle和配对计时。
2. **将mkdir/目录清理改为本地文件操作。** 本次strip诊断中11次mkdir仍要4.020秒，
   PTXINFO4.246秒、rm0.370秒、未隔离lowering0.876秒，主要仍有首层shell装载。
   保留当前输出目录、清理边界、错误处理和Shader内容，不依赖命令白名单拦截器。
3. **空任务流采用可靠的阻塞唤醒。** 主要目标为CPU效率；需覆盖enqueue、kernel完成、退出和
   锁顺序，不能直接用sleep替代。只要准备缩短，当前忙等也自然缩短；阻塞本身的额外墙钟收益未测。
4. **保留固定owner索引，按需构造大型状态；clear仅处理已构造/活跃槽。**
   同时保持find/erase/迭代、引用稳定性、owner独写及多kernel生命周期。
   这可减少真实Renderer和其余初始化成本，独立收益未测，不简单把容量256改成当前8。
5. **随后再考虑PTXINFO缓存。** key需含输入PTX、转换脚本、ptxas版本/flags及相关ABI；
   完整shader oracle保持。现有数据先支持消除无关装载，尚未证明纯编译或磁盘IO需要缓存。

这轮三对数据足以确认启动链的问题；不当作默认路径接受，不把70.75%外推到Robot、
Context192＋Shared Private352或另一CPU。Robot中准备占比更小，绝对节省量要另测。

## 验证与可复查证据

八次仿真严格保持50,517cycle、493,056instructions、图像SHA、8owner各398PMU＋末周期、
22个PTX/PTXINFO文件、389行各9列source计数、完整ICNT全流/每owner摘要及资源排空。
实际Worker order/context/ICNT descriptor/RT LSU pending错误均为0。
两组观察DSO相同；当前库maps/hash检查通过，未混用旧candidate。
新冻结17个输入、cem13的106和cem14的109个源输入最终全部hash通过。
新增观察字段全部为M/O/V，硬件carrier/width/tag/资源新增0。

本地证据：workspace-root `tmp/startup-prepare-investigation-20261014/raw/`。
完整归档`final-evidence-20261014.tar.gz`，133,838,297字节，SHA256
`1a3f82176abe2109beaa246f65d73680b3c5827cccc695c7d24a621ef6daae78`。
远端独立capsule `/home/qianliang-liu/projects/graphics/.build/cem15/`。
归档省略可重建的profile-input串联和pycache；保留原stdout/profile、runner、fixture、观察源码、
冻结哈希和完整结果。运行`analyze.py window-off/window-strip`、`summarize.py`可重建统计。

离线bring-up曾因忽略write返回值触发-Werror，已修复并记录；本地安全解包拒绝绝对symlink，
改为只提取普通文件/目录，完整归档保留旧capsule指针。未发生仿真功能失败、资格差异或丢弃负样本。
