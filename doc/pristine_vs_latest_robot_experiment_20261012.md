# 原生 Vulkan-Sim 与当前优化版 Robot 端到端对照

状态：2026-10-12 用户明确要求实际运行；main agent / l2_lite。

比较同一 Robot scene10、shader0、64×64、4 samples/max-samples、16 SM、详细 timing simulation。
原生使用仓库登记的 pristine-v2 基线：Simulator a3056d18、Mesa b2255c0c、应用 cbedd466；
这些提交仅含历史基线已登记的宿主构建适配。当前版使用本工作树最新已保留运行库，
Context480+Private139、16 Worker、H100、replay events 与 DRAM quiet on；不重新启用撤回的 lane
候选、work frames 或 preparation reuse，不恢复已暂停的 Worker 数矩阵。

共同 GPU 配置以当前 Robot 的 RTX2060 衍生16-SM配置为准，固定 core/ICNT/L2/DRAM clocks、
cache容量、DRAM timing、网络拓扑和队列参数。先检查原生解析器能否直接读取同一配置；
如必须移除新版本独有选项，逐项记录，不能静默改变共同参数或换成功能模式。
两条数据路径与 RTcore 模型不同，因此比较端到端 wall、user/system CPU、cycles、instructions、
cycles/s、图像及场景/资产摘要；报告跨版本周期、访存及图像差异，不把结果解释为纯宿主优化收益。

执行边界：独立 Simulator/Mesa/应用和每次运行目录，不写原仓库、既有固定 Robot 工作目录、
已暂停测试的证据或 RTcore authority。运行设置是建模配置M、计时与负载是观察O、hash/结果
核对是验证V；新增硬件carrier、ABI字段、tag、容量和周期语义修改均为0。

先分别做16×16/1spp短测，检查完整退出、输入资产、实际映射库、16 SM及完整图像；当前版
还需匹配现有725172-cycle短测oracle。正式计时关闭profiler、逐事件日志与验证interpose，
保留独立结果摘要和同样的stdout策略。使用共同固定≤24 logical CPU affinity和2400% cgroup
上限，启动前验证；编译最多16 jobs。服务器有足够资源时可并行准备/构建；正式性能测试
用原生/当前/当前/原生顺序，避免互相竞争。每个条件两次，所有正负结果均保留，样本只支持
探索性端到端比较；记录运行时负载，不依据最好一次声称稳定加速。

短测最长30分钟，完整单次最长2小时；错误、非法图像或加载错误立即停止依赖测试，保留现场。
先导检查如发现相同scene编号对应不同资产，修正共同资产选择后再开始正式计时。
完成后自动离线汇总两个版本的全部原始计时、模拟工作量与图像差异。服务独立执行，
不主动监视后台或创建自动聊天唤醒；用户提醒时检查。

证据目录：`../tmp/pristine-vs-latest-robot-20261012/`。对原生运行有利或不利的结果同样报告。

## 已启动的执行设置

两套源、库、配置、场景和工具冻结579个文件；原生库SHA256为
`2f6a3e13639bc4ad16b382d089ab2453e32138242450f350ae157ba9e76f6046`，
当前库为 `3e3afbcac2a1c6216e9230190c6211cfc24ceaaa835a95dedae237faee5d4e1c`。
Robot场景构造函数逐字节一致，两臂读取当前已验证的同一份Blender_2.78资产目录，
保留各自版本编译的shader与原始RTcore路径；共同GPU配置不改写。

固定24个不同物理核（socket1）：48,49,50,51,52,53,54,55,56,59,68,70,71,72,73,74,
76,77,78,79,80,82,83,95。CPUQuota2400%，继承seccomp拒绝运行中扩大affinity，
与同一份stdout过滤器用于两臂；滤掉高频文本、保留模拟统计和结果文件，不加profiling。
主机仍有其他负载，原始负载随每次运行保存，不宣称独占CPU。

原生构建仅通过环境提供Embree头文件、先生成其原始Mesa headers、使用已有Python Mako环境；
三份基线tracked source保持干净。原生Mesa采用debug、b_ndebug=true、b_lundef=false，
这是历史基线的post-simulation u_surface兼容设置；当前Mesa保留已验证debug构建，
该构建差异单独记录，不解释为宿主优化收益。

后台unit：`codex-pristine-vs-latest-robot-20261012.service`。已验证cpu.max、实际affinity与
原生RayTracer的唯一libcudart映射。状态见 `status.json`；完整运行、资格及汇总由独立service
连续执行，结束写入 `comparison.json` 和 `results.md`，不自动唤醒聊天。

## 首轮小测与运行目录修复

原生16×16/1spp小测已成功：wall296.519604秒、user414.176248秒、system22.419177秒，
1055447模拟周期、626837条模拟指令，完整768通道图像SHA256
`34825dbdf6a593588319f40572ed66bcc9103b82beb4406aca702bbc2e8bfa4a`。
当前版首轮小测在模拟开始前因 `../assets/textures/white.png` 缺失退出，18.877169秒不计为
完成时间或性能样本；四次正式性能运行未启动。

原因是runner为当前版选择了未构建的工作树资产目录。修复只将当前版资产改为已验证的
`/home/liuql/projects/graphics/RayTracingInVulkan/build/linux/assets` 的独立只读快照，并在准备
阶段检查white.png及raygen SPIR-V存在。两版的库、共同场景、GPU配置和stdout策略未改变。
修复前核对首份579-file manifest全部一致，原始status/manifest/scripts保存于 `attempt1/`，
失败小测目录保留；当前版本的小测改用 `smoke-latest-r2/`。

续跑unit为 `codex-pristine-vs-latest-robot-20261012-r2.service`。仅复用已通过的原生小测作为
功能先导检查；当前版重新验证，四次正式性能计时仍全部重新执行。新的资产和脚本重新冻结，
完整文件数见当前manifest，不覆盖初版冻结证据。

## 2026-10-13 存储故障恢复

完整运行已有三份：原生r1 wall6744.431400秒；当前r1/r2分别976.524162、938.625044秒。
当前两份均为16676112周期、47985999指令、原有完整图像SHA256，原生r1为9236104周期、
31112308指令。首对端到端耗时比6.9066；两版完整图像1798/4096像素不同，保留该差异。

最后的原生r2在2026-10-12 19:59:23因文件系统只读退出；Python返回120，随后pipeline写
失败status也触发errno30，因此旧status错误地停留在running。systemd日志明确记录退出，
不能用已经回收的unit属性或旧progress判定仍在运行。其图像只有1350/12288通道，
没有完整result，不作有效功能或性能样本。

2026-10-13恢复前检查：文件系统rw，写入/fsync/读回/删除通过，661个原冻结文件全部不变，
三份完整结果的图像hash复核通过。失败run与status/manifest/journal保存在
`attempt2-filesystem-failure/`；原执行capsule另行归档，原库/配置/工具均未修改。
仅重跑原生r2，续跑脚本独立于原冻结脚本，完成后调用原离线分析器汇总四份有效运行。
新的unit为 `codex-pristine-vs-latest-final-20261013.service`，同一affinity/2400% quota，
最长2小时；不恢复Worker数矩阵，也不自动唤醒聊天。

## 最终结果（2026-10-13）

状态：四份有效完整运行及离线汇总完成，2026-10-13 11:38:50+08:00结束。
原始计时、统计、图像及共同配置独立复核通过；661个冻结文件全部不变。
逐版本的两次模拟周期、模拟指令数、图像均完全一致，当前版仍匹配原有完整Robot oracle。

| 版本 | 第1次wall（秒） | 第2次wall（秒） | wall中位（秒） | 累计CPU中位（秒） | 模拟周期 | 模拟指令数 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 原生pristine-v2 | 6744.431 | 4872.895 | 5808.663 | 5918.305 | 9236104 | 31112308 |
| 当前优化版 | 976.524 | 938.625 | 957.575 | 4685.400 | 16676112 | 47985999 |

两版wall中位数之比为 **6.0660×**，时间减少 **83.5147%**，即96.811分钟降至15.960分钟。
两对原始耗时比分别6.9066×、5.1915×；累计CPU时间中位减少20.8317%，与墙钟收益分开。
原生两次绝对时间波动明显，且最后一次因存储故障在次日补跑；两次/版本及共享宿主只能支持
本条件下的探索性端到端比较，不足以认证稳定的普遍加速比。

两版完整图像差异在两对中一致：1798/4096像素、4641/12288通道不同，通道MAE6.2168、
最大差169。两版RTcore/shader路径、模拟周期和指令数不同，因此6.0660×包含不同模型
工作量的影响，不称为等价模型下的纯宿主执行优化或功能一致性证明。

机器可读最终结果：[pristine_vs_latest_robot_results_20261013.json](pristine_vs_latest_robot_results_20261013.json)。
原始证据和独立复核分别在证据目录的 `comparison.json`、`final-audit-20261013.json`。
本对照任务收尾，所有后台服务已退出；Worker数矩阵继续保持用户暂停状态。
