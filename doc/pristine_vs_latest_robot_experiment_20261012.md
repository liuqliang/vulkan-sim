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
