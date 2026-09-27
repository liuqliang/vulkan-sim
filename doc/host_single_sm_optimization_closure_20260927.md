# 单 SM Host 执行优化收尾（2026-09-27）

状态：第一层工作关闭；不再从现有热点清单派生新的局部优化。后续若新的固定条件画像
显示出显著且可消除的单线程热点，可以单独重开；当前路线转入单实例内的多 SM 并行。

## 1. 范围与不变量

本阶段只减少宿主机执行模拟器时的重复扫描、复制、分配、日志和派生状态计算，不改变
模拟硬件的延迟、带宽、容量、仲裁、冲突、发射顺序或事件周期。主要资格负载为
LumiBench scene 1、shader 18、32×16、2 samples、Context480 + Private139、4-bank、
单 SM。保留修改在其资格实验中维持：

- `gpu_tot_sim_cycle = 233238`；
- result commit 数为 36,864；
- 关键边界事件数、内容和顺序一致；
- 图像 SHA-256 为
  `04c521b4fb79611ed23c51a8c47664bf47d61bdbbf4ab710a270c8c3a455bf80`；
- 普通 cache、occupancy、互连统计以及最终资源守恒在对应实验中一致。

这些结论只覆盖已登记的配置和工作负载，不替代整个 Simulator 的完整回归认证。

## 2. 已保留的优化

第一批修改去除了 RT target engine 的大对象复制、结果提交中的重复查找与临时分配、
高频环境变量解析、空旧式 RT 队列的预分配、已注册 Private139 target 的重复读取检查、
互斥 timing state 的无用构造，以及 ready-result 收集中的临时容器。记录的同一优化序列
把墙钟从 40.36 秒降至两次 19.64/19.74 秒，均值 19.69 秒，下降 51.2%；模拟周期/秒
提高约 105%。该数字是这一条连续实验序列的端到端墙钟结果。

随后完成的扫描与派生状态优化包括：

- S1–S7：Private139 活动索引、ready result index、warp priority cache、owner 直接绑定、
  completion 只读复制移除和 Global 请求计数；
- 02a/02b：排序比较器引用优先级数组并直接读取缓存优先级表；
- 03：completion 真正完成后才构造完整返回包；
- 04：GPUWattch 关闭时跳过未消费的每周期功耗观察汇总；
- 05：result address/apply 重试避免重复读取和第二次全表扫描；
- 06：V0.5 replay 路径跳过空的旧式 warp 状态扫描；
- 07：compact 日志只输出每个 owner SM 的最终累计记录；
- 08：空 root、Instance 和 Primitive 服务快速返回。

这些后续切片分别有固定 CPU 配对、局部画像或输出量证据，单项记录收益从约 0.5% 到
8.2% 不等。实验基点、CPU 干扰和 gate 组合不同，因此不能把单项百分比相乘成新的
累计端到端数字。2026-09-24 的独立资格运行记录为 17.00 秒；带 profiler 的低干扰样本
为 16.33 秒。它们说明当前量级，不是与 40.36 秒起点的受控同机 A/B。

S1–S7 所在的 event-index 路径仍由默认关闭的
`VULKAN_SIM_RTCORE_V05_EVENT_INDEX_CANDIDATE=1` 控制。其代码和验证证据已保留，但本次
收尾不把候选 gate 提升为 production/default。其余不依赖该 gate 的保留修改维持现状。

## 3. 已实验但不应用的候选

下列候选已经完成实验，不再继续实现：

| 候选 | 结果 | 决定 |
| --- | --- | --- |
| full warp scheduler list 复用 | 两次均值比基线慢 0.3% | 撤回 |
| `mem_fetch` 构造复制调整 | 变化小于测量噪声 | 撤回 |
| production gate 临时缓存 | 热点消失但墙钟无可测收益 | 撤回 |
| Private139 五个临时 vector 容量复用 | 六组墙钟均值增加 0.30%，仅 1/6 更快 | 撤回 |
| INHERIT waiting 顺序缓存 | 墙钟下降 0.01%，系统态 CPU 增加 6.24% | 撤回 |
| S6 completion 资格索引 | 相对优化后 main 的三个合格配对全部变慢，wall 均值 -2.612% | 不应用 |
| S8 observation occupancy 计数 | 正确性/PMU 一致，辅助指令数增加 0.785% | 不应用 |
| S9 per-SM active mask | 正确性一致，辅助指令数仅减少 0.065% | 不应用 |

S6 的严格墙钟 95% 小样本区间仍跨零，不能声称统计上证明退化；工程决定依据是没有
任何正收益证据且维护成本真实存在。S8/S9 的数字是整个进程树的用户态动态指令数，
不是墙钟加速百分比。三项实验代码从本工作树源码中移除；结果文档与原始提交
`91d96a9f`、`ec578b4c`、`c486a24a` 保留，可供追溯，不进入第二层基线。

## 4. 关闭依据

当前画像中剩余的大项主要是真实的 RTcore、cache、互连和 DRAM 模型工作，或需要改变
Simulator 执行框架才能并行的工作。现有局部候选要么已保留，要么已经用正确性 oracle
和性能实验否决；继续围绕同一容器扫描和小型缓存修改的预期收益低于测量噪声，并增加
派生状态维护风险。

因此第一层在以下意义上关闭：不再主动搜索单 SM 内的微优化；不删除现有 profiler 和
复跑证据；不把“当前没有合格候选”外推为未来永远没有局部热点。下一层以降低单次
多 SM 仿真的端到端延时为目标，先建立多 SM 串行基线、共享状态读写清单和确定性分段
协议，再实现默认关闭、可与串行路径逐周期差分的最小并行原型。第二层入口见
[单实例多 SM Host 并行计划](host_multi_sm_parallelism_plan_20260927.md)。

## 5. 证据入口

- [Host simulation optimization evidence](host_sim_optimization.md)
- [当前重复工作与优化方案](host_sim_redundant_work_plan.md)
- [Host scan-elimination work plan](host_sim_scan_elimination_plan.md)
- [S6 / S8 / S9 待实验方法验证](host_pending_validation_20260927.md)
- [S6 独立净收益验证](host_s6_isolated_validation_20260927.md)
- [2026-09-24 当前画像](host_sim_runtime_profile_current_20260924.html)
- [四版本固定 CPU 对照](host_speed_comparison_20260922.html)
