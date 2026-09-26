# S6 / S8 / S9 待实验方法验证（2026-09-27）

状态：保守原型首轮验证结束；正确性通过，墙钟性能未决。候选默认关闭，不声明硬件架构接受。

用户范围：仅验证此前未实验的三项；已证实效果差的旧候选不重试。
基线：Graphics `c7602124` / Vulkan-Sim `ae7b6627`。

## 候选边界

- S6：在真实 boundary 状态提交后维护完成资格索引；未知或复用 uid 走完整查询。
  只剪去尚未完成的候选状态查询，保留逐周期 blocked 统计、adapter 到期、
  访存、交点延迟、retire ACK、scoreboard 检查及最终顺序。
  这不是删除整个 warp 循环；完整的事件化 completion 调度不在本轮实现中。
- S8：按容器插入/删除维护 submitted headers，按 queue reserve/pop 维护三个
  target occupancy；Complex 使用已有分配数减退休数。RequestControl/ResultCommit
  原本就有计数。诊断分类扫描保留，PMU 定义不变。
- S9：Node、Instance、Primitive、Complex 的活动位从已有精确生命周期计数得到；
  比较并替代重复的内部固定数组空闲扫描，保留 ready 队列探测和周期统计。
  其余组件保守执行，未实现跨全部组件的全局 idle-SM 跳过。
  这是新的计数驱动实验，不重试此前撤回的 wrapper 前置扫描。

这些索引/活动位属于 Simulator 的 M 派生状态，occupancy 属于 O，完整扫描 oracle
属于 V；均不增加硬件包字段、credit、容量或 epoch。

## 方法

真实 workload 为 LumiBench scene 1 / shader 18 / 32×16 / 2 samples。
两种存储后端分别做完整扫描 oracle 核对；S9 另用 8、16 SM。
保留每个后端/SM 配置自身的模拟周期，不跨配置要求周期相同。
逐项比对图像、边界事件及顺序、普通 cache/occupancy/interconnect 统计、
最终资源守恒；S8 额外逐行比较现有 PMU 输出。

性能 pilot 计划：同一冻结二进制，每项 4 组 AB/BA；profile 和 oracle 均关闭。
每组先选低负载物理核，两侧用同一 CPU，guard 禁止线程扩大 affinity。
SMT sibling 均值超过 6% 或预采样超过 10% 的配对全部保留但不纳入估计。
user、wall 与 system 时间单独报告，使用小样本 paired t 95% 区间。
CPU cgroup quota 为 3400%；真正运行的线程固定在单个逻辑 CPU。
S6/S8 主 pilot 为 SRAM、1 SM；S9 为 SRAM、16 SM。

原始数据：`../../tmp/host-pending-validation-20260927/`。
源 patch、各源文件 SHA256、冻结 ELF SHA256、外部 Mesa/renderer ELF SHA256
由该目录 manifest 保存；运行会再次核对二进制未变。

## 已发现并处理的问题

S6 第一次 oracle 在 uid=1978 检出遗漏：lane completion ingress 直接修改
就绪状态。补上发布后的通知后重新资格验证；保留原失败记录。
Shared 初次携带历史 SRAM-only selector，触发一致性校验；修正 runner 的
后端配置。一次 relink 期间启动的样本遇到 library file too short，列为无效环境样本。
正式配对只在冻结构建后串行运行。

## 结果

| 候选 | 正确性/实际命中 | 辅助指令数诊断（B 相对 A） | 决定 |
| --- | --- | --- | --- |
| S6 | SRAM/Shared 全扫描 oracle 及签名通过；剪去 302,910 次查询 | 减少 1.632% | 优先等待低干扰环境补测耗时 |
| S8 | SRAM/Shared oracle、功能及 PMU 逐行一致；228,237 个 PMU 周期 | 增加 0.785% | 未显示收益，暂不扩大实现 |
| S9 | SRAM 8/16 SM、Shared 16 SM 签名一致，oracle 通过 | 减少 0.065% | 信号接近零，暂不扩大实现 |

12 个硬件计数诊断样本全部成功，每项固定 ABBA、每侧两次；profile/oracle 关闭。
计数是 perf 采集的整个被测进程树用户态 instructions，包含启动/renderer 等工作，
不是仅 Simulator 主循环，也不是墙钟加速百分比。均值差没有充分重复或置信区间，
不能据此断言 S8 必然退化或 S9 永远无效。数据见
[instruction-summary.json](host_pending_validation_20260927/instruction-summary.json)。

严格墙钟 pilot 在 S6 连续三组遭干扰后停止：最低预采样负载仍为约 32–46%，
SMT sibling 均值约 34–72%，无一符合预先规定的阈值。第四组中止样本保留。
S8/S9 未继续发起同样不合格的严格耗时配对。所有耗时不用于接受优化，不能将
“环境无法测清”写成“优化已证实无效”。此前已经否决的旧优化均未重试。

图像 SHA256 均为 `04c521b4fb79611ed23c51a8c47664bf47d61bdbbf4ab710a270c8c3a455bf80`。
SRAM 1/8/16 SM 周期分别为 233238/49100/43248；Shared 1/16 SM 为 367744/43913。
所有成功资格/诊断样本最终资源清零、quiescent=1、lifecycle_conserved=1，
Complex reserved/issued/result_accepted/retired 均为 22016。
owner-counted container 测试在 O0/O3 通过；Complex stack 现有探针 7 项通过。

## 证据与复跑

冻结候选 ELF SHA256：`e0b24b643fc4203d51da29ef93c498bdc4ce3c4dcb94053a4ad29503f85cd31f`。
[证据目录](host_pending_validation_20260927/) 保存源码/依赖哈希、样本清单、
功能签名、每次 ABBA 的 command/result/perf CSV 和被排除的配对记录。
完整大日志、初始失败和中止样本在 Graphics worktree 的
`tmp/host-pending-validation-20260927/`，不删除或伪装成通过。

`scripts/host_pending_validation/build.sh` 构建；`run.py --name UNIQUE
--candidate completion --verify` 可复跑 S6 oracle。S8 使用 `--candidate occupancy
--pmu --verify`，S9 使用 `--candidate activity --sms 16 --verify`；Shared 加
`--backend shared`。性能运行去掉 `--verify`，加 `--perf` 仅采集辅助计数。
`compare.py BASE_DIR CANDIDATE_DIR` 比较签名。运行依赖本机已存在的 renderer、
Mesa、Embree 和配置/guard 脚本；具体绝对路径记录在 settings、command 和 build 脚本中，
并非独立可移植 benchmark 包。严格配对须在低干扰机器准备 manifest/settings 后运行 pairs.py。

三个开关默认均为 0，VULKAN_SIM_HOST_PENDING_VERIFY 是验证 oracle。
控制组为同一实验 ELF 的三个开关关闭；occupancy 计数维护本身仍存在于实验代码，
因此这些 A/B 数字不能代表相对原始 main 的净收益。未推广或合并到 main。
当前代码只保留在实验分支供审阅，完整事件化 S6 和跨全部组件 S9 仍未验证。

下一步仅优先 S6：合格 CPU 环境下补足 profiler/oracle/perf 全关闭的 AB/BA，
同时增加原始 main ELF 对照以计入索引维护成本；证实净收益后再考虑扩大工作负载。
S8/S9 留存本轮证据，暂停进一步优化。

控制状态同步成功；历史 control journal 缺失 offset 导致的 validator KeyError
仍是已有问题，本轮未改写历史事件以绕过它。
