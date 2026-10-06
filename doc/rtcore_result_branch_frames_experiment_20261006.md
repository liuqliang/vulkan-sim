# 公共 ResultCommit 分支临时状态实验

状态：实验完成；功能资格通过，性能筛选未通过；运行时代码已撤回，保留候选补丁及证据。

## 目标与既有实验的区别

以当前加速分支 `d2fd75f7` 为源码基线，沿用修复 OBJ 输入后的 Robot。
补测发现公共提交入口每次分配约 788 KB 栈并做 192 次 page probe。
398.91 秒 call/body 差值含观测和返回成本，不能作为预期 wall 收益。

旧 WORK_FRAMES 已尝试空 apply 时不进入整体工作 frame；旧 TLS scratch
尝试共用大型副本，均没有可靠的多 Worker wall 资格。本轮不重开它们。
独立候选将大型副本放到各自的 **producer/exposure 分支** 中：只有
Instance→BLAS 分支进入含 524 KB target 快照的同步 helper；Node、pause 和
各 terminal 分支分别进入自己的 timing 快照 helper。即使 apply 非空，也
不为本次未执行的分支探测栈页。Complex/Primitive/native 入口不作改动。

## 合同、实现边界与风险

流程仍为每周期 Address 准备 → completion 收集 → 原仲裁 → 按 key apply。
保留 ready age、PMU、事务副本、校验、回滚、publication、索引移除及输出顺序。
helper 同步借用本次调用的引用，不跨周期保存、不异步执行、不增加 TLS/heap scratch。
分支原有 `continue` 改为返回 retry，由调用方继续原 apply 循环；局部 RAII
仍在原 retry/success 边界析构，外层 retry/schedule scope 生命周期不改变。

实验原型的 `VULKAN_SIM_RTCORE_RESULT_BRANCH_FRAMES=off|on` 默认 off，仅 Context480+
Private139 的 replay events 资格有效时启用；与旧 WORK_FRAMES 同时 on 拒绝。
Shared352、Perfect memory、atomic/ICNT、硬件时序、ABI 和默认路径不迁移。
process mode 为 `l2_lite`：有界内部执行组织；无模型/架构合同变更。若发现
模型差分或需要改变仲裁/时序，停止性能资格评估并记录，不放宽等价条件。

新增 gate 和 callable 引用均为 M（host 执行控制）。现 timing/target 临时
副本是既有模型事务快照，C++ 栈大小不代表硬件存储容量；H carrier、宽度、
访存 tag、generation 与 O/PMU 均不新增或改变。不修改 RTcore stable authority。

## 执行与验证（正式计时前固定）

1. 保存当前独立 baseline 库、源/input/config hash。release 构建≤16 jobs，
   所有本任务计算限制在 CPU 136–159，无可写 delegated quota，逐线程 watcher
   纠正 affinity；一次只跑一个 renderer，不终止外部工作。
2. 源码结构审查及反汇编，确认原 per-cycle 大 frame 缩小，且 target 大 frame
   只在 Instance→BLAS 分支建立，保留 stack-clash 保护。
3. Robot 16×16/1spp 的 frozen baseline、新 off、新 on 完整资格；cycles、
   每 owner PMU/末周期、图像、PTX、shader、ICNT stream/content digest、资源
   排空相同。已有借用引用/空工作/异常退出 helper 测试及 sanitizer 测试执行。
4. 正式 wall 使用 profile/activity/detail 全 off、详细 ICNT 输出 off，Robot
   64×64/4spp、16SM/16W/H100。主要对照是独立 frozen baseline vs 新 on；
   新 off 用于编译布局消融，不能替代冻结 baseline。
5. 完整 Robot 首对先 baseline→on。无模型资格立即停止；若 wall 缩短≥3%，
   再做反向 on→baseline；两对均≥3% 才给出该场景的初步收益资格。即使通过，
   仍需更多重复与架构审阅才能讨论默认启用。若首对低于3%，收尾为无收益资格，
   不继续重复先前低收益方向。短 smoke 时间只作诊断，不作大场景收益结论。
6. 必要时独立带 observer 诊断验证成本转移，计时不与 profiler-off 混用。
   记录实际版本、各臂库 hash、CPU/wall、负结果、适用范围和未覆盖路径。

## 结果

### 已完成的结构及小场景资格

release 构建通过，保留 stack-clash protection。冻结 baseline 为 d2fd75f7，
候选仅修改 common impl 和 gate header 两个源文件；478项冻结清单除这两项
及重建库外均未变。按原文精确还原八个包装后，72,773字节公共函数与基线
逐字相同；Node/Instance 六条 retry 边映射回原循环 continue。外层 schedule/
event retry RAII、事务 retirement 和所有 PMU/Address 语句保持原位置。

| frame（C++ host 临时栈） | 分配B | 4KiB probes |
|---|---:|---:|
| frozen baseline 公共入口 | 788088 | 192 |
| 新库 off 公共入口 | 788088 | 192 |
| 新库 on 公共入口 | 24536 | 5 |
| on Instance→BLAS helper | 560952 | 136 |
| on Node helper | 29440 | 7 |
| on pause/terminal helper（各） | 28952 | 7 |

既有 helper 测试 O0/O3/ASan+UBSan通过，覆盖空调用、引用、副作用和异常退出；
这是 helper 测试，不宣称整个仿真库 ASan/TSan 资格。小 Robot 三臂均通过
725172 cycles、398 PMU fields/owner、末周期、图像、PTX统计、20 shaders、
ICNT 188988 records及stream/content digest、实际资源与mailbox排空对照。

| 16×16/1spp 资格运行 | wall(s) | process-tree CPU(s) |
|---|---:|---:|
| frozen baseline | 125.258 | 354.307 |
| new off | 126.980 | 334.183 |
| new on | 126.333 | 359.014 |

每臂仅一次；小场景没有明显wall改善，不作大Robot性能结论。正式完整Robot
profiler-off配对已完成。基线首臂通过完整模型资格，wall=923.736534s，
process-tree CPU=5208.240297s，gpu_sim_cycle=16676112，model SHA-256=
`57476589c2cc813de666d5f1b7f669932b81bcabefcd8868f227a51bce7d7f10`。各臂以相同selected-lib路径预加载自己的冻结库，
renderer、启动方式、stdout过滤器和库载入成本保持同一设置；实际maps和库hash
逐臂检查，未用历史另一运行位置的时间代替本轮baseline。


### 完整 Robot 性能筛选与决定

正式臂为同一修复输入、64×64/4spp、scene10/shader0、16SM/16W/H100、
Context480+Private139、events on；所有 host/activity/detail profiler off。
详细 ICNT 日志关闭，仍检查 stream/content digest。各臂一次，顺序 baseline→on。

| 正式运行 | wall(s) | process-tree CPU(s) |
|---|---:|---:|
| frozen 当前基线 | 923.736534 | 5208.240297 |
| 分支 frame 候选 on | 921.994375 | 5139.548910 |
| 减少 | **0.1886%** | **1.3189%** |

候选通过与基线完全相同的16676112 cycles、398 PMU fields/owner和末周期、
图像、1653条PTX执行统计、20 shaders、17170267条ICNT stream/content digest、
mailbox及实际资源排空。478项候选冻结清单在全部运行前后不变。

**未达到预注册首对≥3%的筛选门槛，不触发反向重复，不授予收益或应用资格。**
单次0.19%墙钟差不足以证明稳定改善；不能宣称多Worker有可用加速，也不从
聚合CPU差推断wall收益。编译结果证明大栈入口缩小，但本轮未进一步测量为何
该局部变化没有转为总时间收益，不给出未经验证的同步/缓存归因。

两处运行源代码恢复为d2fd75f7，active libcudart.so恢复为冻结基线SHA-256
`45c9ae4ccebec70ea2291455ba23d2a30696453c03da2d69d4dbe8cc0d8f72f8`。
恢复后478项源码/输入/配置/库hash与本轮基线全部相同；没有保留新运行gate。
无需为精确恢复的同一基线重复模型测试。旧WORK_FRAMES继续off，不追认其旧实验收益。

可复原原型保存为[实验补丁](rtcore_result_branch_frames_candidate_20261006.patch)，
原型gate、代码和资格只描述该补丁/冻结候选库；不代表当前生产源码已采用。
[结构化结果](rtcore_result_branch_frames_results_20261006.json)保存各臂身份、
完整资格摘要、frame数据和恢复验证。原始workspace：
`tmp/rtcore-result-branches-20261006/`，含runner/qualifier、库、原始日志和冻结清单。
补丁SHA-256：`db6e580843963ab503c3faa3a1dc270949033717a18a7de6290b8e5f1c0f33f3`。
候选库SHA-256：`ce5fd9c52bdbd101780e6ba727209a9b2202ec4b9cbc4fc464f62ea79b2be4b9`。

后续仍优先Private139/Address的候选准备去重：分离不变成员列表、动态排名及
逐周期PMU/age记账；先shadow逐周期比较候选顺序与grant。它是另一个任务，
本轮未实现，不以此次负结果声称整个replay advance已无优化空间。

compact全量validator仍因继承旧事件缺offset而失败；没有修复或重写历史日志。
本轮追加前缀、offset/sequence/idempotency与最新checkpoint五项hash另行验证，
历史3项active index及32项production snapshot stale保持原样；不声明全量通过。
