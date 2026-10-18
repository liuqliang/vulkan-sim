# 整体 replay advance 事件调度实施

状态：本轮事务事件调度候选实现、限定配置验证和性能实验已完成；默认关闭，Robot 未达预设应用门槛。
最终结果见 [实验报告](rtcore_whole_replay_event_results_20261005.md)。以下 P1/P2 的“未完成”表述是当时的增量检查点。
用户明确范围：Context480＋Private139；Context192＋Shared Private352 保留周期路径。
基线 `b5208737`，沿用 [研究](rtcore_whole_replay_event_dispatch_research_20261004.md)
及 [全路径活动观测](rtcore_whole_replay_activity_experiment_20261004.md)。
模式 `heavy_l2_l3`。不改硬件 ABI、资源容量、仲裁规则、模拟延迟、PMU含义或窗口边界；
候选不提升为稳定架构/default。RTcore design/common只读。

## 执行与完成条件

1. producer 驱动的 owner-local completion mailbox：最后 ACK/无写 completion 入队，
   一次性处理 completion；保留按原 key 排序的同阶段可见顺序；用控制 slot 索引定位选中的事务。
2. 接通 RequestControl/address、目标容量、bank/latch/执行单元释放及计时事件，
   将等待对象从反复探查集合移至具名依赖集合。成功提交后通知，失败的 staged 操作不发通知。
3. 扩展 Node/Instance/Primitive/Complex、Private139、base/boundary/sideband；
   保留每周期带宽、连续时间和统计的必要结算，将事务扫描/尝试与记账分开。
4. 每个增量先 shadow 比较候选集合、winner和实际转移，再切换行为；每个未覆盖入口显式回退。
   不用“没有progress”代替依赖证明，不把重试推迟到错误的phase。
5. 完整候选跑 WKND、Robot、atomic、PMU、排空及配置回退验证。性能运行关闭观测器，
   同一版二进制 off/on 比较，保留源码、库、配置 hash。报告 wall、advance CPU及维护成本。

本任务不以完成观测、提交局部队列或单项微优化作为终点。若性能未达门槛，仍报告完整行为
验证和实际收益/退化，并按既定规则保持候选关闭；不能把未完成版本说成事件驱动已完成。

## 派生状态与风险

所有新事件字段均为 M/V/O 类 Simulator metadata，没有新增硬件 carrier/位宽。
事件复用已有 owner、slot、operation identity；不向普通请求加入新 epoch。
owner独占邮箱、due集合、资源订阅；固定容量由已有硬件对象上界决定。
退休先删除事件与订阅，再释放权威对象；禁止跨生命周期保留 map iterator。
mailbox排序只恢复原遍历次序，不拥有仲裁权。

主要风险为漏唤醒、错误同周期可见、slot复用、回退遗漏和统计积分错误。
验证必须包含连续/间隔事件、同周期phase前后到达、重复通知、取消再复用、多阻塞依赖、
width/II/age计时、外部 ACK、owner并发及最终排空。shadow oracle可扫描，行为路径不可每周期
重建全量候选图来伪装事件驱动。

## 实验约束

继续使用本地 CPU136–159，build -j16，正式仿真串行运行；保留 affinity监视与主机负载记录。
WKND资格：44677 cycles、493056 instructions、117328条完整ICNT、PPM和PMU对照。
atomic资格：5542 cycles、240 instructions、counter16、ticket/ICNT和窗口fence。
Robot：scene10、64×64、4 spp、16SM/16W/H100。禁用全量活动观测的正式计时臂；
独立诊断臂验证覆盖/统计。WKND六对至少5/6正向且中位≥3%；Robot首对≥3%再反向确认。
更广配置、同步新语义、Perfect memory并行化及动态owner迁移不属于本任务。

## P1 已实现增量（长测进行中，整个任务未完成）

`VULKAN_SIM_RTCORE_REPLAY_EVENTS=off|shadow|on`，默认 off。

- completion mailbox 在最后 ACK/零写 completion 时登记，完成状态转换仅消费新事件；
  等待下一 target 的 READY 事务按 control slot 常驻，仲裁 winner 直接查找，不再全量复制
  和遍历这些 waiter。未闭合的非 READY completion 仍有显式 next-tick fallback。
- Node pipeline/result、Instance/Primitive pipeline、Complex issued operation 与 Private139
  read/write 使用固定 64 槽上限的 host 到期索引。insert/erase 在实际模型转移中更新，
  metadata 随 staged state 拷贝，未提交的操作不会向权威对象发出事件。
- RequestControl/latch 的已有 mutation/counter 变化触发重新提名；无变化周期仅累计占用。
  地址候选保存按 Private bank 划分的就绪集合；新 latch 的可见性定时到下一周期，保持原
  selected_cycle 限制。年龄改变只改变已有候选的排名，不能凭空使一个空 latch 有新候选。
- terminal producer/consume/slot clear 维护有界集合，按原轮转起点查找 terminal；空周期
  不再复制整个 timing state。Complex 的结果出口只查看 ready membership。
- 各 timing driver 仍在原 phase 结算 service、stall、occupancy、width PMU。CORE tick、
  L1/LSU、窗口/coordinator、ICNT 和 atomic 生效点均未改动。

这不是“整个 advance 已彻底停止周期检查”的结论。还需检查并继续接通资源阻塞路径：
Node/Instance 结果等待 Complex、Private139 frontier/target 等待执行 credit/port 等仍保留
周期重试；base/sideband 已有队列也需逐项确认是否还包含变化无关扫描。不能把这些剩余项
用单次性能提升代替完成证据。当前 Robot 与小场景 A/B 是本增量的收益/风险检查点。

### 初步资格证据

原始记录：workspace `tmp/whole-replay-events-20261004/`。

- 有界 mailbox、随机 200,000 步 calendar insert/advance/cancel/slot reuse、staged copy
  隔离、slot-set 边界：O0/O3、ASan+UBSan 通过。
- 现有 Complex/Private139 定向模型测试：shadow、on 各 16 项通过。
- WKND shadow/on/off 与 1 Worker/H1：44677 cycles、493056 instructions、117328 条
  ICNT 完整序列 hash 均为 `b6d8296b888552a1295dd3f8d143d7bf9c176769b7b5fc39570ddddb2892ce32`，
  图像 hash 均为 `04c521b4fb79611ed23c51a8c47664bf47d61bdbbf4ab710a270c8c3a455bf80`。
- 三组 PMU：312 行 FINAL/SUMMARY 排序后逐字一致，hash
  `ab0af0e732d3b1ce9ee8605bcb4507bdedc0081642c59c5cb3f1187f661fb9a2`。
- detailed atomic on/off 的 counter、ticket、32 条 ICNT 与周期/指令数一致；它无 RT 操作，
  是边界回归而非内部 RT 事件覆盖。
- WKND 每 owner completion 2304 次登记/投递/退休，无额外 retry delivery，所有新增集合排空。
- Shared352 初次回退运行错误地继承 Private139 address gate；第二次遗留 target preflight gate。
  两次均被配置校验拒绝，保留失败记录；尚不能记为 Shared352 回归通过。需用成套 shared 配置验证。

每个 due_calendar 为 664 host bytes，Node 含两个，其余适用引擎一到两个。
这些是 M 类宿主调度结构，没有新硬件 carrier/width；会增加 staged copy 和常驻内存成本，
正式 A/B 包含该维护成本。所有候选继续默认关闭，无架构晋升或合并到默认路径的结论。

## P1 Robot 检查点与 P2（2026-10-05；整体任务仍未完成）

P1 冻结源码/库的 Robot 首对：off 1027.7019 s / 5759.0673 CPU s；
on 972.3427 s / 5266.9139 CPU s，墙钟减少 5.39%，CPU 减少 8.55%。
图像 hash 相同；on 的 9,348,694 个 completion 恰好各投递一次并全部退休。
主机外部负载有变化；这只是部分实现的一对检查点，不是最终收益结论。
原定后续 P1 重复长测推迟到完整候选，不消耗多轮长测在中间版本上。
原始数据 `tmp/whole-replay-events-20261004/p1-performance-checkpoint.json`；
在结束检查点前重新核对全部冻结 hash，通过。还需真正的 b520 二进制对照。

P2 扩展到资源等待及 resident/root：

- Complex 的成功模型转移推进 host revision；producer 首次经过完整校验后遇到容量或结果
  等待，登记 revision＋已知 due cycle。依赖未变化时只结算原 blocked attempt/PMU，
  不再构造 timing 副本、materialize Node 结果或重复 sink 调用。定时到期即使早于该周期
  Complex service phase，也会恢复 producer 的原时序。
- Node/Instance 的候选仍按原仲裁顺序记账，宽度耗尽后的 waiter 不额外计数。同 phase 中
  较早的 winner 释放资源时，较晚的 deferred candidate 重新验证并可立即提交。
  未登记依赖的其他 sink backpressure 保留正常路径，不能猜测其唤醒条件。
- resident 的绑定、root packet 提交、初始化 ACK、恢复、mask shrink 和退休维护有界待处理
  membership；root 已发布 lane 不必每周期再做幂等 publish。shadow 用原全量扫描核对
  membership，并继续执行旧 publish，避免用新索引自证。取消先清 work set 再 erase record。
- 这些 revision、work set、wait certificate 全部是 M/V 宿主元数据；没有新增硬件 epoch、
  carrier、资源或延迟。资源统计保留现有定义。

P2 正确性：WKND shadow/on 与 P1 off 的周期、指令、117328 条 ICNT 完整序列相同；
312 条 RTCORE FINAL/SUMMARY 排序后 hash 仍为
`ab0af0e732d3b1ce9ee8605bcb4507bdedc0081642c59c5cb3f1187f661fb9a2`。
Node/Instance 定向测试覆盖阻塞旧结果与独立年轻结果、同 phase 释放、到期边界、
width 耗尽、保留 credit、最终排空与 PMU；O0/O3/ASan+UBSan 通过。
修正配置后的 Shared352 on/off 均 enabled=0，44282 cycles / 401920 instructions、
图像和完整 ICNT 相同，ICNT hash
`83898756016e8e454fec78a481b26b45e3ce70979496761315abc57c48d343cf`。
之前两次配置拒绝保留为失败配置证据，不能算作功能回归失败或通过。

诊断采样（非正式 wall 加速证据）中，Node loop iterations 123130→7021、address
293757→17893、root 4798→82。Private139 仍为 78437→77437，属于下一增量重点；
Instance future 检查仍有 34 次，需要把 duplicate-owner 校验与到期推进分开。
还需完成 Private139 credit/port 等待依赖、target prepared-read 发现、剩余 advance
路径审计以及完整候选的 Robot/性能/真实基线比较，不能把 P2 称为整体收尾。

## P3 行为覆盖与最终实验入口（2026-10-05）

Context480＋Private139 当前 native Generation-2 replay 路径的 host 调度改造已贯通，
接下来冻结该候选做大场景资格和性能。这里的“事件化”指事务推进工作由 producer
变化/到期驱动；CORE 时钟、每周期端口仲裁与带宽、PMU 记账仍存在，不是跳过硬件周期。

| advance 工作 | 行为路径的驱动来源 | 保留的周期义务 |
|---|---|---|
| completion / successor | 最后 ACK / 零写完成投递 mailbox，slot 查找 | 仲裁 grant、未覆盖非 READY 显式回退 |
| RequestControl / address | 已有 mutation、latch 转移和 next-visible timer | 每周期 bank/width 与占用统计 |
| Node / Primitive / Instance | issue/capture 维护到期集合；资源 wait dependency | ready 候选竞争、width/II、stall 计数 |
| Instance ownership 校验 | membership revision 时检查全部 live（包括 future） | 不再为纯等待重复校验 future |
| Complex | issued 到期集合、输入预留变化时维护 next_due、ready membership | 输入到期错误检查、执行带宽与 waiting 计数 |
| Private139 ACK / 返回 | 既有 due queue，加模型 read/write 到期索引 | SRAM clock/fire histogram |
| Private139 credit 等待 | pipeline/result/input reserve/cancel revision＋II timer | bank/return port 每周期重新可用，正常竞争与 PMU |
| target prepared read | root B ready / direct target / collector 配置登记 slot | 按原 reservation age 消费；过期通知可丢弃 |
| admission / root | bind/commit/init ACK/restore/shrink/retire 更新待处理集合 | admission 原单次成功上限 |
| terminal / boundary | terminal membership、外部 LSU/ACK 事件 | 原发布/可见阶段及带宽 |
| base / memory / sideband | 既有 ingress、memory wake、unit wake、outgoing queue | 每周期预算、统计与实际 SM 接口 |

默认 Context192＋Shared352 保留原实现。Private139 的非 elastic Primitive 配置显式保留
原 preissue 路径；兼容 continuation 模型的队列未替换 native 显式 RT submit/return。
未知 sink backpressure 没有凭空登记依赖，仍走正常校验。原先的非 READY completion
next-tick 回退保留安全性；WKND/P1 Robot 无额外重复投递，但不能据此声称所有未来 workload
都不会触发回退。

P3 在 WKND 的实测计数：producer WAIT 直接记账 80,313 次，frontier credit WAIT 4,986 次，
target input credit WAIT 185,004 次，避免对应的大状态副本和重试；最终 prepared/root/
admission/completion/due membership 排空。新增独立报告逐字段输出每 owner 的 399 个
模型周期和 PMU 数值，off/shadow/on 全部一致；不对 padding、指针或 host 事件字段做
伪等价 hash。该报告也可用于 stdout 被抑制的 Robot。

新 Complex/Private139 定向测试 shadow/on 各 16 项通过。Node/Instance retry 的 O0/O3/
ASan+UBSan 测试通过；Instance 新增 future duplicate-owner 在到期前拒绝的负向测试。
P3 shadow/on、真正 b520 二进制的 WKND 完整 ICNT 与 312 条 FINAL/SUMMARY 仍逐字一致。
1 Worker/H1、Shared352 对照及完整 atomic host counter/ticket 另见
`tmp/whole-replay-events-20261004/final-qualification.json`。

### 冻结后测量

b520 是本轮事件化之前已包含此前多 SM/window 优化的工作基线，不是 Vulkan-Sim 原始版。
在独立 archive checkout 构建其 release 库，使用相同编译器/CUDA/现有 Mesa include；
运行时记录 `/proc` 实际映射的 libcudart 路径，防止误用当前库。首次 archive 构建缺少
相邻 Mesa include 路径，已通过指向现有 Mesa checkout 的符号链接修正，源码未改变。

- WKND：六轮 baseline/off/on 轮换顺序，全部关闭 profiler；统计配对 wall、child CPU，
  on/off 与 on/真实 baseline 分开报告。门槛沿用至少 5/6 正向且中位墙钟收益≥3%。
- Robot64×64、4spp：先 current-off/on 和真 baseline；若首对收益≥3%，反向重复确认。
  比较图像、各 owner 模型周期/PMU、资源排空；真 baseline 用已验证的同场景输出。
- 诊断单独打开采样 profiler，报告 advance CPU 组成；不能把带 profiler 的 wall 当正式收益。
- 正式运行期间不改源码或库，不并行运行 renderer/编译，保留所有 hash 与主机负载。
- 最终结果无论达标与否都报告；未获架构 authority 晋升，候选仍 default-off。
