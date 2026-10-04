# 整体 replay advance 事件调度实施

状态：实施中，默认关闭；继续到行为实现、正确性验证及性能实验完成。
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
