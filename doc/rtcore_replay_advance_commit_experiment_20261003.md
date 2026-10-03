# Replay advance / result commit 实验

状态：计划冻结，实施中。基线 Vulkan-Sim `9b7773f24107e49d5523865a5251160559ea8089`。
工作树：graphics-simulator-acceleration/vulkan-sim。仅优化 host 执行，不改变模拟硬件。

## 目标与边界

按用户授权验证两条独立路线：生产者维护到期事件，和仅暂存实际写集的 commit。
`replay advance` 包含 node result commit；嵌套 CPU 不相加，不承诺 CPU 降幅等于 wall 降幅。
不重复已经失败的 idle wrapper、ready-row、target journal、TLS 大栈帧实验。
保留基线包含 target preflight、address/owner index、sparse visible nominee；全部实验与它比较。

过程模式 heavy_l2_l3，切片风险 L2（内部状态暂存/API 与推进数据结构），所属并行任务风险 L3。
行为 gate 默认关闭；任何时序、资源/仲裁、ACK/publication 改变均不是本实验的可接受优化。
本实验只做 Simulator M/V/O 表示转换；若必须改变硬件协议，停止该子候选并提交架构评审候选。
不修改 RTcore design/common，不把性能资格视为架构默认提升。用户允许合入已确认修改组合。

## P0：归因与源码审计

核实 TimingDriver 的读写集，按 owner 和调用点记录 snapshot/commit/retry 数与复制字节。
使用现有 Robot 64×64、4 spp、16SM/16W、H100 归因作为导航，新增实际运行确认。
对相同 owner 同时只有一个 Worker 的前提保持断言/现有调度协议。
CPU 仅用于归因；正式性能关闭 profiler，固定最多24个 host CPU。

## P1：单 lane 事务投影

先覆盖 active-result 的单请求路径及 Node producer commit。现有 prepare/reserve/publish 顺序保留。
TimingDriver 的 resident/request allocator 在这类操作中只读；写集为一个 lane control、
mutation_epoch、result_commit_control。以这个已审计的写集提交，不复制256个 lane。
第一版保留 allocator 整体只读快照，降低读集遗漏风险；其他 lane 不允许读取。
无法证明单 lane 读写集的 lifecycle/retire/scan 路径继续完整快照。

三种模式：off 原完整快照；on 仅复制 header/allocator + 目标 lane，按写集提交；
shadow 使用完整快照执行原操作，在提交前断言 header只读部分、allocator、其余lane均未改变，
再按写集提交。拒绝/重试不得修改 live state。nested helper 不得扫描其他 lane。
诊断记录站点与 owner；统计不进入性能测量。对影子模式和 on 模式分别跑等价验证。
这不是 target mutation journal；不提前修改 live state，也不产生中途 rollback。
本阶段如果不达性能门槛即撤回，后续不继续扩展同根因修改。

字段：lane/header 仍承载原 H/M/V 混合状态，无新增硬件位；host staging、site id为M/O；
shadow比较为V；复制字节、次数、耗时为O。既有软件epoch不成为新增硬件carrier。

## P2：生产者维护 Node 到期事件

Node issue 在已知 result_ready_cycle 时登记 pipeline index；capture成功时删除。
配置 node_latency 对同一 state 固定，service_cycle和issue_age单调，因此可使用有界 FIFO
表示按 issue age 排序的到期事件，无需固定7周期 timing wheel或通用堆。
队头未到期则本周期无成熟结果；队头受反压则保留，下一周期重新仲裁。
同时由 issue/capture/commit维护 active mask，替换固定容量空槽扫描。
同周期 commit→capture→issue 顺序、每周期宽度、PMU计数保持原样。
先替换内部扫描，外部response和owner窗口推进不变；不声称整个RTcore已成为离散事件引擎。
若局部事件表示没有wall收益，停止扩大该候选，避免重做低收益skip-call方案。

新增 FIFO index、mask属于M，不是硬件队列或额外credit。容量取现有pipeline上限64；
shadow逐周期将FIFO/mask与原数组扫描交叉检查，覆盖反压、同周期多个到期、空/满/复用。

## 验证、性能和合入

1. 定向测试/必要 sanitizer；release build；git diff --check。
2. WKND scene1 shader18 32×16 spp2：off/on/shadow，H100/H1；必须保持44677 cycles、
   493056 instructions、PPM 04c521b4fb79611ed23c51a8c47664bf47d61bdbbf4ab710a270c8c3a455bf80、
   ICNT117328，stream629f96f70e9ac51d/contentf6dfce5cdea4b445；PMU按相同gate逐行比对。
3. detailed global atomic16SM：counter16、ticket permutation及摘要、5542 cycles/240 instructions、
   ICNT32与atomic窗口中断保持一致。1W补充验证owner迁移/复用没有线程局部污染。
4. 每个候选六组交错AB，profile off。保留门槛：至少5/6正向，独立wall中位数缩短至少3%。
5. Robot scene10 shader0 64×64 spp4：PPM190962c961775a60b8df36b92dc340562cfcff005c1200b4e09410c65cd9262f。
   新运行诊断与profile-off比较分开；小场景通过后做至少两对反向AB，均正向且中位数至少3%
   才合入Robot推荐组合。小场景失败不宣称Robot加速；可用一次Robot候选筛查负载敏感性。
6. P1、P2单独测量，通过后再测组合；不把百分比直接相加。失败候选撤回行为，保留证据。
7. 汇总 raw路径、revision/patch、配置、功能差分、wall/CPU、保留/撤回结论；提交通过的修改。

## 结果

待执行。历史938秒/966秒数据不充当本次AB样本。
