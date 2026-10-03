# Replay advance / result commit 实验

状态：实验完成；候选未达门槛，行为代码已撤回，原组合重建和冒烟验证通过。基线 Vulkan-Sim `9b7773f24107e49d5523865a5251160559ea8089`。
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

历史938秒/966秒数据不充当本次AB样本。

### P0/P1 归因和实现

实现覆盖 ready-result service 内8个单lane staging分支、Node producer候选校验和提交。
WKND shadow记录380,896次snapshot、37,376次commit。其中producer验证181,232次，
producer提交尝试181,232次、成功18,944次。约89.55%的提交尝试受到后续资源反压。
现有验证API通过对副本执行complete_result_commit来验证，因此验证本身也复制完整状态。

state_v0=28,832B；header+完整allocator=6,304B；单lane=88B。
投影snapshot复制6,392B，commit复制100B。按同一执行次数计算，登记站点的复制量
由12,059,618,304B降至2,438,424,832B，减少79.78%。这仅指登记站点的逻辑复制，
不是全进程内存带宽，也不等同于wall收益。原active-result copy统计仍是逻辑全状态大小；
新增projection报告才是该候选的实际字节统计，二者不混用。

Node生产者维护容量64的FIFO和两个active mask；不改变模拟资源容量。shadow逐cycle
核对FIFO、数组valid、issue age及due顺序，并比较原成熟结果选择器。
这一步替换了内部扫描，尚未让整个SM/RTcore跨周期跳跃。

### 定向及首次差分

- Timing projection：off/on/shadow各10,000次事务，混合成功和丢弃，ASan/UBSan通过；
  shadow拒绝其他lane和只读allocator被修改两种负例。
- Node selector：100个随机物理slot排列和ring-wrap状态，每个80个cycle；同周期到期、
  空/满、等待、blocked head均与数组选择器一致；ASan/UBSan通过，损坏index负例被拒绝。
- WKND combined on、combined shadow均完成；六组矩阵的24次运行全部保持cycles、instructions、
  PPM和完整117,328行ICNT trace逐字节SHA-256一致。
- 报告必须由rtcore_emit_observations_before_process_stop显式输出：Simulator使用_Exit，
  因此首次atexit报告为空；修正后重建并重跑，得到176行owner/site统计。空报告不作为证据。

### 六组四配置交错结果（profiler off）

每组按base→projection→events→both与反向顺序交替。所有候选共享同组baseline，
因此这是四配置交错矩阵；不得描述为24对独立AB。

| 配置 | wall独立中位数(s) | 相对baseline缩短 | 正向组数 |
| --- | ---: | ---: | ---: |
| retained baseline | 7.342807 | — | — |
| single-lane projection | 7.145071 | 2.6929% | 3/6 |
| Node event index | 7.572560 | -3.1290% | 2/6 |
| combination | 7.583439 | -3.2771% | 2/6 |

三项均未达到预先冻结门槛，不批准合入。短测存在明显波动，保留全部原始结果，
不选择性删除负向样本。由于用户指出负载差异，继续一次Robot profile-off baseline/projection
筛查；单对结果不能取代原资格门槛或证明稳定加速。

本轮CPU affinity为136–159（24核）。当前cgroup cpu.max为max 100000且未授权写入，
没有可配置的delegated quota；affinity在Worker创建前由runner施加。实验不并发运行。


### Robot 执行修正

`robot-off-r1`已中止，不计性能样本。原因是继承WKND runner使用原graphics的wrapper，
该版本没有SIM_PROCESS_LD_PRELOAD支持，stdout抑制未生效。换用acceleration worktree
的wrapper，重新执行baseline/candidate两臂（r2）。运行时/proc确认LD_PRELOAD正确、
Cpus_allowed_list=136-159；该修正不触及Simulator源代码或WKND矩阵结果。

### 字段与执行边界审阅

| 新增host表示 | C++承载 | 分类 | 硬件映射/寿命 |
| --- | --- | --- | --- |
| 单lane staging | state_v0，28,832B自动对象；只初始化所审计读集 | M，复制既有H/M/V内容 | host临时副本，无新增硬件carrier；成功按写集提交或失败丢弃 |
| projection site | unsigned（本构建32bit） | O | 调用点标识，不随模拟请求传输 |
| projection计数 | per-owner map，四个uint64_t | O | profiler显式启用后累计到进程结束；不计为硬件PMU |
| event_pipeline/result_mask | 两个uint64_t | M | 由现有valid状态派生，不新增credit；owner state寿命 |
| event_fifo | uint8_t[64] | M | host到期索引；硬件仍使用既有pipeline，非另加64项队列 |
| event_head/count/mode | 三个uint8_t | M | host环索引/长度/实验选择；initialize复位 |
| shadow数组/FIFO比较 | 临时uint64_t和已有state读取 | V | 只验证派生表示，不参与合法路径仲裁 |

读集审计：被投影的TimingDriver方法只能读取header/allocator和指定lane；需要扫描lane、
提交allocator生命周期修改或retire/resubmit的调用不迁移。ready-result分支继续保留既有
resource检查、staged target/complex操作和发布顺序。Node producer的Generation2 sink只校验
TimingDriver指针非空，不从中扫描其他lane。完整快照shadow检测写集；它不等同于任意未来
helper都满足读集约束的证明。因此后续扩展调用点必须重新审计，不能把该API当成通用快照。

Node的FIFO按issue_age而非可任意重排的时间戳排序。固定node_latency确保due顺序相同；
variable-latency、取消、运行中改延迟及64bit时钟/age回绕不在该候选的已验证范围。
事件失效和额外的generation包字段没有被加入模拟硬件协议。

### 对照文档与复现

- [原active-result归因](rtcore_active_result_path_experiment_20261003.md)
- [target staging/preflight](rtcore_active_result_staging_experiment_20261003.md)
- [被否定的target journal](rtcore_active_target_journal_experiment_20261003.md)
- [Robot完整运行时间归因](host_multi_sm_robot_runtime_attribution_20261003.md)
- [字段分类约定](../../../graphics/docs/hardware_simulator_field_contract.md)

原始目录：`graphics-simulator-acceleration/tmp/replay-plan-20261004/`。
`manifest.json`记录基线、源码/二进制/补丁hash与执行边界；每次运行的`command.json`
记录完整环境配置，`result.json`记录wall、退出码和图像hash；`suite.py`检查完整ICNT流，
`qualify.py`补充H1、1W、PMU及atomic；`run.py`支持单独重复指定候选。
运行候选需要在记录的base上应用归档补丁并release重建，不能在已撤回源码上仅设置旧gate。

### Robot 64×64、4 spp筛查结果

| 配置 | end-to-end wall(s) | child user CPU(s) | child system CPU(s) | aggregate CPU(s) |
| --- | ---: | ---: | ---: | ---: |
| retained baseline | 954.486519 | 5566.793768 | 157.519513 | 5724.313281 |
| single-lane projection | 949.217176 | 5585.214112 | 141.944942 | 5727.159054 |

wall仅缩短0.5521%；聚合CPU反而增加0.0497%，可视为基本不变。两次均返回0，
PPM都为190962c961775a60b8df36b92dc340562cfcff005c1200b4e09410c65cd9262f。
这是一对顺序筛查，不是稳定收益证明；不因0.55%的差值追加更多同根因微调。
Robot没有救回WKND不合格候选，按停止规则不进行第二对/组合大场景性能实验。

执行控制补充：Mesa的闲置disk-cache线程曾放宽affinity（累计CPU tick为0），已约束回
136–159。候选初始化期间还发现短暂的外部初始化线程单核绑定，约束后所有68个存活线程
均为136–159；cgroup无委派权限。单对结果仅作筛查，不提升为严格隔离主机的性能结论。

### 决策

三个WKND配置均未通过“至少5/6正向且中位数至少3%”门槛；Robot的0.55%也不足以
构成有价值收益。完成剩余功能门禁后撤回全部本轮行为和观察代码，保留归档补丁、
测试、配置、raw数据路径和本报告。既有target preflight、address/owner index及sparse nominee
继续作为原组合，不把本轮候选混入。

本轮证据只否定所测试的single-lane projection和Node到期索引方案；没有证明完整RTcore
事件驱动无效。Node FIFO仍按cycle调用，资源等待仍会反复准备/验证candidate。
真正消除这些重复操作需要进一步设计资源释放/响应到达驱动的事务唤醒，另行证明
同周期仲裁、反压、PMU驻留时间和publication边界。该全局化重构未在本轮实现，不能标记完成。

### 最终回归证据

- H1 off/on、1 Worker H1、H100 profiler计数运行均保持44,677 cycles、493,056 instructions、
  原PPM和完整117,328行ICNT trace hash。
- 1 Worker H100被现有资格gate按预期拒绝（134）；改为H1覆盖单线程复用多个owner。
  不把配置拒绝记为candidate功能错误，也不修改窗口gate来让测试通过。
- PMU全部288行FINAL/SUMMARY输出逐字节一致，SHA-256
  `92f1515c7a2e832138543eff1abacbe539f5bde75314b1f62298e2110a416069`。
- detailed global atomic：5,542 cycles、240 instructions、counter16、ticket
  `0x14769caeea458ce3`、permutation pass、ICNT32（stream ec353b3619799cd5、
  content ece03b82d1b9b7f5）和一次atomic completion fence，off/on完全一致。
- 额外非perfect instruction/constant cache atomic对照：6,107 cycles、240 instructions、
  counter16、ticket a81f2a0de8b156d7、ICNT64，off/on一致。这里关闭的是指令/常量cache的
  perfect选项，global atomic本身一直走detailed memory；不是Perfect Memory并行化候选。
- projection profiler-on实际报告2,434,687,232B snapshot、3,737,600B commit，
  与之前基于次数的2,438,424,832B总量估计一致；host profiler accounting parser通过。

可复现实现与两个sanitizer测试保存在
[归档补丁](rtcore_replay_advance_commit_candidate_20261003.patch.gz)。
在记录的base上用`gzip -dc <patch.gz> | git apply`恢复实验代码；测试入口为
`tests/rtcore_timing_projection/run.sh`和`tests/rtcore_node_events/run.sh`。
该补丁仅归档，不是生产源代码或推荐配置。

### 撤回闭合

全部候选source/test修改已精确逆向应用归档补丁撤回。`src/`与`tests/`相对9b7773f2
无差分；原有三个retained gate保持原实现。完整release重建通过；撤回后H100冒烟返回0，
仍为44,677 cycles、493,056 instructions、原PPM及117,328行完全相同的ICNT trace。
本轮只提交实验文档、机器可读结果及可复现候选补丁，不合入新的性能行为。
