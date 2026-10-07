# DRAM 无内部事务快速路径实验（2026-10-07）

状态：计划冻结；候选已实现并通过有界 native/atomic 预检查；Robot 候选资格和性能矩阵待跑。
Simulator 性能实现 review candidate，默认关闭；过程模式 `l2_lite`。
用户授权减少 DRAM 无事件调用中的重复工作。主 agent 串行实现，无新硬件/ABI/时序语义。

## 基线与本轮范围

实际 Simulator `04e6fc4c`（观察实现 `e842cb57`，原模型 `d2fd75f7`），ROOT `19c0ac35`。
使用我们的已确认基线；16 SM/16 Worker、H=100、Robot64×64 / 4 spp、Context480＋Private139、
replay events on，所有失败的每-event channel barrier/global reply-frontier 继续撤回。
上一轮 513113172 partition calls：quiet50.262%、live-wait41.782%、event7.229%。
297.458 秒是带观察后的抽样成本，不作为本轮速度基准。性能时关闭 DRAM event observer。

首个候选只替换 `dram_t::cycle()` 内部无事务且全部 timer=0 的重复 bank/调度扫描。
保留每个全局 clock event、每次 `memory_partition_unit::dram_cycle()` 调用及其现有順序：
reply 排出 → DRAM 内部 → L2-to-latency 接受 → 到期请求 `dram_t::push()`。
不跳过全局或 DRAM clock、不改 H、不并行 DRAM、不改变请求/返回/credit 仲裁。
外部 L2/latency queue 有请求仍可调用此内部快速路径；外层照常处理，到期 push 立即撤销 cache。
因此本轮减少的是内部重复扫描，实际覆盖率不必等于上一轮完整 partition 的 quiet 比例。

## 等价条件与更新

维护 channel-local 模型 cache：内部 live-request 数（push→最后 data beat 完成）、quiet-ready。
constructor 空队列/零 timer 时成立；任何 push 立即 invalidate；只有一次原完整 cycle 完成后，
live=0、returnq 空、全部全局/bank/group timer=0 才能再置 ready。
ready 期间相关内部状态只由本 dram owner 写；外部只能消费 returnq 或通过 push 注入。
FR-FCFS separate-write-queue 首版不支持（空队列时其 mode 也可变化），启用时 fail closed。
FIFO 与普通 FR-FCFS、single/dual bus 的空调度不改变 prio 或 scheduler 状态。
DRAM command/debug compile modes 首版拒绝，避免遗漏逐 tick 文本/调试行为。

快速 tick 的原模型更新精确为：n_cmd/n_cmd_partial、n_nop/n_nop_partial、idle_bw 各加一；
所有 bank n_idle 各加一；其余 row/column/BLP/activity/queue-average/限制计数加零或不变。
注意原 n_activity 依据 mrq/timer 判定，不因 BANK_ACTIVE 保留打开行而自动加一。
bank n_idle 用 host-only pending idle ticks 合并，进入原完整路径或 `print()` 读取前 materialize；
unsigned wrap 需保持原每周期累加的模语义，任何额外读取点都必须纳入 flush。

**仍执行原 `rwq->pop()`**（returnq 不满，且返回必须为 NULL）。原 delayqueue 的占位节点
及 `m_n_element` 会逐次变化，首版不跳过或重写它；不增加 FIFO valid-count 作为硬件状态。
原 `dram_log`、power/partial/global 统计的调用时刻不变；立即可见的 channel counters 不延后。

## 字段合同与权限边界

| 新字段/载体 | C++ | 分类与用途 | 硬件承载/宽度 |
|---|---|---|---|
| 内部 live-request 数 | uint64_t | M，派生 host cache，保证空路径无未完成事务 | 原 queue/bank/数据流水已表达占用；新增硬件 carrier=0 |
| quiet-ready | bool | M，复用已证明的内部零 timer/无事务条件 | 不是新硬件 valid/credit；新增硬件 carrier=0 |
| pending bank idle ticks | uint64_t mutable | M/O，等价延迟累加现有统计，读取前 flush | 原 Simulator n_idle 不自动成为硬件 PMU；新增 carrier=0 |
| fast/full/entry/wake/shadow counts | uint64_t | O，资格覆盖率/候选诊断 | 不参与仲裁，不新增硬件 PMU |
| 实态检查、守恒/闭合 | asserts / shadow | V，验证 cache 无漏唤醒/错误 eligibility | 无硬件 tag/generation/epoch |

新增普通请求/访存功能字段、硬件包宽、资源、时钟、tag 为零。M 不能依赖 observer gate 开关；
observer 可以验证但不提供功能 cache。遵守 main workspace hardware_simulator_field_contract。
不修复无关旧字段初始化，不提升新 RTcore/default/common 合同；独立架构接受另行处理。
本候选是保持既有模型可见行为的宿主实现等价变换，不修改 RTcore 架构规范。

## 开关、资格与风险

`VULKAN_SIM_HOST_DRAM_QUIET_FASTPATH=off|shadow|on`，缺失/空/off/0 默认原路径。
非法模式、simple DRAM、separate write queue、被排除的 debug build 启用时明确拒绝。
shadow 仍执行原完整路径，但每个 cache 命中时检查所有实际 queue/bank/timer 与 live 守恒。
on 正式路径无需重新全扫描判断；带显式 shadow/check 资格时验证 guard，性能时关闭扫描检查。
独立 summary 输出记录 fast/full/eligible/wake/最终 live/pending 状态，无逐 cycle 大日志。

风险为遗漏唯一 push/complete hook、遗漏 timer、lazy n_idle 读取、保持行时误增 activity、
占位 FIFO accounting 改变、split read/write scheduler mode、诊断开销和性能对照污染。
上述风险用实际原 dram cycle 及 fixed-input oracle 验证；任何不一致停止依赖结果的长跑。

## 验证与性能顺序（冻结）

1. 实际 production dram_t 原周期 vs candidate 对比：初始空闲、保留 BANK_ACTIVE 行、
   所有 timer 种类非零/到期、bank/group indexing、FIFO/普通 FR-FCFS、single/dual bus、
   CL=0/1/7 占位、uint32 n_idle wrap、partial counter reset/周期中读取、重复再进入。
   用已构建实际 library 的有界 native test；不把 helper sanitizer 声称为整 Simulator sanitizer。
2. release build（136–159，-j16）。冻结源代码/候选库/旧库/renderer/config/input及执行脚本。
   同一独立 service 在启动前同时设置 affinity 136–159 与 CPUQuota=2400%，实际 cgroup 验证；
   core dump=0。串行测试，不同时 build/renderer；renderer internal affinity containment 继续保留。
3. Robot16×16 /1spp：旧冻结基线、新库 off、shadow、on（带检查和 DRAM observer），比较全模型
   PMU/last-cycle、GPU cycles、图像、shader、PTX、ICNT digest、lifecycle/末态；DRAM observer
   的所有事件/tick 分类/hist（去除 CPU ns/samples）与 off 完全一致；全部新增闭合通过。
   on uninstrumented smoke 再核验。同址 detailed global atomic 的 H=1/H=100 保持 counter/ticket/
   completion fence 结果；gate 负向控制为有界预期失败，不扩大 Perfect/同步语义资格。
4. 一份完整 checked-on Robot64×64 /4spp 资格先行：16676112 cycles、16×398 owner PMU、既有
   模型/图像/PTX/ICNT 摘要、所有 resource drain、observer 事件和分类/hist精确比较；末态 live=0。
   通过后进入六组交错配对，**同一个候选库的 off/on**，observer/shadow/check 全关。
   次序 AB/BA 交替，输入路径和二进制不变；每次完整模型资格，记录 wall/aggregate CPU/host load。
   不因负向结果删除样本。保留 gate：至少5/6正向且配对 wall 收益中位数≥3%，否则撤回行为。
5. 后台独立串行 service 自动做资格与矩阵；保持用户选择，不监视、不自动唤醒，用户提醒才检查。
   完成后写结果/提交；若通过只保留可逆 default-off 候选，不据此改变 production/default。
   本轮原全局多 SM 任务继续 running，不新增 scheduled automation。

原始证据目录：`../tmp/dram-quiet-fastpath-20261007/`。未知边界保持原周期路径。

## 实现与预检查记录

实现入口为 `src/gpgpu-sim/host_dram_quiet.{h,cc}`、`dram.{h,cc}`。
`delayqueue.h` 只增加只读 payload 检查，`l2cache.h` 只增加末态报告调用。
`l2cache.cc`、全局 clock、coordinator/Worker、DRAM 请求排序和原有调度实现未修改。
Release 构建通过；候选 library SHA256：
`f07a4a29ae6294ca5eb5b48fbf92c4a2463625243883a0f6f5b3669998850344`。

- `tests/host_dram_quiet/run.py` 链接实际 production library，O0/O3 各48组通过。
  包含原 `print()` 在空闲区间中途读取、bank idle wrap、partial reset、全部 timer 类和 FIFO 状态；
  错误 timer/FIFO payload/returnq、模式与输出 gate 负向检查通过，共20项记录。
- summary analyzer 读取实际48份 native 报告，4种破坏字段均拒绝。
- Robot16×16/1spp 的旧冻结库基线通过既有模型 oracle：725172 CORE cycles。
  此首个 baseline 已用 affinity/containment 运行，但未置于 quota service；这是预检查的执行例外，
  不作为速度证据。后续资格和性能全部从 service 启动即施加24 CPU quota与指定 affinity。
- atomic H=100：旧冻结库与 checked-on 的 counter/ticket、ICNT、cycle、打印的 DRAM计数／bank idle、
  全部 DRAM event/tick分类/hist精确一致；H=1 checked-on 独立 oracle通过，H=1 off对照由矩阵补齐。
  本轮明确 `gpgpu_perfect_inst_const_cache=0`，global memory仍为 detailed，产生7个DRAM请求；
  旧记录该选项为1、只有1个DRAM请求，不能复用其5542-cycle oracle。
  本轮冻结oracle：6107 cycles、counter16、ticket digest `0xa81f2a0de8b156d7`、ICNT64条、
  stream `0x2bb27cd4b9660c00`、content `0x6e3a8f1fd53a2efd`；H1 fence0、H100 fence1。

首次 atomic 启动额外 LD_PRELOAD 候选副本，而 binary 的 `libcudart.so.11.0` 又解析到活动库，
造成重复 runtime加载及退出 double-free；修正测试启动脚本，采用单一库目录/别名并实际检查 maps。
失败原始记录保留；该修正不涉及 production 候选代码。native fixture 的旧未初始化统计只在测试中
显式归零，不修复 production 旧字段，也不声称做过完整 Simulator sanitizer。

后续自动串行 runner：证据目录中的 `service_entry.py` → `matrix.py` → `run.py`/`qualify.py`，
atomic 使用 `run_atomic.py`；`candidate-frozen.json` 冻结源文件、二进制、脚本、输入与oracle。
每次运行前后核查 hash，smoke最久1800秒、full最久3600秒、atomic/分析最久120秒。
service 入口在任何仿真之前断言实际 `cpu.max=2400000 100000` 与 CPU136–159。
任何资格/守恒失败停止后续实验；目前不声称完整 Robot 已通过或已有性能收益。
