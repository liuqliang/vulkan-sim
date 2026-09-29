# 多 SM 因果窗口与共享存储层批处理任务（2026-09-29）

状态：S0 shadow feasibility、S1 exact-window-1、旧 S2 early-fence 实验、S3 配置派生 horizon + owner ingress journal、S4 扩展配置/gate 验证，以及 S5 global atomic completion fence 已完成。同地址 `atomicAdd` 的 gate-off/H=1/H=100 精确对照通过。候选保持默认关闭，等待独立架构审查。

Process mode: `heavy_l2_l3`

Architecture candidate:
`RTcore/docs/architecture/simulator/patch/proposal/host-multi-sm-causal-window-candidate-v0.1.md`

## 目标

把当前“每个 CORE tick 唤醒并汇合全部 Worker”的协议改成多个 owner-local cycle 共用一次 host
epoch，并把离开 L1/RTUnit 的请求按原始 cycle 记录后交给 coordinator 批量推进 request ICNT、
L2 和 DRAM。返回以 ready-cycle 路由给 owner，不能被 Worker 提前消费。

新 unified Texture 路径是本候选的前提。legacy Texture 进入 memory subpartition 后绕过 ROP；
新路径与普通 Load/Store 一样经过 ROP/L2，因此当前 profile 不再存在该 Texture 快速返回边界。

## 已知基线

- 16-SM RayTracer 当前执行约 44.7k CORE ticks，即约 44.7k 次 dispatch/wait/commit；
- 8 Worker 的 Worker critical path 约 4.586 s，dispatch + barrier residual + commit 约 0.646 s；
- coordinator 的 ingress/ICNT/L2/DRAM sampled CPU 合计约 1.6 s；
- Local XBar 使用两个 subnet，request 与 reply 分离；per-source input limit 为 512；
- RTX2060 profile 的 `gpgpu_l2_rop_latency=160`，普通和 unified Texture request 都进入该队列；
- perfect memory 在资格配置中关闭。

这些数字说明窗口值得实验，但不把 160 或硬件实测的 38/48-cycle Texture completion offset 当成
固定窗口。窗口由当前 Simulator 配置和所有可见反馈边界共同决定。

## 实施切片

### S0：shadow feasibility

默认关闭的 shadow probe 不改变 request 提交或模拟顺序：

1. 给 committed descriptor 记录 origin cycle、source 和 source-local sequence；
2. 在 response 进入 cluster 时记录 injection-to-ingress latency；
3. 对 1/8/16/32/64/80/128-cycle bucket 统计每 source descriptor high-water；
4. 报告 Texture 是否走 unified path、ROP latency、network mode/subnet 和 perfect-memory 前提；
5. 任何未覆盖 request class、早于 horizon 的 response 或容量风险都显式拒绝对应窗口。

S0 只回答“当前模型允许多大因果窗口”，不以一次 workload 的稀疏请求替代配置约束。动态数据用于
发现更严格的边界和验证保守公式。

完成结果（16-SM RayTracer，8 Worker）：

- `gpu_sim_cycle=44677`，请求/返回均为 117328；
- 所有已观察 request class 的 injection-to-cluster-ingress 最短延迟均为 165 cycle；
- 128-cycle 窗口的 per-source descriptor high-water 为 128，低于 512-entry Local XBar input limit；
- 44,677 个 CORE tick 中 19,400 个 tick 在 cluster ingress 前已有 reply 可见；
- 动态窗口估算 epoch：H=8 为 22,912，H=16 为 21,383，H=32 为 20,637，H=128 为 20,106。

所以 160-cycle ROP 可以保护“本窗口新请求不会在同一窗口返回”，但在途旧请求仍会频繁截断窗口。
H=8 已获得理论可用同步缩减的主要部分，首个行为实验使用 H=8；H=16 作为第二档，暂不直接实现
80/128。

### S1：window=1 重构

建立 per-owner egress/ingress journal 和 request/reply 分相 helper，但窗口固定为 1。要求 cycle、
图像、ICNT stream/content digest、cache/DRAM counters 与现有路径精确一致。

完成结果：Local XBar request/reply subnet 已提供独立推进接口，cluster ingress 已拆为 owner-local
response FIFO 消费与 network pop 两段。默认关闭的
`VULKAN_SIM_HOST_MULTI_SM_CAUSAL_WINDOW_PROTOCOL_CANDIDATE=1` 使用 exact window=1：gate off/on
均为 44,677 cycle、117,328 ICNT records，stream digest `0x629f96f70e9ac51d`、content digest
`0xf6dfce5cdea4b445`，最终 PPM SHA-256 均为
`04c521b4fb79611ed23c51a8c47664bf47d61bdbbf4ab710a270c8c3a455bf80`。

### S2：小窗口行为实验

先测试 8 cycle，再测试 16 cycle。coordinator 对窗口内 request subnet 与 memory-subpartition ingress
仍按原 cycle replay；reply boundary 会提前结束窗口。先减少 Worker dispatch/join，再评估是否值得对
共享层内部的连续空闲/无冲突步骤做事件跳跃。
若任一窗口需要 rollback、越过未记录反馈或改变功能结果，停止扩大并记录拒绝边界。

完成实现：

1. coordinator 在窗口 pre-phase 推进既有 reply subnet、DRAM 和 L2 cache cycle；SM 可见 reply 会在下一个
   CORE tick 前触发 early fence；
2. 每个 SM Worker 使用 thread-local virtual cycle 连续执行窗口内 owner-local pipeline，不再在窗口内部
   每个 tick 汇合；
3. Worker 产生的 ICNT descriptor 按
   `(origin_cycle, source, source_sequence)` 稳定排序，带 `origin_cycle+1` ready-cycle 延迟写入 request
   subnet；
4. coordinator 在 post-phase 按记录的 clock-domain event 重放 request subnet 和
   memory-subpartition ingress；
5. CTA exit 在窗口结束统一提交。global atomic 请求可在窗口内发出；当下一 ICNT event 将在
   `memory_sub_partition::pop()` 执行 atomic callback 时，窗口在该 event 前结束，完整 event 退回
   原逐 tick 路径。CDP、single-step、L2 flush、power/internal profiling 与不合格 topology 仍 fail
   closed 或退回逐 tick 路径；
6. 仿真结束窗口按 per-owner completion tick 收短。只有窗口入口 L2/ICNT 已空、出口所有 owner 和共享层
   均 drain 时才允许收短；本测例最终窗口从 8 tick 收为 1 tick，消除了多报的 7 个空周期。

H=8 的 16-SM/16-Worker 结果为：

- `gpu_sim_cycle=44677`、`gpu_sim_insn=493056`；
- L2 accesses/misses/pending/reservation fails 为 `117328/38608/2261/3851`，DRAM reads/writes 为
  `9104/0`；
- ICNT records 为 117328，stream/content digest 分别为 `0x629f96f70e9ac51d` 和
  `0xf6dfce5cdea4b445`；
- PPM SHA-256 为 `04c521b4fb79611ed23c51a8c47664bf47d61bdbbf4ab710a270c8c3a455bf80`；
- 20,276 个受窗口覆盖的 CORE tick 合并为 2,886 个窗口；全程 Worker dispatch 从 44,677 降为
  27,287，减少 38.9%；
- `gl_mem resource_stall` 是受 host 线程交错影响的观察计数；逐 tick 重跑自身已有波动。H=8 重跑落在
  同一波动范围，而功能结果、请求流及 cache/DRAM 计数保持一致。

本机固定 CPU 48--71、交错三次的中位数：

| 指标 | H=1 | H=8 | 变化 |
|---|---:|---:|---:|
| wall | 9.687 s | 8.762 s | -9.55% |
| task-clock | 35.928 s | 33.885 s | -5.69% |
| host instructions | 173.061 B | 170.135 B | -1.69% |
| host cycles | 163.215 B | 154.499 B | -5.34% |
| context switches | 2,135,561 | 1,868,954 | -12.48% |

H=16 也得到相同 cycle、instruction、ICNT digest、L2/DRAM counters 与 PPM，但与同轮 H=8 交错
对照相比 wall 中位数从 9.022 s 增至 9.280 s（+2.86%）。这是 reply early-fence 实现的历史结果；
S3 删除了该 fence，所以它不再用于拒绝新协议中的 H=16 或更大窗口。

### S3：配置派生 horizon 与 owner ingress journal（已完成）

1. 从当前配置读取 `gpgpu_l2_rop_latency` 与 `dram_latency`，首版公共上限取二者最小值；当前
   RTX2060 profile 为 `min(160,100)=100`，不得硬编码；
2. 只允许 detailed DRAM；simple DRAM、perfect memory、legacy Texture bypass 与其他已有未覆盖路径
   fail closed；
3. 删除 reply early fence。coordinator 在原 CORE tick 将 reply-network output 转成 per-owner ingress
   record；Worker 保持原 `local FIFO consume -> network response accept` 顺序；
4. 用初始 response FIFO occupancy 加窗口内 ingress 数量做保守容量预测。无需假定 Worker 一定会
   消费；若下一笔 response 会超过 ejection buffer，窗口在该 tick 前结束；
5. 窗口严格为 `[T,T+H)`。边界 request/proposal 全部导入后才能推进 timestamp `T+H` 的共享事件；
6. 对 detailed DRAM 断言 controller/column command 不早于 L2-to-DRAM enqueue 加配置的
   `dram_latency`；
7. 以 H=1 为 oracle，依次验证 8/32/64/100。旧 H=16 回退只属于 early-fence 实现。

完成结果：

- shadow 与行为 gate 都从配置读取 `gpgpu_l2_rop_latency=160` 和 `dram_latency=100`，报告并采用
  `configured_horizon_limit=100`；H=101 在仿真开始前拒绝；把临时测试配置的 `dram_latency` 改为 64
  后，派生上限随之成为 64 且 H=65 被拒绝，证明 100 不是硬编码；
- gate off、shadow、H=1/8/32/64/100 均为 44,677 cycle、493,056 instructions、117,328 个 ICNT
  record，ICNT stream/content digest、L2 四项主计数、DRAM 读写数和最终 PPM 全部精确一致；
- H=8/32/64/100 分别把 39,676 个可窗口化 CORE tick 合并为 4,960/1,244/756/586 个窗口；
- H=100 触发 301 次保守 ingress-capacity fence。该 fence 只缩短当前窗口，没有丢弃或提前消费 response；
- detailed DRAM 请求携带从 L2-to-DRAM latency queue 得到的 earliest-column cycle；进入 controller 和发出
  RD/WR column command 时都断言没有越过该配置边界；
- owner ingress accept 只写 owner-private FIFO；reply network pop 与共享流量统计继续由 coordinator 执行，
  behavior gate 与 observe-only shadow 同时开启时自动退回逐 tick 路径；
- 临时 simple-DRAM 配置在仿真开始前被资格 gate 拒绝。

本机 CPU 48--71、16 Worker、每档三次交错运行的中位数：

| 指标 | H=1 | H=100 | 变化 |
|---|---:|---:|---:|
| wall | 9.379 s | 7.001 s | -25.36% |
| task-clock | 35.021 s | 34.011 s | -2.88% |
| host instructions | 172.810 B | 166.894 B | -3.42% |
| host cycles | 158.434 B | 155.452 B | -1.88% |
| context switches | 2,160,150 | 1,804,608 | -16.46% |

因此保留“使用配置派生上限”的实现，当前 profile 的最大行为窗口为 100。这个数字不是常量；修改
ROP 或 DRAM 配置后会随 `min(rop_latency, dram_latency)` 变化。候选仍为 default-off。

### S4：扩展资格验证（已完成，H>1 atomic 协议未覆盖）

1. 建立 DRAM-limited 与 ROP-limited 两个临时 memory profile，分别在 gate-off oracle 和配置派生的
   最大窗口下比较 cycle、instruction、ICNT、L2/DRAM 计数与最终结果；
2. 使用至少 16 个可同时驻留的 thread block，对同一个 global address 执行 atomic read-modify-write，
   比较逐 tick 与最大窗口的最终值、每 invocation 返回 ticket 以及完整模拟统计；
3. 验证普通 perfect memory、RT perfect memory、legacy Texture 和非一-SM一-Worker 配置均在行为路径
   启动前 fail closed；
4. 只验证当前 Simulator 已有 atomic 语义。不借此引入 acquire/release、mbarrier 或数据竞争程序的
   新语义合同。

完成结果：

- DRAM-limited 临时 profile 为 `ROP=160, DRAM=64`，派生 `Hmax=64`。gate-off 与 H=64 均为
  42,995 cycle、493,056 instructions；ICNT records/digest/content digest 均为
  `117328/0x371897de730229cb/0x45bce80ade199a65`；L2
  accesses/misses/pending/reservation-fails 为 `117328/38608/2239/2334`，DRAM reads/writes 为
  `9104/0`，最终 PPM 相同。H=65 在仿真开始前被拒绝；
- ROP-limited 临时 profile 为 `ROP=48, DRAM=100`，派生 `Hmax=48`。gate-off 与 H=48 均为
  31,325 cycle、493,056 instructions；ICNT records/digest/content digest 均为
  `117328/0xe01161ce50e4abc9/0xcbfb5f03cb43e851`；L2 四项为
  `117328/38608/2250/4049`，DRAM 为 `9104/0`，最终 PPM 相同。H=49 在仿真开始前被拒绝；
- 普通 perfect memory、RT perfect memory、legacy Texture 和 8-Worker/16-SM 配置都在行为模拟
  开始前以 exit 134 fail closed。它们没有静默进入大窗口；
- 定向 CUDA 用例让 16 个 block、每个 block 1 个线程对同一个 global `uint` 执行 `atomicAdd`。
  原始运行并未发射 atomic：kernel 第一个参数位于 parameter-space address 0，而 const/param
  access 生成器把 address 0 当作“没有更多访问”的哨兵，因此生成 0 个 timing access；perfect const
  cache 路径先登记 0 个 pending write，随后仍执行一次递减，使 `%rd1` 的 pending count 下溢到
  `UINT_MAX`。warp 实际停在 atomic 之前的 `cvta.to.global.u64 %rd3, %rd1`，旧记录中“卡在
  `atom.global.add.u32`”的归因不正确；
- 仅在本次运行目录关闭 perfect const cache，并允许 host 在 timing kernel 结束后继续做结果验证后，
  gate-off 的 16-SM timing oracle 正常结束：6,107 cycle、240 instructions、counter=16，16 个 invocation
  的 atomic 返回 ticket 构成 `[0,15]` 的完整 permutation，ticket digest 为
  `0xa81f2a0de8b156d7`；ICNT 为 64 records，digest/content digest 分别为
  `0x5ffe5133efa717a2/0x6e3a8f1fd53a2efd`；
- 在同一可运行前提下启用 H=100 后，请求到达 `icnt_inject_request_packet()` 时命中现有
  `worker_window_active() && mf->isatomic()` 保护并以 exit 134 主动终止，明确报告窗口尚未覆盖
  atomic memory request。因此 gate-off oracle 已具备，当前缺口是窗口内同址 atomic 的排序、返回值
  归属和提交协议，H>1 仍保持未资格化。

S4 没有修改生产代码或默认配置。它增强了配置派生公式和 fail-closed 边界的证据，纠正了 atomic
基线失败的归因，并把剩余缺口收敛为 H>1 窗口协议尚未覆盖 same-address atomic。

### S5：global atomic completion fence（已完成）

S5 修复 parameter-space address 0 被误作空地址哨兵的问题，并在 perfect const cache 的 pending-write
递减前加入非零断言。原始配置 `gpgpu_perfect_inst_const_cache=1` 现在可以直接运行 atomic timing
用例，不再需要运行目录覆盖。

窗口协议保留 atomic 请求的 descriptor、稳定注入排序和真实 ICNT/ROP/L2/DRAM 仲裁。它不按请求
产生顺序直接执行 atomic。pre-phase 在调用 `next_clock_domain()` 前检查下一 ICNT event：若某个
memory subpartition 顶部是可送出的 atomic response，则当前窗口在该 event 前结束；该完整 event
随后由原 `gpgpu_sim::cycle()` 执行，并只在原 `memory_sub_partition::pop()` 位置调用一次
`do_atomic()`。pre-phase 的实际 pop 路径另有断言，禁止 atomic callback 被提前执行。

16-block/16-SM 同址 `atomicAdd` 的结果：

- 两次 gate-off、H=1 和四次 H=100 都得到 5,542 cycle、240 instructions；
- 三者均为 counter=16、ticket permutation `[0,15]`，且每 invocation 归属敏感的 ticket digest
  均为 `0x14769caeea458ce3`；
- ICNT 均为 32 records，stream/content digest 均为
  `0xec353b3619799cd5/0xece03b82d1b9b7f5`；L2 accesses/misses/pending/reservation-fails
  均为 `32/17/3/114`，DRAM reads/writes 均为 `1/0`；
- 四次 H=100 都记录 `atomic_completion_fences=1`，证明窗口在 functional RMW 生效 event 前被打断；
- 原 RayTracer gate-off/H=100 回归继续保持 44,677 cycle、493,056 instructions、117,328 条
  ICNT records 及全部 digest、L2/DRAM 主计数和 PPM SHA-256 完全一致；该 workload 没有 global
  atomic，H=100 的 `atomic_completion_fences=0`。

最终 atomic-fence 代码又执行三组交错 RayTracer H=1/H=100 wall 复测。H=1 为
10.469/10.165/10.038 s，中位数 10.165 s；H=100 为 8.182/7.837/7.787 s，中位数 7.837 s。
H=100 当前降低 wall 22.90%，即 1.297× 加速。六次运行仍保持相同 cycle、instruction、ICNT
digest 和 PPM。此前带完整 perf-stat 的三组结果为 25.36%；两组实验的 host 负载与时间不同，当前
结论采用最终代码的 22.90% wall 复测，不把差值单独归因于 atomic 检查。

该资格结论覆盖当前 Simulator 已有的 detailed global atomic RMW 路径和本次同址 `atomicAdd`
验证，不扩展到 perfect memory、acquire/release、mbarrier 或新的硬件内存模型语义。

## 验收

- gate off 与当前已提交路径逐项一致；
- shadow probe 的所有统计默认不输出、不写入调度状态；
- unified Texture 开启时不出现 legacy ROP bypass；
- window=1 精确 oracle；
- 每个行为窗口保持最终图像、request/response 守恒、owner 路由和资源 drain；
- 性能结论使用交错多次运行的 median；未达到至少 3% wall 改善的复杂行为修改不保留；
- 新候选不成为默认路径，等待独立 architecture review。

## 风险与回退

形式风险为 L3：这项工作改变 host 并发、模拟时间推进和共享内存层调度。错误可能表现为早到返回、
漏 stall、错误 cache/DRAM 仲裁、数据竞争或死锁。每一切片都使用独立 gate；关闭 gate 即回到当前
逐 tick 路径。S0 为 observe-only，可独立保留；S1 以后只有完整正确性与性能门槛通过才提交。
