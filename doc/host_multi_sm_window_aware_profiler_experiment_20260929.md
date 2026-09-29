# 多 SM 因果窗口感知 Host Profiler 实验（2026-09-29）

状态：已实施并通过验证。本文是 Simulator 的观测与性能归因实验，不改变模拟硬件语义、
因果窗口协议或默认执行路径。所有新增 profiler 继续默认关闭；profile-on 数据只用于归因，
正式性能结论只使用 profile-off 运行。

Process mode：`heavy_l2_l3`。风险来自并行采样状态、运行时配置资格和热点路径计时；预期功能影响
仅为观测能力。若 profile-on 改变周期、指令、请求流、cache/DRAM 主计数、atomic 返回归属或最终图像，
本实验失败并保持 H>1 profiler gate 关闭。

## 1. 问题与实验目标

旧 `host_sim_profile` 假定一次 `gpgpu_sim::cycle()` 对应一个模拟事件，并在该函数进入普通逐周期路径后
才调用 `begin_cycle()`。H>1 因果窗口在 `try_host_multi_sm_causal_window()` 成功后提前返回，一次调用可
推进多个 CORE tick。因此旧 profiler 只能观察窗口外的 fallback 周期，不能观察窗口内 pre-phase、
Worker 连续 owner-local cycle、post-phase 和收尾；直接解除 gate 会产生不完整且分母错误的数据。

本实验建立下面的可闭合时间层级：

```text
端到端 wall
├── 仿真前：wrapper、进程、Vulkan/Mesa、场景、AS、Shader 初始化
├── simulation driver wall
│   ├── driver/stream-manager outside accounted cycle/window
│   ├── fallback cycle path
│   └── causal-window path
│       ├── window pre-phase
│       ├── Worker scheduler
│       │   ├── dispatch
│       │   ├── coordinator wait
│       │   │   ├── Worker critical wall
│       │   │   └── barrier residual
│       │   └── proposal commit
│       ├── owner-effects commit
│       ├── window post-phase
│       └── terminal/tail
└── 仿真后：统计、图像读回、PPM/PNG、哈希与 wrapper 收尾
```

wall、Coordinator CPU 和 Worker aggregate CPU 必须分开报告。只有同层、互斥的 wall 阶段可以相加；
Worker critical 嵌套于 coordinator wait，Worker aggregate CPU 是所有线程之和，二者都不得重复加入
端到端 wall。日志开销横跨各阶段，通过 full-log/filtered-log A/B 单独报告，不伪装成顺序阶段。

## 2. 配置与兼容策略

保留 `VULKAN_SIM_HOST_PROFILE` 作为总开关，新增显式模式：

```text
VULKAN_SIM_HOST_PROFILE_MODE=cycle   # 旧逐周期 profiler
VULKAN_SIM_HOST_PROFILE_MODE=window  # 新窗口感知 profiler
```

- 未设置 mode 时保持历史 `cycle` 行为；
- H>1 + `cycle` 继续 fail closed；
- H>1 + `window` 才能通过 host profiler 资格检查；
- H=1 可使用两种模式，作为兼容性与分母检查；
- power profiler 继续在 H>1 下禁止；
- scheduler profiler 在 `window` 模式下自动启用并复用现有计时，不重复读取时钟；
- scheduler 同时输出全程统计和仅限 accepted causal window 的统计；后者用于拆分
  `window_stage=worker_scheduler`，全程统计用于观察 5,001 个 fallback CORE tick 中的调度成本；
- `VULKAN_SIM_HOST_PROFILE_PERIOD` 继续控制详细 Worker 采样频率。

## 3. S1：窗口粗粒度计时

在 `try_host_multi_sm_causal_window()` 内记录互斥的窗口阶段：

| 阶段 | 开始 | 结束 | 说明 |
|---|---|---|---|
| `total` | 确认当前调用可尝试行为窗口 | 窗口完成返回 | 包含本次接受窗口的全部 Coordinator wall/CPU |
| `pre` | 创建 event/ingress 工作区 | 窗口长度确定 | 推进入口已有 reply、DRAM、L2 和 reply subnet |
| `worker_scheduler` | 调用 `run_parallel()` 前 | `run_parallel()` 返回 | 包含 dispatch、wait 和 scheduler proposal commit |
| `owner_commit` | Worker join 后 | post replay 前 | frontend effects、全局 progress、RT LSU pending |
| `post` | 开始按 event 重放 | request ingress/subnet 重放结束 | 导入本窗口新请求 |
| `tail` | post 结束 | 更新周期并返回 | quiescence、terminal trim、latency、cache invalidate |

每个阶段记录 `calls/cpu_ns/wall_ns/min/max`。`total` 与五个互斥子阶段应闭合；差值单列为
`unattributed`，不得静默吸收到任意阶段。

同时记录窗口尝试、接受、fallback 次数，以及窗口覆盖的 logical CORE ticks。最终报告必须能证明当前
RayTracer 的 586 个窗口、39,676 个窗口 CORE ticks 和 5,001 个 fallback 周期均有明确归属。

## 4. S2：pre/post 子阶段

只有 Coordinator 写这些 counter，不需要锁。记录：

```text
pre_owner_ingress
pre_icnt_reply
pre_dram
pre_l2
pre_reply_transfer
post_l2_ingress
post_request_transfer
```

这些 counter 嵌套于 `pre` 或 `post`，用于定位共享层成本，不能和父阶段重复相加。父阶段减去子阶段之和
作为 planning、vector/journal 管理、循环与计时开销的 residual。

## 5. S3：线程私有 Worker 采样

旧 `current_sample_mask` 只适用于逐周期路径。窗口模式新增 thread-local 上下文：

```text
valid, sid, logical_cycle, sample_mask
```

每个 Worker 在每个虚拟周期调用 `begin_window_worker_cycle(sid, cycle)`，在结束时调用
`end_window_worker_cycle()`。采样 bucket 由 `(SM owner, logical cycle)` 确定，使不同 owner 的采样错开，
且不依赖宿主线程完成顺序。

每个 SM 只写自己的 window counter 和采样分母；Coordinator join 后报告。窗口 counter 与旧 cycle
counter 分开，避免用 fallback `cycle_calls_seen` 缩放窗口样本。现有 shader、RT、replay、
replay-consume 和 activity 记录函数在 thread-local window context 有效时路由到 window counter，
否则保持旧行为。

新增 Worker 外围阶段：

```text
ingress_local
ingress_accept
core
```

详细阶段仍按 `VULKAN_SIM_HOST_PROFILE_PERIOD` 采样；不得在每个 Worker/逻辑周期对所有细项无条件读取
时钟。

## 6. S4：driver 与端到端生命周期

现有 `record_driver_loop()` 在 window 模式继续生效，并输出 simulation driver CPU/wall。报告中：

```text
driver_cpu_unattributed = driver_cpu - fallback_cycle_cpu - window_total_cpu
```

若出现负值，报告 accounting error，不做无符号下溢。

运行器记录 `runner_start/process_start/process_end/runner_end`，并从 simulator 报告取得 driver wall。
首版将进程外 wrapper 准备、RayTracer 进程和输出/哈希分开；RayTracer 进程内部初始化与仿真后的差值
作为 app-side residual。若需要再拆 Scene/AS/Shader，只在粗粒度结果证明其显著后增加应用计时点。

## 7. 输出与解析

输出 schema 升级但保留旧记录。新增记录至少包括：

```text
VULKAN_SIM_HOST_PROFILE kind=summary version=2 mode=window ...
VULKAN_SIM_HOST_PROFILE kind=window_stage name=<stage> ...
VULKAN_SIM_HOST_PROFILE kind=window_coordinator_substage name=<stage> ...
VULKAN_SIM_HOST_PROFILE kind=window_worker_stage name=<stage> id=<sid> ...
VULKAN_SIM_HOST_PROFILE kind=window_shader_stage name=<stage> id=<sid> ...
```

解析器输出机器可读 JSON，并检查：

- window total 的 wall/CPU closure；
- scheduler total 与 dispatch/wait/commit closure；
- wait 与 Worker critical/barrier residual 的关系；
- driver CPU closure；
- window/fallback 周期覆盖；
- 所有 counter 非负且分母非零时才计算比例。

其中 `VULKAN_SIM_HOST_MULTI_SM_WINDOW_SCHEDULER_PROFILE` 只累计
`begin_worker_window()` 到 `end_worker_window()` 之间的调度，必须满足 dispatch 次数等于 accepted window
数。原 `VULKAN_SIM_HOST_MULTI_SM_SCHEDULER_PROFILE` 保留全程统计，两者不能混用作窗口闭合。

## 8. 验证矩阵

### V1：构建与静态检查

- release build；
- profiler mode parser 的 off/cycle/window/非法值检查；
- 默认关闭时不得出现新增 profile 记录；
- H>1 + cycle 必须 fail closed；H>1 + window 必须允许；power gate 不变。

### V2：RayTracer H=1 profile-off/on

比较：

- `gpu_sim_cycle=44677`；
- `gpu_sim_insn=493056`；
- ICNT record count、stream digest、content digest；
- L2 accesses/misses/pending/reservation fails；
- DRAM reads/writes；
- PPM SHA-256。

### V3：RayTracer H=100 profile-off/on

除 V2 全部 oracle 外，要求：

- `horizon=100`；
- `windows=586`；
- `window_core_ticks=39676`；
- `ingress_capacity_fences=301`；
- `atomic_completion_fences=0`；
- window/fallback coverage 与阶段 closure 通过。

### V4：16-SM 同址 atomic H=100 profile-off/on

要求：

- 5,542 cycles、240 instructions；
- final counter=16；
- ticket permutation `[0,15]`；
- invocation-sensitive ticket digest `0x14769caeea458ce3`；
- ICNT/L2/DRAM oracle 一致；
- `atomic_completion_fences=1`。

### V5：观测开销与统计解释

- 至少三次 profile-off H=100 与三次 coarse profile-on H=100，交错执行；
- profile-on wall 只报告观测开销，不替代正式性能；
- detailed sampled profile 至少一次，确认 Worker counter 和采样分母有效；
- full-log/filtered-log 结果分开，日志净影响不加入阶段树；
- 输出最终 7--8 秒的 additive wall 树、Coordinator CPU 树和 Worker aggregate CPU 树。

## 9. 停止条件与回退

出现以下任一情况立即停止扩大 profiler：

- profile-on 改变任一功能或主模拟 oracle；
- 并行 counter 存在数据竞争、跨 owner 写或负的 closure；
- H>1 cycle 模式被静默接受；
- window 模式仍以 fallback `cycle_calls_seen` 缩放 Worker 数据；
- 计时点要求改变模拟顺序、锁协议或 request/response 生命周期；
- coarse 模式观测开销大到无法稳定归因。

所有改动保持环境变量控制、默认关闭并可从当前 `fea2f391` 基线单独回退。

## 10. 实施结果

实现提交为 `97b742c0b409a983aa8b7bf9aaea3f6775e48615`。新增能力包括：

- `cycle`/`window` 显式模式与 H>1 fail-closed 资格检查；
- accepted window 的互斥 wall/CPU 阶段、Coordinator pre/post 子阶段和 CORE fallback 计数；
- 以 `(SM owner, logical cycle)` 决定采样 bucket 的线程私有 Worker counter；
- 全程 scheduler 计数和 accepted-window-only scheduler 计数；
- simulation driver 的绝对 monotonic 起止时间；
- schema v2 解析器、时间闭合、周期覆盖、采样分母与 Worker granted-tick 自动检查。

release build、`git diff --check`、Python 编译和真实日志的 `--require-valid` 均通过。默认关闭运行不输出
profiler 记录；H=100 + `cycle` 和非法 mode 均以 exit 134 fail closed。H=1 + `window` 可运行，44,677
个 CORE tick 全部归入 fallback。

## 11. 功能等价性

RayTracer H=100 的三次 profile-off 与三次 profile-on 全部保持：

- 44,677 cycles、493,056 instructions；
- 117,328 条 ICNT record，stream/content digest 分别为 `0x629f96f70e9ac51d` 和
  `0xf6dfce5cdea4b445`；
- L2 `117328/38608/2261/3851`，DRAM `9104/0`；
- PPM SHA-256 `04c521b4fb79611ed23c51a8c47664bf47d61bdbbf4ab710a270c8c3a455bf80`；
- 586 个 accepted window、39,676 个执行 CORE tick、5,001 个 fallback tick，合计恰为 44,677；
- Worker 实际执行 39,705 个 granted tick，其中末尾 29 个被 terminal trim。

16-SM 同址 atomic 的 profile-off/on 均保持 5,542 cycles、240 instructions、counter=16、ticket
permutation pass、digest `0x14769caeea458ce3`、ICNT `32` 条与原 digest、L2
`32/17/3/114`、DRAM `1/0`。H=100 仍有 1 次 atomic completion fence；窗口 profiler 没有改变
atomic 生效点或返回归属。

## 12. 观测开销

本地 CPU 48--71、16 Worker、H=100、full-log 模式下交错运行三次：

| 模式 | 三次 wall（秒） | 中位数（秒） |
|---|---|---:|
| profile-off | 8.077, 8.279, 8.109 | 8.109 |
| profile-on | 8.198, 7.999, 8.276 | 8.198 |

中位数观测开销为 1.09%。这个数只说明 profiler 足以用于归因；优化收益仍必须由 profile-off A/B
决定。

## 13. 端到端 wall 时间树

生命周期资格运行总进程时间为 8.453 秒。runner 和 simulator 都使用同一 monotonic clock，得到下面的
严格顺序分解：

| 顺序段 | wall（秒） | 占进程时间 |
|---|---:|---:|
| driver 前的应用/wrapper 初始化 | 1.953 | 23.11% |
| simulation driver | 6.255 | 74.00% |
| driver 后的统计、图像与退出 | 0.244 | 2.89% |

driver 内部由 5.981 秒 accepted-window wall 和 0.274 秒窗口外/fallback wall 组成。accepted-window
进一步闭合为：

| 窗口阶段 | wall（秒） | 占窗口 wall |
|---|---:|---:|
| pre-phase | 0.681 | 11.39% |
| Worker scheduler | 5.110 | 85.44% |
| owner-effects commit | 0.0006 | 0.01% |
| post-phase | 0.187 | 3.13% |
| tail | 0.0009 | 0.02% |
| 计时边界 residual | 0.0009 | 0.02% |

Worker scheduler 的 5.110 秒又由 dispatch 0.0139 秒、Coordinator wait 5.0418 秒、proposal commit
0.0521 秒和计时 residual 0.0026 秒组成。wait 中最长 Worker critical wall 为 5.0237 秒，真正的
barrier residual 只有 0.0182 秒（wait 的 0.36%）。因此“Coordinator 在等待”主要表示最长 Worker
仍在执行 owner-local 工作，并不是 5 秒的纯同步开销。

pre-phase 的主要成本为 DRAM 0.349 秒、L2 0.136 秒、reply transfer 0.102 秒、ICNT reply 0.035 秒、
owner ingress 0.019 秒，剩余 planning/residual 0.040 秒。post-phase 的 L2 ingress 和 request transfer
分别为 0.077 秒和 0.100 秒，residual 0.010 秒。

## 14. Worker 内部采样与下一步

所有 16 个 Worker 都有非零采样分母。Worker aggregate CPU 为 21.800 秒；采样估计的 owner-local
core 为 21.063 秒，local ingress 1.107 秒，ingress accept 0.305 秒。嵌套热点中，shader total 约
21.466 CPU 秒、RT unit 约 19.172 秒、RT replay advance 约 15.175 秒、node replay 约 7.685 秒、
node result commit 约 5.602 秒。这些是不同嵌套层级的采样估计，不能彼此相加，也不能加入 wall 树。

结果把下一步目标收敛到 owner-local Worker core，优先进一步拆分 RT replay 的 node/result-commit
路径。Coordinator dispatch、commit 和 barrier residual 已经很小，不应继续作为主要优化目标。完整机器可读
证据见 `host_multi_sm_window_aware_profiler_validation_20260929.json`。
