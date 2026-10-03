# Robot 多 SM 运行时间归因实验

状态：计划与独立 profile 输出已验证，等待 16 Worker Robot 诊断运行。

日期：2026-10-03

## 1. 问题

Robot scene 10、64×64、4 spp 的真实运行已经证明 16 Worker 优于 static 8 Worker；离线调度
上限又证明 12 Worker 即使采用理想分配也无法击败 16 Worker。因此较少 Worker、固定重组和
dynamic FIFO 路线停止。下一步必须判断保留的 16 Worker 时间主要位于：

1. 每个 owner 内的 shader/RTcore 有用计算；
2. Coordinator 的窗口 pre/post、ICNT、L2、DRAM 和 proposal commit；
3. dispatch、barrier residual 或窗口外的 fallback/driver 工作。

该归因决定下一项优化进入 owner 内部，还是进入共享 ICNT/L2/DRAM 层。它不修改模拟行为，
也不构成 RTcore architecture authority。

## 2. 固定配置

- Robot scene 10，shader type 0，64×64，4 spp；
- 16 个模拟 SM、16 个固定 owner Worker，CPU 136--159；
- causal-window horizon `H=100`；
- 使用当前 retained stack，owner queue behavior 保持 `off`；
- 开启 `VULKAN_SIM_HOST_PROFILE=1`、`MODE=window`、sampling period 256；
- 开启 scheduler profile，但关闭 owner queue 离线 replay，避免重复计算；
- 保持与 938.0107 秒 profile-off Robot baseline 相同的 stdout sink、配置和功能候选。

正确性 oracle 是 PPM SHA-256
`190962c961775a60b8df36b92dc340562cfcff005c1200b4e09410c65cd9262f`。运行还必须返回 0，
host-profile parser 的 `--require-valid` 必须通过窗口闭合、scheduler 闭合、周期覆盖和采样分母检查。

## 3. 统计口径

端到端 wall 按下列非重叠层级报告：

```text
process wall
├── driver 前应用时间
├── simulation driver
│   ├── accepted causal windows
│   │   ├── pre
│   │   ├── Worker scheduler
│   │   │   ├── dispatch
│   │   │   ├── Worker critical + barrier residual
│   │   │   └── proposal commit
│   │   ├── owner-effects commit
│   │   ├── post
│   │   └── tail/residual
│   └── fallback / driver residual
└── driver 后应用时间
```

pre/post 中的 ICNT、L2、DRAM 子阶段嵌套在父阶段内；Worker aggregate CPU 和 shader/RTcore
采样也嵌套在 Worker critical wall 内。它们只用于内部归因，不与 wall 树重复相加。

## 4. 决策门槛

1. 若 Worker critical wall 占 accepted-window wall 超过 70%，且 RTcore/replay 是 Worker CPU 的
   最大组成，继续 owner 内事件驱动、数据布局或算法级工作；
2. 若 Coordinator pre+post 占 accepted-window wall 至少 15%，或 ICNT/L2/DRAM 的 Coordinator
   CPU 至少占 simulation driver wall 的 10%，建立共享层 partition/source 并行任务；
3. 若 dispatch、barrier residual 和 proposal commit 合计不足 accepted-window wall 的 5%，停止
   同一套 barrier/通知原语的微调；
4. 低于 3% 的独立端到端收益上限不进入行为实现；
5. profile-on wall 只用于组成比例，不与 938.0107 秒 profile-off baseline 直接计算性能收益。

如果 owner 内和共享层均有足够空间，先选择不改变跨 SM 可见性、且预计端到端上限更高的一项。

## 5. 输出

保留原始 `run.log`、runner `result.json` 和
`scripts/parse_host_sim_profile.py --require-valid` 生成的 `host-profile.json`。完成后在本文追加
wall 树、Coordinator CPU、Worker aggregate CPU、决策和下一项候选；机器可读摘要写入同名 JSON。

Robot 的 stdout 抑制预加载器也会抑制原 profiler 写往 stdout 的最终记录。为了保持与 profile-off
baseline 相同的输出条件，新增默认关闭的：

```text
VULKAN_SIM_HOST_PROFILE_OUTPUT=/absolute/path
```

启用 host profiler 且设置该路径时，host、causal-window、Worker/scheduler、owner shard 和 relaxed
UID 报告写入该文件；其他模拟器 stdout 行为不变。路径在 `gpgpu_sim::init()` 的 profiler reset
阶段探测，无法创建时立即中止。

WKND H=100 smoke run 在 stdout 被抑制的情况下生成 2,487 行独立报告，parser 的 14 项 accounting
check 全部通过，并保持 44,677 cycles、493,056 instructions、原 PPM、117,328 条 ICNT 及
stream/content digest。未设置输出路径的 profile-off 运行也保持原 PPM。不可写路径在 1.88 秒内
以 status 134 中止，并明确报告 `No such file or directory`；因此 Robot 长测不会在结束时才发现
证据文件不可用。
