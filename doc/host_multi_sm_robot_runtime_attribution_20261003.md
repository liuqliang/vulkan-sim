# Robot 多 SM 运行时间归因实验

状态：实验完成；停止 Worker 调度微调，下一层进入共享 ICNT/L2/DRAM 工作。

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

## 6. Robot 正式运行

16 Worker 诊断运行返回 0，端到端 wall 为 966.689 秒，child user/system CPU 为
5,381.608/193.911 秒，峰值 RSS 为 39,699,632 KiB。PPM SHA-256 为
`190962c961775a60b8df36b92dc340562cfcff005c1200b4e09410c65cd9262f`，精确匹配历史
Robot oracle。独立报告共 2,488 行；parser 的 14 项 accounting check 全部通过：211,631 个
accepted window、16,671,104 个 window CORE tick、5,008 个 fallback tick 与 16,676,112 个协议
tick闭合，16 个 Worker 都有非零采样分母。

profile-on wall 只用于组成比例。相对 938.011 秒 profile-off baseline 的差值包含计时、共享主机
波动和运行顺序，不作为候选性能结果。

## 7. 端到端与窗口 wall 树

端到端 966.689 秒中，simulation driver 为 882.030 秒（91.24%）；应用初始化、场景/AS 准备、
输出与 wrapper 的合计 residual 为 84.659 秒（8.76%）。本轮 runner 没有记录 driver 前后的绝对
边界，因此不再把这 84.659 秒强行拆成前后两段。

driver 中 accepted windows 为 879.511 秒，窗口外/fallback 仅 2.519 秒。accepted-window 的互斥
阶段如下：

| 阶段 | wall（秒） | window 占比 |
| --- | ---: | ---: |
| pre | 274.932 | 31.260% |
| Worker scheduler | 515.842 | 58.651% |
| owner-effects commit | 0.247 | 0.028% |
| post | 87.873 | 9.991% |
| tail | 0.284 | 0.032% |
| 边界 residual | 0.334 | 0.038% |
| **accepted windows** | **879.511** | **100%** |

Worker scheduler 中的真实 Worker critical wall 为 485.942 秒，占整个 window wall 的 55.25%。
调度协议本身为 dispatch 3.823 秒、barrier residual 7.298 秒、proposal commit 17.636 秒和
scheduler residual 1.144 秒，合计 29.900 秒，只占 window wall 的 3.40%。因此继续替换 barrier、
通知或 Worker 数不能成为主要路线。

## 8. Coordinator 共享层

pre+post 合计 362.805 秒，占 window wall 的 **41.25%**，远超预先设定的 15% 进入门槛。各嵌套
子阶段为：

| Coordinator 子阶段 | wall（秒） |
| --- | ---: |
| pre DRAM | 158.566 |
| pre L2 | 43.793 |
| pre reply transfer | 41.020 |
| post L2 ingress | 40.464 |
| post request transfer | 43.429 |
| pre ICNT reply | 9.779 |
| pre owner ingress | 5.590 |

这些子阶段的 Coordinator CPU 合计 341.556 秒，相当于 driver wall 的 38.72%；父阶段剩余约
21.25 秒来自窗口规划、循环、journal/vector 管理和计时边界。DRAM 是最大的单项，L2 ingress/
cycle 与 ICNT 两向传输合计也构成稳定的第二组目标。

## 9. Worker 内部

Worker aggregate CPU 精确计数为 4,964.612 秒。sampling period 256 的估计存在约数个百分点的
采样误差，且下层嵌套在上层中，不能相加：

| Worker 嵌套阶段 | estimated CPU（秒） |
| --- | ---: |
| owner core | 5,028.943 |
| shader total | 5,015.653 |
| RT unit | 4,615.285 |
| RT replay advance | 3,256.097 |
| node | 1,741.630 |
| node result commit | 1,368.830 |
| RT replay consume | 773.197 |
| result address | 601.557 |

owner 内仍有很大的算法级空间，但 Worker critical 只占 window wall 的 55.25%，没有达到本实验
冻结的 70% “优先继续 owner 内”门槛。此前的 active-result 微调也已经覆盖或拒绝 node/result
commit 中的低收益局部方案，不能重复实施。

## 10. 决策

下一层进入共享 ICNT/L2/DRAM，优先分析 158.566 秒 DRAM 中的活动/空闲推进，以及各 DRAM
channel、L2 sub-partition 和 ICNT source 的独立边界。候选必须复用现有持久 Worker 协议或建立一次
window 级任务，不能为 1,667 万个逻辑周期各增加一次 host dispatch/barrier。

第一步只做 observation：分别统计 DRAM/L2/ICNT 子阶段的调用、活动、状态变化、每 partition/source
成本和可并行 critical lower bound。只有理论端到端上限超过 3%，才实现行为候选。任何行为修改都
保持默认关闭，并继续通过 Robot PPM、WKND cycle/instruction/ICNT、same-address atomic 和窗口闭合
资格。
