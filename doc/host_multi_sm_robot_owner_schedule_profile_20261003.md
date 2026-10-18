# Robot owner 调度上限观测计划

状态：实验完成；较少 Worker 与 dynamic FIFO 路线停止，不进入行为实现。

日期：2026-10-03

## 1. 触发证据

WKND 32×16、2 spp 上，static 8W 相对 16W 的六组独立中位数缩短 7.90%；Robot scene 10、
64×64、4 spp 的首组却从 938.0107 s 增长到 1,134.5246 s，回退 20.95%。Robot 8W 的 child
CPU 同时减少 14.48%，说明固定减少 Worker 降低了 host 争用，却因 owner 长尾损失更多并行度。

不能据此直接恢复 dynamic takeover。此前 WKND Phase A 中 dynamic FIFO 相对 static 8W 的增量
只有 1.11%–1.95%，低于 3%。本轮先在 Robot 上重新测量上限。

## 2. Observation-only 修改

保留 `VULKAN_SIM_HOST_MULTI_SM_OWNER_QUEUE_PROFILE=1` 的一对一 16-owner 资格约束，只增加：

1. `VULKAN_SIM_HOST_MULTI_SM_OWNER_QUEUE_PROFILE_OUTPUT=/abs/path`：将四条最终 aggregate profile
   写到独立文件，使 Robot 可以继续使用 stdout sink；不设置时仍写调用者传入的 `FILE*`；
2. worker options 从 `{1,2,4,5,8,16}` 扩为 `{1,2,4,5,8,12,16}`，补充介于 Robot 失败的
   8W 与 baseline 16W 之间的点；
3. 文件打开失败必须立即报错，避免长测结束后静默丢失证据。

profile 仍只读取每次 dispatch 已记录的 per-owner wall/CPU duration，在全部 Worker 完成后离线计算，
不改变任务映射、modeled state、proposal、Coordinator commit 或窗口时序。新输出是 Simulator
observation metadata，没有硬件 carrier。

## 3. Robot 运行与离线比较

运行当前 retained stack 的 16W Robot 64×64×4、H=100，使用 scheduler profiler、owner profile
和独立输出文件；其余配置与 Robot 反证 baseline 相同。验证退出、PPM 与四条 profile 完整性。

对 accepted window 的 wall-derived 与 thread-CPU-derived 数据分别比较：

- cyclic static W=8/12/16；
- FIFO dynamic W=8/12；
- per-window LPT 和 `max(sum/W,max_owner)` 下界；
- 根据累计 per-owner CPU duration 离线构造一次全程固定的 LPT 分组，作为“不迁移 owner、只改善
  固定分组”的上界。

wall-derived 会叠加 16W 已发生的抢占/争用，CPU-derived 不含 cache 冷启动和同步成本；二者均是
候选选择证据，不是预期 wall。

## 4. 行为候选门槛

1. 若 W12 或负载感知固定分组相对 16W 的 CPU-derived critical estimate 没有至少 5% 空间，停止
   较少 Worker 路线；
2. 只有 dynamic FIFO 相对同 W 的最佳 static/fixed grouping 在 wall 与 CPU 两种估计中至少一项
   超过 3%，且另一项方向不为负，才实现 dynamic behavior；
3. dynamic 行为必须单独测量 owner 跨核迁移、原子领取和 cache 冷启动成本，不能把离线上界当收益；
4. 任一 modeled cycle、PPM、ICNT、PMU 或 atomic oracle 差异都撤回行为候选；
5. 未过门槛的调度方案只记录反证，不进入默认路径。

## 5. 实现与验证

实现了默认关闭的独立输出路径：

```text
VULKAN_SIM_HOST_MULTI_SM_OWNER_QUEUE_PROFILE_OUTPUT=/abs/path
```

profile 启用时在 Worker pool 创建阶段探测文件可写性，失败立即终止；结束时覆盖写入四条
`all/window × wall/cpu` aggregate。未设置路径时保持原先写调用者 `FILE*` 的行为。worker options
扩为 `{1,2,4,5,8,12,16}`。

不可写路径定向测试在 1.93 s 内以 status 134 失败，并明确报告路径与 `No such file or directory`，
证明长测不会到结束时才发现证据文件不可用。

WKND H=100 定向验证中，独立文件恰好四行且包含 12W；仍保持 44,677 cycles、493,056
instructions、原 PPM 和 117,328 条 ICNT stream/content digest。Robot profile 正常退出，PPM
SHA-256 为 `190962c961775a60b8df36b92dc340562cfcff005c1200b4e09410c65cd9262f`，与 Robot
oracle 一致。profile wall 为 959.04 s，相对无 profiler 16W 的 938.01 s 增加 2.24%；该 wall
不参加性能 A/B。

## 6. Robot accepted-window 结果

共观察 211,631 个 accepted-window dispatch。单位均为累计秒：

| metric / schedule | actual 16W critical | 8W static | 8W FIFO | 8W LPT | 8W lower bound |
| --- | ---: | ---: | ---: | ---: | ---: |
| wall-derived | 499.833 | 827.056 | 816.495 | 749.029 | 696.449 |
| thread-CPU-derived | 477.351 | 790.661 | 781.732 | 721.466 | 671.363 |

| metric / schedule | actual 16W critical | 12W static | 12W FIFO | 12W LPT | 12W lower bound |
| --- | ---: | ---: | ---: | ---: | ---: |
| wall-derived | 499.833 | 812.678 | 716.498 | 646.644 | 515.873 |
| thread-CPU-derived | 477.351 | 779.494 | 690.965 | 626.955 | 494.382 |

8W FIFO 相对 8W cyclic static 只改善 wall 1.28%、CPU 1.13%，再次低于 3%。12W FIFO 相对
12W cyclic static 的离线上限为 11.83%/11.36%，但它相对 actual 16W critical 仍慢
43.35%/44.75%。即使允许每个窗口按已知 duration 重新做 LPT，12W 仍慢 29.37%/31.34%；任何
12W schedule 都不能低于的 work lower bound 也仍慢 3.21%/3.57%。

因此不需要继续求一次性固定 LPT 分组：每窗口可重新选择的 LPT 已比任何固定分组更自由，而理论
lower bound 仍不优于 16W。累计 owner CPU 最小约 208.26 s、最大约 378.09 s，但把它们重新配对
不能突破每窗口 barrier 的下界。

## 7. 决策

停止较少 Worker、负载感知固定配对和 dynamic FIFO 行为路线。dynamic 对 12W cyclic 的相对改善
看似超过 3%，但它没有击败当前 16W，实施原子领取和跨核 owner 迁移只会在更慢方案上增加成本。
Robot 8W 的真实回退与本次上限方向一致。

多 SM 层当前应保持一 SM 一 Worker。下一项必须减少每个 owner task 内的真实工作，减少
Coordinator/global phase，或提出能把单个长 owner 拆成多个彼此独立任务的新边界。由于同一 owner
的相邻 modeled cycles 存在状态依赖，任何拆分都需要新的因果性证明，不能从本调度实验直接推出。

机器可读原始 aggregate 与比较结果见
`doc/host_multi_sm_robot_owner_schedule_profile_20261003.json`。
