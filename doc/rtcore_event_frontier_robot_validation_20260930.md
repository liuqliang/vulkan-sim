# RTcore 事件前沿 Robot 64×64×4 负载敏感性验证（2026-09-30）

状态：`实验完成 / 默认路径参考完成 / shadow 仅作诊断 / 粗粒度候选待实现`

Process mode：`heavy_l2_l3`。本实验不改变 RTcore 功能或时序语义；它验证已有默认关闭的
事件前沿 shadow 在更重、不同形态负载上的事件分布，并测量当前默认模拟器的进程墙钟时间。
架构候选仍见 RTcore
`docs/architecture/simulator/patch/proposal/rtcore-v05-event-frontier-host-scheduler-candidate-v0.1.md`，
尚未获得架构接受。

## 1. 问题与实验边界

此前资格负载是 WKND scene 1、shader 18、32×16、2 samples。它只有 633,328 次 owner RTcore
调用，细粒度 shadow 判定其中 75.05% 可跳，但真实逐周期行为 gate 的 wall 收益只有 0.80%–2.60%，
因此行为代码已被拒绝并删除。

本轮把工作负载整体改成 Robot scene 10、shader 0、64×64、4 samples。像素采样标量是旧负载的
16 倍，但 scene 和 shader 也同时改变，所以本实验是**复合负载敏感性**验证，不能把时间或调用数
增幅单独归因于分辨率或 SPP。

固定配置：

- 当前 acceleration worktree，Vulkan-Sim 起始提交 `4503c1ae`；
- 16 clusters × 1 SM、16 Worker、causal window `H=100`；
- 1365:1365:1365:3500 MHz，`dram_latency=100`；
- Gen2 Context480 + Private139、event index、统一 Texture 路径；
- shadow 与默认 r1 使用 24 个物理核 `48-71`；
- RayTracer 提交 `31609f78` 的既有 release binary，SHA-256
  `7fceb7a3be9e3329f31557b4a49bccc5904057ec9d34b94a72553a5ff8aae7d1`；
- GPGPU-Sim config/ICNT SHA-256 分别为
  `6a6813188ecbf7dfd546d45476ad660e35eef2c5404c32f526dbff3e32863061` 和
  `6cdabea7013905cb2fd255837a4391b095b3aa5b7877f5bde4da93dc904b2d84`。

Legacy Simulator 会无条件格式化并输出 GB 级调试文本，直接把日志格式化变成计时瓶颈。本实验把
stdout sink 只注入 RayTracer 子进程，在 libc 格式化入口丢弃 stdout，同时保留 stderr 和非 stdout
文件；两种模式使用完全相同的 sink。shadow 汇总通过
`VULKAN_SIM_RTCORE_V05_EVENT_FRONTIER_OUTPUT` 单独写文件。该措施只用于 host 性能测量，不进入
模拟语义。

## 2. 默认执行时间

| 模式 | 运行 | 进程 wall |
| --- | --- | ---: |
| shadow off | r1 | 1335.536 s |
| shadow on | r5 | 1672.693 s |

这里的 wall 从 launcher 启动 RayTracer 到正常退出，包含场景/模拟器初始化和末尾 PPM 检查转换，
没有打开会扰动 H=100 的内部 host profiler。因此它是可复现的端到端 Simulator 进程时间，不是只含
kernel simulation loop 的细分时间。

两次复测未进入结果集：r2 开始约 45 秒后，其他用户的 `rodinia_nw_sm89` 固定占用 60–71 及其
SMT siblings，另有 `verilator_bin` 进入相同集合；r3 改用采样时空闲的 24 个物理核后，又有新的
`rodinia_srad_sm` 和 `conda` 进入该集合。两轮均在发现后中止，没有移动或终止外部任务。RTX 5060
主机虽空闲，但只有 31 GiB RAM，低于本负载实测约 34–36 GiB RSS，故未运行不可比的 swap/OOM 配置。

默认运行和 shadow 的 PPM SHA-256 都是
`190962c961775a60b8df36b92dc340562cfcff005c1200b4e09410c65cd9262f`。shadow 比默认参考轮
慢 337.156 s，即 25.25%；这是 oracle 每周期完整扫描的测量开销，不能解释为事件驱动版本的性能。

这是一组探索性单次配对，不构成正式性能分布。运行期间的 host 采样显示明显相位变化：初始化/
早期通常约 1.7–2.2 个满核，中段瞬时约 4–8 核，尾段再次下降。16 Worker 均已创建且都曾运行，
但大部分时间没有 16 份持续可运行工作。

## 3. Robot 事件前沿

shadow 正常退出后汇总：

| 指标 | Robot 64×64×4 | 旧 WKND 32×16×2 |
| --- | ---: | ---: |
| owner calls | 197,628,226 | 633,328 |
| predicted skip | 151,206,847（76.51%） | 475,314（75.05%） |
| ready commit wake | 34,280,278（17.35%） | 150,447 |
| address work wake | 141,008（0.071%） | 544 |
| ready target wake | 3,088,668（1.56%） | 3,719 |
| internal due | 8,911,409（4.51%） | 3,288 |
| actual progress calls | 42,636,832（21.57%） | 未记录 aggregate |
| missed Node / ResultCommit / address | 0 / 0 / 0 | 0 / 0 / 0 |
| future due 平均距离 | 3.851 cycles | 未记录 |
| future due 最大距离 | 7 cycles | 7 cycles |

Robot 的可跳比例只比旧负载高 1.46 个百分点，未来内部事件仍最多只隔 7 cycles。负载变重没有让
细粒度前沿变成长跨度事件队列；因此旧的“每 CORE tick 判断后跳过 Node/ResultCommit”方案仍不值得
恢复。

变化更大的是 owner 不均衡：

- owner 5 只有 7,501,078 calls、70.36% predicted skip；
- owner 15 有 16,671,111 calls、80.29% predicted skip；
- 最忙/最闲 owner calls 比为 2.222×；
- owner 最后 service cycle 从 7,506,078 到 16,676,111，相差同样约 2.22×。

这与尾段并行度下降一致：部分 SM 已无工作，剩余 owner 继续推进。单纯增加 Worker 数或只减少
每次 RTcore service 的固定成本，无法消除这种 owner 长尾。

## 4. 结论与下一步

工作负载确实会显著改变总运行时间、RTcore 调用规模、并行相位和 SM 间负载平衡；但对当前已观察的
Node/ResultCommit/Private139 前沿而言，Robot 与 WKND 的空闲比例和最大内部事件距离非常接近。
这意味着：

1. 保持细粒度 behavior gate 的拒绝结论，不恢复此前低于 3% 的实现；
2. 保留默认关闭 shadow 作为资格 oracle，但大负载验证只跑一次，不能把其 wall 当性能结果；
3. 下一实现应让 producer 维护 O(1) 的 owner 前沿，并把整个 owner-local RTcore 推进到下一个事件，
   同时为跳过区间批量记账 PMU/occupancy；
4. 调度器还要处理 owner 长尾：空闲 Worker 应可接管仍有工作的 owner，或按更细的 owner task 动态分派；
5. 下一轮行为 A/B 至少同时使用旧 WKND 小负载和本 Robot 重负载，分别报告吞吐收益与尾部负载不均，
   不能再用单一场景决定是否保留优化。

本轮没有实现 whole-owner 跳跃，也没有改变默认路径、atomic fence、memory ordering 或硬件可见结果。
