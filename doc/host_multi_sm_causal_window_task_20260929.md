# 多 SM 因果窗口与共享存储层批处理任务（2026-09-29）

状态：S0 shadow feasibility 与 S1 exact-window-1 已完成；S2 首个行为窗口选择 8 cycle，尚未启用大于 1 的行为。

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

### S3：大窗口与性能资格

在 S0--S2 通过后测试 32/64/80/128。窗口上限从配置派生，并能因 pending response、source credit
或全局事件提前结束。比较 1/5/8/16 Worker 的 wall、task-clock、instructions、context switches、
epoch 数和共享 replay CPU。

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
