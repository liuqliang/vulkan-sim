# RTcore active-result 大栈帧实验计划

状态：实验完成；精确性和 aggregate CPU hotspot 验证通过，但端到端性能未达到资格门槛，scratch 实现已撤回。

日期：2026-10-03

## 1. 观察

在已资格化的 target-capacity preflight 基线上重新构建并采样 `perf-target-preflight-retained-h100-r1`。运行保持 44,677 cycles、493,056 instructions、PPM SHA-256 `04c521b4fb79611ed23c51a8c47664bf47d61bdbbf4ab710a270c8c3a455bf80`、117,328 条 ICNT 记录及既有 stream/content digest。

flat cycles 中 `rtcore_service_v05_ready_result_commits()` 占 6.04%。IP 采样几乎全部位于函数入口 `+0x1c/+0x21`。反汇编表明编译器在入口预留 `0xc0588` B，即 787,848 B 固定栈帧，并循环执行 192 次 4 KiB stack-clash page probe；该成本在检查 owner 是否有有效工作之前就发生。

最大局部对象是 Instance→BLAS active-result 分支中的 `fetch_target::engine_state_v0 staged_target`，C++ 对象为 523,592 B。函数另有七个互斥分支各自声明 28,832 B `timing_driver::state_v0`；编译器没有复用所有地址会逃逸的 stack slot。它们只在真实 transition/commit 时需要 staging，但普通 C++ 自动局部变量使编译器对每次 service call 都为整组对象保留栈空间。资格负载只有 24,576 次成功 target reservation，却有 610,877 次 result/address service。

## 2. 候选

把 staged target 和 staged timing 改为每个 host Worker 独立的 `thread_local` scratch：

1. 每次进入 Instance→BLAS 分支仍调用原 `rtcore_v05_snapshot_active_target_engine()`，覆盖配置容量内的全部 active state；
2. 原 `try_accept_direct_in_place()`、producer commit、RequestControl reservation、memory request publication 和 live commit 顺序保持不变；
3. scratch 不发布、不跨线程共享，不是硬件 carrier，也不增加 generation/epoch 字段；
4. 同一 host thread 不允许重入这段 service；当前调用图无递归，Worker 对一次 owner task 同步执行到返回；
5. 配置容量外的 backing-array 尾部和原自动局部变量一样不可达，不参与 modeled state 或比较。

该修改只改变 Simulator host 临时对象的存储期。实验以完整重建的 baseline/candidate `libcudart.so` 二进制反向切换，避免为了 runtime gate 保留大自动局部对象而继续生成固定大栈帧。若保留，Git 提交本身提供直接回退边界。

## 3. 验证

1. release build 和反汇编：固定栈帧及入口 page-probe 必须消失或降到不足 64 KiB；
2. 新 perf：入口 probe 样本消失，并记录剩余热点；
3. WKND H=100、H=1：cycles、instructions、PPM、ICNT record/stream/content digest 精确一致；
4. 16-SM 同址 detailed global atomic：counter、ticket permutation/digest、cycles、instructions、ICNT 和 atomic fence 精确一致；
5. 六组完全重建二进制的反向交错 A/B，profiler-off。

保留门槛仍为至少 5/6 对正向，且 baseline/candidate 独立 wall 中位数至少缩短 3%。任何语义差分、thread-local 重入风险、未消除入口 probe 或低于门槛都撤回实现，只保留实验记录。

## 4. 实现与汇编结果

原型将一个 523,592 B staged target 和七个互斥分支中的 28,832 B staged timing 合并为每 host Worker 的 `thread_local` scratch；每次使用前仍从该 owner 的 live state 完整初始化。

完整 release build 后：

| 指标 | baseline | scratch candidate |
| --- | ---: | ---: |
| 固定栈帧 | 787,848 B | 62,456 B |
| 入口 4 KiB page probes | 192 | 15 |
| `rtcore_service_v05_ready_result_commits()` flat cycles | 6.04% | 1.44% |

候选确实消除了预期的 aggregate CPU hotspot，函数 flat cycles 降低 4.60 个百分点。剩余约 60 KiB 栈帧来自小型事务对象和 continuation state，已低于预定汇编门槛。

## 5. 精确性

以下运行全部通过：

- `stack-frame-exact-h100-r1`；
- `stack-frame-exact-h1-r1`；
- `active-result-stack-frame-atomic-h100-r1`；
- `perf-stack-frame-candidate-h100-r1`。

WKND H=1/H=100 保持 44,677 cycles、493,056 instructions、PPM SHA-256 `04c521b4fb79611ed23c51a8c47664bf47d61bdbbf4ab710a270c8c3a455bf80`、ICNT 117,328 records、stream digest `0x629f96f70e9ac51d` 和 content digest `0xf6dfce5cdea4b445`。

atomic 保持 5,542 cycles、240 instructions、counter=16、ticket permutation pass、ticket digest `0x14769caeea458ce3`、ICNT 32 records、stream digest `0xec353b3619799cd5`、content digest `0xece03b82d1b9b7f5` 和一次 atomic completion fence。

## 6. 六组二进制反向 A/B

本机原 168–191 核组存在 guest/其他进程活动，因此正式 A/B 改用采样时平均 96.59% idle、0% guest 的 136–159 核组。baseline/candidate 使用各自完整重建并保存的 `libcudart.so`，每对按反向顺序切换；单位为秒：

| pair | baseline | scratch candidate | reduction |
| ---: | ---: | ---: | ---: |
| 1 | 8.5084 | 8.2866 | +2.61% |
| 2 | 8.7608 | 7.9648 | +9.09% |
| 3 | 8.1822 | 8.6214 | -5.37% |
| 4 | 8.1410 | 8.8157 | -8.29% |
| 5 | 7.8987 | 7.8536 | +0.57% |
| 6 | 7.6509 | 8.9613 | -17.13% |

只有 3/6 对为正，配对改善中位数为 -2.40%。baseline 独立中位数为 8.1616 秒，候选为 8.4540 秒，回退 3.58%。baseline/candidate 样本标准差分别为 0.4013 秒和 0.4552 秒。

RTX 5060 服务器在实验时负载接近空闲，但没有当前 acceleration 工作树、Mesa/RayTracer 运行依赖和已构建二进制，不能直接把这组本地 binary differential 搬过去执行。该事实不构成放宽既定门槛的理由。

## 7. 决定

该实验区分了 aggregate CPU work 与 wall critical path：入口 probe 占总 cycle samples 6.04%，去除后函数样本降到 1.44%，但多 Worker 的端到端时间并未稳定下降。节省发生在 Worker 可并行执行的 CPU 工作中，关键路径仍受较慢 Worker、同步和系统调度波动控制。

因此撤回 target/timing `thread_local` scratch，恢复原自动局部事务副本。没有修改默认行为、稳定架构合同或硬件字段。下一步优先归因约 8.3% 的 `pthread_mutex_lock/unlock` 及其调用方，因为同步成本更可能直接落在 Worker/coordinator 的 wall critical path；不再继续缩减该函数的栈帧。
