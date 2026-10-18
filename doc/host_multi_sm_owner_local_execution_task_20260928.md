# 多 SM owner-local 功能执行实验（2026-09-28）

状态：默认关闭候选已实现并通过固定 RayTracer 工作负载验证。本文是 Vulkan-Sim 实现候选，
不改变生产默认路径，也不构成 RTcore architecture authority。

## 1. 目的与边界

此前 full-core Worker 路径虽然已经把每个 SM 的 pipeline、RTUnit 和 L1 绑定到固定 owner
Worker，但 `issue_warp()` 仍把整个 `func_exec_inst()` 放入按 SM rank 排序的
stable-owner turn。该函数同时执行普通寄存器计算、CTA shared/local memory、RT 指令功能效果和
global memory 功能效果，所以这个粗粒度 turn 把大量 SM 私有工作一并串行化。

本实验采用以下所有权边界：

- 寄存器、warp/CTA 状态、CTA shared/local memory、RTUnit、每 SM L1 及其内部 pipeline 状态，
  均由 owner Worker 直接处理；
- L1 miss、uncached 请求和 RT LSU 请求由 Worker 生成有序 ICNT descriptor，coordinator 在
  network `Advance()` 前按确定顺序提交；
- L2、DRAM、ICNT 以及确实只有一份的宿主全局服务状态仍属于共享层；
- `memory_space_impl` 的对象内 mutex 只保护宿主 C++ backing/container 安全，不定义新的 guest
  memory ordering；
- 当前工作不引入 Acquire、Release、`mbarrier` 或同地址冲突语义。

这条边界意味着 coordinator 不参与寄存器、shared memory、L1 hit 或 RTUnit 私有状态的逐操作
仲裁。只有请求跨过 SM 边界后，或代码实际触及单份全局宿主资源时，才需要共享层仲裁。

## 2. 初始实现事实

1. `issue_warp()` 在 full-core parallel task 中调用
   `run_in_stable_owner_section([&] { func_exec_inst(...); })`。
2. stable-owner turn 每 tick 从 rank 0 开始，Worker body 结束时才推进到下一 rank；即使某 rank
   没有跨 SM 共享操作，也必须参加同一条等待链。
3. 每个 CTA 的 shared memory 按 `hw_cta_id * num_shader + sid` 创建独立
   `memory_space_impl`；当前候选不支持 CTA 跨 SM 迁移。
4. 每个 SM 的 L1D 以 `sid` 创建独立 cache 实例。L1 内部访问留在 owner Worker；跨 SM 共享边界
   从既有 ICNT descriptor 开始。
5. 旧 profile 中 stable-owner 聚合等待 CPU 从 8W 的 11.875 秒增长到 16W 的 25.530 秒，
   coordinator commit 在 16W 仅约 0.111 CPU 秒。因此首先应移除过宽的 functional turn，而不是
   继续调整等待原语。

## 3. 候选实现

新增默认关闭开关
`VULKAN_SIM_HOST_MULTI_SM_OWNER_LOCAL_EXECUTION_CANDIDATE=1`。它依赖已有 parallel/full-core、
ICNT descriptor、RT LSU proposal 和 relaxed UID 候选链；开关关闭时继续使用原 stable-owner
functional 路径。

开关打开时完成了以下修改：

1. `issue_warp()` 在 owner Worker 直接执行 `func_exec_inst()`；
2. functional instruction 统计、PTX 行统计和其他只用于观测的共享计数先在 owner 内累加，再由
   coordinator 合并，避免让统计锁重新串行化功能执行；
3. RT continuation、symbolic token、handoff、launch lifetime、pending completion 等容器按
   `owner_hw_sid` 分片；每个 Worker 只改自己的 shard；
4. PDOM/CFG 数据在 launch 前预构建，并增加线程安全的 `ensure_pdom()`，避免多个 Worker 同时构建
   同一个只读 shader 元数据；
5. vote 临时累加器改为 Worker thread-local；call/access UID 改为原子分配；输出图像和确实共享的
   proxy registry 使用窄锁；
6. functional warp 辅助表使用固定 owner 行，再以 `hw_warp_id` 查找，避免不同 SM 的同号 warp
   共享状态，也避免多个 Worker 并发修改一张外层红黑树；
7. ICNT 提交增加全局、去周期 content 和 per-owner digest，用于检查 coordinator 接收到的请求流
   是否与 1 Worker 完全相同。逐条 trace 仅在
   `VULKAN_SIM_HOST_MULTI_SM_ICNT_COMMIT_TRACE=1` 时输出。

## 4. 发现的隐藏共享状态

第一次放开 functional turn 后，最终图像仍正确，但 16 Worker 的模拟周期会随运行变化。ICNT
逐条比较把首个差异定位到 raygen 的 `pc=0x198`：

```ptx
st.global.f32 [%ssa_14 + 0], %ssa_12_0;
```

该地址来自 `rt_alloc_mem %Ray, 48, 8192`。`%Ray` 的内容属于线程/SM 私有数据，但旧实现通过
`VulkanRayTracing::gpgpusim_alloc()` 从单一 `gpgpu_t::gpu_malloc()` bump pointer 分配 device
address，并写入单一 backing registry。并行调度改变了地址分配先后，进而改变 cache/ICNT timing。

本切片最初只把“全局 device address 分配 + backing 绑定”放入确定的 stable-owner section；其后的
ray payload 初始化、访问和 RTUnit 工作仍在 owner Worker 内执行。后续的 per-owner allocator 切片
已经为每个 owner 预留互不重叠的确定地址区间，并删除这个顺序点。最终结果见
`host_multi_sm_owner_allocator_task_20260928.md` 和
`host_multi_sm_owner_allocator_validation_20260928.json`。

另一个独立问题是 `ptx_warp_info` 原来只以 `hw_warp_id` 为 key。warp id 只在 SM 内唯一，导致
SM0 warp0 与 SM1 warp0 共用 shuffle lane 计数。现在使用固定 `sid` owner 行和行内 warp map。

## 5. 验证结果

固定工作负载为 RayTracer scene 1、shader 18、32×16、2 samples、16 个模拟 SM、每 cluster
一个 core、Context480 + Private139。串行 oracle 为：

- `gpu_sim_cycle = 44806`；
- 716,896 个 logical task；
- 图像 SHA-256
  `04c521b4fb79611ed23c51a8c47664bf47d61bdbbf4ab710a270c8c3a455bf80`。

修复全局 allocator 顺序后，1W、5W、8W、16W 均得到：

- 44,806 个模拟周期；
- 完全相同的图像 SHA-256；
- 117,328 条 ICNT descriptor；
- ICNT 全流 digest `0xeb99c3a4a0dc060e`；
- 去周期 content digest `0xd6d222289ea484d3`；
- 每个 owner 各 7,333 条 descriptor，per-owner content digest 逐项一致；
- instruction/context、ICNT descriptor、RT LSU pending、owner shard 错误计数全部为 0；
- 16W 时 `parallel_max_active=16`，每个 Worker 恰好执行 44,806 个 task。

本地主机最终 profiler-off 第一轮结果如下。主机 1-minute load 约 31，因此这些数值用于判断当前
扩展趋势，不用于选择生产默认 Worker 数。

| Worker | wall time (s) | 相对 1W | 精确 oracle |
| ---: | ---: | ---: | :---: |
| 1 | 18.101 | 1.00× | 是 |
| 5 | 8.806 | 2.06× | 是 |
| 8 | 9.565 | 1.89× | 是 |
| 16 | 9.725 | 1.86× | 是 |

重复运行中，5W 为 9.496 秒，16W 为 9.214 秒；两次仍保持完全相同的周期、图像和 ICNT
提交流。当前工作量下 5–8 Worker 已接近最佳区间，16 Worker 的每周期 dispatch/join、当时仍存在的
stable completion 链以及共享宿主资源竞争抵消了更多并行度。后续 allocator 切片已删除 stable
completion 链，候选 8W/16W 分别为 8.334/9.034 秒，且 profiler 确认 stable-owner wait 为 0。

## 6. 结论与后续工作

该候选证明了本工作负载中完整 SM 私有 functional 路径可以在真实 Worker 上并行运行，并与
1 Worker 的 timing、图像和跨 SM 请求流精确一致。候选继续默认关闭，不进入 production/default。

下一步按以下顺序推进：

1. 已完成：把全局 device allocator 改为 coordinator 预留加 per-owner 确定地址区间，移除最后一个
   stable-owner 功能顺序点；
2. 降低每个模拟周期的 Worker dispatch/join 成本，并用更大单 tick 工作量
   的多 SM 测例复测扩展性；
3. 增加两个 SM 同地址 read/write/write、atomic 返回值与最终值、perfect-memory response 定向
   测例；如果正式模型需要确定 tie-break，应在 ICNT/L2/共享 memory 边界定义；
4. 完成上述资格后再讨论共享 ICNT、L2、DRAM 内部并行化以及默认 Worker 数。

Acquire、Release、`mbarrier` 等同步语义仍保持此前调查结论：当前候选不声明支持，也不以宿主
Worker 调度顺序代替 guest 同步。后续出现依赖这些语义的多 SM 工作负载时，单独重开设计任务。
