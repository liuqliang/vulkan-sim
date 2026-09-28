# 多 SM owner-local device-address allocator 实验（2026-09-28）

状态：默认关闭候选实验。本文只约束 Vulkan-Sim 实现，不改变 RTcore architecture authority 或
生产默认路径。

## 1. 问题

owner-local functional execution 已把寄存器、CTA shared/local memory、RTUnit 和 L1 留在各自
Worker，但 `VulkanRayTracing::gpgpusim_alloc()` 仍调用单一 `gpgpu_t::gpu_malloc()` bump pointer。
因此每个 Worker 为私有 ray/traversal payload 取地址时，必须等待 stable-owner turn。该顺序点还迫使
所有 SM task 按 rank 完成，超出了 ICNT/L2 共享边界。

## 2. 候选设计

仅当 `VULKAN_SIM_HOST_MULTI_SM_OWNER_LOCAL_EXECUTION_CANDIDATE=1` 时：

1. coordinator 在 grid 初始化、Worker 启动前，通过一次 legacy `gpu_malloc()` 预留连续地址池；
2. 地址池按 `owner_hw_sid` 划成等长、互不重叠的固定 slice；
3. owner Worker 只推进自己的 256-byte 对齐 cursor；不同 owner 不共享 cursor、锁或红黑树；
4. host backing 仍绑定到 global `memory_space`。其 mutex 只保护宿主容器结构，不承担模拟仲裁；
5. slice 用尽时 fail closed，不回退到并发全局 bump pointer；
6. gate 关闭时继续使用原 `gpu_malloc()` 地址序列。

默认 slice 为 16 MiB/SM，可用
`VULKAN_SIM_HOST_MULTI_SM_OWNER_ALLOCATOR_SLICE_BYTES` 覆盖；输入向上按 256 bytes 对齐。固定
RayTracer 验证必须记录每个 owner 的实际 high-water mark，确认容量余量。

## 3. 验证门槛

- release build 与 `git diff --check` 通过；
- gate-off 仍得到 44,806 cycles 和原图像/ICNT digest；
- gate-on 的 1W 与 16W 必须彼此精确一致：模拟周期、图像、ICNT descriptor 数、全流 digest、
  content digest 和 per-owner digest 全部相同；
- 16W `parallel_max_active=16`，所有错误与 allocator overflow 计数为 0；
- owner allocator 报告显示 16 个非重叠 slice，每个 owner 的 high-water mark 小于 slice；
- scheduler profile 中不得再因 allocator 需要 stable-owner turn；如果其他代码仍调用
  `run_in_stable_owner_section()`，必须逐项说明。

该实验允许 candidate 的地址布局和模拟周期不同于 gate-off legacy allocator，但要求同一 candidate
在不同 Worker 数下确定且功能结果一致。地址布局是 Simulator 分配策略；同地址冲突、atomic、
Acquire/Release、`mbarrier` 和 perfect-memory 仍需独立资格化。

## 4. 实现结果

候选实现已经完成：

- coordinator 在 Worker 启动前只调用一次 legacy `gpu_malloc()`，为 16 个 owner 预留 256 MiB；
- 每个 owner 得到一个 16 MiB slice，owner Worker 直接推进自己的 cursor；
- `gpgpusim_alloc()` 不再调用 `run_in_stable_owner_section()`；
- backing registry 的 mutex 只保护宿主地址映射容器的结构完整性，不决定模拟请求的接受顺序；
- Worker 完成路径在 owner-local 模式下不再进入 stable-owner completion chain；
- allocator 报告记录 slice 容量、分配次数、各 owner high-water mark 和 overflow。

固定工作负载中共有 1,536 次分配、对齐后合计 524,288 bytes；16 个 owner 每个使用
32,768 bytes，只占 16 MiB slice 的 0.195%，容量余量为 512 倍，overflow 为 0。

## 5. 验证结果

候选 1/5/8/16 Worker 均精确得到：

- 44,677 个模拟周期和 714,832 个 Worker task；
- 相同 PPM SHA-256：
  `04c521b4fb79611ed23c51a8c47664bf47d61bdbbf4ab710a270c8c3a455bf80`；
- 117,328 条 ICNT descriptor；
- stream digest `0x629f96f70e9ac51d`；
- content digest `0xf6dfce5cdea4b445`；
- 每个 owner 各 7,333 条 descriptor，per-owner digest 逐项一致；
- 所有 owner/context、ICNT、RT LSU 和 allocator 错误计数为 0。

本地 profiler-off 单次结果如下；主机 load average 约 22--27，只用于本轮相对比较。

| Worker | wall time (s) | 相对候选 1W | 精确候选 oracle |
| ---: | ---: | ---: | :---: |
| 1 | 17.404 | 1.00× | 是 |
| 5 | 9.179 | 1.90× | 是 |
| 8 | 8.334 | 2.09× | 是 |
| 16 | 9.034 | 1.93× | 是 |

16 Worker profiler run 中 `stable_owner_wait_calls=0`、`stable_owner_wait_wall_ns=0`；
`coordinator_wait_wall_ns=4732568007` 是 coordinator 等待所有 owner 完成本周期的 barrier wall
time，`commit_cpu_ns=124513711` 才是 coordinator 合并 proposal 和导入共享请求的 CPU 时间。
这说明私有执行已不再被 coordinator 顺序仲裁，但每模拟周期一次 dispatch/join 仍是下一项调度开销。

关闭 owner-local gate 后，allocator 报告 `active=0`，并精确回到 44,806 cycles、旧 ICNT stream
digest `0xeb99c3a4a0dc060e` 和同一图像，证明候选保持默认关闭且可逆。

## 6. 结论与边界

本切片实现了约定的所有权边界：寄存器、CTA shared/local memory、L1、RTUnit、私有 payload
地址和其他 owner-local 流水线由所属 Worker 直接处理；coordinator 只在 ICNT descriptor 进入
共享网络前确定接受/导入顺序，并继续推进共享 ICNT、L2、DRAM。功能统计的 coordinator merge
属于观察数据汇总，不是执行仲裁。

候选周期从 legacy 的 44,806 变为 44,677，是固定 per-owner 地址布局改变 cache set 映射后的新
timing oracle；不同 Worker 数下候选自身完全一致，最终图像也与 legacy 相同。因此不能把新旧
周期差解释为单纯 host 性能加速。下一步先降低每周期 dispatch/join 成本，再增加同地址冲突、
atomic 返回值和 perfect-memory response 测例；通过后才进入 ICNT/L2/DRAM 内部并行化。
