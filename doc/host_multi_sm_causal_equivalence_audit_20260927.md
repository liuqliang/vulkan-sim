# 多 SM Host 并行因果等价审计（2026-09-27）

状态：Vulkan-Sim 默认关闭候选的实施审计；不是 RTcore architecture authority，也不授权
production/default 切换。本文修正此前“所有串行中间事件全序都必须逐项一致”的过强要求。

## 1. 验收原则

并行候选必须保持模拟程序可观察的功能结果和性能模型语义。对没有数据依赖、资源竞争或
生命周期依赖的事件，不要求复现宿主串行循环偶然产生的先后顺序。

| 类别 | 必须保持的性质 | 不要求保持的性质 |
| --- | --- | --- |
| SM 私有状态 | 单个 SM 内流水线、warp、scoreboard、cache 的依赖顺序和结果 | 不同 SM 私有动作的宿主执行先后 |
| 共享功能状态 | 内存、atomic、publication 和跨 SM 可见性的读写语义 | 已证明地址与生命周期独立的动作全序 |
| 共享时序资源 | 每个请求的 accept/block 结果、模拟周期、资源竞争与仲裁结果 | 不竞争同一资源的请求之间的日志顺序 |
| 请求生命周期 | 非零唯一身份、请求与响应对应、无重复/丢失、最终守恒 | 身份编号的大小和连续递增顺序 |
| 完成事件 | 因果前驱、每个事件的模拟周期、依赖它的唤醒/退休结果 | 同周期且互不依赖的完成事件全序 |
| 统计与 PMU | 非交换统计的取样语义；交换计数的最终值或规定归并值 | 交换加法的宿主更新顺序 |
| 日志 | 足以重建因果关系的 owner、cycle、request identity | 独立事件的全局打印顺序；需要稳定文本时可离线排序 |

“模拟周期保持一致”仍是当前精确性能模拟器的验收条件。允许变化的是同一周期内独立动作
的宿主执行顺序，不是允许请求提前或延后一个模拟周期。若某种顺序会改变容量、仲裁、回包、
memory/atomic 可见性或后续唤醒，它就是因果顺序，仍必须由协议或模型本身保持。

## 2. `mem_fetch` UID 审计

源码审计覆盖 `get_request_uid()` 的全部消费者、UID-keyed RTcore map、handoff shared timing
token 和 visualizer time vector：

- 没有发现按 UID 大小选择调度、比较先后或计算时延的代码；
- UID 用于 map 的 insert/find/erase、请求/响应相等性检查、time-vector 关联和日志；
- UID-keyed map 的全表遍历用于终态守恒、统计或诊断，没有以最小 UID 驱动模拟进展；
- handoff shared timing 按 ingress deque 的 `order` 服务，UID token 只用于判重和 payload 查找；
- UID `0` 是无效 sentinel，因此任意替代分配器必须保证非零、运行期唯一并处理空间耗尽。

为验证源码结论，默认关闭 gate
`VULKAN_SIM_HOST_MULTI_SM_RELAXED_UID_CANDIDATE=1` 使用 relaxed atomic `fetch_add` 取得逻辑
身份，再用奇数乘法 `uid = logical * 0x9e3779b1 (mod 2^32)` 生成实际 UID。该变换是 32 位
双射，保持非零与唯一性，并刻意破坏编号单调性。它是语义资格候选，不是性能候选。

| 配置 | 模拟周期 | 分配数 | 相邻编号下降 | 结果 |
| --- | ---: | ---: | ---: | --- |
| Local-Xbar，Context480 + Private139 | 43,248 | 244,976 | 151,403 | 通过；重复运行完全一致 |
| Local-Xbar，Context192 + Private352 | 43,913 | 422,688 | 261,235 | 通过 |
| BookSim，Context480 + Private139 | 44,633 | 244,976 | 151,403 | 通过 |

所有组的 `zero_uid_errors=0`。gate-off 新构建与上一提交完全等价；三组 gate-on 的图像、模拟
周期、关键语义事件内容与顺序、普通统计和资源终态均与各自基线一致。机器可读证据见
[UID 因果等价验证](host_multi_sm_causal_uid_validation_20260927.json)，检查器见
[`validate_causal_uid.py`](../scripts/host_multi_sm/validate_causal_uid.py)。因此 UID 的数值大小、
连续性和全局分配顺序可从并行合同中移除；唯一性和生命周期对应仍必须保持。

这项结论只解除 UID 分配点本身的串行化。UID-keyed 全局 `std::map` 仍不是并发容器，必须按
owner 分片、改为 worker proposal，或在 coordinator 边界提交。

## 3. ICNT 审计

Local-Xbar 的 request input queue 是 `net[REQ_NET]->in_buffers[cluster_id]`；BookSim 的 queue 是
`_input_queue[subnet][mapped_cluster_id][class]`。shader-side `HasBuffer()` 因而只读取本 cluster
拥有的输入队列容量。此前逐周期镜像已经证明 tick 起始容量减去本 owner push 数能精确重放
每次容量判断和 tick 末余量。

注入函数本身仍混合了三类状态：

1. owner-local input queue；
2. 可交换的包数统计；
3. BookSim 全局 packet/flit ID、全局 in-flight map，以及随后 `Advance()` 的共享仲裁。

因此 worker 不应直接并发调用现有 `Push()`。下一实现边界改为：worker 根据 owner-local 容量
形成并保留每个 source 的有序 injection descriptor；coordinator 在网络 `Advance()` 前导入
descriptor 并建立全局 in-flight 状态。每个 source 内顺序必须保持。不同 source 的导入顺序
只有在网络 tie-break 或共享目的资源竞争会观察到它时才属于因果顺序；否则可采用固定 merge
rank，而不要求复现 worker 的到达顺序。

请求的 accept/block 也按同一原则处理：独立 source queue 的 accept 结果可由各 owner 从 tick
快照直接计算；会竞争同一 credit、cache/MSHR、bank、functional memory/atomic 或 registry 的
请求仍需要仲裁。此前设想的“所有请求暂停，coordinator 分配 UID 后 worker 再恢复”不再适用于
UID；暂停/恢复只保留给确实会改变流水线 stall 或共享状态的仲裁结果。

## 4. 对 worker 切分的影响

下一轮不再以“关键日志完整全序相同”作为解除全局 turn 的前提，而采用以下检查：

1. 每个 SM 的 owner-local trace 保持顺序；
2. 跨 SM 事件按 request identity 和资源 identity 建立因果边，只比较该偏序；
3. 同周期独立事件作为 multiset 比较；
4. 可交换 counter 按最终值比较，last-writer SID 等纯诊断字段不阻塞并行；
5. 模拟周期、每个有因果影响的 accept/response/complete cycle、图像和资源守恒保持精确。

下一实现切片先把 shader-side ICNT 输入容量变为 owner-local snapshot，把 injection descriptor
写入固定 per-cluster queue，并让 coordinator 在现有 `icnt_transfer()` / network `Advance()`
边界前导入。与此同时继续把资格负载覆盖到的 UID-keyed RTcore 容器按 `owner_hw_sid` 分片。
只有这两类写入退出完整 task-body turn 后，才允许包含 cache/pipeline 进展的 SM-local 区域真实
重叠；functional memory、atomic 和 publication registry 在完成单独的冲突分类前继续串行。
