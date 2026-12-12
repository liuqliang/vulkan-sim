# Texture 路径延迟参数与差分校准实验（2026-09-29）

状态：Simulator review candidate。参数默认关闭；本文不把 RTX 5060 结果写入现有 RTX 2060 默认配置，也不构成 Blackwell 微架构模型接受。

## 结论

现代 NVIDIA GPU 不是“普通 L1”和“Texture L1”两套完全独立的缓存。NVIDIA 的 Blackwell Tuning Guide 明确把它描述为 unified L1/Texture cache；NVIDIA 公开的 L1TEX 简化模型进一步显示，LSU 与 TEX 共享 tag stage、data SRAM、miss stage 以及通往 L2 的 XBAR，但分别使用 `LSUIN`/`TEXIN` 和 LSU/TEX data/writeback 前后端。因此 Simulator 候选应复用公共 L1TEX 与 L2 后端，并保留一个较薄的 Texture 前端和完成聚合层；当前独立 `tex_cache` 加独立 L2 bypass 不应作为现代硬件结构继续固化。

公开资料没有说明现代 NVIDIA 使用与当前 GPGPU-Sim `tex_cache` 相同的 fragment FIFO、request FIFO 和 ROB。当前实现自己注明其来源是 1998 年的 texture-cache prefetch 模型。候选实现可由公共 cache MSHR/sector completion 负责 miss 跟踪，只在一个 Texture 指令产生多个必须聚合的返回时保留轻量 completion tracker。是否仍需专用有序队列，应由返回乱序与多-sector directed test 决定，而不能从旧实现直接继承。

RTX 5060 上测得的约 333 cycles 是普通 `.ca` 依赖 load 在 L1 miss、L2 hit 时的端到端延迟。现有配置中的 `-gpgpu_l2_rop_latency 160` 不是 L2 hit 总延迟；它只是普通非 Texture 请求进入 L2 请求队列之前的一段 ROP 等待。把 333 直接替换 160 会把指令前后端、L1、互连、L2 请求与返回等其他时延重复计入。

在当前 `SM75_RTX2060` 配置与本分支实现中，等价的冷 L1、热 L2 探针得到：

- global `.ca` 测量 kernel：5390 cycles；
- Texture 测量 kernel：5374 cycles；
- 当前有效差值 `Texture - global = -16 cycles`；
- RTX 5060 硬件目标差值为 `+38.133 cycles`；
- 旧路径若要机械拟合这一组 L2-boundary 数据，需要 `38.133 - (-16) = 54.133 cycles`。这个 54 是旧路径误差的诊断结果，不是候选架构参数。

历史实验曾用 54 得到 `Texture - global = +38 cycles`，但该值把旧模型中 Texture 绕过 20-cycle L1D queue 和 160-cycle ROP、独立 FIFO/ROB 以及 4-sector 扩展的净误差一起包进了常数。复现实验不再运行 54，也不会把它写入配置。公共路径建立后，L1 miss/L2 hit 的直接校准目标才是硬件测得的约 +38 cycles。

单 SM、关闭跨 kernel L1 flush 后，稳定 L1 hit 另得到：

- global `.ca`：5221 cycles；
- Texture：5206 cycles；
- 当前模型差值：-15 cycles；
- RTX 5060 硬件目标：+47.922 cycles；该结果随后由 18 个独立进程批次、4 个 L1 工作集和 Nsight Compute 命中计数复核；
- 旧路径加 38 后：+22 cycles。

因此一个放在 ready-result 之后、对 hit/miss 都串行相加的常数无法同时拟合 +47.922 的 L1 hit 与 +38.133 的 L1 miss/L2 hit。首个公共路径候选可以用 38 作为 L1→L2 边界的简化目标，但最终应把延迟放在可与 miss 后端重叠的 TEX 前端/data/writeback pipeline 中，再同时校准两条边界。

曾尝试用 RTX 4090 做跨 GPU 对照，但该卡同时存在其他计算负载，且批次运行器没有逐批记录利用率，因此结果已排除。+47.922 是 RTX 5060 profile 的已复核校准值；本轮实验不对其他 GPU 的数值作推断。完整重复结果见 `texture_l1_hit_repeat_validation_20260929.json`。

## NVIDIA 公开架构约束

- [Blackwell Tuning Guide](https://docs.nvidia.com/cuda/archive/13.1.0/blackwell-tuning-guide/index.html) 把 Blackwell 的 L1 和 Texture cache 明确描述为统一缓存与 warp coalescing buffer。
- [Nsight Graphics System Architecture Guide](https://docs.nvidia.com/nsight-graphics/UserGuide/gpu-trace-system-architecture.html) 对 Turing/GA10x 的公开简化模型说明：`T-Stage`、`Data-Stage`、`M-Stage` 为 LSU/TEX 共享；L1 miss 统一经过 `M-Stage → XBAR → L2`；入口和命中返回则分别经过 LSU 与 TEX 子路径。
- [Nsight Compute Profiling Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/) 仍把普通 global/local 请求描述为 LSU→L1TEX，把 texture/surface 请求描述为 TEX→L1TEX `TEXIN`。这支持“共享缓存主体、保留不同前后端”，不支持“完整端到端管线完全相同”。

RTX 5060 的精确内部级数没有公开。以上约束足以否定两套完全独立 L1/L2 ingress 的模型，但不能把 Turing/GA10x 每一级原样声明为 Blackwell 事实。

## 160 cycles 与硬件 333 cycles 的关系

当前模型对两种请求采用不同入口：

1. 普通 global 请求经过 L1D；L1 miss 后在 `memory_sub_partition::push()` 进入 ROP 队列，并等待 `gpgpu_l2_rop_latency=160`；
2. Texture 请求经过 L1T；L1 miss 后绕过 ROP 队列，直接进入 `m_icnt_L2_queue`；
3. L2 hit 没有独立的固定 tag/data latency pipeline，而是在 L2 cache cycle 中产生 reply；
4. 两条路径还包含不同的 L1 前端、请求粒度、队列、返回和写回行为。

所以 160 只能解释为普通路径的一个模型组件。RTX 5060 的约 333 cycles 则来自完整的依赖访问，二者不处在同一测量边界。后续若建立 Blackwell 配置，应分别校准公共 L2 基础延迟、普通 LSU 路径附加延迟和 Texture 附加延迟。

## 仿真实验方法

探针以 8 个独立的 128-byte cache line 重复以下序列：

1. 用单线程 `.cg` kernel 预热目标 line，绕过 L1D，把它放入 L2；
2. 启动单线程 `.ca` 或 `tex1Dfetch` 测量 kernel；
3. 每一组使用不同 line，使测量访问保持 private L1 miss；
4. global 和 Texture 组使用完全相同的预热 kernel，差分消除预热开销；
5. 通过缓存统计确认测量请求为 L1 miss、L2 hit。

每个测量 kernel 都包含配置中的 5000-cycle kernel launch latency。因此 5390 与 5374 不是可直接对照硬件的单次 load latency；去掉共同的 5000 cycles 后分别为 390 与 374，但仍包含 kernel 收尾和结果 store。这里只使用两条路径间的差值，不把这两个绝对数当作 L2 hit 延迟。

最初尝试在一个 kernel 中运行 global 指针依赖链，但 standalone PTX timing 路径只让第一条 inline global load 形成 L1D 事务，后续 load 指令没有保留地址依赖。最终探针改用多个无参数 kernel，每次只发一个测量请求；缓存事务数和 kernel 数均与 probe 数严格一致。

## 结果

| 路径 | `tex_result_latency` | 测量 kernel cycles | 相对 global | L1 证据 | L2 read 证据 |
|---|---:|---:|---:|---|---|
| global `.ca` | 0 | 5390 | 0 | 8 次测量均为 L1D miss | 8 global hit；共同预热产生 8 global miss |
| Texture | 0 | 5374 | -16 | 8 次测量均为 L1T miss | 32 Texture sector hit，0 miss |
| Texture | 38 | 5412 | +22 | 同上 | 同上 |

Texture cache 当前按 128-byte line 向 L2 产生 4 个 sector read，因此 8 次 Texture 测量对应 32 个 L2 sector hit。硬件实验中 global 与 Texture 均新增 256 个 L2 read sector；这说明当前 Texture 请求粒度也需要在未来的 Blackwell 模型中单独检查。本实验按当前模型实际执行路径校准端到端差值，没有把请求粒度差异解释成硬件事实。

L1 hit 结果如下；首个访问用于填充 L1，表中是后续 7 次稳定命中：

| 路径 | `tex_result_latency` | 稳定 kernel cycles | 相对 global | L1 证据 |
|---|---:|---:|---:|---|
| global `.ca` | 0 | 5221 | 0 | 8 次 read 中 1 miss、7 hit |
| Texture | 0 | 5206 | -15 | 8 次 read 中 1 miss、7 hit |
| Texture | 38 | 5243 | +22 | 同上 |

完整机器可读结果见 `texture_path_latency_parameter_validation_20260929.json` 和 `texture_l1_path_latency_validation_20260929.json`。

## 实现

新增配置：

```text
-gpgpu_tex_result_latency <core cycles>
```

语义是：L1T hit 或 miss return 已经在 Texture cache 中成为 ready result 后，到它进入原有 LSU result FIFO 之前，增加一个固定、可流水的延迟。延迟线每周期最多接收和输出一个结果，容量等于配置延迟；下游阻塞会通过有限容量反压到 Texture cache。

值为 0 时执行原来的直接 `fragment -> result FIFO` 分支。现有配置不写该选项，默认值为 0，所以默认时序不变。任何现有配置都不设置 54；54 只保留为旧路径误差的历史诊断值。

这个参数只修正 Texture 返回路径，不改变 Texture 对 ROP 队列的历史 bypass，也不建立公共 L2 tag/data pipeline。因此它是可逆的差分实验旋钮，不是完整的现代 L1TEX→L2 架构修正。

## 风险评审

本修改按 `heavy_l2_l3`、L2 timing/config change 处理。

- 默认风险：低。参数默认 0，走原分支，现有配置和默认行为不变。
- 启用风险：中。非零值会改变 Texture load 的完成周期、相关 scoreboard 解除时间和整体仿真周期。
- 校准范围：38 是公共 L1TEX→L2 路径建立后的边界目标，不是当前旧路径可直接启用的补偿值。
- L1 限制：现已完成单 SM L1-hit 差分校准。当前 post-result 参数加 38 后只有 +22 cycles，不能达到硬件约 +47.922-cycle 的目标。
- 架构限制：实验没有证明 Blackwell 的内部 TEX/LSU 连线，也没有接受当前 Texture 4-sector 请求粒度。它只校准可观察的路径差值。

评审结论是保留默认 0 的实验旋钮，不接受 54 为配置或架构参数。下一候选先合并公共 L1TEX tag/data/miss/L2 backend 与请求跟踪，再判断 Texture completion tracker 的最小状态，并以 L1 hit +47.922、L1 miss/L2 hit +38.133 两条边界共同校准 TEX 前后端。专门的 Blackwell 配置和独立架构评审完成前，不修改默认 RTX 2060 配置。

## 验证与复现

已通过：

- 完整 release build；
- `tests/texture_result_latency/run.sh`，覆盖 latency 0、38-cycle 可见性、每周期一个结果和有限容量反压；
- 8 组 global/Texture L2-hit 差分实验；
- 参数 38 的 L1-hit 与 L1-miss/L2-hit 端到端复测；
- RTX 5060 四个 L1 工作集各 18 个独立进程批次、每批 9 次，以及一次 Nsight Compute L1 sector 复核；
- RTX 4090 对照原始数据已保存但因并发 GPU 工作负载而排除，不用于结论；
- `git diff --check` 和 JSON/Python 语法检查。

复现命令：

```bash
./doc/texture_simulator_probe_20260928/run.sh \
  --output doc/texture_path_latency_parameter_validation_20260929.json

./doc/texture_simulator_probe_20260928/run.sh \
  --cache-level l1 \
  --output doc/texture_l1_path_latency_validation_20260929.json
```

探针默认读取同目录的 `rtcore_env.json`。其中的 134 项设置来自 2026-09-27 的 `full-core-final-1w-r1/command.json`（原文件 SHA-256 为 `a9dc5b8ec7183d2a5e5e4c9aa4bea6ee521aa52d5c8c76ca8d71db1085430cde`），保留了原探针使用的全部非空 `VULKAN_SIM_RTCORE_*` 设置。需要切换配置时，可设置 `VULKAN_SIM_RTCORE_ENV_JSON` 或传入优先级更高的 `--rtcore-env-json PATH`。
