# Texture 路径延迟参数与差分校准实验（2026-09-29）

状态：Simulator review candidate。参数默认关闭；本文不把 RTX 5060 结果写入现有 RTX 2060 默认配置，也不构成 Blackwell 微架构模型接受。

## 结论

RTX 5060 上测得的约 333 cycles 是普通 `.ca` 依赖 load 在 L1 miss、L2 hit 时的端到端延迟。现有配置中的 `-gpgpu_l2_rop_latency 160` 不是 L2 hit 总延迟；它只是普通非 Texture 请求进入 L2 请求队列之前的一段 ROP 等待。把 333 直接替换 160 会把指令前后端、L1、互连、L2 请求与返回等其他时延重复计入。

在当前 `SM75_RTX2060` 配置与本分支实现中，等价的冷 L1、热 L2 探针得到：

- global `.ca` 测量 kernel：5390 cycles；
- Texture 测量 kernel：5374 cycles；
- 当前有效差值 `Texture - global = -16 cycles`；
- RTX 5060 硬件目标差值为 `+38.133 cycles`；
- 因此当前混合配置上的候选补偿是 `38.133 - (-16) = 54.133 cycles`，取整数 54。

设置 `-gpgpu_tex_result_latency 54` 后，Texture 测量 kernel 为 5428 cycles，得到 `Texture - global = +38 cycles`，与硬件差值相差 0.133 cycle。设置 38 只能得到 `+22 cycles`，因此不能把硬件差值本身直接当作新增参数。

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
| Texture | 54 | 5428 | +38 | 同上 | 同上 |

Texture cache 当前按 128-byte line 向 L2 产生 4 个 sector read，因此 8 次 Texture 测量对应 32 个 L2 sector hit。硬件实验中 global 与 Texture 均新增 256 个 L2 read sector；这说明当前 Texture 请求粒度也需要在未来的 Blackwell 模型中单独检查。本实验按当前模型实际执行路径校准端到端差值，没有把请求粒度差异解释成硬件事实。

完整机器可读结果见 `texture_path_latency_parameter_validation_20260929.json`。

## 实现

新增配置：

```text
-gpgpu_tex_result_latency <core cycles>
```

语义是：L1T hit 或 miss return 已经在 Texture cache 中成为 ready result 后，到它进入原有 LSU result FIFO 之前，增加一个固定、可流水的延迟。延迟线每周期最多接收和输出一个结果，容量等于配置延迟；下游阻塞会通过有限容量反压到 Texture cache。

值为 0 时执行原来的直接 `fragment -> result FIFO` 分支。现有配置不写该选项，默认值为 0，所以默认时序不变。候选值 54 只记录在实验结果中，没有写入 `SM75_RTX2060/gpgpusim.config`。

这个参数只修正 Texture 返回路径，不改变 Texture 对 ROP 队列的历史 bypass，也不建立公共 L2 tag/data pipeline。因此它是可逆的差分实验旋钮，不是完整的现代 L1TEX→L2 架构修正。

## 风险评审

本修改按 `heavy_l2_l3`、L2 timing/config change 处理。

- 默认风险：低。参数默认 0，走原分支，现有配置和默认行为不变。
- 启用风险：中。非零值会改变 Texture load 的完成周期、相关 scoreboard 解除时间和整体仿真周期。
- 校准范围：54 只适用于“当前 SM75 配置 + 当前实现 + RTX 5060 硬件差值”这一混合实验状态。公共 L2 或 ROP 参数变化后必须重新测量。
- L1 限制：参数同时作用于 L1T hit 和 miss return。RTX 5060 的 L1 hit 差值为约 +47.922 cycles，与 54 接近，但当前 standalone 多 kernel 探针无法保持跨 kernel 的 private L1 residency，因此没有完成 Simulator L1-hit 差分校准。
- 架构限制：实验没有证明 Blackwell 的内部 TEX/LSU 连线，也没有接受当前 Texture 4-sector 请求粒度。它只校准可观察的路径差值。

评审结论是保留默认 0 的参数实现和候选 54 的实验记录；在专门的 Blackwell 配置、公共 L2 延迟和 Texture 请求粒度完成校准前，不修改默认 RTX 2060 配置。

## 验证与复现

已通过：

- 完整 release build；
- `tests/texture_result_latency/run.sh`，覆盖 latency 0、38-cycle 可见性、每周期一个结果和有限容量反压；
- 8 组 global/Texture L2-hit 差分实验；
- 参数 38 与 54 的端到端复测；
- `git diff --check` 和 JSON/Python 语法检查。

复现命令：

```bash
./doc/texture_simulator_probe_20260928/run.sh \
  --output doc/texture_path_latency_parameter_validation_20260929.json
```

若当前工作区没有默认的 RTcore 环境 JSON，可通过 `--rtcore-env-json PATH` 指定。探针源文件和运行器位于 `doc/texture_simulator_probe_20260928/`。
