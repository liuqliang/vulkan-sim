# Texture 请求 L1TEX→L2 边界硬件探针（2026-09-28）

状态：硬件微基准已完成。本文是 Simulator 设计输入，不是架构接受，也没有改变当前默认时序语义。

## 问题与结论

本实验只回答 L1 与 L2 的边界问题：现代 NVIDIA GPU 上，L1TEX miss 后的 Texture 请求是否仍具有类似当前 Simulator 的特殊低延迟 L2 入口，使它相对普通 load 固定绕过约 160 cycles。

**在所测 RTX 5060（Blackwell、CC 12.0）上，没有观察到这种优势。** 对确认属于 L1TEX miss、L2 hit 的访问：

- 普通 `ld.global.ca` 依赖链为约 333.0 cycles/access；
- `tex1Dfetch` / `TLD` 依赖链为约 371.1 cycles/access；
- Texture 慢约 38.1 cycles，而不是快约 160 cycles；
- Nsight Compute 差分确认两者各自新增 256 个 L1TEX miss、256 个 L2 hit、0 个 L2 miss。

结果支持“普通 LSU 与 TEX 保留不同的 L1TEX 前后端开销，但 L1TEX miss 后进入共同的 L2 层级”。结果不支持把 Simulator 中 Texture 绕过 `rop_latency` 的历史实现解释为现代 NVIDIA GPU 的真实 L1→L2 快速通道。

## 不能从 CUDA 指南直接推出的结论

当前 CUDA 指南称 Texture/Surface memory 在当前支持的 GPU 上相对直接 load/store 不再有一般性能优势。这不能证明 TEX 硬件已经删除：图形采样、寻址、格式转换和过滤仍需要 TEX 单元。NVIDIA Nsight 的公开模型也仍分别列出 LSU 与 TEX 输入、TEX filter 和 TEX writeback。

此外，Simulator 的 Texture bypass 是 2010 年加入 GPGPU-Sim 的软件模型选择。原提交说明是为了提高相关性到 0.9592，并没有把它记录为 NVIDIA 的公开物理路径。因此，与其问“硬件后来是否删除了该路径”，更准确的问题是“现代硬件是否支持这个遗留模型假设”。本实验结果不支持该假设。

参考：

- [CUDA 当前 Texture/Surface 说明](https://docs.nvidia.com/cuda/archive/13.1.0/cuda-programming-guide/02-basics/writing-cuda-kernels.html)
- [NVIDIA Nsight Graphics L1TEX 简化模型](https://developer.nvidia.com/docs/drive/drive-os/7.0.3/public/nsight/nsight-graphics/AdvancedLearning/index.html)
- [GPGPU-Sim Texture bypass 原始提交](https://github.com/liuqliang/vulkan-sim/commit/826a0dc10ca939af1f2c24d0d2e63eb2b33cb731)

## 实验环境

- 远端：SSH alias `rtx5060`，主机 `qianliang-liu-desk`；
- GPU：NVIDIA GeForce RTX 5060，CC 12.0，30 SM；
- CUDA device property 报告 L2 为 25,165,824 bytes（24 MiB）；
- driver 615.71.09；
- 编译端 CUDA 13.1.115，原生 `sm_120` cubin；
- Nsight Compute 2026.3.0.0；
- profiling 使用 `--replay-mode application --cache-control all --clock-control none`；
- 正式实验开始时 GPU utilization 0%、显存占用 33 MiB；结束快照为 100%、P1，来自刚完成的长依赖链本身。

本机 RTX 4090 当时被其他任务持续满载，因此没有把受污染的本机结果纳入报告。

## 方法

### 依赖式 pointer chase

每个数组保存一个随机单环置换。一个线程执行严格的数据依赖访问：下一次地址由上一次读回值决定，硬件不能用并发 memory-level parallelism 隐藏单次访问延迟。每次计时前先完整遍历一轮，随后计时第二轮。

比较三条 SASS 路径：

| 源级访问 | 关键 SASS | 目的 |
|---|---|---|
| `ld.global.ca.u32` | `LDG.E.STRONG.SM` | 允许 L1TEX + L2 缓存的普通 load |
| `ld.global.cg.u32` | `LDG.E.STRONG.GPU` | 绕过 L1TEX，作为 L2-only 对照 |
| `tex1Dfetch<uint32_t>` | `TLD.LZ` | Texture 读取 |

末尾时间戳之前有依赖于最终 load 值的 `ISETP`，SASS 检查确认 `CS2R` 不能越过最终数据依赖。所有遍历最终 index 均回到 0，正确性检查通过。

工作集：

- 16 KiB：可驻留 L1TEX；
- 8 MiB：大于单 SM L1TEX、小于 24 MiB L2；
- 64 MiB：大于 L2，用作 DRAM 对照。

### L1 miss / L2 hit 计数确认

单线程依次处理 256 个独立、128-byte 对齐的 cache line：

1. 先以 `.cg` 读取目标，建立 L2 residency 且不在 L1TEX 分配；
2. full 版本随后执行 `.ca` 或 `TLD` probe；
3. setup-only 版本省略 probe；
4. 使用 full − setup 的 sector 差分隔离 probe；
5. 每个 NCU pass 前清 cache，但每个 kernel 在内部重新建立 L2-hot 初态。

## 结果

### 延迟曲线

表中是各独立运行的 median cycles/access；16 KiB、8 MiB 各 7 次，64 MiB 为 5 次。

| 工作集 | 普通 `.ca` | L2-only `.cg` | Texture `TLD` | Texture − `.ca` |
|---:|---:|---:|---:|---:|
| 16 KiB | 44.107 | 334.535 | 92.030 | +47.922 |
| 8 MiB | 332.995 | 333.748 | 371.128 | +38.133 |
| 64 MiB | 762.554 | 762.631 | 800.968 | +38.414 |

8 MiB 下 `.ca` 与绕过 L1 的 `.cg` 只相差约 0.75 cycles，说明该工作集的 `.ca` 访问基本处于 L1 miss/L2 hit 区间。Texture 相对普通路径在 L2 与 DRAM 两档都稳定多约 38 cycles，符合 TEX 专有前后端增加固定开销的解释。

16 KiB 下 `.ca` 为约 44 cycles，而 Texture 为约 92 cycles；Texture 在 L1 hit 情况下也没有更低延迟。

### Nsight Compute 差分

| Probe | 新增 LSU global-load L1 miss | 新增 TEX L1 miss | 新增 L2 read | 其中 L2 hit | 其中 L2 miss |
|---|---:|---:|---:|---:|---:|
| 普通 `.ca` | 256 | 0 | 256 | 256 | 0 |
| Texture `TLD` | 0 | 256 | 256 | 256 | 0 |

这组计数消除了“Texture 实际命中 L1，而普通访问落到 L2”的混杂因素。两条被比较的 probe 都是 L1TEX miss、L2 hit。

## 2026-09-29 L1-hit 独立重复验证

上表的 +47.922 cycles 来自原实验中一个进程内的 7 次重复，不是 2026-09-29 新做的 Simulator 实验。为避免把一个批次的结果当成模型常量，追加了目标卡多进程复测和 RTX 4090 跨 GPU 对照。

RTX 5060 复测使用原生 `sm_120` 的同一可执行文件，覆盖 8、16、32、64 KiB 四个 L1 工作集。每个工作集运行 18 个独立进程批次，每批 9 次，共每条路径 162 个样本；工作集运行顺序逐批轮转，并在奇数批反向。

| 工作集 | `.ca` median | Texture median | 18 个批中位数的 Texture − `.ca` |
|---:|---:|---:|---:|
| 8 KiB | 44.151855 | 92.059082 | 47.907227 |
| 16 KiB | 44.107178 | 92.029541 | 47.922363 |
| 32 KiB | 44.084839 | 92.014771 | 47.929932 |
| 64 KiB | 44.073669 | 92.007385 | 47.933716 |

每个工作集的 18 个批中位数极差为 0；单次 Texture 样本只有小于 0.012 cycles/access 的离散。16 KiB 新结果与原实验的 +47.922 完全一致。

新增 Nsight Compute 复核覆盖一次 warm traversal 和一次 timed traversal。16 KiB 包含 512 个不同的 32-byte sector：

| 路径 | L1TEX hit sector | L1TEX miss sector |
|---|---:|---:|
| `.ca` | 7680 | 512 |
| `.cg` | 0 | 8192 |
| Texture | 7680 | 512 |

`.ca` 与 Texture 都只有第一轮首次触及 512 个 sector 时 miss；计时的第二轮完整遍历均为 L1 hit。`.cg` 的 8192 次访问全部绕过 L1，构成对照。

同时尝试了 RTX 4090 对照，但该结果不纳入结论。实验后检查发现本机 GPU 上有两个持续驻留的计算进程，随后 8 秒监控中出现 70–84% SM 利用率和快速增长的显存占用；批次运行器又没有保存逐批利用率。即使采样数、执行顺序和 pointer ring 数量充足，也无法排除 L1TEX、L2、显存和调度竞争。原始约 +56.12-cycle 数据仅作为受污染记录保留，不能用于证明跨架构差异或校准 RTX 4090。

由此得到的有效结论只有：

1. RTX 5060 的约 +48-cycle L1-hit 差值已经得到多进程、多工作集和硬件计数复核，不是原批次的偶然波动；
2. 本轮实验没有建立跨 GPU 通用常量；+48 只能作为 RTX 5060 目标 profile 的校准值。其他 GPU 必须在受控空闲条件下单独测量。

机器可读汇总见 `texture_l1_hit_repeat_validation_20260929.json`。原始证据位于本机 `/home/liuql/projects/Graphics-Architecture/Experiments/Hardware-Calibration/RTX5060/rtx5060-texture-l1-repeat-20260929/`，RTX 5060 原始批次同时保存在远端 `/home/qianliang-liu/projects/graphics/.build/rtx5060-texture-l1-repeat-20260929/`。

## 对 Simulator 的含义

当前 Simulator 的行为来自以下代码结构：

- Texture 请求在 `memory_sub_partition::push()` 中直接进入 `m_icnt_L2_queue`；
- 所有非 Texture 请求先进入 `m_rop`，等待 `gpgpu_l2_rop_latency=160`；
- L2 hit 在一次 `cache_cycle()` 中立即生成 reply，没有单独的 L2 tag/data hit latency pipeline。

因此 Simulator 中约 5-cycle 的 Worker 可见 Texture reply 与普通请求约 166-cycle 的 reply，主要是 legacy `rop_latency` 分流造成的，不是两个都完整建模后的 L2 latency 差异。

本实验支持建立一个 default-off 的时序修正候选：

1. L1TEX miss 后，LSU 与 TEX 使用共同的 L2 ingress/lookup/return 基础延迟；
2. TEX 可以保留单独的前端、过滤和写回附加延迟；
3. 不再用 Texture bypass 一个施加于全部非 Texture 请求的 160-cycle 汇总队列来表达现代硬件；
4. `rop_latency` 本身应拆分为明确的 crossbar、L2 queue、tag/data 和返回延迟，而不是直接把实测约 333 cycles 填成一个常量；实测值包含完整依赖链和指令前后端开销。

在候选模型获得架构评审并完成回归前，当前基线仍保留原时序。如果并行窗口要求与当前基线逐周期等价，Texture 仍会限制当前实现的 lookahead；若使用经评审的新时序候选，则没有硬件证据要求保留这个约 5-cycle 特例。

## 证据与复现

本地证据目录：

`/home/liuql/projects/Graphics-Architecture/Experiments/Hardware-Calibration/RTX5060/rtx5060-texture-l2-boundary-20260928/`

远端证据目录：

`/home/qianliang-liu/projects/graphics/.build/rtx5060-texture-l2-boundary-20260928/`

主要文件：

- `boundary_probe.cu`：微基准源码；
- `boundary_probe`：原生 `sm_120` 可执行文件；
- `boundary_probe.sass`：完整反汇编；
- `chase.jsonl`：全部依赖链原始结果；
- `ncu-{ca,tex}-{0,1}.csv`：setup/full NCU 原始数据；
- `summary.json`：汇总与 full − setup 差分；
- `remote-evidence.tar.gz`：远端证据归档。

关键 SHA256：

| 文件 | SHA256 |
|---|---|
| `boundary_probe.cu` | `614efc7d936989a95fdba8614b1248b210a44a6a0f882b0b7b6a59f3fe0d480c` |
| `boundary_probe` | `e7286e4b8410b49b7a83afde5c869682bc7cdcbdeceea663d9f83baa3090af2e` |
| `boundary_probe.sass` | `597fa757c57312da6389cc55e8dc020934a69fce7e5653d9d21f7ba4e1413089` |
| `chase.jsonl` | `ce97dbbc8c5505300a107cc4e6920aa56b0bfef5bd4f153255a648a811b26a0a` |
| `summary.json` | `1acc298fc74507a9cc731dfd70a308588087bdbe2200a15f03043929d66cfaff` |
| `remote-evidence.tar.gz` | `d552931193152d723efa0fb61b1dd6dbf436ee933f2790c768a4321fd59c3d8c` |

最小复现命令：

```bash
./boundary_probe chase 2097152 7

metrics=l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_hit.sum,\
l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_miss.sum,\
l1tex__t_sectors_pipe_tex_mem_texture_op_ld_lookup_hit.sum,\
l1tex__t_sectors_pipe_tex_mem_texture_op_ld_lookup_miss.sum,\
lts__t_sectors_srcunit_tex_op_read.sum,\
lts__t_sectors_srcunit_tex_op_read_lookup_hit.sum,\
lts__t_sectors_srcunit_tex_op_read_lookup_miss.sum

ncu --replay-mode application --cache-control all --clock-control none \
  --metrics "$metrics" \
  ./boundary_probe probe ca 0 256
ncu --replay-mode application --cache-control all --clock-control none \
  --metrics "$metrics" \
  ./boundary_probe probe ca 1 256

ncu --replay-mode application --cache-control all --clock-control none \
  --metrics "$metrics" \
  ./boundary_probe probe tex 0 256
ncu --replay-mode application --cache-control all --clock-control none \
  --metrics "$metrics" \
  ./boundary_probe probe tex 1 256
```

实验只能证明所测 Blackwell GPU、工具链和访问形式下的可观察行为，不能唯一识别内部物理连线、队列数量或仲裁实现。它足以否定“Texture 在现代硬件 L1→L2 边界具有约 160-cycle 固定优势”这一强假设。
