# RTL 计算校准后的压力与 PMU 检查 · 2026-09-23

## 实验边界

本轮固定 `rtl_compute_v1`，没有改变计算单元数量。独立工作树：
`graphics/tmp/worktrees/rtl-calibration/vulkan-sim`，分支 `codex/rtl-calibration-20260923`。
单 SM、2 samples；Simple Test/One Weekend使用shader18、16 bounce上限，
Sponza使用shader0、1 bounce以覆盖真实三角形求交；不同shader不是等量工作比较。Node 1套50/18、3份共享credit，Primitive 1套63/65，
Instance 1套38/39，Node Frontier 3/1。保留当前 Simulator 调度（fewest_remaining）及其他资源配置。
每次运行使用独立Mesa shader输出目录，避免与主分支性能任务相互覆盖。
三个场景各用8×4、16×8、32×16，实际RequestControl峰值用于确认压力，而非仅以分辨率命名。
每点一次完整仿真；本轮是瓶颈筛查，不是跨单元数量的因果加速比实验。

## PMU 修复和验证

- 原 kernel-limit `_Exit` 跳过 atexit，导致PMU最终汇总缺失。现在两个提前退出入口显式输出PMU及已有计算/Private139细分计数，保留原退出方式。
- Node PMU 原先按3个执行槽+3个结果槽计容量6；校准配置实际共享3份credit。现按实际credit统计，包含pending输入预约、执行和等待提交的结果。
- PMU开/关同构建8×4对照：48474周期、图像一致；有序completion入口记录另存qualification.json。
- 完整release构建、driver容量与背压测试通过。所有成功点须检查PMU守恒、Private读写配对、队列清空。
- 最初缺少汇总、只有粗归因、共享shader目录和中断记录单独保留，不计入正式矩阵。

## 压力矩阵

Node列为共享credit占用；Primitive/Instance列为执行资源占用，均不等同于纯ALU有效计算率。

| 场景 | 分辨率 | 模拟周期 | Request峰值 | Node credit占用 | Node credit满载周期占比 | Primitive占用 | Instance占用 | 平均Node发射间隔 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| One Weekend（混合计算） | 8x4 | 48,474 | 32 | 53.8% | 48.9% | 28.7% | 18.1% | 36.72拍 |
| One Weekend（混合计算） | 16x8 | 116,176 | 128 | 87.2% | 82.7% | 44.9% | 33.8% | 23.47拍 |
| One Weekend（混合计算） | 32x16 | 438,023 | 256 | 90.6% | 86.0% | 46.1% | 37.1% | 22.86拍 |
| Simple Test（miss/控制基线） | 8x4 | 9,005 | 32 | 14.7% | 13.2% | 0.0% | 0.0% | 125.12拍 |
| Simple Test（miss/控制基线） | 16x8 | 14,224 | 128 | 25.4% | 24.1% | 0.0% | 0.0% | 72.05拍 |
| Simple Test（miss/控制基线） | 32x16 | 35,118 | 256 | 31.2% | 29.4% | 0.0% | 0.0% | 58.82拍 |
| Sponza（shader0，单次反弹） | 8x4 | 75,476 | 32 | 61.7% | 55.7% | 24.5% | 3.6% | 29.71拍 |
| Sponza（shader0，单次反弹） | 16x8 | 205,055 | 128 | 84.4% | 80.0% | 33.0% | 5.0% | 21.74拍 |
| Sponza（shader0，单次反弹） | 32x16 | 727,234 | 256 | 93.0% | 89.4% | 35.0% | 5.5% | 19.71拍 |

平均Node间隔=Node service_cycles/issued，包含启动、等待和收尾；硬件单位的18拍II是理想输入充分时的间隔，二者口径不同。

## 输入背压与结果出口

以下均为计数器原值：blocked_pipeline 是逐候选检查次数，result_sink_backpressure 是结果尝试被拒次数，
不同请求可能同拍累加，**不能相加或除以总周期当作停顿比例**。

| 场景/分辨率 | Node输入受pipeline/credit限制 | Node结果sink反压 | Primitive输入受pipeline限制 | Instance输入受pipeline限制 | Complex操作队列容量反压 |
|---|---:|---:|---:|---:|---:|
| scene1-8x4 | 370,034 | 5,546 | 119,094 | 39,037 | 2,064 |
| scene1-16x8 | 5,222,378 | 26,205 | 450,192 | 155,873 | 13,549 |
| scene1-32x16 | 23,279,012 | 109,785 | 2,464,323 | 998,686 | 62,466 |
| scene17-8x4 | 5,799 | 96 | 0 | 0 | 0 |
| scene17-16x8 | 40,538 | 384 | 0 | 0 | 0 |
| scene17-32x16 | 283,532 | 1,536 | 0 | 0 | 0 |
| scene21-8x4 | 683,031 | 7,134 | 12,661 | 22,071 | 0 |
| scene21-16x8 | 8,980,602 | 27,707 | 71,198 | 106,414 | 0 |
| scene21-32x16 | 39,440,968 | 110,285 | 753,782 | 213,142 | 0 |

## 粗归因的已知问题

`PMU_ROOT`只分摊active zero-issue周期，不是总运行时间占比。Private139路径下，旧分类器仅看
`pending_private_response_count`：该值为0时，会把`ReservedWaitDataOrCommit`归到CACHE_MEMORY，
但此状态也可能正在等Private139输入预约、计算credit或producer commit。故CACHE_MEMORY不能直接解释为
DRAM带宽瓶颈。UNKNOWN也不能直接解释为功能fault；本轮保留原值并明确这个测量缺口。

| 场景/分辨率 | UNKNOWN占active零发射周期 | L2 data port利用率 | L2 reservation失败 |
|---|---:|---:|---:|
| scene1-8x4 | 8.0% | 0.4% | 0.0 |
| scene1-16x8 | 45.2% | 0.7% | 0.0 |
| scene1-32x16 | 51.5% | 0.8% | 0.0 |
| scene17-8x4 | 3.8% | 0.1% | 0.0 |
| scene17-16x8 | 1.9% | 0.2% | 0.0 |
| scene17-32x16 | 3.5% | 0.3% | 0.0 |
| scene21-8x4 | 18.7% | 0.1% | 0.0 |
| scene21-16x8 | 18.5% | 0.3% | 0.0 |
| scene21-32x16 | 18.5% | 0.3% | 0.0 |

旧 `BACKEND_ATTRIBUTION_FINAL` 的内存计数在本路径全零，未覆盖当前访问；不能据此声称没有内存请求或16个tag未用满。
L2端口低占用也只能排除该端口持续饱和，不能排除缓存miss延迟、请求前端限制或未正确建模的RTcore访存资源。

## 结果有效性与后续

逐点原始计数、图像hash、PMU守恒和队列排空见相邻JSON；原始日志在
`graphics/.build/rtl-pmu-pressure-20260923/scene*/stdout.log.gz`。

本profile尚未完整校准共享bridge、Private物理lane/优先级和Context128读接口。
特别是Node credit在Simulator现有Route sink接纳后释放，可能晚于RTL Route→bridge交接。
此外本profile是一条通用Node链的投影，RTL已存在root/child两条专用链，不能把“Simulator 1→2通用单元”直接当作“RTL新增一套”。
因此Node高占用首先定位到“Node计算与结果出口这条链”，不能直接等价为“Node算术单元数量不够”。

## 本轮判断与下一轮顺序

1. **优先检查Node链。** 最高档One Weekend/Sponza的Node credit占用分别为90.6%/93.0%；One Weekend有86.0%的观测周期三份credit全满。
2. **把计算与结果出口分开。** One Weekend每次Node的credit占用积分/issued为62.11拍，而配置计算延迟为50拍；结果sink反压计数为109,785。额外占用包含输入预约、恢复、结果等待，不能全部归给算术计算。
3. **Primitive、Instance暂不优先增配。** 在本轮负载中，其执行资源占用明显低于Node；这是本场景集的证据，不是所有工作负载的最优配置结论。Private bank冲突与计算输入容量检查次数是不同口径，不能直接相减或按比例估计增配收益。
4. **先补资源对应关系，再做Node数量对照。** 核对root/child专用链和credit释放边界，并补齐粗PMU对Private139输入/commit等待的分类；随后固定其余参数，对照Node数量变化，同时观察Primitive及结果出口是否成为新的限制。扩充Private bank或所有计算单元不作为本轮的直接结论。

9/9正式点通过；PMU开关对照通过。没有做单元数量变化，因此没有声称Node翻倍的实际加速比，也没有将PMU占用当作DC面积或频率结果。

## 文件与复现

代码提交：`bf001caa`（PMU观测修复），计算校准基线：`b5e55d80`。

- [机器可读结果](analysis.json)、[资格检查](qualification.json)、[构建与源码摘要](manifest.json)、[实验参数](plan.json)。
- `points/` 保存逐点环境、最终PMU原文和结果；`run_isolated.py`及shell脚本为本轮实际运行脚本快照。
- 脚本使用本工作区固定路径，原始证据根目录为 `/home/liuql/projects/graphics/.build/rtl-pmu-pressure-20260923/`。
  在该证据目录运行 `python3 analyze.py`、`python3 validate_results.py`、`python3 render_report.py` 可复核和重建表格。
- 没有进行Native差分或多次统计重复；成功是完整仿真和内部守恒/排空通过，不是所有场景功能签核。
