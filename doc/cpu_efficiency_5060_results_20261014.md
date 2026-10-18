# 5060主机：多SM共用Worker的CPU效率复测结果

实验于2026-10-13 17:39:13（UTC+8）完成，2026-10-14独立复核。
36次正式计时、9次WKND资格和7次atomic资格全部通过同模型检查；两项候选在两种
Worker配置下均未通过预先登记的CPU效率或稳定墙钟收益门槛。生产源和默认配置未改变。
本次复测完成，保留候选冻结库，不应用候选，也不自动恢复此前暂停的Robot实验。

## 场景、基线与资源

WKND scene1/shader18，32×16、2spp、8个模拟SM，Context480＋Private139，
detailed memory、power=0、H100；replay events和已确认的DRAM quiet保持启用。
主机为RTX5060服务器的i5-14600KF；这里测量的是CPU上执行仿真器的耗时。
SM Worker为2或4，每个Worker分别承载4或2个SM，另外有1个ICNT/L2/DRAM coordinator，
模拟执行线程总数分别为3或5，符合最多6个且包含coordinator的用户限制。

统一affinity=0,2,4,6,8,10，即六个P-core各一个logical CPU；CPUQuota=600%，
MemoryMax=24GiB、MemorySwapMax=0。辅助线程也受同一CPU集合和quota限制。
每轮开始前检查P-core及其SMT sibling；18份背景负载采样全部合格，六个物理核busy总和
的均值最高2.34%，单核与其sibling的busy之和最高11%。这些是轮前采样，不是全程负载归因。

三臂均使用冻结e419候选库，主要基线为同一库的两个gate都off；lane和frames分别单独on。
当前3e3a库只用于建立新8SM oracle与兼容资格。每Worker配置执行三臂的全部六种排列，
Worker配置顺序逐轮交替；正式计时关闭所有内部Profiler、检查与调用interpose。
计时包括renderer及其子进程；累计CPU为user＋system，墙钟是该次程序启动到退出的耗时。

## 正式结果

收益先在同轮逐对计算，再取六对中位数；正数表示减少，负数表示增加。

| SM Worker | 每Worker SM | 候选 | CPU减少中位 | 墙钟减少中位 | CPU正向对数 | 墙钟正向对数 | 最差墙钟退化 |
|---:|---:|---|---:|---:|---:|---:|---:|
| 2 | 4 | lane观察消除 | 0.879% | 0.879% | 5/6 | 5/6 | 3.421% |
| 2 | 4 | 按需工作栈帧 | 3.013% | 3.079% | 4/6 | 4/6 | 1.403% |
| 4 | 2 | lane观察消除 | -1.060% | -1.091% | 2/6 | 2/6 | 2.234% |
| 4 | 2 | 按需工作栈帧 | 1.606% | 1.533% | 3/6 | 3/6 | 3.332% |

预设CPU效率条件是CPU中位减少至少5%、至少5/6对CPU减少、墙钟退化中位不超过3%、
至少5/6对墙钟退化不超过5%。四组均未达到CPU收益条件；frames还未达到正向对数条件。
另外的旧墙钟标准要求中位减少至少3%且至少5/6对改善，四组也均未通过。
不删除负样本，不因第六轮frames达到约8.4%／8.7%墙钟收益而只报告该轮。

逐轮原始收益如下，每格为CPU减少%／墙钟减少%：

| 轮次 | 2W lane | 2W frames | 4W lane | 4W frames |
|---:|---:|---:|---:|---:|
| 1 | 0.254 / 0.418 | 2.097 / 2.256 | -1.254 / -1.159 | -2.083 / -2.058 |
| 2 | 0.352 / 0.177 | -1.383 / -1.403 | -2.090 / -2.234 | -3.106 / -3.332 |
| 3 | -3.555 / -3.421 | 3.929 / 3.901 | 2.516 / 2.578 | 3.866 / 3.824 |
| 4 | 1.406 / 1.376 | 4.681 / 4.451 | -1.004 / -1.103 | 5.809 / 5.757 |
| 5 | 3.194 / 3.071 | -0.914 / -1.032 | -1.116 / -1.078 | -0.653 / -0.759 |
| 6 | 1.463 / 1.340 | 8.556 / 8.359 | 1.336 / 1.293 | 8.701 / 8.727 |

各臂耗时中位数供理解规模；不能用这些独立中位数相除来复算配对收益。

| SM Worker | 臂 | 墙钟中位(s) | CPU中位(s) |
|---:|---|---:|---:|
| 2 | off | 55.956 | 109.859 |
| 2 | lane | 55.848 | 109.563 |
| 2 | frames | 55.095 | 108.031 |
| 4 | off | 54.568 | 110.590 |
| 4 | lane | 54.770 | 110.937 |
| 4 | frames | 54.296 | 109.904 |

## 功能与冻结证据

主agent从保存的raw stdout、events、图像和PTX source统计独立重建全部52份signature，
核对远端重算的shader hash与106项冻结输入hash，并重新计算六轮配对及接受条件。
所有运行退出0，无timeout、affinity越界、Worker顺序／instruction context／ICNT descriptor
或RT LSU pending错误。正式样本全部使用选定e419库，未混入当前库或其他库。

全部45份WKND运行（9资格＋36正式）与当前库1W/H1新oracle精确一致：50517cycles、
493056instructions、8owner×398PMU＋node_last_cycle、22个PTX/PTXINFO文件、
389条source统计且每条9列、完整ICNT摘要、图像、mailbox及实际资源排空。
图像SHA256为04c521b4fb79611ed23c51a8c47664bf47d61bdbbf4ab710a270c8c3a455bf80。
7份atomic的counter16、ticket permutation/digest、周期／指令／ICNT精确一致；
H100 completion fence为1，H1为0。后台service已退出且无本实验进程残留。

## 历史结果与结论边界

原lane实验在本地EPYC、Robot64×64/4spp、16SM/16W/H100上得到CPU减少14.84%、
墙钟减少0.71%，CPU6/6正向而墙钟3/6；这次是另一CPU与WKND8SM模型，不能直接把
差值解释为仅由Worker数变化导致，也没有重新否定原Robot的CPU节省证据。

原frames在WKND16SM/1W/H1上得到CPU减少5.97%、墙钟减少6.47%，6/6正向；
16W/H100主要对照为CPU-1.14%、墙钟-1.51%。原主要基线是独立冻结prior旧库，
本次主要基线是同一e419库off，两轮对照定义也不同，不作百分比等价解释。

本轮说明在已验证的WKND8SM、2/4SM-Worker配置下没有足够稳定的接受收益。
没有内部关键路径Profiler，因此不将波动归因于特定Worker、coordinator、系统调用或主机干扰。
后续若要验证Robot的大CPU收益，应另选满足geometry内存需求且资源稳定的环境；
本次状态检查不启动额外实验。另一storage、Perfect memory及同步语义资格不扩大。

原始证据在workspace-root `tmp/cpu-efficiency-5060-20261013/final-20261014/`，
远端目录 `/home/qianliang-liu/projects/graphics/.build/cem13/`。
本地保存两份带SHA256的最终证据归档及可重复的`audit_final.py`。
完整36条性能记录、配对、hash、资源与资格汇总见
[结构化结果](cpu_efficiency_5060_results_20261014.json)；计划见
[实验文档](cpu_efficiency_5060_experiment_20261013.md)。
