# S6 独立净收益验证（2026-09-27）

状态：正确性通过；未观察到性能收益，不应用该候选。

## 对照边界

本轮的 A 侧是当前优化后的 Vulkan-Sim `origin/main`：
`ae7b66271b633f95665eb21eec28b7c02a818f22`。Graphics `main`
`c76021248ce5a546879d506caea8b5d53dd66996` 的 submodule 也指向该提交。
没有使用老旧的 `baseline/pristine-v2` `a3056d18`。

B 侧从 `ae7b6627` 新建独立 worktree 和分支
`codex/simulator-s6-isolated-20260927`，提交为 `c486a24a`。相对 A 侧只改：

- `src/cuda-sim/rtcore_host_completion_candidate.h`
- `src/cuda-sim/vulkan_ray_tracing.cc`
- `src/gpgpu-sim/shader.cc`

它只包含 S6 完成资格索引、状态转换刷新、未就绪查询剪枝和验证 oracle，
不含 S8/S9 的计数、occupancy 或活动判断修改。候选由
`VULKAN_SIM_HOST_COMPLETION_CANDIDATE=1` 显式开启，默认关闭。

冻结 S6 ELF SHA256 为
`73fd09ac25dbed4a6d9d8ee29da4f81f05611de3ea8bdf525d26173d6030166e`；
A 侧 ELF SHA256 为
`ba4d9352151fa6789cdec49fde13a4074571ce5c2ca6ac837cd187f0301099cd`。
每次运行均独立复制并从 `/proc` 校验实际映射的 ELF，且运行后重验哈希。

## 正确性

LumiBench scene 1、shader 18、32×16、2 samples：

| 后端 | 模拟周期 | 剪去查询数 | 结果 |
| --- | ---: | ---: | --- |
| SRAM / 1 SM | 233238 | 302910 | oracle、图像、159232 条边界事件、统计及资源守恒一致 |
| Shared / 1 SM | 367744 | 642209 | oracle、图像、45056 条边界事件、统计及资源守恒一致 |

两者图像 SHA256 均为
`04c521b4fb79611ed23c51a8c47664bf47d61bdbbf4ab710a270c8c3a455bf80`，
最终 `quiescent=1`、`lifecycle_conserved=1`，无 affinity 违规。

## 严格耗时配对

SRAM / 1 SM 上计划收集 4 个合格 AB/BA 配对。每个配对先选最空闲物理核，
A/B 使用同一逻辑 CPU；预检负载必须小于 10%，运行期间 SMT sibling 均值必须
小于 6%。profile、oracle 和 perf 均关闭，因此这里测的是完整 benchmark wall/user
耗时，不是动态指令计数。

12 次尝试中得到 3 个合格配对，7 个因运行期干扰剔除，2 个因预检负载超标未启动。
所有实际运行的 A/B 功能签名一致。合格结果为：

| 配对 | wall 变化（正数表示加速） | user 变化 |
| --- | ---: | ---: |
| AB | -1.775% | -2.251% |
| BA | -1.895% | -2.191% |
| AB | -4.167% | -4.560% |
| 均值 | **-2.612%** | **-3.001%** |

三组 wall 变化的 95% 小样本 t 区间为 `[-5.960%, +0.736%]`，user 为
`[-6.357%, +0.356%]`。因为没有集齐预注册的 4 组，且区间仍跨零，不能声称
统计上证明了退化；但三个合格配对全部变慢，也没有任何可用于接受优化的正收益证据。

## 决定

S6 在当前优化后的 main 和这个 workload 上不具备应用资格。删除未就绪查询带来的
工作减少没有转化为端到端收益，当前索引维护和查找方案不继续扩大，不合入 main，
默认路径不变。这个结论针对本候选和本 workload，不外推为所有事件化完成调度都无效。

原始汇总见
[isolated-s6-pairs.json](host_s6_isolated_validation_20260927/isolated-s6-pairs.json)。
SRAM/Shared 的运行命令和结果也保存在同一证据目录；完整 stdout/stderr 和被剔除样本
保留在 worktree 的 `tmp/host-pending-validation-20260927/`。
