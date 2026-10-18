# RTcore active/due replay 组件级推进实验

状态：已完成；保留 observation-only shadow；所有行为候选因端到端收益不足撤回。

日期：2026-10-03

## 1. 问题与结论

调用级空闲省略已经证明大量 replay 调用在功能上可以跳过，但调用本身很轻。本实验继续把
Private139、Node core、result-commit/address 等固定顺序组件拆开，分别判断本周期是否存在
ready 或 due 工作，并只在 shadow 证明不会漏推进后试验 default-off 行为 gate。

在当前 WKND 资格负载上，组件级空周期门控没有可应用的收益。Node core gate 省略 75.93%
的调用，但独立中位数只缩短 1.36%；result/address gate 在 O(1) 查询后仍只缩短 1.05%；
Private139 安全可跳比例只有 28.79%，按 P0 成本折算的理论上限已经低于 3%。因此行为代码全部
撤回，只保留 default-off shadow 作为后续 active-path 优化的观测工具。

这说明下一步不能再以“少调用一次轻量 service 函数”为目标。后续应优化真正有 work 的
active path，例如 address preparation、result apply 和请求状态的数据结构；Robot 64×64×4
用于检查更大负载下 active work 的形态。

## 2. 基线、范围与资格门槛

基线为 Vulkan-Sim 提交 `e8fcd5e9`。资格负载为 RayTracer WKND scene 1、shader 18、
32×16、2 samples、16 SM、16 Worker、H=100；H=1 用于窗口无关性差分。

行为候选预设门槛：

- cycles、instructions、PPM SHA-256 完全一致；
- ICNT record/stream/content digest 完全一致；
- 性能资格通过后继续检查 L2/DRAM、PMU 和同址 atomic；
- 六组反向交错 A/B 至少 5/6 为正；
- 独立中位数 wall 缩短至少 3%。

性能不合格的候选提前停止后续 PMU/atomic 扩展验证并撤回。所有 shadow 都是 Simulator
调度/观测元数据，不改变 RT ISA/ABI、包字段、Node/Private139 时序容量、L1/L2/ICNT/DRAM
或 atomic 语义，且默认关闭。

## 3. P0：成本归因

H=100 window-aware profiler 中，RT unit 占 shader stage 估算 CPU 的 24.48%；其中 replay
advance 占 77.14%，replay consume 占 16.98%。

| 组件状态 | 估算 CPU | 占 replay advance |
| --- | ---: | ---: |
| Node progressed | 2.959 s | 26.54% |
| Node no-progress | 2.484 s | 22.28% |
| Private139 progressed | 1.791 s | 16.06% |
| Private139 no-progress | 0.683 s | 6.13% |
| Primitive progressed + no-progress | 0.675 s | 6.05% |
| Complex progressed + no-progress | 0.547 s | 4.90% |
| Instance progressed + no-progress | 0.286 s | 2.56% |
| boundary/recovery | 0.276 s | 2.47% |

Node 完整路径的估算 5.443 秒中，result-commit 子阶段为 3.776 秒、Node core service 为
0.970 秒、日志判断为 0.464 秒。行为实验说明这些采样估算不能直接解释为可消除的端到端
wall 时间，尤其是 no-progress 调用已有内部 fast path。

## 4. P1：组件 shadow

启用 `VULKAN_SIM_RTCORE_V05_NODE_COMPONENT_FRONTIER_SHADOW=1` 后，shadow 在完整服务前
预测各组件是否需要执行，完整路径仍照常运行，再比较实际进展。

### 4.1 Node 复合边界

最初只观察 Node pipeline、ready target 和 ready result commit 时出现 448 次 false skip。
详细诊断证明它们全部来自同一函数内的 Private139 address-prefetch。加入 address-work 后：

- calls：361,357
- predicted composite skip：194,686（53.87%）
- actual progress：90,518
- false skip：0
- maximum skip interval：773 cycles

这证明原函数包含两个独立组件：Node core，以及 result-commit/address。

### 4.2 Node core

只比较 Node issue/capture/commit：

- predicted core skip：274,370（75.93%）
- actual core progress：41,101
- false core skip：0
- false core wake：45,886

行为候选保持 H=100/H=1 的 44,677 cycles、493,056 instructions、PPM SHA
`04c521b4fb79611ed23c51a8c47664bf47d61bdbbf4ab710a270c8c3a455bf80` 和 ICNT digest
`0x629f96f70e9ac51d` / content digest `0xf6dfce5cdea4b445`。

| Pair | Shadow (s) | Gate (s) | 改善 |
| ---: | ---: | ---: | ---: |
| 1 | 9.1492 | 9.1243 | +0.27% |
| 2 | 9.3182 | 9.2823 | +0.38% |
| 3 | 8.9158 | 9.1017 | -2.08% |
| 4 | 9.1932 | 8.8786 | +3.42% |
| 5 | 8.6268 | 8.6081 | +0.22% |
| 6 | 9.0780 | 8.7168 | +3.98% |

5/6 为正，但成对改善中位数仅 0.33%，独立中位数缩短 1.36%，未达到 3%。行为 gate 已撤回。

### 4.3 result-commit/address

预测在 Node core 执行之后进行，以包含同周期新生成的 commit/address work：

- calls：361,357
- predicted skip：209,854（58.07%）
- actual result progress：83,463
- actual address progress：63,038
- false result skip：0
- false result wake：68,040

以 RequestControl mutation epoch 和 ready-entry cache 构造的 O(1) 查询与完整 256-entry oracle
比较 361,357 次，disagreement、false skip、false wake 均为 0。

生产形态关闭 shadow、只使用 O(1) 查询后的结果：

| Pair | Base (s) | O(1) gate (s) | 改善 |
| ---: | ---: | ---: | ---: |
| 1 | 7.6931 | 7.5893 | +1.35% |
| 2 | 7.5967 | 7.6195 | -0.30% |
| 3 | 7.5606 | 7.6226 | -0.82% |
| 4 | 7.8421 | 7.4239 | +5.33% |
| 5 | 7.6825 | 7.6801 | +0.03% |
| 6 | 7.6877 | 7.5494 | +1.80% |

只有 4/6 为正，成对改善中位数 0.69%，独立中位数缩短 1.05%。候选保持 H=100/H=1 精确，
但性能不合格，行为 gate 和 idle fast-forward 均已撤回。

### 4.4 Private139

producer-maintained active/due queues 给出的 O(1) frontier 结果：

- calls：361,357
- predicted skip：104,045（28.79%）
- actual progress：50,105
- false skip：0
- false wake：207,207

P0 的 Private139 no-progress 成本为 0.683 秒。即使把安全 skip 都按等成本计算，可消除上限约
0.228 秒，约占当前 7.8 秒 wall 的 2.9%，尚未扣除必须保留的 atomic cycle accounting。
该候选在写行为代码前即因上限低于 3% 停止。

## 5. 最终保留内容与回归

代码只保留 default-off observation shadow：

- 每 owner 的 Node frontier 与 core/composite 预测统计；
- result/address full-scan oracle 与 cached-ready O(1) differential；
- Private139 active/due 预测统计；
- false-skip 来源细分和连续可跳区间。

最终 default-off H=100 回归：

- cycles：44,677
- instructions：493,056
- PPM SHA-256：`04c521b4fb79611ed23c51a8c47664bf47d61bdbbf4ab710a270c8c3a455bf80`
- ICNT records：117,328
- ICNT digest：`0x629f96f70e9ac51d`
- ICNT content digest：`0xf6dfce5cdea4b445`

`active-due-p1-node-shadow-r4` 曾在仿真完成后的 PPM 转换阶段因根分区满而报 `ENOSPC`；
后续 build/runtime 临时目录固定到
`/home/liuql/projects/graphics-simulator-acceleration/tmp`，完整运行正常退出。

## 6. 下一步

组件级 idle gate 到此收尾。下一轮先在无行为改动的 profile 中按 active work 数量归一化
`result_address` 和 `result_apply`，定位实际容器遍历、排序、复制或日志成本，再选择数据
结构优化。候选通过 WKND 后，再用 Robot 64×64×4 检查更高 active density 和 owner 长尾。
