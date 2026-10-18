# Static owner multiplex：Robot 64×64×4 扩展验证

状态：首组完成；8W wall 退化 20.95%，按停止规则不运行第二组。

日期：2026-10-03

## 1. 目的

WKND 32×16、2 spp 上，8 Worker static owner multiplex 相对 16 Worker baseline 的六组独立
wall 中位数缩短 7.90%。本实验检查该收益在 Robot scene 10、shader 0、64×64、4 spp 下是否
仍存在。Robot 的 owner calls 最忙/最闲历史比值约为 2.22×，因此它同时检验固定
`{w,w+8}` 映射在 owner 长尾下是否会抵消减少宿主线程争用的收益。

本实验不用于把候选提升为默认路径。候选继续由
`VULKAN_SIM_HOST_MULTI_SM_OWNER_QUEUE_CANDIDATE=static` 显式开启，且仍是未接受的 Simulator
review candidate。

## 2. 固定配置

- 当前 retained stack：target preflight、address/owner indexes、sparse visible nominee；
- 16 SM，causal window H=100，统一 Texture 路径；
- baseline 为 16 Worker；candidate 为 8 Worker，静态映射 `owner_rank % 8`；
- CPU 136–159，profile-off；
- Robot scene 10、shader 0、64×64、4 spp；
- 使用与 2026-09-30 Robot 实验相同的 stdout sink，避免 Legacy Simulator 的 GB 级格式化输出
  成为 wall 主因；两种模式使用完全相同的 sink；
- 比较端到端 launcher wall、PPM SHA-256、退出状态、child user/system CPU 和 peak RSS。

stdout sink 会丢弃 GPGPU-Sim 普通 stdout，因此本轮不能用 stdout 中的 modeled cycle/ICNT/PMU
汇总替代此前 WKND、atomic 和 PMU 精确资格。该限制对 baseline/candidate 对称；功能结果以 PPM
为扩展 oracle。

## 3. 分阶段判定

先运行一组 `16W → 8W`。由于单次历史 wall 约 22 分钟，一组结果只判断方向，不构成正式性能
分布：

1. 任一退出失败或 PPM 不一致，立即停止并撤回 Robot 资格；
2. 若首组绝对差小于 3%，记为 inconclusive，不用它改变 WKND 的保留结论；
3. 若首组差异至少 3%，再运行反向 `8W → 16W`，排除时间漂移；
4. 两组都正向且两侧独立中位数至少缩短 3%，可把“Robot 上方向一致”写入候选证据，但仍不
   支持默认启用；默认路径仍需要更多重复与架构审查。

动态 owner 接管不在本实验范围内。Phase A 已证明它相对 static 的估计增量不足 3%，本轮不因
Robot owner 不均衡而未经新上限证据恢复该实现。

## 4. 首组结果

| metric | 16W baseline | 8W static | 8W 相对变化 |
| --- | ---: | ---: | ---: |
| end-to-end wall | 938.0107 s | 1,134.5246 s | **+20.95%** |
| child user CPU | 5,383.2567 s | 4,646.0400 s | -13.69% |
| child system CPU | 143.2784 s | 80.4459 s | -43.85% |
| child user + system CPU | 5,526.5351 s | 4,726.4860 s | -14.48% |
| peak RSS | 37.87 GiB | 37.87 GiB | 约 0% |

两轮都正常退出，PPM SHA-256 都为
`190962c961775a60b8df36b92dc340562cfcff005c1200b4e09410c65cd9262f`，与 2026-09-30
Robot oracle 一致。CPU 136–159 上两轮都存在一个约 34% 的既有 podman 线程；它在 baseline
启动前已经存在并贯穿 candidate，未发现只污染其中一轮的高负载任务。

8W 少消耗约 800.05 CPU-seconds，却多用 196.51 wall-seconds。它确实降低了宿主线程的调度、
system 和 cache 争用，但 Robot 的 owner 长尾使固定 `{w,w+8}` 配对失去过多并行度。峰值内存
没有变化，排除容量或 swap 作为退化原因。

## 5. 决策

首组绝对差已经超过 3% 且方向为负，按预先规则停止第二组约 30 分钟的反向长测。8W static
不具备跨 workload 的默认资格，也不再作为后续性能基线；它只保留为显式、default-off 的小负载
实验配置和后续调度研究基础。

WKND 的 6/6 正向与 Robot 的明显回退共同说明，单一固定 Worker 数不可作为全局方案。下一步应在
Robot 16W 上重新做 observation-only owner duration profile，量化以下方案的独立上限：

1. 保持足够 Worker，仅改善 owner 到 Worker 的负载感知静态分组；
2. 只在长尾阶段减少或重映射 Worker；
3. dynamic takeover 相对最优 static 分组的额外收益是否重新超过 3%，并把跨核状态迁移成本计入
   行为 A/B。

在得到 Robot 上限证据前，不恢复 dynamic 原子领取，也不新增自动 workload heuristic。
