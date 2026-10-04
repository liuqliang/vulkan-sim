# 修正并发基线后的 Node prepare / wakeup 重跑

状态：实验完成，三个性能候选未达保留门槛，撤回候选；保留并发安全修复。
用户要求重新运行此前实验并继续优化分析。
起点：08dfcef7，包含8448d088的boundary evidence owner修正；旧候选仍撤回。
过程heavy_l2_l3：L3并发收尾与L2 host缓存/依赖候选。范围仅Simulator M/V/O，
不改硬件功能、延迟、资源、PMU含义、架构默认或RTcore design/common。

## 执行和停止规则

1. 先将Worker中丢弃返回值的owner-sharded erase(iterator)改为已有key erase，
   避免为了计算全局后继读取其他owner。保持通用迭代器语义、size记账及owner生命周期。
   用真实容器并发定向测试和baseline WKND验证；该修复同时施加于全部实验臂。
2. 恢复归档R2 patch到这个基线上，默认off；不继续用旧的预编译candidate库。
   原始off路径及既有三项优化保持不变。保存源码/二进制hash和完整配置。
3. O0/O3/ASan+UBSan directed；combined shadow；H1/1W、PMU、detailed atomic。
   WKND应保持44677 cycles、493056 instructions、117328条完整ICNT及原PPM。
4. 六组WKND四臂base/prepare/wakeup/both，奇偶组反向，全部profiler off。
   至少5/6正向、独立中位wall缩短≥3%才获得小场景保留资格。
5. Robot64×64/4spp/16SM/16W/H100/Context480+Private139正式重跑：
   至少完成新base及both成对筛查，修复此前没有有效候选完成时间的证据缺口。
   若WKND有其他合格候选，优先测最优候选；有≥3%正向信号则反向重复确认。
   WKND不合格时Robot单对仅作为场景敏感性筛查；若Robot独立显示≥3%，
   补反向一对确认，仅允许明确的Robot适用范围，不宣称通用收益。
6. 依据本轮局部CPU/尝试次数与端到端结果，说明剩余advance/commit成本在哪里。
   无稳定收益则恢复当前修正基线并归档结果；不把减少调用数当作已加速。
   如有新一轮局部实现依据，先在本文记录假设和有界验证，不无穷细调。

## 运行隔离与风险

所有仿真实验串行，避免竞争同一Mesa shader输出及相互影响计时。
CPU136–159共24逻辑核，进程树每0.5s约束affinity；build≤16 jobs。
检查cpu.max委派，若root-owned max则记录硬quota不可设，不声称严格CPU隔离。
正式计时不加载tree guard、owner guard、perf或host profiler；Robot保留两臂相同stdout sink。
每轮保存主机负载与命令/PPM/退出状态。长任务若停滞先诊断，失败样本不参与speedup。

候选风险沿用原文：slot复用、动态合法性、同周期释放、PMU/仲裁不变、依赖指针寿命。
历史EVT-3353 offset缺失另行记录，不改写历史事件。
原始数据：`../tmp/replay-wakeup-rerun-20261004/`。

## 基线收尾

七处Worker callsite改用已有key删除：child release/unwind、recursive suspend/restore、
preissue rollback、memory outstanding release、completion packet release。
真实sharded容器的双线程erase probe：旧iterator路径Helgrind退出87，key路径零错误，
结束size=0且两个shard均空。通用erase(iterator)行为未改，增加使用边界注释。
修正基线release及WKND通过：44677 cycles、493056 instructions、原图像和完整ICNT完全一致。

## 正确性和WKND矩阵

恢复R2后O0/O3/ASan+UBSan三种定向构建全部通过，combined shadow、H1、1W/H1通过。
24次矩阵运行保持44677 cycles、493056 instructions、原图像及117328行完整ICNT。
312行RTCORE FINAL/SUMMARY逐字节一致；detailed atomic保持5542 cycles、240 instructions、
counter16、ticket14769caeea458ce3、ICNT32及两个digest，一次completion fence一致。
正式矩阵沿用原WKND的ICNT记录设置，两臂相同；与关闭该记录的Robot时间不可混用。

| 模式 | wall中位(s) | 相对base缩短 | 正向对数 | 聚合CPU中位(s) |
|---|---:|---:|---:|---:|
| base | 7.385809 | — | — | 26.268450 |
| prepare | 7.031297 | 4.7999% | 4/6 | 24.695869 |
| wakeup | 7.426244 | -0.5475% | 3/6 | 26.190230 |
| both | 7.168643 | 2.9403% | 3/6 | 24.936865 |

三项均未达到冻结门槛。prepare有正向中位但一致性不足，不因单个中位批准保留。
Robot按规则测新base/both，避免因原始异常缺少候选完成时间；若首对≥3%才补反向确认。

Robot正式计时关闭详细ICNT/过程stdout，验证范围为正常结束、最终PPM及一致配置，
不声称该大场景逐中间事件/PMU完全相同。WKND和atomic的更强oracle另列于上。

## 继续归因：当前候选没有覆盖什么

独立profile-on WKND off/on各一轮，parser各14项accounting检查通过。此为组成与调用规模
观察，不能用这两次wall做speedup或将嵌套CPU重复相加。

- 原181232次sink尝试降为40216次；141016次依赖等待被省略，减少77.81%。
- prepare=18944、reused=21272；动态合法性、仲裁位置和逐cycle stall记账仍保留。
- profile-on sink聚合CPU这次是off0.695140s、on0.747594s。计时开销、机器波动和保留
  的昂贵成功提交均影响这个数；一次样本不能把0.052454s的差值归因于某条代码。
- profiler命名必须区分：`node_service`包括Node生产者、receipt与本次retry sink；
  `node_result_commit`在后面调用`rtcore_service_v05_ready_result_commits`，包含统一
  ResultCommit/address推进，并不等于本次优化的sink。

| baseline嵌套阶段 | estimated CPU(s) |
|---|---:|
| replay advance | 14.743 |
| node（包含以下Node子阶段） | 7.054 |
| node service | 1.275 |
| node result commit | 4.785 |
| result address（嵌套于后续统一提交） | 1.760 |
| result apply（嵌套于后续统一提交） | 1.059 |
| result arbitrate | 0.450 |
| result collect | 0.197 |

Worker精确聚合CPU20.195s。sink计时只有约3.44%的这个量级，且与采样嵌套阶段口径不同；
不能把它与4.785s相加或把77.81%套用到整个replay commit上。后续优化应优先找统一提交
和address路径中尚未覆盖的工作，而不是继续只按sink调用数挑选方案。

此外，源码确认本轮wakeup仍逐cycle扫描result_commit_capacity，检查owner/slot、
构造并排序候选，在仲裁位置再次检查依赖。它只跳过阻塞项的部分prepare/sink调用，
不是按资源事件直接调度活跃transaction，也没有取消整个每周期commit服务。
这解释了为何“跳过141016次sink”与“跳过141016次完整RTcore推进”不是同一件事；
这些保留成本的单独份额尚未测出，不能凭代码推断具体耗时。

另确认了固定临时对象初始化成本：当前candidate构建cycle_result=36880B，
prepared candidate array=38912B；objdump确认caller与service_cycle各执行一次36880B memset，
commit_results还清零整个38912B数组。它们是host临时存储，无新增硬件容量含义。
候选数组仅[0,candidate_count)被使用且每个有效candidate已有单独初始化；caller只在
service_cycle成功后消费result，callee成功路径保证初始化。存在删除冗余初始化的合理方向，
但本轮未实现、未测其独立收益，不能宣称加速；它仍只是1.275s子阶段的一部分。

本轮不会把先前已否决的索引、单lane projection、target journal重新包装为新方案。

### address阶段的额外定位

`rtcore_v05_prepare_private139_address_prefetch`构造39936B的局部const empty_array，
用于owner尚无Private139 array时的fallback。当前Release汇编在“已有真实array”分支
也回到同一memset，再把真实array传给`address::step`；因此这不是仅由源码猜测的成本。
该成本位于较大的统一提交/address阶段，而非只在Node retry sink内。raw目录保存五段
objdump定位片段，地址对应本轮candidate-manifest的二进制。

下一组有界实验可区分三个独立变化：
1. address fallback改为只读、一次初始化的host空对象，真实Private139仍按owner存放；
2. 去掉caller对Node cycle result的重复初始化，保留callee初始化；
3. 仅初始化会进入candidate_count范围的候选，保留每个有效entry自身完整初始化。

这三项均是host scratch表示与生命周期优化，不是新硬件资源，也不等于RTcore事件驱动。
仍需独立off/on、未命中fallback、非法参数、空/满candidate、PMU及全场景验证和成对计时；
不能因为删除了memset就承诺wall收益。本轮定位后未改正式计时二进制。

## Robot正式结果与决策

两臂为同一R2候选二进制，均包含8448d088和822d1aab两项并发修复；仅prepare/wakeup开关
与输出目录不同。这里的base指同一二进制off/off，不是历史未修复或带guard的时间。
64×64、4spp、16SM/16W、H100、Context480+Private139，详细ICNT、profiler及诊断guard关闭。

| 模式 | wall(s) | 聚合子进程CPU(s) | 退出 | PPM |
|---|---:|---:|---:|---|
| base off/off | 928.659198 | 5406.353184 | 0 | 与历史golden一致 |
| prepare+wakeup | 930.879917 | 5524.077536 | 0 | 与base一致 |

候选wall增加0.2391%，聚合CPU增加2.1775%。这只有一对筛查，不能据此断言稳定退化；
但未触发预设≥3%的反向复测条件，也没有大场景独立保留依据。新候选正常完成，补齐了
此前“候选停滞而没有有效完成时间”的证据缺口；不能因此证明原始唯一停滞根因。

CPU136–159，root-owned cpu.max仍为max 100000，无可用硬quota委派。
两臂affinity监测分别修正237、254次线程mask（进程内第三方库重置）；0.5s监测间隙
可能有短暂越界，不宣称严格隔离或消除主机噪声。运行代码/fixture/动态库hash在结束后
重新核对完全一致。原始配置、affinity记录、各次结果及摘要保留于raw目录。

决策：三项性能候选全部撤回，不进行生产/default推广；之前已确认的优化栈保持。
保留822d1aab的七处key erase并发安全修复。归档R2补丁仍可用于重现，新增的scratch
初始化定位只是下一轮独立实验依据，本轮未实现、未测收益。

数据汇总：`rtcore_retry_wakeup_rerun_20261004.json`；执行脚本与配置证据压缩包：
`rtcore_retry_wakeup_rerun_20261004_evidence.tar.gz`。大体积完整日志保留在raw目录。
恢复后的release与WKND回归结果见JSON的restore字段。

撤回后release重新构建成功；最终WKND保持44677 cycles、493056 instructions、117328行ICNT
及原PPM完全一致。src/tests相对822d1aab无差异。compact-control全量validator仍被既有
EVT-3353缺失offset阻断；本轮仅追加事件，保留历史前缀并单独检查新增offset，不宣称全量通过。
