# 修正并发基线后的 Node prepare / wakeup 重跑

状态：执行中。用户要求重新运行此前实验并继续优化分析。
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
