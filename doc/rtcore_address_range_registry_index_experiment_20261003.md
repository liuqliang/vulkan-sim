# RTcore 地址范围注册表索引实验计划

状态：已通过资格门槛并保留为 default-off review candidate；地址-only 候选因收益上限不足，最终实现为 address + owner 双索引。

日期：2026-10-03

## 1. 已知观察

资格化的 target-capacity preflight 基线中，`std::_Rb_tree_increment(const*)` 占 flat CPU cycle samples 的 3.65%。DWARF callchain 中可识别的调用主要来自：

1. `register_provisional_group()` 在注册一次 RT publication group 时扫描已有地址记录；
2. `observe_provisional_range()` 在普通 L1 访存预检查时按地址扫描记录。

互斥锁不是下一候选。RayTracer `pthread_mutex_lock/unlock` 的 weighted samples 中，93.88% 位于第一次 GPU execute sample 之前；正式 execute 区间内只有 6.12%。把它折算到约 7.79% 的 lock/unlock flat samples 后，执行阶段上限约为总 CPU samples 的 0.48%，主要反映仿真线程等待 host 提交工作，而不是多 Worker 执行关键路径。

`address_range_registry::records_` 当前是 `std::map<record_id, range_record>`。`record_id` 适合 transaction completion 通过 token 精确回查，但地址查询无法使用这个排序关系，只能从 `begin()` 线性遍历红黑树节点。注册表保证所有 live/provisional range 互不重叠、按 32 B 对齐，因此地址查询理论上只需在按 `base` 排序的索引中查找 `upper_bound(address)` 的前驱，并验证 `address < base + byte_count`。

注册表是进程级语义状态：它跨 SM 检查 publication/context 地址范围是否重叠，并维护 provisional、pending-bind、live、cancel/release-pending 以及 outstanding transaction 生命周期。该实验不按 SM 分片注册表，也不放宽跨 SM 冲突检查。

## 2. Phase A：只读归因

增加默认关闭的 `VULKAN_SIM_RTCORE_V05_ADDRESS_RANGE_PROFILE=1` 观察门，仅统计 Simulator host 容器行为：

- registry record 数量的最大值；
- group 注册次数、duplicate-owner 扫描节点数、range-overlap 扫描节点数；
- address point lookup 次数、命中/未命中及访问节点数，区分 observe、provisional validate/accept、live validate/accept；
- owner/lifecycle 全表扫描节点数；
- 插入和删除的 record 数量。

这些计数不是硬件字段、PMU 或架构可见状态。profile-on 运行只用于解释热点，不能作为性能结果；性能 A/B 必须 profile-off。

profile-on H=100 保持 44,677 cycles、493,056 instructions 和精确 PPM。记录表峰值为 1,024 条：16 个并存 group，每组 32 lanes × handoff/context 两条 range，共 64 条。

| 类别 | calls | record visits |
| --- | ---: | ---: |
| address point lookup 合计 | 230,544 | 129,875,232 |
| owner/lifecycle lookup 合计 | 62,560 | 64,067,456 |
| register overlap | 16 | 491,520 |
| snapshot/release 其他扫描 | 47 | 25,088 |

address point lookup 包含 provisional accept/validate、ordinary-store observe 和 live accept/validate。其中 `observe_address` 单项为 127,616 calls、77,191,280 visits。owner 类中最大的两项是 `provisional_group_outstanding` 的 39,150,592 visits 与 `live_group_outstanding` 的 23,276,544 visits。

总计约 1.9446 亿次 record visits。地址扫描占 66.79%，只消除它至多覆盖 3.65% flat `Rb_tree_increment` 的约 2.44 个百分点，未达到 3% 保留门槛。因此不执行原 address-only 候选。owner 扫描与地址扫描具有同一根因：权威表按 `record_id` 排序，却用 address 或 owner 查询。Phase B 改为同时建立 address 和 owner 辅助索引，覆盖约 99.7% 的 record visits。

## 3. Phase B 候选

保留 `records_` 作为 record identity 和 transaction completion 的权威容器，在同一个 registry mutex 保护下维护两类辅助索引：

- `std::map<range_base, record_id>`；
- provisional/live owner 到该 group 64 个有序 `record_id` 的映射。

具体规则：

1. group 注册成功时，在 `records_` 与 address index 中原子加入完全相同的一组记录；
2. cancel、release 或 drain 删除记录时同步删除索引；
3. reset 同时清空两者；
4. 点查询用 `upper_bound(address)` 的前驱得到至多一个候选，再回到 `records_` 验证 record id、range end、owner、lane、object 和 phase；
5. overlap 查询只检查 `lower_bound(new_base)` 指向的后继和它的前驱，因为索引内区间始终不重叠；
6. provisional/live owner 查询从 group 索引取得原 record-id 顺序的 64 条记录，逐条回到权威 `records_` 验证 phase、outstanding transaction 和 exact range；
7. provisional→live bind 增加 live-owner 索引，但保留 provisional-owner 索引直至 group 删除，以维持原 duplicate-owner 生命周期；
8. cancel、release 和 terminal transaction drain 先验证同组所有记录，再一次性移除 address、provisional-owner、live-owner 索引和权威记录。

候选必须由显式 default-off gate 控制。启用时，在定向测试中可以把索引结果与原 full scan 结果作差分断言；正式 wall A/B 关闭额外断言和 profile。

该索引是 Simulator validation/modeling metadata，没有独立硬件承载含义，不改变 simulated memory hierarchy、访存顺序或 publication 可见性。

## 4. 验证与保留门槛

1. release build；
2. 定向 registry/bridge 生命周期：重叠拒绝、空洞地址 miss、区间首末 32 B chunk 命中、provisional→live、outstanding transaction、cancel/release 后索引清除；
3. WKND H=100 与 H=1：cycles、instructions、PPM、ICNT record/stream/content digest 精确一致；
4. 16-SM 同址 detailed global atomic：counter、ticket permutation/digest、cycles、instructions、ICNT 和 atomic fence 精确一致；
5. candidate perf 中 `std::_Rb_tree_increment` 及调用方 samples 必须下降；
6. 六组 profile-off、反向交错 A/B。

保留门槛仍为至少 5/6 对正向，且 baseline/candidate 独立 wall 中位数至少缩短 3%。任一语义差分、索引一致性失败或性能低于门槛，都撤回候选实现，只保留实验记录。候选即使通过也保持 default-off，等待独立架构审查后才能考虑默认路径。

## 5. 实现结果

候选由 `VULKAN_SIM_RTCORE_V05_ADDRESS_RANGE_INDEX_CANDIDATE=1` 显式启用。原 `records_` 仍是 transaction token 按 `record_id` 回查的权威容器；新增索引只保存 `record_id`：

- address index 以 range base 排序；点查询使用 `upper_bound(address)` 的前驱，overlap 查询只检查 `lower_bound(base)` 的前驱与后继；
- provisional owner index 和 live owner index 分别保存该 group 原 record-id 顺序的记录集合；
- 所有命中都会回到 `records_` 再验证 base/end、owner、lane、object、phase 与 outstanding transaction；
- register、bind、cancel、release、terminal transaction drain 和 reset 都在 bridge 已有的 recursive mutex 临界区内同步更新权威表与辅助索引；
- `commit_live_bind()` 在修改 record 之前取得并验证 provisional index 快照，避免内部索引异常时产生半提交状态。

索引是 Simulator host metadata。它没有硬件 carrier，不改变 L1/L2/ICNT/DRAM、atomic、publication 可见性或调度规则。gate 关闭时仍执行原 full-scan 路径，三个辅助容器保持为空。

首次增量构建曾在启用候选后崩溃。GDB 显示旧的 `rtcore_v05_pre_submit_publication_bridge.o` 仍按修改前的 registry object layout 解释成员地址，把新增 `address_index_` 的位置当作 mutex。对依赖该头文件的 translation unit 做一致重编译后故障消失；ASan/UBSan 和全部语义回归均未发现候选逻辑错误。该事件不计入候选结果，但说明修改 registry header 后必须执行依赖完整的构建。

## 6. 正确性验证

定向 V0.5 registry fixture 在 gate=0/1 的 release 与 ASan/UBSan 四种组合中均通过，并覆盖：

- registration shape、重复 owner 和跨 group overlap 拒绝；
- range 起点、最后一个 32 B chunk、exclusive end 与相邻 range 之间的 hole；
- provisional transaction、pending bind、atomic live commit 与 duplicate live identity；
- outstanding transaction 下的 cancel/release pending，以及最终 drain 后的整组删除；
- reset 后 record/transaction identity 不复用。

完整仿真保持下列 oracle：

| 场景 | cycles | instructions | PPM / functional | ICNT |
| --- | ---: | ---: | --- | --- |
| WKND H=100 | 44,677 | 493,056 | SHA-256 `04c521b4fb79611ed23c51a8c47664bf47d61bdbbf4ab710a270c8c3a455bf80` | 117,328 records；stream `0x629f96f70e9ac51d`；content `0xf6dfce5cdea4b445` |
| WKND H=1 | 44,677 | 493,056 | 同上 | 同上 |
| 16-SM 同址 detailed global atomic，H=100 | 5,542 | 240 | counter=16；ticket digest `0x14769caeea458ce3`；permutation pass | 32 records；stream `0xec353b3619799cd5`；content `0xece03b82d1b9b7f5`；1 次 atomic completion fence |

最终完整构建中，gate 关闭的 H=100 回归也保持相同的 WKND oracle。

## 7. 热点与 wall 结果

在同一 target-preflight 资格基线上，flat perf 中 `std::_Rb_tree_increment(const*)` 从 3.65% 降到 0.37%，mutable overload 从 0.30% 降到 0.21%。原先 0.1% 以上的 `observe_provisional_range()`、`provisional_group_outstanding()`、`live_group_outstanding()`、`validate_live_access()` 和 `accept_live_access()` registry 符号均退出 0.1% 列表。

六组 profile-off、反向交错 A/B 固定在 CPU 136-159：

| pair | order | baseline (s) | candidate (s) | reduction |
| ---: | --- | ---: | ---: | ---: |
| 1 | baseline → candidate | 8.1400 | 7.2345 | 11.12% |
| 2 | candidate → baseline | 8.4239 | 7.0732 | 16.03% |
| 3 | baseline → candidate | 8.1040 | 7.0327 | 13.22% |
| 4 | candidate → baseline | 8.4441 | 8.1722 | 3.22% |
| 5 | baseline → candidate | 7.7809 | 7.5774 | 2.61% |
| 6 | candidate → baseline | 8.0483 | 7.4203 | 7.80% |

六组全部正向。baseline 独立中位数为 8.1220 s，candidate 为 7.3274 s，缩短 9.78%；配对改善中位数为 9.46%。结果通过“至少 5/6 正向且独立中位数缩短至少 3%”的保留门槛。

## 8. 决定与边界

保留双索引实现，并继续默认关闭。它在当前 WKND 32×16、2 spp、16-SM/16-Worker、H=100 资格负载上获得了明确端到端收益，同时保持 H=1、H=100 与 atomic oracle。该结果没有证明其他场景具有相同收益，也没有获得架构接受或默认路径资格。

机器可读数据位于 `rtcore_address_range_registry_index_experiment_20261003.json`。下一轮重新采样 retained target-preflight + address/owner index 的热点，再选择理论端到端上限超过 3% 的 active-work 候选。
