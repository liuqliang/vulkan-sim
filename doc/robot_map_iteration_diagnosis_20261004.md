# Robot map迭代异常定位

状态：有界诊断及最小修复验证完成。原始停滞的唯一根因归属仍有证据限制。
用户授权检查此前Robot组合候选的具体问题。
过程heavy_l2_l3：只读定位及独立诊断插桩；若发现并发写，需要L3修复与独立回归证据。
诊断起点是4543f6c2对应的已恢复基线。当前仅保留8448d088的owner-local证据查找修正，
不重新启用已拒绝的优化。
不改RTcore design/common，无硬件参数/语义变更。

## 已知证据和待证问题

先前Robot64×64、4spp，16SM/16W/H100/Private139：off完成938.306s；组合on未完成，
重复采样位于std::_Rb_tree_increment(const node*)，无caller stack。尚不能确定容器、
迭代器生命周期、竞争或新候选是否直接造成错误。此前判断“不是普通性能下降”成立，
“哪一类功能错误”仍需证据。

## 本次方法

复用保存的原candidate libcudart.so与完全相同配置，通过仅用于诊断的LD_PRELOAD拦截
libstdc++两个tree increment重载，执行同一parent/right/left迭代算法。超过4096步输出原始
node及当前node字段、线程号和进程内backtrace，再_exit(86)避免产生巨型core或长期忙等。
正常树高度不可能接近该门槛；插桩不能作为性能计时或生产修复。
验证包含1万节点插入/删除/有序遍历，以及故意对空map.end()递增触发诊断的负例。

捕获后用保存的二进制符号和对应候选补丁映射源码；定位具体map的读写/owner及锁边界。
如发现明确缺陷，构造最小定向复现，验证修复，并用当前基线检查是否同样可触发。
不能仅凭一种候选失败就认定该候选是根因；不能用不复现当成已修复。

Raw：graphics-simulator-acceleration/tmp/robot-map-diagnosis-20261004/。
候选patch和前次报告：rtcore_retry_wakeup_experiment_20261004.md。

## 已确认的 owner 隔离遗漏

`rtcore_emit_boundary_candidate_evidence()` 使用
`g_rtcore_resident_rt_warp_records.begin()/end()` 扫描全部256个owner shard，
却会从Worker执行中的direct shader input / compatibility continuation路径调用。
另一个Worker可以同时insert/erase自己的resident记录。分片只隔离写，不使跨分片读自动安全。
即使stdout被抑制，该扫描仍然执行。它是Simulator观察元数据（O），不是硬件cache/DRAM仲裁。

这段全表扫描来自ca0d7e2e5（2026-08-18）；f251feab5（2026-09-28）只更新了容器迭代器类型，
遗漏了将这里改为owner-local。故它早于此次Node wakeup/prepare候选。

上一轮99个perf4k样本的BP均为0x75d46a31c640，恰好等于当时libcudart基址
0x75d42ba00000 + resident-map符号偏移0x3e91c640。保存二进制中helper也将该表放在BP，
并从offset 0x2b802a调用const tree increment。它是强关联证据，但不能替代完整caller stack。

最小修正只把此helper扫描改为`shard(thread->get_hw_sid())`，保留thread_uid匹配和未命中fallback。
未重启/推广已拒绝的Node优化，不改硬件延迟、资源、PMU、内存/atomic语义。

### 定向检查

- 真实`rtcore_owner_sharded_map`双线程试验：全表扫描Helgrind退出87；只扫描自己的shard退出0。
- 直接从生产源码抽取helper（同一lookup代码，外围thread/record/output桩）的回归：
  旧helper与另一个owner的insert/erase报数据竞争；修正后Helgrind零错误，
  resident UID匹配和未命中context fallback断言通过。留存脚本：
  `tests/rtcore_owner_evidence/run.py --helgrind`。
- GCC ThreadSanitizer在启动时因unexpected memory mapping失败，两种变体均未执行，
  不能记作通过；使用Helgrind替代。
- release build通过。固定版WKND H100：44677 cycles、493056 instructions、
  PPM SHA-256 04c521b4fb79611ed23c51a8c47664bf47d61bdbbf4ab710a270c8c3a455bf80；
  117328条ICNT trace SHA-256 b6d8296b888552a1295dd3f8d143d7bf9c176769b7b5fc39570ddddb2892ce32，
  与前次基线完全一致。本轮插桩/并发诊断时间不可作性能数据。

## 其他审计发现及范围

owner-sharded wrapper的`erase(iterator)`为返回全局后继，会调用`skip_empty()`读取后续shard；
即使调用方丢弃返回值也存在隐藏跨owner读。resident suspend/rollback等路径有此调用。
这是独立的后续审计项；当前最小patch不改容器API或递归路径，也不声称全Simulator无竞争。

## 实际Worker调用栈与复现边界

在保存的旧candidate二进制上，将Node prepare和wakeup都设为off，
Robot16×16/1spp/16SM/16W/H100的诊断在112.500s主动退出88：
`executing_owner=1 record_owner=0 caller_offset=0x2b802f`。这不是自然崩溃，
而是诊断hook在真实Worker跨owner遍历时主动停下。

调用链（自外向内）：

```text
ordered_worker_pool::worker_loop
  try_host_multi_sm_causal_window lambda
  shader_core_ctx::cycle_parallel_writeback_frontend
  shader_core_ctx::issue -> scheduler_unit::cycle
  rtcore_service_shader_continuation_pseudo_op
  rtcore_prepare_v04_direct_shader_input_context
  rtcore_emit_boundary_candidate_evidence
  owner_sharded_map::const_iterator::operator++
  std::_Rb_tree_increment(const node*)
```

该附加hook仅针对保存二进制中上述callsite地址：读取node后紧邻的key.owner，并与
`current_parallel_owner()`比较；偏移通过nm/objdump确认，不能拿去当通用生产检查。
它确认Worker真实执行了违规的跨owner读取，**不是对数据竞争时间重叠或永久循环的直接捕获**。
与定向Helgrind竞争及上次99个寄存器采样共同构成强归因证据。

同时，原始Robot64×64/4spp组合候选的tree-step-guard重跑在1063.027s完成，
PPM SHA-256为190962c961775a60b8df36b92dc340562cfcff005c1200b4e09410c65cd9262f，
与原基线相同，没有触发4096-step检查。这是一次未复现，不能推断bug不存在或候选全面正确；
原始停滞仍无完整caller stack，不能将上述缺陷写成已排除其他可能性的唯一根因。
并发诊断和hook都改变host interleaving，此时间不作为速度样本，不改变两项优化撤回结论。

其他诊断尝试也留在raw目录：一个WKND额外hook运行退出139、无可用栈（与另一个run的
shader生成有重叠，不作原因证据）；一个小Robot前期probe被精确PID终止，退出143，
不作性能或正确性样本；后续独立shader生成的small-fast probe才获得上面的88和调用栈。

所有运行使用136–159共24逻辑CPU，process-tree affinity每0.5s检查/修正。
会话cgroup的cpu.max为root-owned `max 100000`，未暴露可写CPU quota；
affinity watcher存在两次采样间隔内的限制，不声称硬quota已生效。

## 修正后完整Robot结果与交付

修正后的当前基线（Node候选已撤回）运行Robot64×64、4spp、16SM/16W、H100、
Context480+Private139，带tree-step-guard：退出0，1101.909s，子进程CPU5932.734s。
PPM SHA-256为190962c961775a60b8df36b92dc340562cfcff005c1200b4e09410c65cd9262f，
与此前成功的原基线及本轮候选诊断重跑完全相同。没有触发tree-step检查。
插桩、机器负载和部分诊断重叠使本轮耗时不适合作为速度对照。

交付代码提交：8448d088（只修正owner lookup并增加定向回归）。
验证了这处读写隔离和本轮图像/小场景时序，不宣称全Simulator无并发缺陷，
不改变之前两项优化的性能否决结果。

后续有界任务：审计owner-sharded `erase(iterator)`丢弃后继时的隐式跨shard读，
优先在Worker调用点使用owner-local key erase，并独立跑并发检查及对应生命周期回归。
不改变通用容器全局迭代语义，不将这个独立缺陷直接指认为本次原始停滞原因。

控制文件验证仍在历史EVT-3353缺失offset处失败；本次新增事件offset/type检查通过，
原有events字节前缀未改动。没有为本任务改写历史记录。
