# 大场景准备内存：Simulator Vulkan地址索引修复

2026-10-14。用户要求解决CAR准备OOM并判断软件归属。本轮l2_lite，主agent实施；
准备阶段目标是减少宿主地址索引的冗余，不改变GPU内存模型、请求时序、几何或材质。
本轮实现和具名验证已完成并保留；完整CAR/ROBOT已在原24GiB限制下运行成功。
这不等于六场景正式性能验收完成。

## 问题归属与原始证据

5060的CAR4×4/1spp在BLAS准备阶段触发24GiB cgroup OOM，尚无RayGen launch，
见[六场景验收记录](simulator_merge_validation_plan_20261014.md)。Renderer加载完整资产，
Mesa/Embree构造并打包BVH，随后Simulator登记GPU虚拟地址到native buffer的对应关系。
内存最大冗余点在Simulator的`memory_space_impl::bind_vulkan_buffer`：每16字节一条红黑树记录。

失败日志已完成504次互不重叠的buffer绑定，合计4,587,236,904字节（含staging等历史绑定），
产生286,702,308条记录。当前GNU x86_64 ABI下value32字节、tree node72字节，
仅node对象payload就为20,642,566,176字节，**19.225GiB**，尚不含allocator额外开销。
这是宿主软件索引估算，不是进程RSS实测，也不是GPU存储容量。单凭失败发生在Embree日志附近，
不能认定Embree本身泄漏；Renderer/buffer/BVH及GEN_RT parent registry仍有其真实内存成本。

## 实现与保持的行为

`vulkan_buffer_range_map.h`按buffer登记区间；重绑定只拆分/替换涉及的区间。
通常每个buffer一个节点，重叠情况下记录数由绑定次数和区间分裂决定，不随buffer字节数增长。
memory.h的私有表换成该helper，memory.cc的bind/find/checked read委托给它。

保留以下既有行为：

- 同一16字节块上的最新绑定覆盖原记录，包括短尾绑定使该块其余字节不可访问。
- find返回原native地址；checked read保持allocation边界/身份检查、逐16字节复制次序以及
  后续失败之前已经写入destination的前缀，包含定义明确的原地别名复制。
- 原查找对unaligned binding keys不可见，该行为保持；有限地址wrap及UINT64_MAX端点对照覆盖。
- 零长度/空destination行为、稀疏Simulator backing的优先级、standalone CUDA与native fallback保持。
- 同一host recursive mutex保护索引和读写；没有改变owner/worker边界或buffer所有权。
- 原接口没有unbind，本轮也未新增生命周期行为；native存储仍由原调用者持有。

## 字段与架构边界

| 字段/表示 | 分类、C++载体 | 硬件carrier/width |
|---|---|---|
| 区间首/末16字节块 | M，uint64_t地址和std::map节点 | 宿主索引，无新增硬件carrier；16是旧软件覆盖单位，不是cache line |
| native pointer | M，unsigned char* | 宿主指针，无新增硬件字段 |
| allocation base/size | M/V，uint64_t/size_t，保留原边界检查信息 | 不新增GPU边界表、generation/epoch/tag；Guest地址协议不变 |
| range_count、样本、hash和RSS记录 | O | 仅具名host fixture/观测，不作为硬件PMU |

硬件carrier/width/tag/资源增量0；模拟L1/L2/DRAM容量、延迟、atomic和缓存路径不变。
这是保持既有查找语义的host表示优化，不是新Simulator架构/default promotion。
RTcore design/common只读；旧PMU campaign继续DEFERRED。

## 已完成的验证与当前状态

- C++11差分fixture：5000随机绑定、326466组查找/checked read，和旧生产per16 map严格相同。
  比较成功/失败、native地址和失败时destination前缀；另测别名复制及4GiB extent只需一个区间。
- 差分fixture ASan/UBSan通过，包括边界、重绑定、gap、短尾和wrap。
- 编译实际生产memory.cc的API fixture：native读写、sparse/standalone优先级、fallback、
  8个owner线程/8000事务通过；ASan/UBSan通过。GPU类未实例化，debug回调为不可调用stub，
  此fixture关闭GPU RTTI的vptr sanitizer，其他UBSan与ASan保留；不扩大为完整GPU类认证。
- 同一实际API fixture的Helgrind：0 errors。这是具名host内存接口检查，不是整个Simulator的race认证。
- 完整release构建通过；最终候选库SHA256为
  `b66e2a081e168c6e0b094cb2f0e6ee2af37a34e9274915233ab03d0b02e2f035`。
- 远端新capsule `cem18`：先对旧616库/候选做WKND、默认Shared原周期路径、detailed atomic
  三项完整签名对照已经通过（共6次成功运行），再运行相同24GiB/6P-core限制下的CAR/ROBOT小档及16×16筛查。
  Profiler off，但保留诊断线程/RSS采样；不将这些单次测量接受为正式性能加速比。

结构化结果见[结果JSON](simulator_prepare_memory_mapping_20261014.json)。
来源与原始证据在workspace-root `tmp/simulator-prepare-memory-20261014/`。
`cem17`失败、旧binary/asset hash及raw输出保持不变；`cem18`独立保存baseline/candidate、
私有Mesa工作目录、完整输入hash和失败。新脚本首次API链接缺GPU RTTI，按上述fixture边界
修正vptr instrumentation；没有为该fixture链接问题改变生产编译选项。
## 大场景恢复结果

相同完整资产、同一Renderer/Mesa、8SM和24GiB/6P-core约束，以下是新库单次诊断，
不是旧库到新库的正式墙钟加速比。旧CAR基线在准备阶段OOM的原始失败保留。

| 场景/规模 | 新库1W/H1原周期参考 | 新库2W/H100 events/quiet | 进程树峰值RSS |
|---|---:|---:|---:|
| CAR4×4/1spp | 41.297秒 | 38.031秒 | 最大5.403GiB |
| ROBOT4×4/1spp | 78.557秒 | 65.764秒 | 最大6.820GiB |
| CAR16×16/2spp筛查 | 未补该档serial oracle | 69.604秒 | 5.402GiB |
| ROBOT16×16/2spp筛查 | 未补该档serial oracle | 151.081秒 | 6.809GiB |

CAR4×4两组完整签名相同：112610周期、35594指令；ROBOT4×4为771974周期、64755指令。
签名含图像、Shader/PTX/逐行计数、活跃owner的PMU及完整ICNT；资源最终quiescent，Worker错误0。
16×16两项也完整退出/资源排空，但尚未做该档独立serial oracle，不扩大其等价性资格。
峰值RSS取每次单独进程树rusage，与额外/proc样本单列；不采用systemd wait摘要的可疑低Memory peak。

总计12次完整成功模型运行：旧/新WKND、Shared和atomic三对共6次；新库CAR/ROBOT
Worker/window两对共4次；两个16×16筛查。五对完整签名一致。
此前OOM没有提供完整旧版CAR/ROBOT签名与进程RSS峰值，不能据此编造旧版终态、峰值或加速比。

本问题的主要冗余属于Simulator host地址索引；Renderer/Mesa/Embree的几何与BVH成本仍存在。
修复后两个完整大场景都不再触发24GiB OOM，已达到本轮恢复验证目标。目前无后台任务。
下一步回到六场景合并验收：补四项加载与正式视角、16×16同模型oracle及稳定资源下的配对计时。
