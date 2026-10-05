# 独立 L1 Cache 请求注入实验

不启动渲染器、shader 或 RTcore。链接当前 release Simulator 库中的真实
`l1_cache`、mem_fetch、地址映射，复用实际四 bank wavefront 接收器与
`rtcore_memory_functional_write.h`。测试端口替代 L2/DRAM，控制阻塞和回包延迟。
生产路径没有加入临时注入入口；只有测试可执行程序接受外部请求。

先构建当前 Simulator release，再在 Graphics 根目录运行：

```sh
bash vulkan-sim/tests/cache_request_injection/run.sh
CACHE_INJECTION_SANITIZE=1 bash vulkan-sim/tests/cache_request_injection/run.sh
bash vulkan-sim/tests/cache_request_injection/run.sh /absolute/path/to/input.trace
```

`SIMULATOR_LIBRARY_DIR`可覆盖 release 库目录，`CUDA_INSTALL_PATH`可覆盖CUDA头文件位置。
默认无参数运行23个内置用例、example.trace及一个必须失败的读值反例。
ASan/UBSan模式额外编译真实`gpu-cache.cc`并插桩；依赖库其余部分仍是release构建。
默认关闭LeakSanitizer，因为全局Simulator context/解析器存在进程寿命对象；不宣称
整个Simulator通过内存泄漏检查。完整日志保留已有头文件编译警告。

## 外部文件格式

每行六列，`#`开头为注释：

```text
arrival R/W address mask data delay
```

- arrival：进入wavefront池的cycle，文件顺序须非递减；下一拍可见。
- address：32B对齐地址，支持0x十六进制。
- mask：非零32bit byte mask。
- W的data：一个0–255的字节值，复制为32B payload，只更新mask选中部分。
- R的data：64个hex字符，按内存字节顺序给出期望的32B，检查mask选中的字节。
- delay：正整数，下层端口实际接收后到回包可用的cycle数。MSHR合并的读由原
  miss回包唤醒，不另生成一个假的下层事务，因此合并读自己的delay不生效。

功能内存初值为零。成功Cache接受时绑定读快照/执行masked写；拒绝不绑定；
读回包检查已保存的快照，写ACK不再次写数据。输出每笔接受/拒绝/完成事件及守恒结果。
最多运行100000 cycle，不能排空或数据不匹配则返回非零。
示例见`example.trace`：两个写的ACK顺序反转，旧读fill在较新写之后返回。

## 验证内容与边界

内置：旧read miss→W1→R1→W2→R2→hit；W2 ACK先于W1；两项MSHR占满后的
真实拒绝/重试和替换；下层阻塞使真实write miss queue满；20个seed、各100笔
masked同址读写；最终pool/MSHR/响应全部排空，功能写次数等于接受写数。
错误读值反例验证检查器确实能发现数据错误。

固定实验Cache配置：`S:1:128:4,L:T:m:N:L,A:2:4,4:0,32`，即4-way、128B行、
sector cache，WT、no-write-allocate，2个MSHR、每项4个合并请求，miss queue为4。
四bank使用当前映射。数据/fill端口仍服从Cache现有预算；没有把返回带宽改成128B。
这些是故意压小以触发反压的实验参数，不是新架构参数。

本实验验证真实Cache admission/MSHR/fill与功能绑定helper的组合；RT运行时身份校验、
RC/SM边界生命周期不在独立夹具中重复实现，它们由已有场景对照覆盖。
本版不模拟真实L2/DRAM、不覆盖write-allocate/retain、物理部分有效位或数据转发延迟，
也不声称验证跨SM一致性。功能backing是M数据oracle；请求中的地址/mask/payload具有H
含义，测试id、arrival/delay、期望值和回包调度属于M/V，不是新增硬件字段。

## 真实互连、L2 与 DRAM 基线（R4）

```sh
bash vulkan-sim/tests/cache_request_injection/run_hierarchy.sh
CACHE_INJECTION_SANITIZE=1 bash vulkan-sim/tests/cache_request_injection/run_hierarchy.sh
bash vulkan-sim/tests/cache_request_injection/run_hierarchy.sh /absolute/path/to/input.trace
```

无参数套件可设 `CACHE_HIERARCHY_EVIDENCE_DIR=/absolute/path/new-directory`，永久保存
全部trace、逐例完整日志、命令/环境覆盖与输入/输出/测试binary/生成器哈希。
目录必须不存在，避免覆盖失败证据；manifest仅在全部套件断言通过后标记passed。
此选项只保存测试证据，不改变访存时序、Cache策略或生产配置。

新入口复用上面的请求与功能值检查器，将下层接到实际 LocalInterconnect →
`memory_sub_partition`/L2 → `memory_partition_unit`/FR-FCFS DRAM → 回包互连 → L1 fill。
只建立GPU容器和内存子系统，不启动shader/kernel/RTcore；不调用完整GPU cycle，
测试驱动器按现有内存阶段顺序推进所有时钟域，每域每拍一次（500:500:500:500）。
生产时序、默认配置和候选开关不变。严格UBSan发现默认`warp_inst_t`析构读取
未初始化的`m_per_scalar_thread_valid`；一并补false初始化，修复无指令mem_fetch释放时的UB。

外部trace仍用相同六列格式，**delay列在本模式下不参与时序**；必须为正整数以保持
输入兼容。真实Cache/互连/DRAM决定返回时刻，套件验证把delay从1改为999不改变结果。
无参数运行19个正向用例和1个错误读值反例；每个用例启动独立进程，避免Cache预热混入。

实验配置（有意缩小以制造反压，非商用GPU校准）：

- 一个请求端、一个内存通道/子分区；真实LocalInterconnect的两个子网，输入/输出队列各4。
- L1保持R3的WT/NWA配置；L2为4组×4路×128B，sector、WB/lazy-fetch-on-read，
  8项MSHR、每项4路合并、miss queue 4，线性索引。
- 分区四队列各4，FR-FCFS队列8、DRAM返回队列4；真实DRAM，非simple延迟模型。
- ROP延迟1、DRAM入口延迟20；DRAM其余时序保持当前注册默认值
  `4:2:8:12:21:13:34:9:4:5:13:1:0:0`，4 bank，数据burst仍用当前模型。
- `CACHE_HIERARCHY_DRAM_LATENCY=0..1000`覆盖入口延迟；
  `CACHE_HIERARCHY_L2_BYPASS=1`让本夹具Global请求旁路L2；
  `CACHE_HIERARCHY_REPLY_HOLD_UNTIL=0..10000`暂停测试端回包消费以验证反压。
  套件清除这些外部覆盖后逐例设置，以保证可复现。

输出包括接受/完成事件、L1统计、L2 read hit/miss/sector miss、真实DRAM ACT/PRE/RD、
普通写和独立writeback命令、互连两端阻塞、从trace arrival到完成的平均/最大延迟。
`dram_nonwb_wr`是现有power API中的普通写计数，**不包括L2写回**；完整原生日志
`n_wr_bk`才是写回命令数，套件另输出`dram_writeback_commands`。
命令数不是请求数：本夹具32B请求可能对应两次数据burst命令。

套件断言包括：冷读57拍；DRAM入口延迟增加80拍后完成增加80拍；L1 hit不新增下层
请求；L1替换后的L2 hit（最后一笔9拍）与L2旁路（43拍）对照；sector miss；64次写
及后续读触发128条writeback命令、127次PRE与入口反压；回包暂停触发出口反压；
10个seed各100次masked读写；错误期望必须失败。数字属于该夹具配置。

`external_drained=1`表示所有注入请求恰好完成一次、下层sent=returned、bank池、L1
MSHR、互连及分区外部跟踪为空。现有partition busy并不完整跟踪内部writeback，
所以额外在完成/可观察DRAM活动之后继续推进1024拍。这个有界settling guard是实验
防护，**不等于已经新增可证明所有内部队列为空的生产quiescence接口**。驻留脏行不要求
写回；只有真实替换产生的writeback计入。`last_completion`和延迟不包含settling尾部；
原生DRAM利用率及总cycles包含尾部，不能直接用于负载吞吐比较。

Sanitizer模式插桩真实gpu-cache、l2cache、dram、dram_sched、local_interconnect、
mem_fetch和驱动器，检测错误即退出；其余仍链接release库，LeakSanitizer默认关闭。
原R3的合成下层入口独立保留，适合强制反序ACK等真实基线未必自然产生的情况。

H/M/V/O分类沿用R3：地址/mask/payload有硬件功能含义；功能backing、读快照、
请求ID/指针、测试时钟和延迟参数属于M/V；统计和时间戳属于O。额外的回包暂存指针是
测试接收端的建模状态，未据此冻结新硬件寄存器或tag宽度。
本轮覆盖真实下层时序基线，**没有新增物理payload阵列、byte-valid覆盖、store-to-load
转发或转发端口争用模型**。读值仍由接受时功能快照检查，不能证明真实Cache数据转发
正确性。也未覆盖多SM一致性、异频域、生产全规模网络，未实现拟议128B共享回包带宽；
ready MSHR waiter仍按原夹具扇出。因此不能把这些周期直接当作未来RT Memory Unit
或商用GPU的绝对性能。后续物理转发实验需要单独定义容量、可用字节、查找/读取端口和
旁路延迟，并使用本基线做对照。

严格验证启用`-fno-sanitize-recover=all`。早期允许恢复的sanitizer运行不作为通过证据；
修复上述初始化后再以不可恢复模式验收。
