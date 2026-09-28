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
