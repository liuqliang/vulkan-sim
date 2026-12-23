# NVK 模拟驱动的 RT 实施计划与验收标准

在 codex/nak-dynamic-issue 分支先修复 AS 构建、释放和资源属性，再补全 RT 管线的栈接口、SBT 选择与注册生命周期。保持 Vulkan 的离屏提交入口、SM75 严格 NAK 逐指令时序、CUDA-Sim 动态值、RTcore BVH 与 Context480 + Private139。保留 SM 指令化调用、Local、描述符和已有寄存器预算规则，不启用性能实验。审阅和实现先覆盖前两阶段，其余阶段按下面的依赖顺序推进。

## 数据流和边界

应用经 Mesa Vulkan runtime 录制命令，NVK 模拟 ICD 以命令缓冲区为单位重建绑定状态。NVK/NIR 和 NAK 从 SPIR-V 生成同源功能 PTX、时序程序和资源元数据。同步队列在当前发射结束后才继续复制、通知 fence。BVH 构建器由旧 Mesa 和新 ICD 共享，两个调用方都要构建验证。新能力仅注册在模拟 ICD。基础对照见[缺陷复现与功能审阅](../../../../../Experiments/Simulator/NVK/nvk-api-audit-20261212/REPORT.md)。

## 阶段一　修正已复现的三类错误

| 编号 | 修改和边界 | 通过条件 |
|---|---|---|
| A1 | 共享 vsim_bvh_build.c 按 indexType 决定 primitiveOffset 的字节基址。NONE 加到顶点流，UINT16/UINT32 加到索引流，firstVertex 在索引后仅加一次。禁止空指针算术。NVK 端检查索引、实际取点和可选变换的完整读范围及乘加溢出，失败不发布根。 | 同一缓冲区放远离射线的三角形和目标三角形，基址加 36 与 range 加 36 分别按 4×4 A→B→A 运行。每槽 8 命中、8 未命中，48 份 RGBA32F 全部逐位一致，核对 fence 后三个独立区及守护字节。加入非零 firstVertex、16/32 位索引、错位诱饵和越界拒绝。 |
| A2 | CUDA-Sim 按对象、代际和成功发布状态释放 replay、sidecar 和实例引用。仅分配对象无发布可撤销，仍需清理绑定和地址表。保留已发布对象缺失或代际不符的诊断。区分零次构建、重建、构建失败。 | BLAS、TLAS 创建后直接销毁及同地址重建均正常退出。未实现的 CLONE 返回失败后目标可释放，源仍可清理。有效构建的引用及 replay 正常释放，负向代际检查依然失败。 |
| A3 | 对模拟 ICD 共用同一能力常量，常规每阶段和跨集合 AS 上限各 16。当前只接 set 0，每个 AS binding 一个元素，数组和 update-after-bind 不冒充支持。约束布局总数并确保所有 16 个槽可独立发布。 | loader 查询两值均 16，1 和 16 个标量 AS binding 能创建并用第 16 个槽发射，17 个在模拟 ICD 拒绝。原应用单 TLAS、非 AS 图像数组与复制读回仍通过。 |

[构建偏移](https://docs.vulkan.org/refpages/latest/refpages/source/VkAccelerationStructureBuildRangeInfoKHR.html) · [设备限制](https://docs.vulkan.org/spec/latest/chapters/limits.html)

## 阶段二　RT 管线、栈、SBT 与生命周期

1. B1。管线拥有分组类型、局部 stage 索引、运行时 ID、成员种类及每个 stage 的字节需求。链接端从最终 NAK 机器调用帧布局导出有版本的记录，逐 stage 绑定 ID、类型、路径和帧大小。raygen 使用入口帧，其余使用对应可调用函数，Any-Hit 取普通与 Report 两种入口最大值。Local 调用保存、传参区、已在 Local 中的 continuation 只计一次。独立的 RTcore 遍历存储和固定 Context 不计入。校验缺失、重复、身份错配和整数溢出，错误时不发布句柄。
2. B2。实现 vkGetRayTracingShaderGroupStackSizeKHR，按组和 GENERAL、CLOSEST_HIT、ANY_HIT、INTERSECTION 选择具体 shader。令 R、H、M、I、A、C 为管线所用各类 shader 中的最大字节需求，D 为声明的最大递归深度，静态预算取 R + min(1,D) × max(H,M,I+A) + max(0,D−1) × max(H,M) + 2C。查询结果与独立读取最终链接帧逐项对照，覆盖重排分组、相同 group 0 的不同管线及嵌套 Callable。
3. B3。录制 vkCmdSetRayTracingPipelineStackSizeKHR。执行时每个命令缓冲区独立跟踪有效位与字节数，绑定静态管线时按 Vulkan 动态状态规则失效，动态管线只消费有效设置。预算随 dispatch 传给运行时，在 raygen 和每个 lane 的实际调用与返回上计量、检查峰值。允许低于静态上界但覆盖实际链的设置。错误必须可诊断，不能让不足的预算继续通过。保持原有物理 continuation 容量检查独立。测试静态、动态、设置覆盖、重录清空、未设置与少一字节，并检查正确链上发射和退休无变化。
4. B4。检查 SBT 区域、stride、完整记录范围与绑定管线的组归属，至少覆盖非零首组、填充 stride、不同管线的 group 0、销毁重建和错误句柄。同步提交结束后才能释放管线持有的元数据和活跃注册，失败创建回滚。区分仿真器进程内的不可变代码缓存和活跃管线，禁止旧句柄误命中新管线。专用常量、缓存、任意内联记录和完整三维发射保留后续扩展项。

[栈语义与 SBT](https://docs.vulkan.org/spec/latest/chapters/raytracing.html) · [组成员查询](https://docs.vulkan.org/refpages/latest/refpages/source/vkGetRayTracingShaderGroupStackSizeKHR.html)

## 回归与证据

- 每阶段独立构建受影响组件，通过 loader 使用实际的模拟 ICD，记录构建树、环境、命令、日志和失败样本。功能检查不得静默回退到旧 PTX 时序。非法输入测试只验证模拟器自身的防护。
- 同一命令缓冲区重录 4×4 → 33×17 → 4×4，每批 A→B→A，共 9 次发射，核对 1,779 个读回像素和每条 NAK 的标识、掩码、发射及退休周期，optimized 与 reference 零差异。上轮 71,817 条为对照值，若指令数改变说明原因。
- 33×17 Scene 34 严格 NAK 的 Any-Hit 调用与返回各 1,122 次，Closest-Hit 各 561 次。两个 binding 各 561 像素分别与原 PTX、RTX 5060 归档逐位相等。64×64 分歧同样逐位相等，Cornell、Shadow、Weekend 各路径输出与[对应归档](../../../outputs/nvk-dispatch-cycle-alignment-20261211/REPORT.md)逐字节对照并保留跨后端差异。复测 4×4 Report 接受、忽略、嵌套 Callable 的两图和调用恢复。归档硬件数据不作实机重测结论。

## 第三至六阶段的先后关系

| 阶段 | 开发内容 | 验收出口 |
|---|---|---|
| 三 | 接 AS UPDATE、CLONE、query pool 和 COMPACT，维护引用和代际 | 动态几何与重建的图和命中标识相同。源释放后副本仍可遍历。压缩查询完成且按查询大小分配可用。 |
| 四 | 在固定 Mesa 的 Meson 中构建独立模拟 ICD，替换外部重链接 | 干净构建生成独立清单，普通 NVK 设备功能不变，模拟 ICD 通过传输、三次发射、五场景。 |
| 五 | 贯通多 set、动态偏移、push constants、图像视图与采样及更多着色器参数 | 不同槽位写入唯一值，覆盖绑定交换和跨调用恢复，逐位或按格式规则核对独立期望值。 |
| 六 | 将 BVH、ABI、公用编译支持从旧 Mesa 独立打包，清理启动和编译宏 | 不挂载旧 Mesa 目录或 Lavapipe ICD，独立构建并复跑主路径。原 PTX 在隔离环境中作为对照。 |

每轮审查保留原始结论、修改理由和未决项。计划通过两方复审后再改实现。重大问题包括会产生错误像素、泄漏活跃资源、违反栈语义、无法判定结果或误报通过的设计缺陷。

## 实现边界与反例

- A1 在调用共享构建器前完成预检，覆盖该批所有三角形，避免中途失败遗留实例引用。使用验证过的索引值和格式确定实际最高读字节，分清 vertexStride 与格式宽度。仅测试已声明的几何子集，不将此项外推到任意 AABB 或指针数组。
- A2 在成功发布时按 AS 类型、对象 ID、代际独立标记，释放时使用该记录。绑定表清空根后返回的快照不能判定曾否发布。重建覆盖同一代的旧版本，销毁后该键无活跃条目。未发布对象仍退还地址映射、实例引用，不能把所有 object_not_found 当成正常结果。
- A3 使用 16 个独立标量绑定，首槽绑定远离光线的 TLAS，末槽绑定目标，交换后应全部 miss。单独测试含多个元素的 AS binding 明确拒绝。能力表未宣称完整 KHR 一致性。
- B1 至 B3 用最终 pipeline.rtir 各函数 frame_bytes 作独立对照，零帧合法。kernel 持有每次提交的预算和有效位，避免依赖提交线程的 thread_local 状态。绝对峰值在入口和每次有效 CALL 读参数前以 64 位累加当前 Local SP、调用者帧和目标帧。RET 按现有指针回退。静态预算用各成员最大值，动态验证以真实执行的函数帧为准。通过具有非零被调帧的 Report 或 Callable 验证临界值及少 1 字节。无效调用只能在隔离的负向测试中产生可识别诊断。
- B4 当前支持直接发射、32 字节 handle、完整对齐记录和可选的尾部填充。检查 raygen、已用 hit/miss 及 callable 表，保留未用空洞。用组内保留字区分归属和组号，不改变 GPU 使用的前三个字。首次实现对 callable 的 ID 0 冲突显式限制。动态选择验证需用实际 selector 与 region 长度，不能依赖相邻地址是否能读。当前不承诺对任意非法着色器的所有越界读提供隔离，单独列出未覆盖路径。销毁 A 后再发射 B，再创建 A′ 并拒绝 A 的旧句柄。运行时按稳定 ID 查找活跃对象，不能在压缩向量后继续把 ID 当下标。ID 耗尽先拒绝，防止回绕。

## 最终验收细则

此处细则补充表中的通过条件。测试里的非法调用用于模拟驱动防护，不能作为 Vulkan 对非法应用的返回码要求。

| 编号 | 新增检查和判定 |
|---|---|
| A1 | NONE 字节地址为 vertexData + primitiveOffset + (firstVertex + v) × vertexStride。索引流加字节偏移后取 i，顶点用 firstVertex + i。检查 maxVertex 和字节范围，非空 transformData 加 transformOffset 后完整读 48 字节。分别测非零 firstVertex、非零变换偏移和越界矩阵。 |
| A2 | 成功重建同一对象替换旧代 replay、sidecar 与引用，预检失败保留原有发布直至销毁。不再遍历时两种销毁顺序都要正常。以相同对象二次构建、已发布对象重建预检失败、失败清理后各表无活跃条目为证据。 |
| B1/B2 | 允许多组共享同一 stage。未使用成员与缺失类别按 0 处理，缺失编译记录拒绝。当前递归深度 1 至 8，公式用 64 位并检查下溢。每种有效入口的实际计费不大于该成员查询值。 |
| B3 | 动态状态先设后绑动态 RT 管线或连续绑动态管线均保留，绑定静态 RT 管线清空有效位。检查 Set→静态→动态→Trace 未重新设置时拒绝，静态预算不受旧动态值干扰。重录不继承。Report 的接受、忽略与终止均按实际 RET 回退，进入后续 Closest-Hit 时不再累加已退的 Intersection/Any-Hit。合法紧预算要通过。不足按实际峰值减一构造。录制或提交前能识别的非法状态返回明确错误，不置完成 fence。运行中非法 CALL 在独立负例进程触发带预算、所需字节和函数名的硬错误，不得假成功。 |
| B4 | 只接受 raygen 的 size 等于 stride 且含完整 handle。可选空表跳过。非空表支持有效对齐的完整记录，零 stride 暂不在模拟子集。用 64 字节步长读取第 1 条，32 字节位置放诱饵。拒绝类型不符和过期句柄，保留未用全零空洞。动态 hit/miss 检查使用活跃 lane 的 selector 和实际记录，终止转最终命中复用已捕获地址。Callable 本期只检查范围、对齐和非空句柄归属，不宣称任意非法 Callable 索引隔离。第五阶段补齐全零 hit、miss 组被实际选中的语义，并保留 Callable 空组语义。 |
| B4 | 活跃注册持续至 vkDestroyPipeline，跨多次 submit 有效。运行时唯一 stage ID、管线专有产物路径和链接产物共同隔离程序，不对不同管线重新使用同一个可变程序。销毁只撤销活跃注册，不改不可变代码缓存。销毁后改 shader 重建，验证新图和旧句柄拒绝。 |

Local SP 是当前调用者帧的起始偏移，frame_bytes 来自已经含对齐填充的最终机器布局。一次 CALL 检查 SP + 当前帧 + 目标帧，Report 调用 Any-Hit 时同时计入 I 与 A。A2 的旧版回收发生在新版本通过预检后、提交替换时，不能在预检前破坏旧记录。三角形 primitiveCount 为 0 时跳过输入读取检查，空 AS 的完整支持另行验收。第一、二阶段拒绝实际选中的全零 hit/miss 记录。第五阶段使用现有空 shader 入口，保证 payload 不变，禁止错调零号 shader。组类型检查包括相同成员位置的 general stage 区分。第一、二阶段在提交层拒绝多集合绑定。第五阶段已接入多集合，详见[构建与支持范围](nvk_vulkan_sim_migration.md)和[合并验收](nvk_rt_release.md)。
