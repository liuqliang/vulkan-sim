# NVK 模拟 ICD 第三至六阶段验收

2026-12-12，基于 Mesa 25.2.8、SM75 严格 NAK、CUDA-Sim 功能值、RTcore Context480 与 Private139。在 [实施范围与构建步骤](nvk_vulkan_sim_migration.md) 所述的离屏单队列环境完成验证。该环境用于功能和时序一致性检查。RTX 5060 的比较采用已有的 620.70.06 驱动归档，本轮没有重测实机性能。

## 合并判据

[原计划](nvk_rt_implementation.md)要求 Scene 34 和 warp 分歧场景的两张 RGBA32F 与原 PTX、归档 RTX 5060 都逐位相同。Cornell、Shadow、Weekend 保留原有的跨后端差异，对每个后端分别核对迁移前的原始字节、编译产物和三方差异数量。任何新差异都会阻止合并。测试不比较 PNG 或显示器上的颜色。

| 场景 | 分辨率 | 发射并退休的 warp 指令 | 与上轮逐字节一致的 PTX 和 NAK 文件数 | NAK 对原 PTX 不同像素 | NAK 对 RTX 5060 不同像素 |
|---|---|---:|---:|---:|---:|
| Scene 34 双实例 | 33×17 | 46,512 | 23 | 0 / 0 | 0 / 0 |
| warp 内分歧 | 64×64 | 195,072 | 23 | 0 / 0 | 0 / 0 |
| Cornell | 64×64 | 2,597,336 | 21 | 5 / 5 | 5 / 76 |
| Shadow | 64×64 | 593,105 | 21 | 0 / 0 | 0 / 2,559 |
| Weekend | 64×64 | 2,887,113 | 21 | 2,649 / 2,318 | 2,308 / 2,663 |

末两列按 binding 1 / 2 列出。每像素按 16 字节核对，有任何一位变化就算一个不同像素。文件数为严格路径同上轮严格路径比较，包含各阶段的功能 PTX、时序 NAK 和链接程序。原 PTX 路径的模块另与自己的归档核对。驱动迁移没有消除三个场景已有的数值差异。

## 分项证据

- **AS 与查询**。同址 UPDATE、异址 UPDATE、CLONE、COMPACT 都在 BLAS 和 TLAS 上执行。UPDATE 将偏离相机的几何与实例移回参考位置。复制时销毁源 AS 后再遍历，三次独立读回和重建基线逐字节相同。单三角形样例的 BLAS 由 384 字节压到 192 字节，TLAS 由 448 字节压到 256 字节。检查查询可用位、读回守护字、缺少更新资格和少分配一字节的负例。
- **独立构建**。从空对象目录编译模拟库并从空 Meson 构建目录生成 NVK 工具和模拟 ICD。运行时未挂载旧 Mesa 源码，动态链接依赖无 Lavapipe 和旧 BVH 库。在同一 Meson 构建目录关闭和启用模拟 ICD，普通 `libvulkan_nouveau.so` 的 SHA-256 均为 `46050db484cc18c3506f84d0f8110693dae22c9f7e4792774e5cce1365c6f2e1`。两次上传、64 字节带偏移复制和 fence 后的守护区读回通过。
- **资源参数**。共 43 个 Vulkan 合约用例，覆盖正常发射和预期失败。资源用例的 set 0 和 set 1 同时使用 binding 3，动态 UBO 和 SSBO 以不同于声明的顺序录制偏移。跨 hit 或 miss 返回后读取动态值、偏移 16 处的 push constant 和 ID 7 的专用常量。采样视图选择第 1 层、第 1 级，实际起点为 640 字节，行跨度 64 字节。蓝色映射到红色，最近点重复和线性边缘钳位得到 16、20、16，另核对每次采样的独立地址数。
- **全零组**。按 [Vulkan SBT 语义](https://docs.vulkan.org/spec/latest/chapters/raytracing.html)，全零记录的成员均为空。仅对含空记录的表建立发射期副本，把三个 ABI 成员编码为未使用，保留原表用于验证。分别测试空 hit、空 miss 和两者同时为空，确认 payload 保持调用前的值。空 raygen、伪造仅前三个字为未使用的记录、跨管线句柄和首个越界记录均拒绝。副本保留一个只供边界诊断的物理步长，逻辑可选范围不变。
- **调用与写回**。Scene 34 的 Any-Hit 调用及返回各 1,122 次，Closest-Hit 各 561 次，每张图写入 561 个像素。另一组测试让两张图的 alpha 分别为像素序号加一和常数一。33×17 和 64×64 分别有 560、4,095 个像素可区分，交换绑定后物理图像完整对调。
- **管线与时序**。同一命令缓冲区重录 4×4 → 33×17 → 4×4，每批 A→B→A、一个 fence，读取 1,779 个像素。optimized 和 reference 的 71,817 条动态 warp 指令逐条匹配，绝对发射和退休周期差异均为零，两边累计 361,676 周期。
- **栈和恢复**。4×4 Report 接受、忽略与嵌套 Callable 均核对两张图。预算 592、592、576 字节覆盖实测峰值，591 和 575 字节的负例在预期调用处拒绝。每个动态用例独立核对 11 项组成员查询。
- **兼容性**。旧 Mesa 的 261 项 RT 测试通过。嵌套 Report 的旧断言已按 Context+428 中 HitKind 的位域修正，检查先重建打包字再解码。Python 枚举的两条弃用警告仍存在。CUDA-Sim 与 NAK 指令级用例通过，包含过期 PTX、缺失程序、错误地址和错误谓词的拒绝测试。

## 复核

[本轮证据目录](../../../../../Experiments/Simulator/NVK/nvk-finish-20261212/REPORT.md)保留命令、构建日志、接口测试、两条路径的输出与逐场景报告。先运行 [接口测试](../tests/nak_issue/run_nvk_contracts.py)、[管线校验](../tests/nak_issue/verify_multi_pipeline.py)、[栈校验](../tests/nak_issue/verify_nvk_stack.py) 和 [场景校验](../tests/nak_issue/verify_nvk_icd.py)。然后在模拟器仓库根目录用以下命令复核本轮归档。它重新读取 fence 后的两张原始图、各后端历史图和时序程序，并检查测试集合的完整性。

```bash
outputs="$workspace/Experiments/Simulator/NVK"
trial="$outputs/nvk-finish-20261212"
python3 -B tests/nak_issue/verify_nvk_release.py \
  "$trial/accepted" "$trial/contract-final" \
  "$outputs/nvk-dispatch-cycle-alignment-20261211/accepted/scenes" \
  "$outputs/nvk-scale-5060-20261210/hardware"
```
