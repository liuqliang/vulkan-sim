# Robot 跨版本像素差异诊断

状态：2026-10-13 有界图像、native GPU消融与源码诊断完成；main agent / l2_lite。
没有修改Simulator、渲染器、shader或production/default行为，Worker扩展矩阵仍暂停。

复用已完成的原生/当前Robot64×64/4spp结果，核对逐通道误差、阈值分布、空间分布和源码。
同版本两次图像完全一致，因此先调查确定性的输入与功能路径差异。场景资产不变不代表
OBJ解析后的顶点、法线、UV或AS输入相同；当前应用已有缺失corner索引修复，原生应用没有。

先验证真实运行使用的应用和shader：随机数/散射主体、normal/UV读取、输出format、采样器
声明，以及原生closest-hit保存与当前typed求交/提交。区别已确认事实与未证实的根因比例，
不把像素数或代码差异直接等同于某一缺陷的因果贡献。

若本地NVIDIA GPU有资源，用相同Robot输入与已冻结的当前shader做native64×64/4spp参考，
优先比较现有修复前/修复后应用二进制（其差异仅Model.cpp）。这是loader消融，不是
原生Vulkan-Sim/当前RTcore的GPU配置实验。每次最长180秒，独立capsule，清除Simulator
预加载与ICD，明确选择NVIDIA ICD；CPU仍限24 logical cores和2400% quota，core=0。
GPU运行只用于功能参考，不复用它的墙钟做Simulator性能结论，不改变任何production路径。

原始性能证据与冻结文件保持不动。统计、绘图、来源hash与定位说明属于O/V；新增硬件
carrier/字段/标签/容量为0。保留Worker矩阵暂停状态，不重跑大型性能矩阵。

证据目录：workspace-root `tmp/pristine-latest-pixel-diagnosis-20261013/`。如native验证不足以确定原因，
报告剩余不确定性与具体需核对的首条ray/命中/UV边界，不将历史SPNZA结果外推到Robot。

## 结果：差异规模

取已验证完整的pristine-r1/latest-r1图像，同版本两次重复分别逐像素相同。
统计显示RGB编码后的8-bit显示值，不是线性辐射度误差，坐标以文件左上角为(0,0)。

|每像素三个通道中的最大绝对差|像素数|占全部4096像素|
|---|---:|---:|
|0|2298|56.10%|
|1–2|360|8.79%|
|3–10|573|13.99%|
|11–50|762|18.60%|
|51–255|103|2.51%|

1798像素不同（43.90%）；4641通道不同。全图通道MAE=6.216797/255，
RMSE=15.137924/255，最大差169/255。865像素至少一通道差>10，103像素差>50，
因此不能统称为末位舍入。当前相对旧版的RGB平均有符号变化为(-2.2224,-1.5095,-1.7261)。

## 新增真实GPU参考和loader消融

本地RTX4090运行scene10、shader0、64×64、4spp、bounces16；两个已有应用二进制
只隔离Model.cpp缺失normal/UV索引guard修复，其余冻结对象、当前shader、scene相同。
不是原始应用全部源码/原始shader的native复现，也不是RTX2060/5060时序校准。
输出PNG解码为RGB后与Simulator P3 PPM比较，方向检查确认identity比翻转误差小。

- before应用SHA256：7fceb7a3be9e3329f31557b4a49bccc5904057ec9d34b94a72553a5ff8aae7d1。
- after应用SHA256：ece73307a6e5dea9e72034928f2bfa1840c54eb2fae7a3ba272a4b28e3cbd101。
- 相同NVIDIA ICD、相同24 logical CPU affinity、cpu.max=2400000 100000、core=0；
  无Simulator预加载。实际maps记录NVIDIA RTcore库、/dev/nvidia0，无cudart/Lavapipe。
- 两次均exit0、无timeout，完整输出64×64 PNG，PNG SHA256均为
  e07bbb72e114b98eb38a6b939ac5d7ddf1fc7afd0c2b98a331a642c893bdde21。
- **loader修复前后图像完全相同**。不能将旧版已证实的OBJ越界问题直接当作本次
  图像主因；这次native消融未观察到画面影响。越界修复对输入布局/地址的影响及其
  历史ASan证据仍然成立，不能据此声称越界无害或所有加载环境均无图像影响。

|与相同当前shader的RTX4090参考比较|完全相同像素|不同像素|通道MAE|RMSE|最大差|
|---|---:|---:|---:|---:|---:|
|原生Vulkan-Sim|2302|1794|6.230469|15.193795|169|
|当前Simulator|3975|121|0.329427|3.129710|87|

当前版MAE相对旧版减少94.7126%，完全相同像素占97.05%。1798个跨版本变化像素中，
1695个当前值与native完全相同；22个旧值与native完全相同；81个两者均不同。
另有18个两Simulator相同但均与native不同。不是所有像素单调改善。

例如(51,27)旧版=(177,177,177)，当前=(9,8,18)，native=(9,8,18)；
(36,36)旧版=(0,0,0)，当前=native=(111,126,144)。这些差异不是输出量化的一两级。

## 功能实现核对与归因边界

随机数主体、相同seed、路径追踪的采样/反弹/散射公式没有改变。shader0 raygen明确
使用gl_RayFlagsOpaqueEXT。输出声明rgba8→rgba32f、采样器数组和索引声明有变化，
所以不能把所有shader代码或功能输入宣称为逐字节相同。

原生`baselines/pristine-v2/vulkan-sim/src/cuda-sim/vulkan_ray_tracing.cc:920–936`
仅用`world_thit < min_thit`保护距离更新；`closest_leaf/instanceLeaf`、变换、object ray、
object t仍在命中落入原始Tmin/Tmax时无条件覆盖。若后访问的较远triangle已经排入栈，
或其AABB入口没有被当前最近距离剔除，就可能保留先前较近t，却改成较远primitive的身份。
这是源码中可确定的功能缺陷条件，不是线程调度或PMU统计差别。例如先命中A(t=5)，
再访问B(t=8)，该代码会保留距离5但改写身份为B。

当前`src/cuda-sim/rtcore_v05_typed_primitive_kernel.cc:465–471`要求candidate更近，
`rtcore_v05_primitive_result_semantic_applier.cc:162–174`再次验证更近后才能提交相关命中事实。
距离、身份、结果作为同一candidate处理，和原生逻辑有实质区别。

原生在`:1081–1084`先用object ray+t重建交点，再在`:1171`重新求重心坐标。
当前typed triangle kernel在Möller–Trumbore求交过程中直接产生两个重心分量
（`:421–434`），并随candidate保存（`:465–466`）。公式在实数下可以等价，浮点运算路径
不同；normal/UV插值与后续反弹能够放大数值差别。仅凭此不能把每个亮度变化都归给舍入。

**目前证据支持旧版与当前功能求交/命中处理存在差异，且当前最终图像整体更接近真实GPU。**
不能从跨版本图片不相同直接推断Worker并行或事件驱动破坏结果；此前相同当前功能基线的
Robot完整replay off/on、候选组合回归图像完全一致，见
[固定输入后的回归](rtcore_robot_timing_reproducibility_20261005.md)。
但本轮没有采集Robot各sample/各bounce的首个命中分叉，不能声明上述closest缺陷或重心
计算变化分别解释了多少像素，更不能把全部1798像素归因到某一个函数。

当前与native剩余121个差异像素包含38个差1–2、31个差3–10、47个差11–50、5个差>50，
最大差87；不声明当前与真实GPU完全等价。若继续正确性定位，先对这5个大误差像素记录
sample、bounce、ray origin/direction、tmin/tmax、instance/primitive、hit t、bary、normal/UV，
以首个分叉区分求交数值/选择、属性插值和纹理采样。不要重开大型Worker性能矩阵。

原先6.066×结果继续仅为不同功能/时序模型的实际端到端比较，不因更接近native图像而
自动变成等工作量、纯host优化倍率。

## 证据与验证

结构化结果：[JSON](pristine_latest_pixel_diagnosis_20261013.json)。详细逐像素统计、
native结果/maps/stdout、方向检查、像素例子、四图对照和可重运行分析脚本位于
`tmp/pristine-latest-pixel-diagnosis-20261013/`（workspace-root相对路径）。
`native.py`每个native运行有180秒上界，实际完成；`analyze.py`可离线重跑。
最终重新hash性能实验冻结的661文件，全部未变。没有生产源代码、模型或默认值改动。
