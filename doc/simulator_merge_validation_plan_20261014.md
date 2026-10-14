# Simulator速度优化合并验收：六场景输入与验证计划

2026-10-14。用户选择CAR、ROBOT、Bistro室外、Bistro室内、San Miguel、Hairball，
替换此前建议的性能场景组合。本次为compact_l0_l1输入调查和计划登记，未运行仿真或执行合并。
机器可读路径、metadata hash、几何header计数和加载状态见
[输入清单](simulator_merge_validation_plan_20261014.json)。

## 1. 输入位置与实际加载状态

输入仓库`/home/liuql/projects/rt-precision-research`只读，六场景已有登记：
`experiments/multiscene_matrix_20261003.json`。所有六份RQI1几何、primary rays和属性目录存在。
以下三角形/实例数从实际RQI1 header读取，是精度实验导出数据的规模；不是当前Simulator实测计数。

| 场景 | 三角形数 | 实例数 | 原始输入与当前Renderer状态 |
|---|---:|---:|---|
| CAR | 12,734,834 | 270 | `Scenes/Blender_2.77/`；当前scene9已有入口，目录301个OBJ，loader跳过空模型；需核对导入后计数及排序 |
| ROBOT | 20,610,049 | 248 | `Scenes/Blender_2.78/`；当前scene10已有入口，目录248个OBJ；需核对导入后计数 |
| Bistro室外 | 2,832,120 | 1,296 | `build/asset-downloads-20261003/bistro/Bistro_v5_2/BistroExterior.fbx`；当前无场景入口，OBJ loader不能直接加载FBX |
| Bistro室内 | 1,046,609 | 1,186 | 同目录`BistroInterior.fbx`；当前无场景入口，需输入适配 |
| San Miguel | 9,980,699 | 1,004 | `build/asset-downloads-20261003/san-miguel/san-miguel.obj`；当前有San_Miguel函数，但未加入AllScenes；旧Scenes/San_Miguel目录只有MTL、没有OBJ |
| Hairball | 2,880,000 | 1 | `build/asset-downloads-20261003/hairball/hairball.obj`；当前无场景入口，此输入为三角形网格，不将其描述为原生曲线求交验证 |

表中路径相对于精度仓库。当前Graphics Renderer的目录也已有CAR/ROBOT资产，尚未逐文件核对
它们与精度仓库的内容。CAR/ROBOT从各自`.camera`读取相机；精度导出保留相机位值。
另四项已有bounds-derived三组pilot camera，metadata明确标注需检查后才能冻结正式视角，
尤其Bistro室内不能只用包围盒外视角便宣称已覆盖内部遍历与着色负载。

精度仓库的RQI/RQC/RQA及其Math/RTX/Custom结果用于输入定位、规模和内容核对，不作为
Simulator功能通过证据。当前Renderer也没有这些格式的直接加载入口。
精度材料sidecar为受控不透明基础色适配，未覆盖原资产完整PBR/alpha/normal-map语义；
不得通过改变材质、删除纹理、烘焙/丢失实例变换或缩减几何来使性能测试容易通过。

## 2. 执行阶段

1. **输入接入与冻结。** 保留现有场景编号，新增入口或离线格式桥接单独记录。先选择能保持
   完整几何、实例变换/索引、材质/纹理和相机的加载方式，再验证导入后的数量、边界和图像。
   所有A/B共享同一冻结的Renderer、资产、camera、shader和随机种子；若测试原Renderer变化，
   另做兼容对照，不混入Simulator宿主加速归因。冻结资产/sidecar实际hash与有序加载清单。
   本次只读取几何header、统计目录和hash小型metadata，未完整扫描/哈希大型资产。
2. **低分辨率功能门禁。** 六场景从4×4、1spp开始，几何完整，不裁剪/降面。
   接着32×32、2spp验证足够非空射线工作及内存资源需求；固定shader、深度、照明和种子。
   同步在当前HEAD重跑两套storage的既有功能/资源回归与准备工具/退出/owner定向检查。
3. **同模型并行资格。** 同一模拟SM配置下，以分支1SM-Worker/H1原周期路径为reference，
   对照2/4SM-Worker，再逐步启用配置派生窗口、replay events和DRAM quiet。
   主要加速配置为Context480+Private139；默认Context192+Shared352保持既有周期路径。
   比较图像、模拟周期/指令、关键内存计数、共享仲裁/因果次序、请求响应守恒/owner路由及
   最终资源排空。独立内部日志不要求逐字一致。补测atomic、窗口端点、背压与连续kernel/退出。
4. **正式性能对照。** 目标六场景64×64、4spp。先做单对规模/资源筛查，再对稳定负载进行
   交错重复：较短负载六对，大负载三对。先冻结Worker选择，避免用正式样本挑选最快配置。
   对照当前main/最终候选，同时保留分支内同模型串行参考以区分模型校准和宿主优化收益。
   Profiler关闭、输出方式/缓存状态一致，报告wall、进程树user+system CPU、峰值内存和波动。
   准备/循环/收尾细分另外做profile-on诊断，不加入正式计时样本。
5. **实际合并候选重建。** 三仓库提交组合固定，重建实际合并树并重跑关键功能门禁。
   功能不一致或可重复的明显性能回退需定位、修复或排除对应候选；不能以总平均掩盖。

5060最多六个执行线程，包括coordinator；优先8SM、1/2/4个SM-Worker，执行线程为2/3/5。
辅助线程与子进程也限制在六个P-core affinity和600%聚合quota内。顺序跑，不用同机并行A/B
增加噪声。先评估大几何常驻内存/总时间，再排正式批次；内存不足或背景负载异常单独记录，
不悄悄换成low-poly或功能模式。强制detailed/performance仿真，避免runner自动选functional模式。

## 3. 合并与证据边界

保留源码/库hash、输入hash、逐run命令、资源状态、原始输出、比较结果和失败；使用新目录，
不覆盖旧精度研究或Simulator证据。六场景输入发现完成，接入、相机资格、功能和性能均待执行。
没有自动恢复旧Robot Worker矩阵，也没有新增Perfect/acquire/release/mbarrier资格。
旧PMU campaign继续DEFERRED；本计划的现有模型统计一致性检查不表示旧PMU语义回归通过。

按workspace AGENTS.md和process_policy，候选默认关闭且可逆；合并代码不自动推广默认路径。
并行/窗口/事件及Texture模型候选的稳定架构/默认开启仍需独立架构审查。
本次新增硬件carrier/width/tag/资源为0，未修改RTcore design/common、精度仓库或生产实现。

已有累计实现与证据：[性能总结](simulator_performance_summary_20261014.md)。
下一步先完成场景加载适配、固定相机与资产清单，再进入功能门禁，尚无后台测试任务。
