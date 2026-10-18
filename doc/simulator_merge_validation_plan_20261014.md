# Simulator速度优化合并验收：六场景输入与验证计划

用户最新调整（2026-10-14）：暂停性能测试，以有界功能验证通过作为本次合并条件，
合并后默认使用已验证的优化实验配置。六场景性能重复测量、其余四项场景加载接入继续延期，
不登记为通过。合并验证、发现的RT共享统计竞争修复、默认入口及ICNT旧统计的适用限制见
[本次合并报告](simulator_main_integration_20261014.md)。原始计划和失败证据保留如下。

2026-10-14。用户选择CAR、ROBOT、Bistro室外、Bistro室内、San Miguel、Hairball，
替换此前建议的性能场景组合。初始compact_l0_l1输入登记不运行仿真或执行合并。
执行更新：用户随后同意推进并要求降低分辨率；本轮以l2_lite准备已有CAR/ROBOT入口的
有限smoke/screen批次，正式六场景性能验收仍待功能门禁及加载接入完成。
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
   接着16×16、2spp验证足够非空射线工作及内存资源需求；固定shader、深度、照明和种子。
   同步在当前HEAD重跑两套storage的既有功能/资源回归与准备工具/退出/owner定向检查。
3. **同模型并行资格。** 同一模拟SM配置下，以分支1SM-Worker/H1原周期路径为reference，
   对照2/4SM-Worker，再逐步启用配置派生窗口、replay events和DRAM quiet。
   主要加速配置为Context480+Private139；默认Context192+Shared352保持既有周期路径。
   比较图像、模拟周期/指令、关键内存计数、共享仲裁/因果次序、请求响应守恒/owner路由及
   最终资源排空。独立内部日志不要求逐字一致。补测atomic、窗口端点、背压与连续kernel/退出。
4. **正式性能对照。** 默认改为六场景16×16、2spp，64×64/4spp移出本轮默认矩阵。
   先做单对规模/资源筛查，再对稳定负载进行
   交错重复：较短负载六对，大负载三对。先冻结Worker选择，避免用正式样本挑选最快配置。
   对照当前main/最终候选，同时保留分支内同模型串行参考以区分模型校准和宿主优化收益。
   Profiler关闭、输出方式/缓存状态一致，报告wall、进程树user+system CPU、峰值内存和波动。
   准备/循环/收尾细分另外做profile-on诊断，不加入正式计时样本。
5. **实际合并候选重建。** 三仓库提交组合固定，重建实际合并树并重跑关键功能门禁。
   功能不一致或可重复的明显性能回退需定位、修复或排除对应候选；不能以总平均掩盖。

5060最多六个执行线程，包括coordinator；按用户最新要求采用4SM、1/2/4个SM-Worker，执行线程为2/3/5。
辅助线程与子进程也限制在六个P-core affinity和600%聚合quota内。顺序跑，不用同机并行A/B
增加噪声。先评估大几何常驻内存/总时间，再排正式批次；内存不足或背景负载异常单独记录，
不悄悄换成low-poly或功能模式。强制detailed/performance仿真，避免runner自动选functional模式。

### 规模选择与第一批执行

| 阶段 | 分辨率/采样 | 用途 |
|---|---|---|
| 功能smoke | 4×4/1spp | 完整几何、加载/完成/资源回收及初步串行-并行结果对照 |
| 资格/耗时screen | 16×16/2spp | 8SM下足够CTA，检查非空工作、内存和一次运行耗时 |
| 正式对照默认 | 16×16/2spp | 通过资格后，Profiler off的重复A/B |
| 超时降档 | 8×8/1spp | 筛查不能在300秒内完成时单独另开对照，所有arm重新用相同参数；先检查完整几何准备是否才是瓶颈 |
| 有条件增档 | 32×32/2spp | 仅小档准备占比过高/工作覆盖不足、且预计耗时预算允许时另行冻结；不自动恢复64×64 |

当前RayGen按每行一个CTA（宽度≤32），4×4仅四个CTA，不以该档认证8SM加速。
降低分辨率不减少完整资产/BVH加载内存与准备工作；超时作为预算未完成记录，不伪装成功。
每场景分辨率可以不同，但同一场景所有被比较arm及Worker数必须一致，改档后不能混用旧样本。
shader/递归深度/材质/纹理与几何也不随arm改变。

第一批只调度已有入口的CAR/ROBOT：各4×4/1spp，以同一个最终库比较1SM-Worker/H1原周期
参考和2SM-Worker/H100显式events/quiet候选；两份签名一致后才运行该场景16×16/2spp筛查。
最多六次顺序probe，每次300秒上限，6P-core/600% quota、memory24GiB/swap0。
新capsule使用私有Mesa工作目录、完整资产副本及hash，来源cem16只读；这些不是main性能A/B。
后台状态仅在用户要求检查时读取，不建立自动聊天监视。

### 首批检查结果：准备阶段内存超限

用户要求检查后确认，5060的`cem17-small-probes-20261014.service`在15:18:08结束，
systemd为`Result=oom-kill`、`ActiveState=failed`、`MainPID=0`。首个CAR4×4/1spp reference
运行停在BLAS构建/打包，尚未记录RayGen launch或gpu_sim_cycle；**六项中完成0项**，
ROBOT未启动，没有功能通过或性能结果。最后一个Renderer观测约99.76秒，整组unit累计CPU
106.51秒；这些是不完整执行的诊断，不能计入加速比。

启动前连续三份CPU负载样本均合格；触发的是24GiB cgroup内存上限，不能将该上限当作
单个进程精确RSS峰值。OOM也杀掉了任务驱动，原`status.json`因此残留running；原文件不改写，
另存`observed-terminal-state.json`，以服务终止记录为准。
原日志、线程采样、配置、unit journal与失败摘要已保留到
workspace-root `tmp/simulator-merge-validation-20261014/oom-observation-20261014/`，hash在JSON。

当前没有后台仿真，未自动重试或降低几何。下一步先评估完整场景准备内存的组成与预算。
本机约618GiB可用内存，但CPU后台较重；可考虑将功能验证与正式计时分开选择环境。
进一步降低分辨率不能解决此次几何/BVH准备超限，原小分辨率及完整几何约束继续保留。

### OOM恢复：按buffer登记Simulator地址区间

上述失败随后按用户要求完成归因与修复，详见
[准备内存修复报告](simulator_prepare_memory_mapping_20261014.md)。Simulator原来每16字节保存一条
native映射，CAR已绑定的4.59GB对应约2.87亿tree records；node payload本身约19.225GiB。
改为buffer区间索引后保留原查找/重绑定/checked read/backing与锁语义，没有缩减几何或改硬件模型。

新capsule `cem18`在相同24GiB限制下完成CAR/ROBOT4×4参考/窗口对照和16×16筛查，
最大RSS分别5.403/6.820GiB；4×4两对完整签名一致。另有旧/新WKND、默认Shared和atomic
三对完整对照通过。总计12次成功模型运行、五对精确签名；两个16×16筛查尚无serial oracle。
原cem17 OOM证据与stale running文件保持不变，不能将恢复结果改写进失败run。
目前无后台测试；剩余四场景加载、相机、16×16资格和正式配对计时继续待执行。

### 继续执行：16×16同模型资格矩阵（cem19）

用户再次要求继续后，已启动独立`cem19-screen16-20261014.service`，不覆盖cem17/18。
固定修复后的同一Simulator库`b66e2a08…`（源码`4d4c4a54`）、原Renderer/Mesa、完整资产、
加载顺序与shader0。两场景各运行以下三项，共六次，先完成CAR再运行ROBOT：

| 场景规模 | SM数 | SM Worker | coordinator | 窗口与事件路径 |
|---|---:|---:|---:|---|
| 16×16/2spp | 8 | 1 | 1 | H1，events/quiet关闭，作为同模型参考 |
| 16×16/2spp | 8 | 2 | 1 | H100，events/quiet开启 |
| 16×16/2spp | 8 | 4 | 1 | H100，events/quiet开启 |

每场景两组完整签名对照，共四组；另要求参考运行实际覆盖全部八个owner。
沿用图像、周期/指令、逐owner模型计数、完整ICNT签名、PTX与资源排空检查。
Profiler关闭；现有进程/线程采样仍开启，所以计时只作资格诊断，不计作正式重复性能样本。
这也不是main与优化分支的性能对照。

启动检查已确认6个P-core affinity、600%聚合quota、24GiB内存、swap0；最多五个仿真执行线程。
单次300秒、整个队列40分钟上限。结果不一致、失败/超时、背景CPU gate不通过或输入变化
均停止队列，不自动重试。后台进度继续仅在用户要求时检查。
运行状态与原始结果位于5060的`/home/qianliang-liu/projects/graphics/.build/cem19/`，
本地启动证据在workspace-root `tmp/simulator-merge-screen16-20261014/`。
本节登记的是已调度任务，不宣称任何尚未收取的通过结果。

### 用户调整：当前矩阵改为4SM（cem20）

用户要求将仿真规模设为4个SM。已停止上述8SM的cem19队列，systemd确认MainPID=0、inactive。
停止时CAR三项完成、两组签名对照通过，ROBOT参考运行中断；原日志和状态文件保留，
其中driver的running状态由独立stop-observation说明已失效，不算作ROBOT成功结果。

新`cem20-4sm-screen16-20261014.service`使用独立配置副本，唯一硬件配置差异为
`-gpgpu_n_clusters 8 → 4`，每cluster仍为1个SM；其余输入、库、分辨率/采样和资源限制沿用。
CAR、ROBOT各以1/2/4个SM Worker重跑，每Worker分别承担4/2/1个SM，另有1个coordinator。
仍为六次运行、四组同模型签名比较；检查实际配置输出为4×1，owner范围为0–3且参考覆盖四个owner。
配置副本和修改前后hash纳入冻结证据；4SM的结果独立比较，不与8SM的周期或耗时混合。
新队列已启动，尚未收取完成结果。进度仍仅在用户要求时检查。

后续检查确认cem20六次运行和四组对照全部通过。4SM串行参考墙钟为CAR92.664秒、
ROBOT222.163秒，4Worker候选分别52.094/94.559秒；均为单次诊断计时。完整结果、
CPU时间及用户新要求的原生Vulkan-Sim补测见
[4SM结果与原生补测](pristine_4sm_supplement_20261014.md)。原生与当前版本另在本机共同补跑，
避免原生ROBOT超过5060的24GiB限制，也避免将两台机器的墙钟直接相除。

### 其余四场景的加载核查补充

只读核查确认，不能将精度实验的现有RQI/RQA导出直接视作完整Renderer输入：

- **Bistro室外/室内：** 原始输入为FBX；基础色纹理分别有132/70个唯一引用，原文件为DDS。
  当前Renderer采用tinyobjloader与`stbi_load`，需要分别解决FBX几何/材质、纹理解码与实例变换
  接入。精度导出明确只覆盖opaque diffuse，未携带完整PBR/alpha/normal-map语义。
- **实例路径：** 当前`Application::CreateTopLevelStructures`对每个Model创建一个identity
  TLAS instance；`Model::LoadModel`将OBJ shapes合入一个Model。直接转成单个OBJ会改变BLAS/
  TLAS组织，不能据此声称保留原场景实例结构。新适配应保留局部几何、mesh/instance映射和
  变换，并单独验证非identity变换到Vulkan矩阵的布局。
- **Bistro室内相机：** 找到精度仓库的
  `build/experiments/multiscene-20261003/bistro-interior-author-camera-v1/cameras.json`。
  这是可用候选，仍需与导入坐标/单位核对并预览；不能把bounds外视角直接冻结为室内正式视角。
- **San Miguel：** 现有OBJ与PNG资产可用，但当前旧入口未注册，且单个Model加载会合并shape；
  需要保留对象分组和材质索引。精度导出记录287材质、219个唯一基础色纹理引用。
- **Hairball：** 原OBJ为单个三角形网格，导出记录无材质/纹理；接入范围最小，可优先作为
  新入口验证，再接San Miguel和Bistro。仍保留完整2,880,000个三角形，不能当作曲线求交测试。

这些是接入范围与验证要求；本次未修改Renderer/着色器或将新输入认定为通过。

## 3. 合并与证据边界

保留源码/库hash、输入hash、逐run命令、资源状态、原始输出、比较结果和失败；使用新目录，
不覆盖旧精度研究或Simulator证据。六场景输入发现完成；四项新入口与正式相机仍待接入，
已调度的有限probe与最终功能/性能验收分开记录。
没有自动恢复旧Robot Worker矩阵，也没有新增Perfect/acquire/release/mbarrier资格。
旧PMU campaign继续DEFERRED；本计划的现有模型统计一致性检查不表示旧PMU语义回归通过。

按workspace AGENTS.md和process_policy，候选默认关闭且可逆；合并代码不自动推广默认路径。
并行/窗口/事件及Texture模型候选的稳定架构/默认开启仍需独立架构审查。
本次新增硬件carrier/width/tag/资源为0，未修改RTcore design/common、精度仓库或生产实现。

已有累计实现与证据：[性能总结](simulator_performance_summary_20261014.md)。
准备OOM已修复；下一步继续其余四场景的加载适配与正式相机冻结，并补16×16参考对照和正式计时；
实际dispatch路径、服务名和执行状态登记在JSON与compact控制记录中。
