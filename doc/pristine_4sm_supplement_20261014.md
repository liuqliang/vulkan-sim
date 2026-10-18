# 4SM CAR/ROBOT：原生Vulkan-Sim补测

2026-10-14，用户要求查询此前未加速数据，并补一组原生Vulkan-Sim结果。
本轮为l2_lite验证任务，不修改原生/当前Simulator、Mesa、Renderer源码或默认配置。

## 已完成的5060同模型对照

`cem20`已完成全部六次运行、四组精确对照。场景均为完整几何，16×16、2spp、shader0、
4SM（4cluster×1core），Context480+Private139。1Worker参考为H1、events/quiet关闭；
2/4Worker候选为H100、events/quiet开启，另有1个coordinator。

| 场景 | SM Worker | 墙钟秒 | CPU秒 | 相对本场景参考 |
|---|---:|---:|---:|---:|
| CAR | 1 | 92.664 | 96.541 | 1.000× |
| CAR | 2 | 62.571 | 78.529 | 1.481× |
| CAR | 4 | 52.094 | 76.508 | 1.779× |
| ROBOT | 1 | 222.163 | 228.499 | 1.000× |
| ROBOT | 2 | 121.439 | 171.302 | 1.829× |
| ROBOT | 4 | 94.559 | 166.598 | 2.349× |

同场景三项图像、周期/指令、四owner模型计数、ICNT、PTX及资源排空签名完全一致。
CAR为934614周期/1148916指令；ROBOT为2583113周期/1706813指令。
本地复核了六份完整结果、图像和PTX hash。原始日志已取回到workspace-root
`tmp/pristine-4sm-comparison-20261014/previous5060/`，审计为`5060-final-audit.json`。
这些是单次诊断计时，不是重复性能验收。1Worker参考仍保留准备阶段和地址映射等已接受的
优化，不能称为原生Vulkan-Sim或main基线。

## 原生补测设计与来源

此前原生ROBOT64×64/4spp、16SM、本机两次墙钟为6744.431和4872.895秒，均值5808.663秒；
其峰值RSS约25.8–27.7GiB，超出5060当前实验24GiB限制。旧场景参数和机器不同，不能直接
与上表相除。因此新补测在内存充裕的本机，为CAR和ROBOT各跑一组原生/当前4Worker对照，
同一机器、同六个CPU核、相同4SM/16×16/2spp/shader0，顺序运行共四次。

原生三仓库保持tracked clean：

- Simulator：`a3056d184d5d72fa08de8c1491e4bf75a3ef4809`。
- Mesa：`b2255c0c40b43f3a3b2fba019c33553802d4d18d`。
- Renderer：`cbedd466a2911b28ad8885aa04f0cfdbfc976919`。

原生库SHA256 `2f6a3e13…`，沿用此前实际验证通过的构建；Mesa为此前debug/b_ndebug=true构建，
其来源和构建差异保留在manifest，不将其包装成统一构建条件下的纯算法加速。
当前库为`b66e2a08…`、Mesa为`72a3eb26…`，与5060本轮完全相同。原生采用其配套Renderer/
shader，当前版采用其配套版本；CAR/ROBOT的SceneList加载函数逐字一致，原生不加入地址索引修复。

共同GPU配置相对于此前已通过的原生配置仅将cluster数16改为4。
1348个场景文件逐一与5060输入hash匹配。两端文件系统的目录遍历顺序不同，因此冻结本机
顺序供两种版本共同使用，并检查运行前后未变；不得宣称本机与5060具有相同的实例编号次序。
每run使用独立Mesa工作目录，保留完整stdout；两种版本均不使用此前的stdout过滤器。
按实际加载库、完整输出图像、模拟完成、实际4SM配置、CPU affinity校验每次运行，当前版
另检查资源排空。记录wall、user/system CPU、RSS、周期/指令及跨版本像素差异。

执行上限为六个CPU核、600% quota、64GiB内存、swap0；每次1800秒、队列9000秒。
原生与当前模型/指令路径不同，跨版本图像差异如实报告，不以精确相等作为必然前提，
也不将端到端比值当作相同工作量的host-only收益。四场景加载及正式重复验收仍未完成。

## 启动状态与证据

前两次CPU gate失败，尚未创建任何Simulator进程；记录保存在`attempt1-load-gate/`与
`attempt2-load-gate/`。第二次选核后到启动间负载发生变化，故第三次将三次采样、选核和启动
放在同一操作内，缩短间隔。最终选择六个不同物理核`57,65,68,81,82,94`，quota/门槛未放宽，
unit为`codex-pristine-4sm-20261014-r3.service`。启动后的三次负载gate均通过，开始原生CAR。
脚本、两套库/资产、shader转换器、配置与加载顺序共1507项冻结。
本节记录启动计划，结果待收取；后台仍仅在用户要求时检查，不设置自动聊天监视。
运行目录为workspace-root `tmp/pristine-4sm-comparison-20261014/`；私有Mesa路径使用
较短的`tmp/p4-20261014/`以满足旧实现的路径缓冲区限制。

## 用户检查：原生CAR完成，后续CPU gate停止

已完成1/4项，原生CAR正常退出：wall102.744618秒，user144.953655秒、system7.006744秒，
合计CPU151.960399秒，峰值RSS21.085GiB；577616模拟周期、864810指令。
完整16×16图像生成，另行复核图像hash/维度与原始日志周期/指令计数通过。

随后`car-latest4`启动前，所选六核的平均背景负载19.48%，其中一个核94%，超过单核50%
门槛。队列记录`waiting_for_resources`并退出，systemd为inactive/MainPID0/Resultsuccess；
不是Simulator崩溃，也没有进行自动重试。本机优化CAR和ROBOT两项均未运行，完成对照0组。
因此不能将本机102.745秒与5060的52.094秒相除来报告加速比，跨版本图像比较也尚未完成。
原状态和运行记录保留；观察摘要为`tmp/pristine-4sm-comparison-20261014/user-check-partial.json`。
