# Robot时序差异：固定输入与首个分歧诊断

状态：有界修复与验证完成，2026-10-05。修复OBJ缺失属性越界后，四组完整Robot对照一致。
这是输入正确性和可重复性收尾，未新增稳定性能收益或main/default应用资格。

本轮从现有优化工作树开始，不使用vendor基线。Context480＋Private139、16SM/16W/H100；
保持当前模型参数和协议。候选默认关闭，不提升稳定架构或默认路径。Shared352不扩展优化范围。

先以exploration_only进行有界诊断；若需要模型/编译/驱动代码修复则升级heavy_l2_l3，
在实现前记录风险、字段分类和验证边界。观测文件、hash、host指针是O/V/M，
不新增硬件carrier/位宽或请求身份字段。不能用图像相同替代时序等价。

## 步骤与判断

1. 固定同一Mesa可写目录、执行目录、配置目录、输出路径、完整环境、源码/库和CPU affinity。
   同一当前库、work-frames=off连续重复，先取25000模拟周期的完整ICNT前缀。
   上限诊断明确为截断运行，不是完整图像/资源排空验收，也不计入性能。
2. 记录模拟前各buffer的device地址/大小、BLAS/TLAS绑定、已发布BVH内容与shader hash。
   host地址按对象/偏移归一化；未使用padding和TLAS中的host参考不得冒充有效数据差异。
   观测器在全部对照中保持相同；若需要依赖观测器结论，复核观测本身不改变模型路径。
3. 比较首个ICNT/RT事件，先分清输入、地址、操作/owner顺序还是cycle差异；
   若前缀未覆盖分歧，则有界增加周期范围或增加相关组件观测，避免反复盲跑完整Robot。
4. 找到根因后进行最小修复，增加能触发该错误的定向或集成检查。
   不放宽时序oracle，不把未证明的padding/随机性当作合法仲裁。
5. 在相同输入和路径下完成Robot重复、当前事件路径off/on及work-framesoff/on比较；
   图像、每owner398项PMU＋末周期、完整或可核验分段事件相同，才重新判断性能资格。
   WKND、atomic和Shared回退按修复影响选择，不重复无关已经通过的检查。

风险包括观测扰动、host地址混入模拟地址、输入BVH构建顺序变化、未初始化数据、
跨owner共享状态及调度顺序。当前均为待证假设，不作为根因结论。
构建与renderer串行执行，affinity136–159（24逻辑CPU）、构建≤16jobs；
无可写delegated quota时说明affinity不等同硬quota。稳定RTcore design/common只读。

代码基线6fac956b（结果文档HEAD0c7369dc）；原始证据位于
workspace `tmp/robot-timing-repro-20261005/`，保留上一轮失败证据不覆盖。

## 已定位的问题与修复边界

第一条 ICNT 已有地址分歧：cycle=5156/owner=0/PC=0x1c0，当前库
0x21015ab20，精确旧库 0x21015b720；差0xc00。相同 shader 文件逐字节一致。
旧库启动时两个顶点 buffer 为551991456 bytes，当前库为551989764 bytes，
相差47个36-byte顶点；两个buffer按256-byte对齐累积出上述3072-byte偏移。
不是请求到达周期先产生差异。

RayTracingInVulkan 的两个 Model::LoadModel 入口只检查整个 OBJ 的属性数组非空，
仍用缺失 corner 的 normal_index/texcoord_index=-1 去下标访问。Robot 的20个OBJ
有已定义UV与缺失UV的混合corner。真实loader的ASan定向测例确认越界读取；
UV-only测例另确认该问题，不能归因于并行RT容器。错误数据参与顶点hash/去重，
改变顶点buffer大小和后续模拟地址，从而可能改变cache映射和时序。

本轮修改只在两个入口增加非负索引条件；缺失属性保留Vertex原有初始化零值。
不修改正常UV翻转、顶点布局、模型端口/延迟、仲裁、atomic和RT ISA/ABI。
现有Vertex功能数据布局仍是Position/Normal各96bit、TexCoord64bit、MaterialIndex32bit，
总288bit/36bytes；负索引是OBJ输入解析的缺失标记，属于软件输入验证，不增加硬件字段。
这是输入正确性修复，不是Simulator架构修订；既有优化候选仍默认关闭，不提升main/default。

真实loader回归测例在RayTracingInVulkan/tests/obj_attributes/，覆盖两个入口、混合缺失
normal/UV、仅缺失UV和合法属性index0。修复前ASan失败，修复后4组ASan/UBSan通过。
修复与回归提交为RayTracingInVulkan `84bec653`；Simulator代码仍为`6fac956b`，
本轮仅增加其结果文档。

## 构建和观测设置的失败记录

所有失败现场保留，不计作模型/性能验收。输入观测器最初不能在RTLD_LOCAL依赖中
使用RTLD_NEXT；随后其constructor错误地在system()子进程中重复打开O_EXCL输出。
观测器改为仅在RayTracer进程初始化；修复后的观测运行须与无观测器ICNT完全一致。

另一次独立重链接误用了共享目录的新头文件：Model实际200bytes，而冻结旧对象136bytes，
造成初始化SIGSEGV。GDB已定位到SceneList返回时损坏的string；修正为本工作树136-byte
头文件后重新执行，不把该失败算成loader修复的功能结论。共享renderer未修改。
隔离复制的原对象和静态库重链接可逐字节复现原renderer；正式修复只替换独立副本中的
Model.cpp对象，使用本工作树实际修复源码和一致的头文件。

以下输入观测证据来自25000-cycle截断诊断，不替代后续完整验证。
原始旧统计不覆盖、不“校正”，修复输入后另立同输入对照。

## 截断输入与事件验证

修复后的current off、current on、old库＋输入观测器、current off＋输入观测器，
均在25000-cycle上限得到140676条ICNT，SHA256为
180dbd2631b0c3f06db841bd68fe44afe27f20d5ae7b61ad640f6879cd66c712。
修复后的old不再出现第一条请求0xc00偏移。观测器与无观测器前缀一致。
两个修复输入观测的780行规范manifest、实际vertex/index buffer逐字节一致。
248个BLAS整个buffer一致。按打包格式遍历TLAS，82个internal node＋248个instance leaf
覆盖[0,37056)，分配47872bytes；逐个校验并归一化StartNodeAddress/BVHAddress后，可达内容相同。
只排除遍历证明不可达的[37056,47872)尾部，保留其他字段与flags，未笼统忽略所有地址或padding。
规范化249个AS的组合hash为d78f3c50c3e3459b87295dfeae600cd62b416b54928fc8e4e5543f60e416df5a。
normalize_inputs.py保留每个buffer/AS及TLAS可达区间证据。

完整验证仍使用固定路径、固定renderer和配置，运行current events on/frames off、
current events on/frames on、current events off/frames off、精确old events on。
每臂必须退出0、16个owner各398PMU＋node_last_cycle、图像hash、完整ICNT数量/hash一致，
全部事件集合和pipeline排空；不同模式的host事件维护统计不当作硬件PMU。
任何失败停止矩阵，不继续用失配数据声明性能。

完整运行启用仅RayTracer有效的stdout筛选器，保留完整ICNT、最终记录和stderr。
其V1 Robot截断前缀仍逐字节相同；V2额外修正非目标子进程puts委托的换行，
完整WKND无观测/筛选对照均117328条ICNT、每owner模型hash
75cb4fefc16fbe1566b4ebe5e94a83367ca914e2d0c3e12bdbeccabb19f9be00、图像相同且排空。
不把筛选日志的wall下降作为replay优化收益。完整matrix的代码/库/脚本/配置冻结475文件。

## 完整验证结果

current events on/frames off 与 current events on/frames on 已完整通过：均退出0，
17170267条ICNT逐字节一致，16个owner各398项PMU＋末周期一致，最大末周期16676111，
图像一致，13类待处理集合/流水线全部排空。模型hash恢复为历史正确结果
57476589c2cc813de666d5f1b7f669932b81bcabefcd8868f227a51bce7d7f10。
ICNT hash为7e9f58c06a91c782d55f8acece653d48c94b0b46527f5e8ca79687f16d65ae94，
图像hash为190962c961775a60b8df36b92dc340562cfcff005c1200b4e09410c65cd9262f。

两组1653条PTX源位置记录的9列执行统计逐项一致，规范hash为
689839a072432a6ad92521a4cd3d42cdc74e2b06aafbc222e1958afd12d7bafe。
其中执行次数合计48895719、建模延迟合计4198328133、DRAM traffic合计13091296；
建模延迟合计不能当作host wall/CPU时间。
当前周期路径也已完整退出，ICNT、PMU、周期、图像及1653条PTX执行统计均与前两组一致。
原资格脚本把缺失completion_resident/completion_pending字段报为undrained，矩阵自动停止。
源码确认：mode=off时mailbox的全部创建/访问入口被replay_events_active()关闭；
summary只在map中存在mailbox时输出这两项及其三个计数。因此这里是未创建，不能伪造为0。
新qualify_v2.py对mode0/enabled0明确要求五项mailbox字段均不存在，对enabled1要求它们
存在且pending/resident为0；所有模式仍要求11类可见待处理集合为0，并追加实际资源终态：
completion_confirmed=quiescent=lifecycle_conserved=1，request_control/result_commit等9项为0。
同时检查owner集合恰为0–15和20个完整PTX/PTXINFO文件一致。三组均通过此显式schema检查。
保留原qualify.py、失败matrix.log与原冻结清单；未改renderer、模型库、运行脚本或配置。
精确旧库最后一组也通过上述检查。四组全部恢复为同一个历史正确模型hash，
同一个完整ICNT/hash、同一个图像/hash和同一份PTX执行统计。
这些每臂一次、带完整事件日志的运行用于正确性资格，不用于确认稳定的Robot性能收益。

| 同输入完整运行 | events | work frames | wall(s) | 聚合CPU(s) | 等价/实际资源排空 |
|---|---|---|---:|---:|---|
| current / full-events-on | on | off | 916.404 | 5246.165 | 通过 |
| current / full-frames-on | on | on | 933.849 | 5356.977 | 通过 |
| current / full-events-off | off | off | 991.726 | 5796.880 | 通过；mailbox未创建 |
| 冻结旧库 / full-prior | on | off | 945.398 | 5161.874 | 通过 |

四组gpu_sim_cycle均为16676112；owner末周期比全局结束周期小1，不能混淆。
聚合CPU是进程树CPU时间之和，可以大于wall；完整日志、启动编译和旧库预加载成本
均包含在这次运行设置中，不替代关闭详细日志、多轮交错的正式配对计时。
本轮未做Robot 1W收益实验，也未确认新的16W收益；既有WKND 1W六对6.47%结果及
16W未通过的判断保留，不把输入修复当作replay优化加速。

475项冻结源码/库/renderer/脚本/配置hash全部不变，冻结manifest hash为
9f646a2f2e5729743638acc1bd89f1bdc4186d7246b58e2d49330a6dd6b81dff。
current三组只映射当前libcudart.so，prior只映射精确冻结旧库；实际renderer均为
ece73307a6e5dea9e72034928f2bfa1840c54eb2fae7a3ba272a4b28e3cbd101。
原共享renderer未修改；没有同时启动自身多个renderer或构建。CPU affinity为136–159，
watcher恢复逃逸线程；无可写delegated quota，不声称硬CPU quota。

原始证据包括full-qualification-v2.json、instruction-stats-qualification.json、
frozen-full-verification.json、四组完整icnt.log及events.log、失败matrix.log、
normalize_inputs.py和输入规范化报告，均保留在workspace的tmp/robot-timing-repro-20261005/。
可检索的结构化摘要见[结果JSON](rtcore_robot_timing_reproducibility_20261005.json)。
compact validator仍在历史缺offset处失败；不修改旧日志，另验旧前缀、新offset及最新checkpoint hash。
扩大索引检查还发现implementation_pack及两个历史probe的3项陈旧hash；均逐字节继承自
workspace基线51f29348，文件和原索引记录都未被本轮修改。当前必要control/checkpoint hash
通过；完整历史控制状态不宣称全部通过，3项索引留在独立证据中，未扩大本轮修复范围。

## 本轮review与交付范围

主agent检查两个loader diff：仅增加per-corner非负检查；有效index0的值、V翻转和hash顺序不变，
缺失属性不触发越界，Vertex/Model布局未改。修改符合输入缺失标记的含义；无GPU架构字段增加，
无跨owner状态或同步协议变动。输入修复可能改变旧错误数据的去重/地址，因此旧Robot timing表
保留为失败证据；完整新对照另行建立，不能覆写旧结果。Model源码在本工作树修复，
共享原renderer及其源目录不写入，不把混合头文件的失败程序当正式构建。

下一步使用这份修复后的固定输入恢复replay advance热点与配对计时，重点验证native return
实际工作边界、Private139重复候选准备和blocked集合维护；大事务复制独立归因。
本轮未扩大Shared352范围、未恢复Perfect memory并行化、未变更atomic/ICNT窗口语义，
未将Simulator候选提升为稳定架构或默认路径。
