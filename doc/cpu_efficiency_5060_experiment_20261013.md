# 5060主机：8SM、多SM共用Worker的CPU效率实验

状态：2026-10-13全部实验完成，2026-10-14独立复核；两项候选四种配置均未通过接受门槛。
最终结果见 [结果报告](cpu_efficiency_5060_results_20261014.md)。main agent / l2_lite。
这是CPU-EFFICIENCY-OWNER-MULTIPLEX-20261013的资源/负载调整，不恢复旧36次Robot矩阵。
本机原实验已停止，保留12项atomic和8项小Robot精确资格，正式性能运行数为0。

## 资源与缩小范围

5060主机为i5-14600KF，6P＋8E cores、20logicalCPU，32GB RAM，约29GB available。
本机Robot16×16小测仍有34GB RSS峰值；缩分辨率无法去掉Robot geometry输入成本。
因此本轮选WKND scene1/shader18、32×16、2spp、bounces16，8个模拟SM。
这不是Robot性能结论；禁止混用本机Robot时间、旧16SM或旧原生Vulkan-Sim作为速度基线。

固定CPU affinity=0,2,4,6,8,10（每个P core仅一个SMT线程），CPUQuota=600%，
MemoryMax=24G、MemorySwapMax=0、core=0。不使用E core或SMT sibling。
Worker参数只计SM执行线程，不包括运行ICNT/L2/DRAM的主线程coordinator：

|SM Worker|每Worker SM|coordinator|模拟执行线程总数|
|---:|---:|---:|---:|
|2|4|1|3|
|4|2|1|5|

最多5个模拟执行线程，符合用户最多6个且含coordinator的要求，剩余P core给运行时辅助工作。
所有辅助线程也限在同一6个logicalCPU和quota内，记录真实thread affinity和CPU成本；
不能把Mesa等辅助线程数量冒充SM Worker数量，也不假称当前实现已做逐线程专用core绑定。

8SM选项改变现有硬件模型配置n_clusters=8，这是被测模型参数选择H；同轮所有臂相同。
clock、ROP160、DRAM100、cache/端口/仲裁保持当前配置。没有新硬件carrier、width/tag或容量
定义。Worker配置/目录/缓存gate为M；时间/host负载为O；hash和oracle为V。
保留Context480＋Private139、详细memory、H100、replay events和DRAM quiet，power=0。

## 两项候选与固定来源

lane观察消除、replay按需工作栈帧分别测试；三臂为off/off、lane on、frames on，不先组合。
全部正式臂使用冻结e419候选库，同一binary的off模式为主要参照；当前3e3a库先做兼容对照。
renderer为修复OBJ guard后的ece73307二进制，current shader/assets、Mesa库f4ebf904和
当前PTX lower/parser脚本；远程旧capsule只提供已匹配hash的依赖，不使用旧Simulator库。
不改生产源、default、RTcore设计/架构权限或另一storage/Perfect/synchronization资格。

## 准入、实验和接受条件

1. 独立remote capsule，复制新库/renderer/assets/配置及compiler脚本，核对完整manifest/hash。
   实际maps必须只映射选定当前/候选Simulator库与指定Mesa依赖；每run私有shader/output目录。
2. 新8SM下先跑当前库1W/H1参考，核对完整图像、8个owner×398PMU、末周期、shader、PTX
   每source行全部9列计数、ICNT stream/content、mailbox及实际资源排空。以此建立本轮模型oracle。
3. 当前库2/4W H100和候选off/lane/frames各2/4W H100共8份资格运行，对本轮oracle全部精确。
   不用旧16SM周期常数替代新模型，H1/H100模型结果必须相同。qualified源码/DSO保持冻结。
4. Standalone同址atomic：8SM当前1W/H1 oracle＋2/4W三臂H100，共7份；16次RMW保持counter16、
   ticket permutation/digest、周期/指令/ICNT、atomic completion边界。不得引用16SM的6107周期。
5. 所有资格通过才跑2/4W×off/lane/frames的六轮三臂次序，每Worker配置六种排列各一次，
   Worker配置顺序每轮交替，共36份WKND正式运行；所有Profiler/check/interpose关闭。
   逐run精确模型/图像/PMU/PTX/ICNT/资源资格；串行执行，不并跑或构建。
6. 每Worker配置每候选6对CPU中位下降>=5%、至少5对CPU下降；wall退化中位<=3%，至少5对
   wall退化<=5%。另列旧wall收益标准（5/6正向、中位>=3%）。两个百分比不混叫加速比。
   报告所有样本及各core/sibling背景负载，保留负样本，不按数据符号换host/core配置或改门槛。
7. 每run上界900秒、atomic120秒；启动时验证quota/affinity/swap=0，内存超限或任何资格失败
   停止依赖性能。每轮前6个P-core及其siblings负载连续3份采样合格才继续，等待上界10分钟；
   不改其他用户进程、governor或turbo。没有chat监视或自动唤醒，用户提醒时检查。

远程证据目录 `/home/qianliang-liu/projects/graphics/.build/cem13/`；本地同步登记目录
workspace-root `tmp/cpu-efficiency-5060-20261013/`。完成后只为此WKND/8SM/Worker预算提供
CPU效率和墙钟资格，不自动启用候选，不外推成Robot或所有RTcore负载的收益。

## 远程启动资格

106项输入/依赖冻结；当前/候选Simulator、renderer和Mesa hash与本地来源相同。
实际CPU affinity/quota、24GiB memory.max、swap.max=0验证通过，swap.current=0。
Standalone CUDA必须通过libcudart.so.11.0及LD_LIBRARY_PATH加载，并复用已有
setup_environment的CUOBJDUMP_SIM_FILE/相关PTX变量；Vulkan使用选定库LD_PRELOAD。
首次遗漏versioned CUDA加载路径、随后遗漏CUDA11 loader变量，各自失败记录保留为
attempt1-cuda-loader/attempt2-cuda-setup，没有kernel执行或性能样本。GDB定位后补齐现有环境，
没有修改Simulator代码。

7项8SM atomic全部通过：当前1W/H1以及候选2/4W off/lane/frames H100的counter、tickets、
cycle/instruction/ICNT精确一致，H100 completion fence均为1。WKND首次在生成PTXINFO前
因未打包现有generate_rt_ptxinfo.py退出，保留attempt3-ptxinfo；补齐同一脚本及其hash后
复用并重新核验atomic，只运行尚未成功的WKND。Shader18包含ANY_HIT，因此本轮22个
PTX/PTXINFO文件；校验成对完整性、精确oracle hash及每source9列计数，不沿用Robot的20常数。

当前库1W/H1新参考通过50517cycle、493056instructions、8owner×398PMU和资源/mailbox排空。
图像SHA为04c521b4fb79611ed23c51a8c47664bf47d61bdbbf4ab710a270c8c3a455bf80，
PTX389条source统计，内存峰值1525832KiB（1.455GiB）。该参考属于资格，不作性能样本；
后续所有2/4W、off/lane/frames必须与这份8SM oracle精确一致。

当前后台单元codex-cem13-5060-r4.service；startup-record.json保留资格快照、真实cgroup、
失败归档、实际library映射和新模型参考。所有正式运行继续使用同一6P-core预算。
