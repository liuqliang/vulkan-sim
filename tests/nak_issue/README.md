# 用 CUDA-Sim 动态值驱动 SM120 NAK 发射

RayTracer 在 `VULKAN_SIM_NAK_MODE=timing` 时为整条 RT pipeline 编译 SM120 post-RA NAK。SM 用 NAK PC 取指，调度器使用物理寄存器、stall 和依赖屏障。CUDA-Sim 按已绑定的语义位置提供每个 lane 的数值。工作区启动器默认启用严格模式。

离屏 RayTracer 可通过 `tools/nvk_sim/run.sh` 选择 NVK 模拟 ICD，在 Vulkan 命令提交层执行资源复制、AS 构建和严格 NAK 发射。下文的旧 Lavapipe 编译和发射入口仍可用于复核基线。NVK 模拟 ICD 的构建、单独的 buffer/fence 测试、双图 staging 读回和三方比较命令见[迁移说明](../../docs/nvk_vulkan_sim_migration.md)。

## 光追目标与分段验证

模拟 ICD 和 RT 编译会话固定选择 GB206（`NOUVEAU_CHIPSET=1b6`）。构建包需重新生成。输入和恢复函数均使用 SM120。已链接的功能 PTX、各分段的 PTX、物理指令和帧布局带有目标标识，加载时检查。配置目录 `SM75_RTX2060` 提供现有硬件模型参数，不参与 RT 编译目标选择。

载入新构建的 `env.sh` 后使用支持 `sm_120` 的 ptxas 检查独立的功能分段。下例沿用 CUDA 11.8 构建模拟库，独立汇编检查使用 CUDA 12.8。整条 RT 管线包含模拟器 ABI 指令，验证它需要运行严格 NAK 用例。

~~~bash
export NVK_RT_PTXAS=/usr/local/cuda-12.8/bin/ptxas
python3 -B tests/nak_issue/verify_rt_corpus.py "$RAYTRACING_ROOT/build/linux/assets/shaders" /tmp/rt-sm120-corpus
~~~

## 独立模拟 ICD 的回归

使用 [独立构建步骤](../../docs/nvk_vulkan_sim_migration.md) 生成模拟库、Mesa 驱动与环境文件后，先加载环境，再运行接口测试。旧 Lavapipe 对照单独构建，需显式向 make 传入 MESA_PATH。以下严格模式测试只用工作目录存放着色器产物。

~~~bash
source build/nvk-sim-icd/env.sh
python3 -B tests/nak_issue/run_nvk_contracts.py /tmp/nvk-contracts --jobs 4
~~~

[合并验收](../../docs/nvk_rt_release.md)列出各用例的判据和五场景复核命令。全零 hit/miss 记录保持 payload，伪造和越界记录仍为负例。

## 光追分派和 NAK 发射依赖

加载当前构建的 `env.sh`，在仿真器源码根目录使用一个新目录。每个探针都实际运行 Vulkan 命令缓冲区。七组正例分别以 21 个 lane 核对逐位输出和调用路径。`record-short` 在仿真侧验证截断记录会在发射前被拒绝。

~~~bash
capture=$(mktemp -d)
for mode in flags identity callfirst calllast empty record record-swap record-short
do
    tests/nak_issue/run_rt_semantics.sh "$capture/$mode" "$mode" || exit 1
done
python3 -B tests/nak_issue/verify_rt_dependencies.py "$capture/record" --step 7
~~~

`--step 7` 要求同时观察到读屏障在操作数收集后释放、独立 Global 与 Local 读在途重叠、前序写确认前的独立寄存器运算。检查器还会匹配同一线程上地址和宽度都相同的 Local 写后读。阶段 5 和 6 只用于回放相应开发阶段的历史采集。

经授权后可用 `tests/nak_issue/compare_rt_hardware.sh "$capture" rtx5060` 在实机临时目录复用正例的二进制与 SPIR-V，自动校验哈希和读回。已有实机文件时可在本地使用 `python3 -B tests/nak_issue/verify_rt_semantics.py "$capture/record" --hardware "$capture/hardware/record.bin"`。实机读回用于验证功能。依赖释放时刻和模拟周期来自 NAK 发射、收集、退休及 LSU 确认记录。

## RT 资源、原子操作、纹理和程序化命中

在 graphics 根目录加载默认安装，再切换到对应的仿真器源码。各用例保留 SPIR-V、NVK NIR、功能 PTX、时序 NAK、发射记录和原始读回。需要 glslangValidator、spirv-val 和 spirv-dis。

~~~bash
source Simulator/build/rt-sim/nvk/env.sh
cd "$(cat Simulator/build/rt-sim/nvk/simulator-root)"
capture=$(mktemp -d)
for mode in image-size image-size-array ssbo-length ssbo-packed ssbo-array \
    ssbo-atomic ssbo-atomic-signed ssbo-atomic-order texture-array texture-cube texture-offset \
    proc proc-swap proc-invalid proc-short proc-wide \
    flags identity callfirst calllast empty record record-swap record-short
do
    tests/nak_issue/run_rt_semantics.sh "$capture/$mode" "$mode" || exit 1
done
~~~

`image-size` 查询同一 binding 的两个二维视图，其中一个选用 mip 1。`image-size-array` 验证不支持的 image2DArray 尺寸查询在管线创建时被拒绝。两种 SSBO 测试在同一命令缓冲区复用一条管线，连续绑定四个范围，静态输入数组步长为 8，动态绑定的末尾数组分别使用 16 和 12 字节步长。一个 fence 后检查每次发射的独立结果和保护区，并核对 PTX 与实际发射的 NAK 描述符加载。

* `ssbo-array` 在同一个 warp 内混合选择两个不同范围的绑定，核对读取、写入、长度和保护区。两个原子正例核对旧值、竞争集合、CAS、位运算、有符号和无符号最值。`ssbo-atomic-order` 要求在发射前拒绝 Acquire。
* `texture-array` 和 `texture-cube` 的四个颜色分量分别表示物理层、级、x、y。逐 lane 核对实际访问的相对地址、各级插值和最终写回。`texture-offset` 检查带显式偏移的采样被拒绝。
* `proc` 和 `proc-swap` 共用七个阶段，核对两个不同记录、两次 Report、忽略与恢复、父子 Callable 以及实际调用掩码。`proc-invalid`、`proc-short` 和 `proc-wide` 分别拒绝错误组、缺失的记录尾部和超出 32 字节的命中属性。
* 可在仿真器根目录用 `g++ -std=c++14 -Wall -Wextra -Werror` 分别编译并运行 `tests/test_gpu_descriptor_table.cpp` 和 `tests/test_sampled_image_access.cpp`，检查记录编码、奇数尺寸、立方体边界及角点。

## 共用编译依赖

先准备一个独立的 Mesa 25.2.8 源码目录。构建需要其 Meson 和 Rust 构建依赖，包括 bindgen、cbindgen 与 libdrm。以下命令在 Vulkan-Sim 仓库根目录运行，`UPSTREAM_MESA` 指向该源码目录，`SIM_MESA` 指向配套的 Mesa Vulkan-Sim 分支，`RAY_LAUNCHER` 指向工作区的 `run_sh/run_raytracer.sh`。仿真器及运行所需的 Lavapipe ICD 使用现有 release 构建。

```sh
python3 -B tools/nak_rt/prepare.py "$UPSTREAM_MESA"
meson setup build/nak-sm120 "$UPSTREAM_MESA" -Dvsim-nak=true -Dbuildtype=release \
  -Dvulkan-drivers=nouveau -Dgallium-drivers= -Dplatforms= -Dglx=disabled -Degl=disabled \
  -Dgles1=disabled -Dgles2=disabled -Dopengl=false -Dllvm=enabled -Dtools=drm-shim
ninja -C build/nak-sm120 src/nouveau/compiler/nak-vsim-compile src/nouveau/vulkan/libvulkan_nouveau.so \
  src/nouveau/vulkan/nvk-vsim-rt src/nouveau/drm-shim/libnouveau_noop_drm_shim.so
```

## 从整份 RT SPIR-V 生成两路产物

严格模式 `VULKAN_SIM_NAK_MODE=timing` 默认选择 NVK 前端，功能模式也可用 `VULKAN_SIM_RT_FRONTEND=nvk` 显式选择。模拟 ICD 将原始 SPIR-V、Vulkan stage 和入口名交给 Mesa 25.2.8 的 NVK。每条管线使用一个 `nvk-vsim-rt` 编译进程。NVK 在原始 RT stage 上完成 SPIR-V 导入和 NIR 预处理，仿真目标在 NIR 上分配 payload、hit attribute 和描述符地址。Mesa 的 `nir_lower_shader_calls` 切分 TraceRay、Callable 和 Report 的调用点及恢复函数。NAK 为每个入口和恢复函数选择、分配和调度整段指令。后端在这些 pass 前将已完成 RT lowering 的函数装入 SM120 compute 执行环境。

模拟 ICD 验证全部 group 的类型、槽位和下标，按声明取引用阶段的并集。它保留所有原始 SPIR-V 和专用化数据，只给被引用的阶段创建编译请求、注册函数并生成栈表。进程的 ID 分配仍按声明数量前进。空洞可以出现在第一项或中间，栈表按原 ID 升序存储。日志中的 `NVK_SIM_STAGE_SET` 记录起始 ID、声明数、编译数和管线内下标掩码。`run_nvk_contracts.py --cases sparse` 用两条各带两个空洞的管线验证同一 shader 的重复引用及销毁。

NVK 按角色构造互斥的目标分支，保留未匹配 ID 的检查和各角色的空记录语义。运行时通过 SBT 提供各组实际选中的 ID。仿真目标的 NIR pass 在每个 TraceRay 调用处计算子 Context 地址，写入启动参数、payload 指针与长度，并执行发布栅栏。遍历完成后，shader 用返回原因读取 SBT 记录，选择 Miss、Closest-Hit、Any-Hit 或 Intersection 的目标 ID 并执行普通 CALL。Any-Hit 返回前按接受、忽略或终止更新 Context。Report 调用的 Any-Hit 通过返回参数传递决定，Intersection 在恢复点读取布尔结果。RT 单元处理遍历及完成通知，现有 Vulkan 运行时管理加速结构、SBT、描述符和图像对象。

TraceRay 的双方通过同一指针访问 Global payload。Outgoing CallableData 属于每次调用的 Local 帧，callee 用传入的地址读写。Mesa 将跨 shader 恢复点的活跃值按需溢出到 Local。NIR 的机器调用 ABI 决定参数、返回值的槽位及每个 stage 的 outgoing block 大小。NAK 链接器在完整函数控制流上分析每个 CALL 两侧的活跃值。进入独立恢复片段的边会将目标片段私有的寄存器标记为未定义，片段内部的回边仍保留活跃值。ABI 寄存器与 Local 帧保持有效。链接器为跨 CALL 活跃的值生成成对的 Local 保存和恢复，排布全部 Local 对象。功能导出器按编译器给出的操作及偏移生成 CUDA-Sim PTX。原 PTX 对照继续使用历史的 Python lowering。

严格时序模式把各函数在最终寄存器分配后的 GPR 数写入 `pipeline.rtir` 的 `nak_registers`。入口的 CTA 预算取所有静态可达函数的最大值，包含 SM120 为 PC 预留的两个 GPR。着色器注册核对预算与 PTX 文件身份，SM 从该入口的预算计算 CTA 上限。运行日志以 `RT_NAK_ADMISSION` 记录实际使用的值。可用 `python3 -B tests/nak_issue/verify_machine_frames.py NAK_RUN_DIR --check-resume` 核对 CTA 准入、每个 CALL 的寄存器、访存宽度、线程掩码和动态 Local 字节数，并拒绝保存其他片段的私有寄存器。用 `python3 -B tests/nak_issue/verify_resume_frames.py /path/to/nak-vsim-compile` 检查恢复边和普通回边指向同一基本块的情况。

功能导出器从已分配的 NAK 指令生成 CUDA-Sim PTX。编译进程保留原生操作对象，链接器将同一批对象的寄存器、控制目标和 Local 偏移接到现有 SM ABI 上，再为链接后的函数分配寄存器并计算依赖屏障。每个可达 shader 指令保留 `stage/part/ordinal` 标识。离开 shader 的 `exit` 重定位为跳到该 shader 的 ABI 尾部。图像服务另有从 NIR 图像操作到最终写回站点的记录。默认编译器和离线 GB206 shim 位于上述构建树内，也可用 `VULKAN_SIM_NVK_COMPILER`、`VULKAN_SIM_NVK_SHIM` 指定。

```sh
VULKAN_SIM_RT_FRONTEND=nvk VULKAN_SIM_NAK_MODE=timing \
  GPGPUSIM_ROOT="$PWD" RAYTRACER_MESA_ROOT="$SIM_MESA" MODE=sim SIM_RUNTIME=source \
  SCENE=34 SHADER_TYPE=29 WIDTH=8 HEIGHT=8 SAMPLES=1 MAX_SAMPLES=1 SHADOW_RAYS=16 \
  bash "$RAY_LAUNCHER"
```

`pipeline_N.nvk/stage-ID.spv` 保存原始输入。同级 `stage-ID.nvk/` 下有 ABI NIR、各恢复函数 NIR、帧大小。每个 `part-I/` 包含 `legal.nak`、`scheduled.nak`、可重定位功能 PTX 和语义绑定。最终 CUDA-Sim 使用 `pipeline_N/*.ptx`，时序端使用 `pipeline_N.native/pipeline.nak`。发射日志中的 `object=stage/part/ordinal` 可定位普通 shader 指令。展开的 ABI 和寄存器分配产生的搬移独立计入发射流。

两路采集和 5060 读回沿用下文 Scene 34 的配置。对整份 SPIR-V 路径运行以下命令。校验器检查两张图分别逐位一致、每个像素的写入顺序、near/far Any-Hit 候选、RT 单元唤醒及记分牌写回。重编译在独立目录中使用捕获的 SPIR-V、stage、入口及管线配置，旧 Mesa 目录仅提供序列化、存储规则、退役指令检查和 PTX 文本共四个模块。校验器逐字节检查所有最终 PTX、各阶段 NAK 和整管线发射表。

```sh
python3 -B tests/nak_issue/compare_nvk_scene.py "$SCENE34_DIR" "$GPU_CAPTURE" \
  --whole-nvk --raw-storage --recompile
```

其余四例使用 `--whole-nvk --recompile` 比较最终 RGB。专门的恢复用例在 Scene 33、4×4、shader 17 使用 `report_resume.rint` 替换 `TraceReportSingle.rint.spv` 的输入。保留原 Any-Hit 跑接受分支，再以 `report_resume.rahit` 替换 `TraceReportAccept.rahit.spv` 跑忽略分支。两次均启用图像审计、NAK 发射跟踪，通过 `verify_report_resume.py ACCEPTED_NAK_DIR IGNORED_NAK_DIR` 检查 Local 恢复和两张原始图像。对嵌套 Callable，用 Scene 0、4×4、shader 15，将 `callable_frame_guard.rcall` 编译到独立资产目录、替换 `TraceCallableNested0.rcall.spv`，在原 PTX 和严格 NAK 启用图像审计。用 `verify_callable_frames.py SCENE_DIR` 验证两条实际 CALL 边以及父子 Local 对象的 guard 和返回值。上述五例使用默认专用化、标量缓冲描述符和 2D 图像。时序目标为 SM120。

## 从原仿真器 lowering 生成 NAK 的对照路径

设置 `VULKAN_SIM_RT_FRONTEND=legacy` 可单独复现实验中的旧前端。Simulator Mesa 执行 Gen-2 RT lowering，包括 Context/payload 发布、调用者保存、Local 参数、SBT 分派与描述符展开。编译器从这套 lowering 冻结全部函数、位点、谓词、调用目标、帧和 PTX 声明，形成 `vsim-rtir-2`。同一份输入可独立重编出功能 PTX、各阶段的物理 NAK 和整条管线的发射表。已支持的标量运算通过 NVK 的 NIR 指令选择器，RT 私有操作进入模拟目标的 NAK 扩展。各函数共用 NVK 的合法化、寄存器分配、调度和依赖计算。注册 shader 时核对 PTX 文件 SHA-256、函数体、Local 对象和发布注解。

```sh
python3 -B tests/nak_issue/rt_scene.py --launcher "$RAY_LAUNCHER" \
  --mesa "$SIM_MESA" --out /tmp/raytracer-nak-scene0
```

严格模式自动查找上述构建中的编译器，也支持 `VULKAN_SIM_NAK_BRIDGE` 指定可执行文件。每次创建 RT pipeline 时生成 `gpgpusimShaders/pipeline_N.native/`。其中 `pipeline.rtir` 包含全部 lowering 位置、静态调用目标与帧布局，`pipeline.nak` 是运行时发射表，每个 `MESA_SHADER_*.nak` 文件保存对应阶段及其函数的完整 post-RA 指令和依赖信息。无法翻译的操作、缺失的编译器和不匹配的产物都会使严格模式终止。

## RT 事件与值

| 操作 | NAK 发射与动态绑定 |
| --- | --- |
| 算术、分支、投票 | 普通 SM120 NAK 指令进入执行流水线。一个 lowering 位置可以对应零条或多条 NAK。分支校验实际目标，分歧与重汇合使用原生 PC。当前 `vote.sync` 支持已重汇合的成员掩码。 |
| CALL、RET 与 Local | `sim.call` 和 `sim.ret` 使用每 lane 的返回栈。调用记录原生返回 PC、调用者和被调用者的帧基址与参数，`sim.call_arg.0` 绑定被调用函数的入参。显式 Local 和 global 访问使用 NAK LD/ST。Local 对象按 CUDA-Sim 的帧分配规则布局。发射前核对原生位移和有效地址，访存完成时沿用 LSU 的合并与缓存路径。 |
| 遍历与释放 | `sim.rt_traverse`、`sim.rt_release` 使用现有 RT 单元的提交、完成与释放协议。RT 完成结果写回绑定的 CUDA 寄存器，记分牌使用同一条动态 NAK 指令的 UID。Context 发布注解附着在已有的 store 上。 |
| 图像、纹理及通用指针 | `sim.image_deref_*` 和 `sim.txl` 调用现有描述符和图像实现，实际地址及宽度交给发射的请求。`sim.local_ptr` 和 `sim.*.generic` 保留现有带地址空间标签的指针 ABI。 |

`OpSimEvent` 是模拟目标内的类型化 NAK 扩展。它携带输入和输出，参与活跃度、寄存器分配和依赖分析，输出给仿真发射器。可直接执行的 NVIDIA 机器码需要另外实现这些服务的硬件 ABI。旧前端的 CTA 驻留使用 PTXAS 资源预算，严格 NVK/NAK 入口使用链接后的 NAK 分配值。SM 周期使用仿真器配置，每个 warp 的供值事件受前序访存完成约束。

`rt_scene.py` 以相同输入分别运行 PTX 与严格 NAK，按逻辑 CTA、线程和该 lane 内的执行顺序比较调用、返回、帧、Local 地址、RT 与图像事件。它还检查每个 NAK UID 的发射与完成、事件的源位置和 lane 掩码，逐像素比较两份原始 4×4 PPM，并执行产物和绑定破坏测试。结果见输出目录的 `comparison.json`、`compiled/` 和两组日志。纯算术数值继续由 CUDA-Sim 提供，最终图像与事件的一致性验证的是这套混合执行方式。

在上述 `rt_scene.py` 命令中加上 `--nak-only`，可单独运行严格 NAK 时序验收。测试按每次 `sim.rt_traverse` 的动态 UID 核对 RT 入队、各活动 lane 的结果写回、记分牌唤醒和 NAK 完成，再沿同一 warp 的物理寄存器读写找到每个 lane 的首条依赖指令。依赖指令可以在完成的同一周期发射，此时发射记录必须排在完成记录之后。各次提交的 PC、寄存器、掩码和周期保存在 `nak_timing.json` 的 `rt_timing` 中。双路径回归在 `comparison.json` 中保存相同的 NAK 时序检查结果。

本次 4×4、每像素 1 个样本的 Scene 0 验收覆盖 10 个阶段、24 个函数。两次运行的 10 份 PTX 逐文件散列一致。严格 NAK 发射 13,149 条动态 warp 指令，其中 514 条为 `sim.*`。两条路径中每个 lane 的事件序列相同，共有 26 次调用与 26 次返回、1,090 次 Local 读与 1,090 次 Local 写、26 次 RT 提交、20 次释放、20 次 Context 发布及 32 次图像写入。16 个输出像素的最大通道误差为 0。

## 完整 NVK 的 compute 双输出

`run_full_nvk.py` 对同一个 GLSL compute shader 分别编译显式 FMA 和 `precise` 版本。每个 SPIR-V 经相同管线布局传给两个独立的 ICD。原装 NVK 提供对照。带导出钩子的 NVK 在合法化之后保存 SSA 和位点，在物理寄存器分配与调度之后保存指令、依赖与编码。功能 PTX 由前者生成，时序 NAK 由后者生成。测试把生成的 PTX 嵌入运行文件，同时逐次核对发射 PC、opcode 和结果位模式。当前 PTX 导出覆盖该用例的单基本块、常量缓冲区、算术、全局写及退出。

`NVK_ICD` 是指向私有构建的 Vulkan ICD 清单，`STOCK_ICD` 是同版本原装 NVK 清单。`TU102_SHIM` 和 `GB206_SHIM` 提供离线编译用的设备类。旧 TU102 对照依赖历史构建。以下 compute 对照与光追执行入口分开，当前 GB206 构建只在这里核对静态编译产物。

```sh
python3 -B tests/nak_issue/run_full_nvk.py --stock-icd "$STOCK_ICD" --nvk-icd "$NVK_ICD" \
  --shim "$TU102_SHIM" --chipset 162 --device 1004 --sm 75 --out /tmp/nvk-fma-sm75
python3 -B tests/nak_issue/run_full_nvk.py --stock-icd "$STOCK_ICD" --nvk-icd "$NVK_ICD" \
  --shim "$GB206_SHIM" --chipset 1b6 --device 2f06 --sm 120 --out /tmp/nvk-fma-sm120
```

## 独立 compute 用例

从仿真器仓库根目录编译 release 版，使用 CUDA 11.8、GCC 11 的 CUDA host 编译器，以及本工作区的 Embree 3.13.4。这组用例通过 `VULKAN_SIM_NAK_PROGRAM` 选择单入口清单。测试使用已编译的 `libcudart.so`、SM75 RTX 2060 配置和现有 SRAM 测试环境。输出目录须为新目录。

```sh
ulimit -c 0
python3 -B tests/nak_issue/run.py --out /tmp/nak-issue-check
```

如有多个仿真库，可用 `--library /absolute/path/to/libcudart.so` 指定。输出包含 `report.json`、每组的 `run.log`、`timing/scene.ppm` 和 `sbt-timing/sbt.bin`。`VULKAN_SIM_NAK_TRACE=1` 会记录 SM、动态 warp、指令 UID、原生 PC 偏移、活动掩码、发射和完成周期。UID 仅用于仿真观测及请求关联。

## 编译产物与动态值

| 输入 | 用途 |
| --- | --- |
| `*.comp`、`*.post-ra` | 两个 compute shader 由 Mesa NVK 25.2.8 在 TU102 目标上编译。保存 `NAK_DEBUG=print` 中 `after calc_instr_deps` 的完整指令体。 |
| `*.cu` | CUDA 入口实现相同计算，测试用 cuobjdump 从正在执行的程序提取 PTX。 |
| `*.map.json` | 手工指定语义相同的访存、分支判定与退出，固定 post-RA 文本和 PTX 指令体的 SHA-256。 |
| `export_nak_program.py` | 从 post-RA 读取控制流、物理源/目的寄存器、stall 和依赖屏障，生成清单。启动时仿真器逐条核对实际加载的 PTX，并为每个 PTX 外部效果检查唯一绑定。 |

遇到映射的事件时，CUDA-Sim 只把活动 lane 推进到对应 PTX 位置。途中可以执行纯计算、读取不可变参数，或越过已验证谓词为假的效果。活动的读写进入同一条 NAK 动态指令，保留原有的合并、缓存和返回处理。每个 warp 当前最多保留一个未完成的功能访存。后续取用 PTX 值的事件须等到它完成，写入还须等待 LSU 确认。独立原生指令可按寄存器和屏障依赖先发射。

`native_values` 可选。在指定的分支或访存处，导出器沿物理寄存器的定义回溯到 lane ID、立即数或已绑定的 64 位 kernel 参数。仿真器仅在这些位置解释谓词和地址所需的整数运算。若跨控制流合并后找不到唯一定义，导出失败。每条带原生地址计算的访存在提交前核对全部活动 lane 的 CUDA-Sim 地址。普通 ALU 指令按条发射，其数值结果由 CUDA-Sim 的对应计算提供。

## 验收范围

- **8×8 正交投影三角形**运行两个 warp。独立像素公式验证 28 个命中、36 个背景。测试逐 PC 检查活动掩码、两个调色板读掩码及 64 个像素。默认供值和原生计算谓词、读地址、写地址两种模式都必须通过。增加 80 个周期的 L2 ROP 延迟后，程序检查依赖消费者的发射随实际加载完成推迟。
- **SBT 分派**运行混合、全 miss、全 final 和全 callback 四组输入。检查 128 个 lane 的返回值和两个条件 Context 读取站点的掩码。这是 RT 分派逻辑的 compute 投影。
- 故意使用过期 PTX、缺失产物、错误谓词、错误读地址以及只在最后一个 lane 出错的写地址，均须触发明确诊断。

compute 清单接受单入口、32 lane、可由后支配栈表达的前向分支，以及普通 32 位全局读写。在支持的分支区域，掩码在后支配点合并，再发射 BSYNC。两份 fixture 分别覆盖 23 和 41 条静态 NAK 指令。ALU 类别使用当前 SM 配置的延迟，依赖屏障按动态指令完成解除，`yield` 提示进入 trace。warp 仲裁仍使用当前调度策略，CTA 驻留仍采用 PTX 资源信息。周期数用于核验依赖，硬件时序精度尚待校准。

## Scene 34 的两个图像写站点

Scene 34 使用 shader 29、每像素 1 个样本。读回脚本未指定尺寸时使用 8×8。PTX 和严格 NAK 分别将启动日志保存为 `ptx/render.log`、`nak/render.log`，逐 lane 的 `VULKAN_SIM_RT_EVENT_TRACE` 保存为各自目录的 `events`。两路均设置 `VULKAN_SIM_STORAGE_IMAGE_AUDIT=1` 记录写入全局内存的字节。NAK 另设 `ISPASS_SM_RESULT_OBSERVER=1` 记录实际寄存器读授权，将 `VULKAN_SIM_NAK_TRACE_FILE` 指向 `nak/issue` 并启用 `VULKAN_SIM_NAK_TRACE=1`。保留 `nak/mesa/gpgpusimShaders/pipeline_0.native` 编译产物。

```sh
python3 -B tests/nak_issue/wide_image.py "$SCENE34_DIR" --library "$SIM_LIBCUDART"
```

校验器按每次 NAK 图像写的 UID，将链接后操作数中的独立物理源逐个与寄存器读授权对照。原 PTX lowering 的宽指令用例要求 25 个独立源。整 shader 路径允许多个逻辑参数复用同一寄存器，本次 Scene 34 每条写指令得到 23 个独立源。从这次发射记录取出解码后的记分牌 ID，链接同一份 CUDA 11.8 仿真库，分别检查仅最后一项被占用、移除最后一项以及解除占用时的行为。两个图像绑定的逐像素写入另与描述符地址、lane 事件、预期 RGBA32F 字节和 PTX 写入比对。标准输出保留各 UID 的发射、最后一项读授权、完成周期及两张图的散列。

在 RTX 5060 上，`readback_scene34.py` 用原 RayTracer 和原资产运行相同的单帧。读回探针从实际描述符集识别绑定 1 和 2，给存储图像补充传输源用途，在 dispatch 后将两张图复制到主机可见缓冲区。`GPU_BUNDLE` 包含原可执行文件、`assets/` 和记录管线输入的 `capture_inputs.so`。将读回的目录带回仿真主机，`compare_nvk_scene.py` 同时核对 SPIR-V、管线描述、运行时发射和两张 RGBA32F 图的每个像素。

```sh
cc -std=gnu11 -O2 -Wall -Werror -shared -fPIC tests/nak_issue/capture_rt_images.c \
  -lvulkan -ldl -o /tmp/capture_rt_images.so
python3 tests/nak_issue/readback_scene34.py "$GPU_BUNDLE" /tmp/capture_rt_images.so "$GPU_CAPTURE" \
  --scene 34 --shader-type 29 --width 33 --height 17
python3 -B tests/nak_issue/compare_nvk_scene.py "$SCENE34_DIR" "$GPU_CAPTURE" \
  --whole-nvk --raw-storage
```

严格 RT 使用 `VULKAN_SIM_NAK_MODE=timing`。`VULKAN_SIM_NAK_MODE=off VULKAN_SIM_RT_COMPILER=nvk` 只执行同一份 lowering 导出的功能 PTX。以原 PTX 编译路径作基线时，使用原运行时构建，关闭 NAK 并清除 `VULKAN_SIM_RT_COMPILER`。

校验器读取提交尺寸、图像描述符、PNG 和 PPM 的尺寸。对每个 storage binding，它按行优先重建原始 RGBA32F，输出三组两两比较的像素数、32 位分量数、散列和首个差异的坐标、分量及十六进制值。任何原始位差异都会使带 `--raw-storage` 的校验返回非零，JSON 仍保留诊断。在 33×17 的 Scene 34，每行包含一个满 warp 和一个只有 lane 0 有效的尾 warp。预期每个像素依次返回两次 Any-Hit、一次 Closest-Hit，两张图各写入 561 次。

`warp_mixed.rgen` 是 Scene 34 的确定性分歧用例。将它编译为 Vulkan 1.2 SPIR-V，放入独立资产目录替换 `TraceSemantic.rgen.spv`，三路运行使用同一份替换资产。偶数 x 射线通过两个 Any-Hit 后命中，奇数 x 射线未命中。累积图 alpha 写入像素的行优先序号加一。以 `--whole-nvk --raw-storage --mixed-warp` 验证两种 CALL 掩码、每个像素的调用与返回、写入地址与两张图的 4 个分量。

## RTX 5060 的 Vulkan compute 测量

`compute_scale.comp` 在 1,024 个 64 线程工作组上执行 128 轮整数运算。两套驱动编译同一份 SPIR-V。运行时由 push constant 提供实际分配的缓冲区地址。以下命令须在装有对应 Vulkan 驱动的 5060 主机运行。

```sh
glslangValidator -V --target-env vulkan1.2 tests/nak_issue/compute_scale.comp -o /tmp/compute-scale.spv
cc -std=c11 -O2 -Wall -Wextra -Werror tests/nak_issue/bench_nvk_vulkan.c -lvulkan -o /tmp/compute-scale
python3 tests/nak_issue/measure_nvk_compute.py /tmp/compute-scale /tmp/compute-scale.spv /tmp/compute-result.json
```

脚本在每个进程只创建一条无应用缓存的管线，每个驱动预热 3 次、正式测量 31 次。GPU 时间使用同一 Vulkan 队列上的成对时间戳，预热 10 次、正式测量 51 次，每次都逐字核验 65,536 个输出。可用 `--drivers nvk` 或 `--drivers nvidia` 测量分次启动的驱动。提供 `--nvk-compile-shim /path/to/gb206-shim.so` 后，缺少原生 NVK 设备的主机仍可测 GB206 的管线创建；其 GPU 时间字段为 `null`。
