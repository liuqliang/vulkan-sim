# 将 RayTracer 的 Vulkan 驱动迁到 NVK

## 已实施的六个阶段（2026-12-12）

[实施计划与验收标准](nvk_rt_implementation.md)的第一、二阶段覆盖几何预检、AS 注册与撤销、RT 栈查询、动态栈预算、SBT 选择和管线寿命。第三至六阶段将动态 AS、Mesa 内建构建目标、资源参数和独立打包接入同一条提交路径。详细结果见[合并验收](nvk_rt_release.md)。

应用仍调用 Vulkan。模拟 ICD 使用 Mesa Vulkan runtime 与 NVK 的命令记录、布局和 shader 编译入口。队列提交时由 [AS 实现](../tools/nvk_sim/acceleration.c) 和 [RT 命令执行器](../tools/nvk_sim/rt.c) 调用仿真器。NVK 导入原始 SPIR-V，在 NIR 层处理 RT ABI，从一次 NAK 编译导出功能 PTX 与时序程序。CUDA-Sim 计算功能值，严格 NAK 逐条发射，遍历由 RT 单元计时。Python 仍负责构建、链接及校验。旧 Mesa 源码树和 `ptx_lower_instructions.py` 不参与此路径。

| 功能 | 目前可用的范围 | 限制 |
|---|---|---|
| AS 更新、复制和查询 | 预检更新资格、几何拓扑和引用代际。同址和异址 UPDATE 都重建打包数据。CLONE、COMPACT 深复制有效字节，按新 TLAS 地址修正叶引用并重新发布根。可读取压缩大小、可用位或复制到缓冲区。 | 保留已有几何子集与同步队列。UPDATE 的 CPU 构建不提供硬件 refit 耗时。复制 TLAS 后仍须保持它引用的 BLAS 存活。 |
| 描述符与参数 | 每个命令缓冲区独立维护 4 个 set，每组 32 个 binding，最多 16 个 AS。按 set、binding 升序消费动态 UBO 和 SSBO 偏移，读取时叠加到绑定快照。每个 RT 阶段保留 128 字节 push constants。专用常量随各自的 SPIR-V 进入 NVK。 | 动态缓冲区每个 binding 限一个描述符。未覆盖所有不兼容布局切换、任意 push descriptor、内联 SBT 数据或集合索引特性。 |
| 图像与采样 | 单采样 RGBA32F、RGBA8 UNORM、BGRA8 UNORM。组合采样器支持二维、二维数组及立方体，显式 LOD、归一化坐标、通道重映射、最近点、双线性和跨级线性插值，二维寻址支持重复、镜像重复和边缘钳位。 | 存储视图及复制区域各选一个 mip、一个层。不模拟立方体数组、各向异性过滤、深度比较、非零 LOD 偏置或边框色。 |
| 构建与启动 | [prepare.py](../tools/nak_rt/prepare.py) 将驱动、BVH 打包器和私有 ABI 放入固定版本的独立 Mesa 源码树。[Meson 目标](../tools/nvk_sim/meson.build) 只对模拟 ICD 包装物理设备入口。 | 保留 Vulkan-Sim 的 RTcore 数据格式、SM120 编译目标和单队列离屏模型。当前交付物适用于本地构建树，清单和环境文件使用绝对路径。 |

GPU 描述符表按 `set × 32 + binding` 定位。仅使用 set 0 时仍保留原来的 32 个指针槽。槽 128 至 133 指向按 shader 阶段区分的 push constants，和应用 set 分开。快照与表共用发射寿命。采样格式字的低 8 位为格式，高位携带过滤、寻址和通道选择，保持 64 字节记录长度。旧 PTX 对照继续使用独立构建的 Lavapipe。两套构建共享接口约定，各自拥有构建器源码，后续修改打包格式需在两边同步验证。

RayTracer 的三角形几何需要把非零 firstVertex 计入 maxVertex。重编译应用后，使用 [run_nvk_icd.py](../tests/nak_issue/run_nvk_icd.py) 的 `--renderer-sha256` 固定新二进制，同时按归档逐一比对原始 SPIR-V。省略该参数时仍要求应用二进制与硬件归档完全相同。动态栈测试通过 [Vulkan 探针](../tests/nak_issue/nvk_stack_probe.c)设置预算，用[栈校验器](../tests/nak_issue/verify_nvk_stack.py)独立读取 RTIR 函数帧，并与静态发射逐指令比较。

### 资源尺寸查询（2026-12-15）

模拟 ICD 和 NVK RT 编译器需配套构建。普通或动态 SSBO 可对最后一个运行时数组成员使用 `.length()`。应用缓冲区的 GPU 描述符从偏移 40 开始保存小端 64 位有效范围，保留 64 字节步长。NIR 在扣除 SPIR-V 成员偏移时将负值截为零，按 ArrayStride 向下取整，再转为 32 位结果。绑定时的静态和动态偏移只作用于基址。`VK_WHOLE_SIZE` 取缓冲区从静态偏移到末尾的字节数，此时动态偏移须为零。

二维存储图像的 `imageSize()` 读取 GPU 描述符偏移 24 处的宽高，取视图选中的单个 mip。二维图像描述符数组支持选择元素。二维阵列存储图像的层数查询仍会被拒绝。

### 数组、原子操作、纹理和程序化命中（2026-12-15）

普通 SSBO 和组合采样器支持定长描述符数组，包含动态一致和非一致选择。SSBO 的地址和有效范围来自同一个元素。设备作用域、Relaxed 的 32 位整数读改写由原生 NAK `atom` 与功能 PTX `atom.global` 通过 `global_atomic` 配对，沿用原有 LSU 回调。编译器会拒绝不支持的作用域、内存语义及类型。

采样图像记录的后 24 字节按顺序保存 64 位层跨度、32 位层数、16 位 mip 数、16 位标志和两个 float LOD 限制。扩展的 `txl` 使用 18 个操作数，保留原位置的 LOD，随后是第三个坐标、记录的七个尾部字和 binding。时序发射使用同一次采样产生的实际地址，最多 8 个不同的采样点。

程序化 Intersection、Report Any-Hit 和 Closest-Hit 共用所选 SBT 记录。命中属性上限为 32 字节。首次 Report 的候选写入须保留，后一次被忽略时恢复已提交属性。嵌套 Callable 的记录索引和数据属于各级调用帧。复核方法见[测试说明](../tests/nak_issue/README.md)。

## 首版实现与验证（2026-12-11）

在模拟器和配套 Mesa 的 `codex/nak-dynamic-issue` 分支，原离屏 RayTracer 已能通过 Vulkan loader 选择 Mesa 25.2.8 NVK 模拟 ICD。在队列提交时，Mesa 记录的命令依次执行上传与复制、构建 BLAS/TLAS、绑定 RT pipeline 和描述符、发射射线、复制图像到 staging buffer。RT 发射等待模拟器完成后返回队列，队列完成提交中的写入后才 signal fence。应用等待 fence 即可映射读回。[队列提交](../tools/nvk_sim/device.c) · [资源与复制](../tools/nvk_sim/resources.c) · [AS 与发射](../tools/nvk_sim/rt.c)

驱动间共享的宿主接口描述资源类型、有效地址范围、图像行跨度、四个 SBT 区域和 continuation 状态。两个驱动用同一份 RTcore BVH 构建器和 64 字节 GPU 描述符编码。严格路径仍从整份 SPIR-V 经 NVK/NIR 和本分支 NAK 后端产生功能 PTX 和时序 NAK。上游 NVK 提供物理设备、buffer、set layout 等实现，带类型的命令记录和对象生命周期使用 Mesa Vulkan runtime，队列执行、RT 对接和资源编码由本分支实现。独立的 BVH 库在构建时复用旧 Mesa 工具与 Embree；运行新 ICD 时不会加载 Lavapipe 驱动。[驱动契约](../src/cuda-sim/vsim_driver.h) · [描述符适配](../tools/nvk_sim/descriptors.c) · [构建入口](../tools/nvk_sim/build.py)

33×17 Scene 34 的两张 RGBA32F 均与原 PTX 及归档 RTX 5060 逐位相同。交换绑定的对照和四个 64×64 功能回归已列入报告。首版覆盖离屏、单队列、set 0 和单 mip 单层 2D 图像。模拟图像使用带行跨度的布局。AS 复制、压缩查询、原生 NVIDIA pushbuffer 和窗口呈现均在当前验证范围之外。[验收报告](../../../outputs/nvk-icd-submit-20261211/REPORT.md)

### 同一命令缓冲区切换 RT 管线和尺寸

严格 NAK 已验证单队列按 A→B→A 顺序执行。SM 在上一发射的 CTA、NAK 副作用、依赖屏障和调用帧全部结束后绑定下一份链接产物。不同产物使用独立的指令缓存地址，重新绑定 A 会取回 A 原来的地址。Intersection 和 Any-Hit 两张表按本次发射的 CTA 网格寻址，容量按历史最大值复用。[程序绑定](../src/gpgpu-sim/nak_issue.cc) · [RT 表](../src/cuda-sim/vulkan_ray_tracing.cc)

在已构建模拟 ICD 的 worktree 中运行以下命令，两个输出目录由脚本创建。测试让 A、B 分别使用自己的 group 0、SBT 和图像。每批三次写入分别复制到独立 staging buffer，提交一次，等待同一个 fence 后才比较全部 RGBA32F 字节。三个批次依次使用 4×4、33×17、4×4。校验器同时检查各次发射的链接指令、活跃 lane、命中与未命中返回、退休和写回。[Vulkan 用例](../tests/nak_issue/nvk_multi_pipeline.c) · [逐发射校验](../tests/nak_issue/verify_multi_pipeline.py)

```sh
bash tests/nak_issue/run_multi_pipeline.sh /tmp/nvk-aba-optimized
SIM_PROFILE=reference bash tests/nak_issue/run_multi_pipeline.sh /tmp/nvk-aba-reference
python3 -B tests/nak_issue/verify_multi_pipeline.py /tmp/nvk-aba-optimized \
  --compare-profile /tmp/nvk-aba-reference
```

优化配置在推进多周期窗口之前检查显存分区中已登记请求的 ROP 延迟，窗口只推进到能确认 GPU 仍有工作的周期。SM 最后一个 warp 退休后，前端停止调度，L1 和 RT 单元继续获得时钟。在详细时序模式下，窗口中的每个核心周期也计入占用率。校验器用同一发射、SM、动态 warp 内的指令序号配对两份记录，逐条比较绝对发射周期、每次退休的绝对周期，并比较每个发射结束时的设备累计时钟。九次发射共 71,817 条动态 warp 指令。[时钟差异定位与本轮验收](../../../outputs/nvk-dispatch-cycle-alignment-20261211/REPORT.md) · [图像与资源绑定基线](../../../outputs/nvk-multi-pipeline-20261211/REPORT.md)

RayTracer 的单帧回归用 `run_nvk_icd.py --profile reference` 生成逐周期对照，再将对照目录传给 `verify_nvk_icd.py scene` 的 `--timing-reference`。它会核对链接产物、两张 fence 后读回的图像、逐条绝对周期、整帧周期和报告的占用率。[场景验证器](../tests/nak_issue/verify_nvk_icd.py)

### 在当前工作区复现

在模拟器仓库根目录运行。预先准备 CUDA 11.8、Embree 3、系统 Vulkan 与 SPIR-V 开发头文件、glslang、Mesa 25.2.8 的 Rust、LLVM、Meson 和 Ninja 环境。`MESA_SRC` 指向单独解包的 Mesa 25.2.8 源码，`NVK_BUILD` 是专用构建目录，`workspace` 指向 graphics 工作区。首次构建需要相应的 Mesa 子项目缓存或可下载依赖的环境。

```bash
export CUDA_INSTALL_PATH=/usr/local/cuda-11.8
export EMBREE_DIR="$workspace/Simulator/embree-3.13.4.x86_64.linux"
export PATH="$CUDA_INSTALL_PATH/bin:$PATH"
export CPATH="$EMBREE_DIR/include:$CPATH" LIBRARY_PATH="$EMBREE_DIR/lib:$LIBRARY_PATH"
source ./setup_environment release
unset MESA_PATH MESA_ROOT
make -j16
python3 -B tools/nak_rt/prepare.py "$MESA_SRC"
meson setup "$NVK_BUILD" "$MESA_SRC" -Dvsim-nak=true -Dbuildtype=release \
  -Dvulkan-drivers=nouveau -Dgallium-drivers= -Dplatforms= -Dglx=disabled \
  -Degl=disabled -Dgles1=disabled -Dgles2=disabled -Dopengl=false \
  -Dllvm=enabled -Dtools=drm-shim
python3 -B tools/nvk_sim/build.py --nvk-build "$NVK_BUILD" \
  --sim-library "$PWD/lib/$GPGPUSIM_CONFIG/libcudart.so" --embree "$EMBREE_DIR" \
  --output build/nvk-sim-icd
source build/nvk-sim-icd/env.sh
python3 -B tests/nak_issue/run_nvk_contracts.py /tmp/nvk-rt-contracts --jobs 4
cc -shared -fPIC tests/nak_issue/capture_rt_images.c -o build/nvk-sim-icd/readback.so -ldl -lvulkan
cc -shared -fPIC "$workspace/Experiments/Simulator/NVK/nak-5060-20261208/capture_inputs.c" \
  -o build/nvk-sim-icd/inputs.so -ldl -lvulkan
```

已有 Meson 构建目录时，修改驱动后重跑 `build.py` 即可。它同步源码、配置私有目标并调用 Ninja。脚本生成的 `env.sh` 指定模拟库、ICD、编译器及 DRM shim。`MESA_ROOT` 在运行时仅作为产物目录。测试用例需要新的输出目录，故意非法的 SBT 和栈预算在隔离子进程中验证。普通 Nouveau ICD 和模拟 ICD 分别生成，普通驱动不链接仿真器。

可先独立运行传输测试。成功时程序输出 `NVK_SIM_TRANSFER two submissions`，并在每次 fence 完成后检查目标区和两侧的守护字节。

```sh
sim=$PWD
cc tests/nak_issue/nvk_sim_transfer.c -o build/nvk-sim-icd/transfer -lvulkan
transfer_dir=$(mktemp -d)
cp configs/tested-cfgs/SM75_RTX2060/gpgpusim.config \
   configs/tested-cfgs/SM75_RTX2060/config_turing_islip.icnt "$transfer_dir"
(
  cd "$transfer_dir" || exit 1
  export GPGPUSIM_ROOT="$sim" PTX_SIM_MODE_FUNC=0 NOUVEAU_CHIPSET=1b6
  export VK_DRIVER_FILES="$sim/build/nvk-sim-icd/nvk_sim.json" VK_ICD_FILENAMES="$sim/build/nvk-sim-icd/nvk_sim.json"
  LD_PRELOAD="$VULKAN_SIM_NVK_SHIM" "$sim/build/nvk-sim-icd/transfer"
)
```

下面核对同一帧。PTX 对照另用配套 Mesa 构建的 Lavapipe 和旧接口模拟库。在启用旧驱动的独立构建环境执行 `make MESA_PATH="$sim_mesa" SIM_LIB_DIR="$legacy_dir"`，然后将 `legacy_lib` 指向该目录的 `libcudart.so`。旧驱动构建脚本 `run_sh/rebuild.sh` 会显式传入 `MESA_PATH`。严格 NVK 路径无需 `--mesa`。`--renderer-sha256` 只允许主机程序重建，脚本仍核对所有 SPIR-V 字节。

```bash
hardware="$workspace/Experiments/Simulator/NVK/nvk-scale-5060-20261210/hardware/instance"
baseline="$workspace/outputs/nvk-nak-call-frames-20261211"
trial=$(mktemp -d "$workspace/outputs/nvk-icd-test-XXXXXX")
common=(--renderer "$workspace/Simulator/RayTracingInVulkan" --reference "$hardware"
        --renderer-sha256 bb2850f6d472141587724941c9193984e237063c4402ad7aefb5797e17fc8e4a
        --inputs-probe build/nvk-sim-icd/inputs.so --readback-probe build/nvk-sim-icd/readback.so)
python3 tests/nak_issue/run_nvk_icd.py "${common[@]}" --driver lavapipe-ptx \
  --mesa "$sim_mesa" --legacy-library "$legacy_lib" --output "$trial/instance/ptx"
python3 tests/nak_issue/run_nvk_icd.py "${common[@]}" --driver nvk --output "$trial/instance/nak"
python3 -B tests/nak_issue/verify_nvk_icd.py scene "$trial/instance" "$hardware" \
  "$workspace/Experiments/Simulator/NVK/nvk-dispatch-cycle-alignment-20261211/accepted/scenes/instance/nak" \
  "$baseline/summary.json" instance \
  --original-ptx "$workspace/outputs/nvk-scale-5060-20261210/runs/instance/ptx/mesa/gpgpusimShaders/pipeline_0"
```

绑定对照使用 `outputs/nvk-scale-5060-20261210/mixed-app` 的 raygen 和相同的 33×17 启动参数，分别运行正向绑定和 `--swap-bindings`，随后调用 `verify_nvk_icd.py bindings DIRECT SWAPPED 33 17`。四个 64×64 回归将归档参考目录改为 `mixed`、`cornell`、`shadow`、`weekend`，其中 `mixed` 也使用该 raygen。独立传输程序使用同一 ICD、DRM shim 和 SM75 配置，校验 CPU 上传、两个非零绑定偏移、重复提交和 fence。[传输用例](../tests/nak_issue/nvk_sim_transfer.c) · [逐帧运行](../tests/nak_issue/run_nvk_icd.py) · [结果校验](../tests/nak_issue/verify_nvk_icd.py)

## 原设计与能力表

以下各节保留迁移前的设计讨论，用于回溯当时的取舍。实际支持范围以本文开头的六阶段实施记录和[验收结果](nvk_rt_release.md)为准。

建议首版交付一个**以 Mesa 25.2.8 NVK 为应用入口、以 Vulkan-Sim 为执行设备的实验 ICD**。同一个离屏 RayTracer 通过 Vulkan loader 创建 NVK 对象。NVK 负责记录 Vulkan 操作，提交时把资源、构建参数和发射状态交给模拟器。Mesa 上游提供 NVK 的 Vulkan 对象实现和 NIR/NAK 编译基础。本分支负责从整份 RT SPIR-V 导出功能 PTX 和时序 NAK，CUDA-Sim 提供功能值，严格模式按 SM75 NAK 发射指令，现有 RT 单元执行遍历。首版的主要开发量在设备内存、图像布局和队列执行。[现有编译入口](../tools/nak_rt/nvk_rt.c) · [当前跨驱动调用边界](../src/cuda-sim/gpgpusim_calls_from_mesa.cc)

## 现状与首版范围

本轮用本地构建的 NVK ICD，分别配 SM75 与 GB206 的 DRM shim，调用 `vkEnumerateDeviceExtensionProperties`。两种配置都报告了 `VK_KHR_buffer_device_address`、`VK_KHR_shader_clock` 和 `VK_KHR_swapchain`。两种配置都缺 `VK_KHR_deferred_host_operations`、`VK_KHR_acceleration_structure`、`VK_KHR_ray_tracing_pipeline`。此前对 RT 管线扩展的显式设备创建探针返回 `VK_ERROR_EXTENSION_NOT_PRESENT`。这些是**设备枚举结果**，执行整帧是后面的验收项。[设备探针与记录](../../../../../Experiments/Simulator/NVK/nvk-closed-codegen-20261209/nvk/diagnostic/anyhit-body/device.txt) · [应用请求的 RT 扩展和 features](../../../../RayTracingInVulkan/src/Vulkan/RayTracing/Application.cpp)

验收对象为当前启用 `OFFSCREEN_RENDERING` 的应用二进制。它选择有 graphics queue 和 geometryShader 的设备，还请求 subgroup shader clock、shaderInt64、samplerAnisotropy、fillModeNonSolid 和 BDA。它会请求 swapchain 扩展，实际 RT 帧用普通离屏图像、图像复制和 fence，跳过 acquire/present 和 UI 绘制。启动仍会分配深度图像并转换布局。[应用构建](../../../RayTracingInVulkan/CMakeLists.txt) · [设备选择](../../../RayTracingInVulkan/src/main.cpp) · [附加 features](../../../RayTracingInVulkan/src/RayTracer.cpp) · [离屏图像](../../../RayTracingInVulkan/src/Vulkan/SwapChain.cpp) · [帧提交](../../../RayTracingInVulkan/src/Vulkan/Application.cpp)

## 能力表

“已有”指固定版本中可复用的上游实现或本分支已有的模拟能力。“拟改”与“验收”是迁移工作。本表按当前 workload 列出开发范围，完整 KHR 扩展还要逐项核对规范中的必需命令、性质与查询语义。Ray query、间接 TraceRays 和窗口呈现可单独立项。[KHR 加速结构](https://docs.vulkan.org/refpages/latest/refpages/source/VK_KHR_acceleration_structure.html) · [KHR RT 管线](https://docs.vulkan.org/refpages/latest/refpages/source/VK_KHR_ray_tracing_pipeline.html)

| 能力 | 已有 | 拟改 | 可观察的验收结果 |
|---|---|---|---|
| 驱动发现、设备创建与能力查询 | Mesa 公共 Vulkan runtime、NVK 设备和队列框架。当前启动器固定选择 Lavapipe | 单独打包模拟 ICD 和 manifest，显式选择模拟设备。接入模拟用内存、VA、提交与完成通知。接好三个缺失扩展及 features、properties，复用 Mesa 公共 deferred-operation 实现。当前应用创建管线时传入空 deferred operation | 原 RayTracer 通过原有设备筛选，创建 device。探针核对实际 ICD、扩展、十个 RT 入口、SBT 大小与对齐、递归与 scratch 限制 |
| 分配、绑定、映射与设备地址（BDA） | NVK 的 buffer、memory、VA 抽象，模拟器已有显存 | 让 `VkDeviceMemory`、映射区和模拟显存共享一致的字节视图。定义绑定偏移、别名、coherent 可见性及非 coherent 的 flush/invalidate。SBT 地址、AS 地址和 TLAS 实例中嵌入的 BLAS 地址都能解析到同一模拟地址空间 | 同一分配上验证不同偏移及重叠区间的 buffer 别名。staging 上传后按 BDA 读回正确字节，销毁重建可区分对象代次 |
| 图像、纹理、描述符 | NVK 有 image、view、sampler、set 实现，严格 shader 已读 GPU 描述符表。现适配器直接读取 `lvp_image` 和 Gallium 的布局 | NVK 将资源写入、set 绑定和 view 范围映射为现有 shader 可读表。首版为支持的离屏格式采用一致的模拟存储布局，上传、采样、storage 写、copy 与 readback 共享同一份数据。若选择 NVK 原生分块布局，需要为这些访问实现相同的分块寻址 | set 0 的 AS、两张 RGBA32F、UBO/SSBO、纹理数组含非零元素正确。用带行填充、非零绑定偏移的图像逐像素验证寻址。采用原生分块布局时加入跨 tile 边界的像素 |
| BLAS/TLAS 对象与构建 | 当前 Lavapipe 对多图元可调用 Embree，项目代码打包节点、发布根与实例引用。NVK 当前未提供这条 KHR 构建路径 | 将几何读取和节点打包从 Lavapipe 对象访问中抽出。NVK 实现大小查询、创建、构建、地址与销毁。设备构建命令在提交时读取三角形/AABB、实例变换、mask、custom index、SBT offset 和 BLAS 引用，发布到既有 RT 单元 | BLAS build → barrier → TLAS build → barrier → trace 顺序成立。双实例区分近远命中，程序几何可走 Intersection/Report。AS 引用能区分重建代次 |
| RT 管线、编译与 shader group | 本分支可从原始 SPIR-V 输出功能 PTX、逐阶段 NAK 和链接程序。应用侧创建与注册在 Lavapipe | 在 NVK 接 `vkCreateRayTracingPipelinesKHR`，传递阶段、入口、group、布局、递归深度和已有执行模式，复用现有编译器。由 pipeline 持有模块与 group→已注册 shader 的映射，失败时清理本次注册 | 固定输入和编号顺序，Scene 34 的 11 份 PTX、11 份阶段 NAK、链接程序和寄存器记录复现。两个 pipeline 可各用本地 group 0，释放其一后另一仍能发射 |
| SBT 与跨 shader 选择 | 应用按驱动报告的属性构造不透明 handle、stride 和 inline data，SM 已按 SBT 分派 | NVK 提供 group handles 和实际支持的对齐、大小、stride 范围。按四个 `VkStridedDeviceAddressRegionKHR` 解析 raygen、miss、hit、callable，保留 inline data 与合法空区域 | 读回正确 group，换 SBT 后同一 pipeline 选择不同 shader。非零 buffer 偏移、空 callable 区、多个 pipeline 能独立验证 |
| 命令记录、调度与同步 | Mesa 有 command buffer、队列和 fence 框架。普通 NVK 队列提交 GPU 命令流。目前 TraceRays 从 Lavapipe 直接接到 Vulkan-Sim | 模拟设备在命令记录时保存操作及对象引用，提交时按序执行 copy、barrier、build、bind、trace、readback。每条 trace 记录自己的 pipeline、绑定的 set、四个 SBT 区域的地址/步长/大小和发射宽高深。执行时按提交依赖解析相应内存内容。模拟写回与后续 copy 都完成后发出提交完成信号 | 同一 command buffer 录制两次不同绑定的 trace，录制后更新允许更新的数据，重复提交或 reset 重录均得到对应结果。等待 fence 后立即映射能看到第二张图 |
| 回读、离屏运行与时序来源 | 有原 PTX、Lavapipe 严格 NAK、RTX 5060 归档和双图探针。模拟侧以前还按写事件重建图像 | 启动器可分别选基线 ICD 和 NVK 模拟 ICD。保留 storage 写事件，再从 Vulkan staging 实际读两张图并交叉核对。记录驱动身份、模块摘要、`RT_NAK_ADMISSION` 和独立的 NAK 发射日志 | 同一应用在 NVK 模拟 ICD 下独立完成整帧，无 Lavapipe 驱动库依赖。实际读回、写事件、严格 NAK 发射三项能分别定位差异 |

应用在启动时用 `vkGetDeviceProcAddr` 解析以下十个名字，任一个返回空都会中止启动。开发时应区分“能解析入口”和“入口已用独立用例验证”。例如五个渲染用例的常规路径不调用 AS copy 或写 AS 查询结果，旧驱动的这两处仍是未实现入口。迁移需给可用操作真实的复制或查询语义，并用单独用例验证，再计入覆盖。研究 ICD 的五场景覆盖与通用 Vulkan 驱动的 KHR 一致性分别验收。[启动时的十个入口](../../../RayTracingInVulkan/src/Vulkan/RayTracing/DeviceProcedures.cpp) · [旧 AS 实现](../../../mesa-vulkan-sim-worktrees/nak-dynamic-issue/src/gallium/frontends/lavapipe/lvp_acceleration_structure.c)

| 类别 | 必须能解析的入口 |
|---|---|
| AS 对象与地址 | `vkCreateAccelerationStructureKHR`、`vkDestroyAccelerationStructureKHR`、`vkGetAccelerationStructureBuildSizesKHR`、`vkGetAccelerationStructureDeviceAddressKHR` |
| AS 命令 | `vkCmdBuildAccelerationStructuresKHR`、`vkCmdCopyAccelerationStructureKHR`、`vkCmdWriteAccelerationStructuresPropertiesKHR` |
| RT 管线与发射 | `vkCreateRayTracingPipelinesKHR`、`vkGetRayTracingShaderGroupHandlesKHR`、`vkCmdTraceRaysKHR` |

## 改动项与落点

| 顺序 | 落点 | 输出 |
|---|---|---|
| 1 | Vulkan-Sim 的 `src/cuda-sim/gpgpusim_calls_from_mesa.cc`、`vulkan_ray_tracing.{h,cc}`、`gpu_descriptor_table.h`，旧 Mesa 的 `lvp_execute.c`、`lvp_descriptor_set.c` | 抽出以设备地址和有明确生命周期的资源描述为参数的宿主接口。先让 Lavapipe 适配器使用它，在相同模拟地址及配置下复核既有产物与事件。把仍访问 `lvp_*`、`pipe_resource` 的图像、纹理、描述符和读回分支留在适配器内 |
| 2 | Mesa 25.2.8 的 `src/nouveau/vulkan/{nvk_instance,nvk_physical_device,nvk_device,nvk_device_memory,nvk_buffer,nvk_image}.c`、`nvkmd/`，启动器 `run_sh/run_raytracer.sh` | 交付独立 manifest、物理设备枚举与模拟设备后端，接入 allocation、VA、map 和 copy。普通 NVK 的 VA/队列概念可复用，DRM shim 的已验证用途是设备识别与离线编译。启动时区分应用 ICD、编译工具目录及每条管线的产物目录 |
| 3 | NVK 的 `nvk_descriptor_set.c`、`nvk_cmd_buffer.c`、`nvk_cmd_copy.c`、`nvk_queue.c` 与配套模拟提交实现 | 从 NVK 对象生成描述符记录，用每个 command buffer / bind point 的状态取代进程级“最后一次绑定”。先交付单 graphics queue 的传输与 fence，再将 AS build、RT dispatch 纳入同一有序队列。验证模拟设备可在无 NVIDIA 物理 GPU 的主机上完成传输 |
| 4 | NVK 新增的模拟 RT 管线和 AS 入口、旧 Mesa 的 `lvp_pipeline_rt.c` 和 `lvp_acceleration_structure.c`、现有 `tools/nak_rt/` | 接入 stage 注册、group handles、AS 构建和根发布。两个驱动仅在各自适配层解析私有结构。复用编译器子进程、Local/caller-save 规则、链接后 NAK 寄存器预算和硬件可见 ABI |
| 5 | `tests/nak_issue/compare_nvk_scene.py`、`verify_machine_frames.py`、`capture_rt_images.c` 与两套 ICD 的启动配置 | 同时记录选中驱动、实际提交、编译产物和图像字节。对新 ICD 增加 staging 字节与发射事件的对比，以及多 pipeline、两次提交、不同 binding 的小用例 |

NVK 源码以固定 Mesa 标签为基线，项目改动随分支管理，由构建步骤应用到该源码树。现有编译器安装机制与上游队列入口分别见 [prepare.py](../tools/nak_rt/prepare.py) 和 [Mesa 25.2.8 NVK 队列](https://gitlab.freedesktop.org/mesa/mesa/-/blob/mesa-25.2.8/src/nouveau/vulkan/nvk_queue.c)。目前 CUDA-Sim 直接读 Lavapipe 结构构表，绑定和 trace 接口还会收到宿主地址，因而更换 manifest 不能完成第 1–4 项。[现有描述符构建](../src/cuda-sim/vulkan_ray_tracing.cc) · [Lavapipe 的 SBT 转换与发射](../../../mesa-vulkan-sim-worktrees/nak-dynamic-issue/src/gallium/frontends/lavapipe/lvp_execute.c) · [启动器](../../../run_sh/run_raytracer.sh)

### 三个跨层约定

- **地址与生命周期。** 建议由模拟设备分配可供 shader、SBT、AS 与 copy 共同使用的设备地址。宿主映射指针只在驱动内部使用。每次合法提交保有所需的对象引用到完成，资源范围用分配身份、绑定偏移与长度检验。描述符绑定按 command buffer 记录，内存与描述符在 Vulkan 允许的更新时点可见。这样能处理别名、设备内地址嵌入以及重复提交。
- **图像与描述符。** 现有 shader 用 set 0 的 32 个 binding 指针索引表，每项数组元素是 64 字节的记录，现适配器最多支持每 binding 256 个元素。RayTracer 的 binding 1/2 是 storage 图，binding 6 是材质，binding 8 是纹理数组。首版建议在模拟设备内针对目标格式实现统一可寻址的存储，应用仍可创建 `OPTIMAL` 图像。实际分配大小、对齐、行跨度及 view 的 mip/layer 偏移须与这份存储一致。区分“应用请求的 tiling”和“模拟内存实际布局”。采用 NVK 原生分块图像时，需要扩展当前按行跨度寻址的读、写、采样和传输路径。[描述符格式](../src/cuda-sim/gpu_descriptor_table.h) · [应用绑定](../../../RayTracingInVulkan/src/Vulkan/RayTracing/RayTracingPipeline.cpp) · [Mesa 25.2.8 图像布局](https://gitlab.freedesktop.org/mesa/mesa/-/tree/mesa-25.2.8/src/nouveau/nil)
- **构建、执行与计时。** 驱动准备 shader group、BVH 和发射参数。Context480、Private139 SRAM、payload、Local 栈帧和硬件可见的描述符表遵循既有 RTcore 合约。运行时地址翻译及资源记录属于宿主接口。跨 shader CALL、Context 发布、遍历请求和图像写继续经原有严格 NAK/RT 路径执行。队列只有在该提交的写入可见后才能完成。当前没有用于给驱动搬运或 BVH 构建估算硬件周期的新模型，本轮的时序对照只统计既有 SM/RT 模型。[RTcore 与模拟器边界](../../../docs/hardware_simulator_field_contract.md) · [严格发射与调用帧基线](../../../outputs/nvk-nak-call-frames-20261211/REPORT.md)

## 分阶段验收

| 阶段 | 完成条件 | 失败时优先检查 |
|---|---|---|
| 接口等价 | 先由旧 Lavapipe 走共用宿主接口。固定原始 SPIR-V、管线状态与 stage 编号，复现 11 份功能 PTX、11 份阶段 NAK、整份 `pipeline.nak`。Scene 34 两图与既有严格 NAK 逐字节一致 | 对象提取、binding、stage ID 或编译请求变化 |
| NVK 设备与搬运 | 只选择 NVK 模拟 ICD。设备探针检查扩展、features/properties 与入口。独立小程序做 buffer 上传、带偏移 copy、图像往返、重复提交及 fence 后映射。对未支持的 feature 有可定位的查询或创建结果 | 设备后端、VA 别名、图像布局、队列或缓存可见性 |
| 第一帧 | 用原应用、相同原始 SPIR-V 与管线状态跑严格 NAK **33×17 Scene 34**。1,122 次 Any-Hit、561 次 Closest-Hit，返回逐 lane 配对。两张 RGBA32F 各写 561 像素，实际 staging 读回各 2,244 个 32 位字，分别与原 PTX 和归档 RTX 5060 逐位相同。写事件按坐标重建的两图也须与 staging 一致 | 先按 stage、group、AS 根和 SBT 区域定位，再查写入地址、行跨度与 fence。读回探针在创建两张 storage 图时补充 transfer-source usage |
| 时序来源与回归 | Scene 34 核对 `RT_NAK_ADMISSION` 的 37 GPR、NAK 发射/退休与模拟 RT 完成事件。64×64 warp 分歧、Cornell、Shadow、Weekend 的每张图与旧严格 NAK 逐字节比较。额外检查嵌套 Callable、Report 接受/忽略及双 pipeline 选择 | 同地址布局和同配置时可用 86,723 模拟周期作诊断基线。地址布局改变时先比较对象内偏移、访存序列与发射记录，再解释周期差异 |

Scene 34 两张图的基线哈希恰好相同，单靠这帧的最终像素无法检出两张图互换。增加一个给 binding 1、2 写入不同位模式的小用例。分别核对描述符指向的图像、写入坐标和各自 staging 缓冲区，交换绑定后预期数据也要随之交换。四个 64×64 用例对 5060 的既有差异按 binding 1 / 2 计，依次是分歧 0 / 0、Cornell 5 / 76、Shadow 0 / 2,559、Weekend 2,308 / 2,663 个像素。迁移回归用旧严格 NAK 的逐图散列作基线，同时保留与实机的差异明细。[逐场景基线](../../../outputs/nvk-nak-call-frames-20261211/summary.json) · [33×17 调用与图像](../../../outputs/nvk-nak-call-frames-20261211/final-entry/scene34.json) · [双图回读探针](../tests/nak_issue/capture_rt_images.c)

## 待讨论的边界

1. **命令提交模拟到哪一层？** 建议首版在 NVK 记录有类型的 Vulkan 操作，在 queue submit 执行到现有模拟器。这能研究同一应用经过 NVK 对象管理和 shader 编译后的行为。若研究目标包含 NVIDIA 命令处理器，就要把 NVK 生成的原生 pushbuffer、copy engine 命令及其同步协议纳入模拟，提交模块与验收数据都要扩展。
2. **资源格式从哪里开始追求原生一致性？** 建议首版沿用现有 RTcore BVH 和 GPU 描述符格式，使用单一模拟图像存储完成等价迁移。随后可独立选择 NVK 原生图像 tiling 或硬件描述符做对照，分别测它们对地址和访存序列的影响。这也决定首版能对 NVIDIA 资源布局作出多强的结论。
