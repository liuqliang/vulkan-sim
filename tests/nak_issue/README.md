# 用 CUDA-Sim 动态值驱动 SM75 NAK 发射

RayTracer 在 `VULKAN_SIM_NAK_MODE=timing` 时为整条 RT pipeline 编译 SM75 post-RA NAK。SM 用 NAK PC 取指，调度器使用物理寄存器、stall 和依赖屏障。CUDA-Sim 按已绑定的语义位置提供每个 lane 的数值。默认 `off` 执行 PTX。

## RayTracer 编译和运行

Simulator Mesa 分支执行现有 RT lowering，包括 Context/payload 发布、调用者保存、Local 参数、SBT 分派与描述符展开。两个后端在这组 pass 结束后共享完整的函数、对象和标签。这里的共同程序使用本项目既有的 PTX 方言。PTX writer 输出这些指令，NAK 前端从同一份内存中的结果提取操作数、谓词、控制流与事件位置，构造 Mesa NAK SSA，调用 SM75 合法化、寄存器分配和依赖计算。注册 shader 时核对 PTX 文件 SHA-256、函数体、Local 对象和发布注解。

先准备一个独立的 Mesa 25.2.8 源码目录。构建需要其 Meson 和 Rust 构建依赖，包括 bindgen、cbindgen 与 libdrm。以下命令在 Vulkan-Sim 仓库根目录运行，`UPSTREAM_MESA` 指向该源码目录，`SIM_MESA` 指向配套的 Mesa Vulkan-Sim 分支，`RAY_LAUNCHER` 指向工作区的 `run_sh/run_raytracer.sh`。仿真器及运行所需的 Lavapipe ICD 使用现有 release 构建。

```sh
python3 -B tools/nak_rt/prepare.py "$UPSTREAM_MESA"
meson setup build/nak-sm75 "$UPSTREAM_MESA" -Dvsim-nak=true -Dbuildtype=release \
  -Dvulkan-drivers= -Dgallium-drivers= -Dplatforms= -Dglx=disabled -Degl=disabled \
  -Dgles1=disabled -Dgles2=disabled -Dopengl=false -Dllvm=disabled
ninja -C build/nak-sm75 src/nouveau/compiler/nak-vsim-compile
python3 -B tests/nak_issue/rt_scene.py --launcher "$RAY_LAUNCHER" \
  --mesa "$SIM_MESA" --out /tmp/raytracer-nak-scene0
```

严格模式自动查找上述构建中的编译器，也支持 `VULKAN_SIM_NAK_BRIDGE` 指定可执行文件。每次创建 RT pipeline 时生成 `gpgpusimShaders/pipeline_N.native/`。其中 `pipeline.rtir` 包含全部 lowering 位置、静态调用目标与帧布局，`pipeline.nak` 是运行时发射表，每个 `MESA_SHADER_*.nak` 文件保存对应阶段及其函数的完整 post-RA 指令和依赖信息。无法翻译的操作、缺失的编译器和不匹配的产物都会使严格模式终止。

## RT 事件与值

| 操作 | NAK 发射与动态绑定 |
| --- | --- |
| 算术、分支、投票 | 普通 SM75 NAK 指令进入执行流水线。一个 lowering 位置可以对应零条或多条 NAK。分支校验实际目标，分歧与重汇合使用原生 PC。当前 `vote.sync` 支持已重汇合的成员掩码。 |
| CALL、RET 与 Local | `sim.call` 和 `sim.ret` 使用每 lane 的返回栈。调用记录原生返回 PC、调用者和被调用者的帧基址与参数，`sim.call_arg.0` 绑定被调用函数的入参。显式 Local 和 global 访问使用 NAK LD/ST。Local 对象按 CUDA-Sim 的帧分配规则布局。发射前核对原生位移和有效地址，访存完成时沿用 LSU 的合并与缓存路径。 |
| 遍历与释放 | `sim.rt_traverse`、`sim.rt_release` 使用现有 RT 单元的提交、完成与释放协议。RT 完成结果写回绑定的 CUDA 寄存器，记分牌使用同一条动态 NAK 指令的 UID。Context 发布注解附着在已有的 store 上。 |
| 图像、纹理及通用指针 | `sim.image_deref_*` 和 `sim.txl` 调用现有描述符和图像实现，实际地址及宽度交给发射的请求。`sim.local_ptr` 和 `sim.*.generic` 保留现有带地址空间标签的指针 ABI。 |

`OpSimEvent` 是模拟目标内的类型化 NAK 扩展。它携带输入和输出，参与活跃度、寄存器分配和依赖分析，输出给仿真发射器。可直接执行的 NVIDIA 机器码需要另外实现这些服务的硬件 ABI。当前 CTA 驻留使用既有 PTXAS 资源预算，SM 周期使用仿真器配置，每个 warp 的供值事件受前序访存完成约束。

`rt_scene.py` 以相同输入分别运行 PTX 与严格 NAK，按逻辑 CTA、线程和该 lane 内的执行顺序比较调用、返回、帧、Local 地址、RT 与图像事件。它还检查每个 NAK UID 的发射与完成、事件的源位置和 lane 掩码，逐像素比较两份原始 4×4 PPM，并执行产物和绑定破坏测试。结果见输出目录的 `comparison.json`、`compiled/` 和两组日志。纯算术数值继续由 CUDA-Sim 提供，最终图像与事件的一致性验证的是这套混合执行方式。

本次 4×4、每像素 1 个样本的 Scene 0 验收覆盖 10 个阶段、24 个函数。两次运行的 10 份 PTX 逐文件散列一致。严格 NAK 发射 13,149 条动态 warp 指令，其中 514 条为 `sim.*`。两条路径中每个 lane 的事件序列相同，共有 26 次调用与 26 次返回、1,090 次 Local 读与 1,090 次 Local 写、26 次 RT 提交、20 次释放、20 次 Context 发布及 32 次图像写入。16 个输出像素的最大通道误差为 0。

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

使用 8×8、shader 29、每像素 1 个样本。PTX 和严格 NAK 分别将启动日志保存为 `ptx/render.log`、`nak/render.log`，逐 lane 的 `VULKAN_SIM_RT_EVENT_TRACE` 保存为各自目录的 `events`。两路均设置 `VULKAN_SIM_STORAGE_IMAGE_AUDIT=1` 记录写入全局内存的字节。NAK 另设 `ISPASS_SM_RESULT_OBSERVER=1` 记录实际寄存器读授权，将 `VULKAN_SIM_NAK_TRACE_FILE` 指向 `nak/issue` 并启用 `VULKAN_SIM_NAK_TRACE=1`。保留 `nak/mesa/gpgpusimShaders/pipeline_0.native` 编译产物。

```sh
python3 -B tests/nak_issue/wide_image.py "$SCENE34_DIR" --library "$SIM_LIBCUDART"
```

校验器按每次 NAK 图像写的 UID 核对 25 个物理源和各自的读授权。从这次发射记录取出解码后的记分牌 ID，链接同一份 CUDA 11.8 仿真库，分别检查仅第 25 项被占用、只读前 24 项以及解除占用时的行为。两个图像绑定的逐像素写入另与描述符地址、lane 事件、预期 RGBA32F 字节和 PTX 写入比对。标准输出保留各 UID 的发射、最后一项读授权、完成周期及两张图的散列。
