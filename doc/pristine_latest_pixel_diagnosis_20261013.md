# Robot 跨版本像素差异诊断

状态：2026-10-13 用户请求定位1798/4096像素差异；main agent / l2_lite，观察与有界验证。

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

证据目录：`../tmp/pristine-latest-pixel-diagnosis-20261013/`。如native验证不足以确定原因，
报告剩余不确定性与具体需核对的首条ray/命中/UV边界，不将历史SPNZA结果外推到Robot。
