# 22 · GGUF 可选依赖与旧环境旁路修复

## 为什么已有 CUDA 环境还缺解析器

基线 `2d3dc438`。排查时分别验证三个条件：权重缓存能否命中、xllamacpp 能否使用 GPU、该版本的显存估算能否读取 GGUF。前两项成功仍可能缺少 Python 解析器。上游 v4.2.0 和当前 4.3.0 的 `core/virtual_env_manager.py` 引擎模板声明 xllamacpp>=0.2.6。4.3 的 `model/_llamacpp.py` 按 estimate_gpu_layers 是否存在选择估算路径。旧轮子即使 CUDA 可用，缺少解析器也会影响动态放置。直接把 gguf 加在 MT3 卡片上会漏掉同引擎其他模型，也无法修复已被判为可复用的旧环境。

## 修复路径与取舍

- xf-runtime 在确定引擎后重新计算 CUDA 选择，首次建环境、旧环境复用、等锁后再查和安装后发布都采用同一依赖判定。模型名不参与规则。禁用独立环境时不修改底座。
- LLM、Embedding、Rerank 的 llama.cpp 使用目标解释器及实际 ABI 路径检查 estimate_gpu_layers 和 GGUFReader、GGUFValueType。原生 fit 路径无需强装。CUDA 专用索引仍只选引擎轮子，解析器走普通 [uv 求解](https://docs.astral.sh/uv/pip/compatibility/)，继承源、排除项和约束，补装后再探测。保留动态估算和原回退。
- 已发布环境不原地改包。若 +xf-deps1 也不兼容，持目标锁在同 ABI 的 +xf-deps2 旁路构建。安装标志存在或缺就绪标志时不可复用。两代已发布旁路都不兼容时返回失败，不无限新建。
- 图像和视频 Diffusers 仅在指定 gguf_quantization 或 gguf_model_path 时补 gguf>=0.10.0、accelerate>=0.26.0。已有显式版本保留并追加最低约束。依据本地 diffusers/quantizers/gguf/gguf_quantizer.py 以及上游 image/stable_diffusion/core.py 和 video/diffusers.py。MiniCPM-OCR、TeleOCR 直接构造 Server，不套用估算器规则。
- vLLM 的 GGUFv2 路径区分[内置量化实现](https://github.com/vllm-project/vllm/blob/v0.11.2/vllm/model_executor/layers/quantization/gguf.py)和[外置插件](https://docs.vllm.ai/en/latest/features/quantization/gguf/)。按已选 wheel 路径和元数据检查解析器约束及[插件入口](https://github.com/vllm-project/vllm-gguf-plugin/blob/main/pyproject.toml)，补插件时锁住已选引擎版本。依赖计划键隔离普通格式与可选插件。其他引擎不因文件名含 GGUF 就加包。

## 定向核验

扫描 4.3 安装包下 397 个模型 JSON。模板含 llama_cpp 或 xllamacpp 且未显式声明 gguf 的有 LLM 88、Embedding 5、Rerank 4。这是候选计数，实际是否缺包由目标解释器决定。对比真实模板普通与量化清单，13 个 image、1 个 HunyuanVideo 在 model_src 下声明，另 1 个 Z-Image-Turbo 在顶层声明。初版扫描断言 14/15，补查后合计 15/15。FireRed-Image-Edit-1.1 已有显式约束，仍保留更严格的 accelerate 下限。

Rust 前段 5 项定向通过，追加视频与 vLLM 分流 1 项通过。Python 前段 11 项通过，追加 4 项通过（内置版本约束、插件入口与解析器、计划键隔离、真实 uv 离线安装模拟 wheel）。计划键测试首次清空环境漏设用户目录，修正测试夹具后只重跑这一项。未在本机实跑 vLLM、媒体或向量模型，清单对拍不代表这些引擎 GPU 实测。

## MT3 两轮实测

原始证据为工作区 audit/.engine-deps-2d3dc438/gpu.py 和 server-51919.log。RTX 4060 Laptop，隔离回环 51919，独立 HOME，生产权重只读。首次默认 PyPI 握手 EOF，改用测试进程的清华镜像。早期脚本用错隔离目录层级，修正可写根后完成以下两轮。未变更全局源。旧环境及其副本的 36 个文件相对路径、大小和修改时间一致，旧环境无 gguf，新旁路为 gguf 0.19.0，两者 xllamacpp 均为 2026.10.11549。

| 轮次 | 环境阶段 | 启动总计 | 动态估算 | 聊天推理 | 卸载 RPC + shutdown |
|---|---:|---:|---:|---:|---:|
| CreatedSide | 32.765 s | 47.086 s | 151.68 ms | 168 ms | 1.122 s |
| Existing | 2.082 s | 16.061 s | 179.38 ms | 157 ms | 1.083 s |

两轮均命中 single_engine，gguf_cache_hit 与 gpu_estimate_ok 均为 true。聊天各完成 5 个输出 token，脚本校验中文后才卸载，均正常退出且未强杀。卸载为服务端两段之和，不含 HTTP 往返。元数据缓存已预热，首轮是旧环境旁路耗时，不代表首次下载权重。该记录验证 llama.cpp 路径，之后追加的其他后端规则只做定向验证。未访问 9997。
