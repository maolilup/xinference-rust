# Hy-MT3-7B 选择 GPU 后仍使用系统内存

## 先区分调度与执行

选择设备 0 影响进程的设备可见性。llama.cpp 要将权重层放入显存，还要求 xllamacpp 自身有 GPU 后端，并且层分配和显存容量允许。GGUF 的内存映射也可占用系统内存，所以单凭任务管理器的内存读数无法判断设备。

## 本机证据

12 月 31 日 runtime.log 记录第 2 和第 3 次加载成功。第 4 和第 5 次进入加载后退出码 1，日志只提供 stderr 字节数，不能确定退出原因。只读查询 launch_history.db 最近成功记录为 08:27:14 UTC、llama.cpp、ggufv2、Q4_K_M、8192 上下文、n_gpu=auto。记录未保留 gpu_idx，不能据此倒推前端未提交 0。检查时 9997 未监听，未重启、未修改任何现网资产。

在两个现有 3.12.5 环境分别以 -I -B -S 运行解释器，显式引入各自 site-packages 和相同的 py312 底座。环境未设置 CUDA_VISIBLE_DEVICES。只读调用 xllamacpp.get_device_info()，未加载权重。

| 项目 | Hy-MT3-7B | Hy-MT2-7B 对照 |
|---|---|---|
| 包版本 | 2026.10.11549 | 2026.10.11549 |
| xllamacpp.pyd 字节 | 16843776 | 142816768 |
| 设备 | 仅 CPU | CUDA0 RTX 4060 Laptop GPU 和 CPU |

## 根因和处理方向

4.3 工作树中 xf-control/python/xf_adapter/venv_provisioner.py 第 189 行在 Windows 固定了版本，但没有复用 xinference/core/worker.py 第 4716 行开始的专用 GPU wheel 来源选择。launch_diagnostic.py 第 55 行只检查导入。CPU 与 GPU 构建可以具有相同的包版本，导入通过仍可能没有 CUDA。MT3 的 .xf-dependency-plan.json 固定的版本号与上表一致。

应按真实设备、ABI 和可用 wheel 选择后端，缓存键同时区分构建来源及设备能力。GPU 模式需要探测实际后端，显式选卡且无可用 GPU 时向用户报告。旧环境应旁路重建并验证后切换，不直接覆盖共享文件。验证应先查设备，再在授权窗口测实际卸载到显卡的层数、显存变化和一次推理。最初定位时未修改环境。后续修复及实测见下文。

## 4.3 分支的改动

参考 [4.3 Worker 源码](https://github.com/xorbitsai/inference/blob/v4.3.0/xinference/core/worker.py#L4716) 和 [CUDA 索引映射](https://github.com/xorbitsai/inference/blob/v4.3.0/xinference/core/virtual_env_manager.py#L248)。上游对 12.8 及以上的 12.x 选择 cu128，对 13 及以上选择 cu132。这里调用同一函数，只有分配了 CUDA 设备且 torch 能使用时才自动选择。优先遵循用户显式指定的索引，离线设置不追加官方 GPU 源。

[uv 的多索引规则](https://docs.astral.sh/uv/concepts/indexes/) 说明候选集受索引顺序影响。为避免同版本 CPU 构建混入，采用独立 uv 安装，只对 xllamacpp 指定专用索引、关闭配置发现、移除继承的包源和 find-links，其他依赖仍可使用普通源。4.3 的上游 configure_gpu_layers 支持新版原生自动估算，因此不再沿用 4.2 的旧版约束。GPU 请求跳过按版本锁定的旧依赖回放，仍能复用 uv 的索引缓存和已通过设备检查的完整环境。

Rust 按副本设备分配结果决定是否需要 CUDA，显式 CPU 和显式 n_gpu_layers=0 保留。Windows 默认按设备设置 0 或 -1。已有环境、并发等待完成后复用的环境、刚装完的环境都在目标解释器中调用 get_device_info，核实 CUDA 类型和设备名。不能只验证 torch.cuda.is_available，因为 torch 和 llama.cpp 使用不同的原生后端。对不兼容环境沿用现有的同 ABI 旁路修复流程，独立目录通过探针后才发布。明确选卡却只有 CPU 包时，不允许静默改走 CPU。

## 定向测试记录

测试进程只使用 audit 下的独立解释器、模型环境副本和已解除链接的 GGUF 副本，绑定随机回环端口。未直接对原缓存和已有模型环境执行启动或修复。

- Python 五个不同的用例覆盖 4.2 与 4.3 版本约束、CUDA 版本映射、显式索引和离线优先、单独安装的源隔离、真实后端判定、LLM/Embedding/Rerank 三类的依赖拆分。后两类仅验证安装命令，不代表已运行相应模型。
- Rust 四项定向测试检查混合副本和显式 vLLM 的选择、环境就绪标记、启动前取消及等待环境锁期间取消。

## 夜间分支后续排查

本轮以 `cloud/xf43-night-20270101@500551cb` 为起点。原测试中环境子进程在 11:54:46 启动，11:57:29 进入 uv 安装，12:04:46 被 600 秒总限时终止（UTC）。也就是说，网络安装只剩约 437 秒。高耗时包括首次解释器导入和目录注册。不能从这个超时推断网络已经断开。

### 时限和取消

复用 xf-config 的秒数校验。普通建环境阶段由 XF_VENV_PROVISION_TIMEOUT_SECONDS 控制，默认 600 秒。仅官方 GPU 专用源安装阶段 uv_cuda_install 由 XF_CUDA_WHEEL_TIMEOUT_SECONDS 单独限制，默认 1800 秒。范围均为 1 至 604800 秒，非法值回到默认值。父进程每次检查子进程时采样阶段，用 Instant 的差值分别累计。阶段切换误差约一个轮询间隔。进度事件和重试不会刷新时限，显式取消、Job 回收和就绪标记规则保留。该配置不改变模型权重下载或推理时限。

### 复用顺序

1. 先由目标 Python 解释器验证已有虚拟环境中的 xllamacpp 是否可见 CUDA 设备。只有 CPU 时保留旧环境，准备同 ABI 独立替代环境。
2. 在需要自动选择专用 GPU 源时，优先使用服务端受信任的本地 wheel。默认取服务启动时的 XINFERENCE_HOME/wheels，也可以由服务端 XF_XLLAMACPP_WHEEL_DIR 指定。路径不取自模型请求。手工索引与离线策略优先级保持不变。
3. 用 packaging.utils.parse_wheel_filename 和 packaging.tags.sys_tags 验证包名、平台、ABI 和所有有效版本约束。针对本机 Windows delvewheel 发行格式，再核对构建记录的 CUDA 主次版本和 wheel 内的 cuBLAS 库名。文件名和版本一致不能证明二进制相同。只接受服务端可信目录中的文件，元数据筛选不提供发布者身份认证。
4. 命中时安装命令使用 --offline --no-index，安装阶段为 uv_cuda_local。未命中时仍使用官方专用 CUDA 索引，保留 uv 缓存。最终必须通过原生设备探针才发布。复用的是安装包，不在不同模型之间共享可写虚拟环境。
5. 参考 [packaging 的 wheel 文件名解析](https://packaging.pypa.io/en/stable/utils.html#packaging.utils.parse_wheel_filename) 和 [uv 缓存机制](https://docs.astral.sh/uv/concepts/cache/)。不对缺少对应标记的其他平台 wheel 猜测 CUDA 版本。

### 本轮增量验证

- Rust 三项计时测试通过，模拟累计时间超过 600 秒、重试和普通阶段超时。Python 三项本地包选择测试通过，含指定版本、错误平台、CPU 包、不同 CUDA、损坏文件及显式直链。
- 隔离端口 53875 上的首次任务在依赖规划阶段手动取消，HTTP 499，测试服务正常退出。随后改用带本地包优先逻辑的构建。未访问 9997。

### RTX 4060 Laptop 实测与判读

夜间分支 debug 构建，独立 4.3.0 Python 环境，使用权重、模型环境和 wheel 的测试副本。两种 GGUF 均选择 Q4_K_M、gpu_idx=[0]、n_gpu=auto。通过 HTTP 启动模型、查询副本、调用 chat/completions、删除模型。对照进程解释器、xllamacpp.pyd 路径、大小和修改时间及安装日志判断复用。显存取整卡已用量，含桌面波动。

| 模型与端口 | 启动秒 | 显存增量 MiB | 推理毫秒 | 卸载秒 | 环境 |
|---|---:|---:|---:|---:|---|
| Hy-MT3-7B 51849 首轮 | 91.22 | 6061 | 219 | 1.844 | 保留原 CPU 环境，旁建 3.12.5+xf-deps1 |
| MT3 第二轮 | 23.83 | 6149 | 172 | 1.797 | 复用新环境 |
| Hy-MT2-1.8B 63475 首轮 | 25.98 | 1359 | 94 | 1.250 | 直接复用已有 GPU 环境 |
| MT2 第二轮 | 22.64 | 1371 | 93 | 1.218 | 同一环境，无安装 |
| MT2 62538 中文指令补验 | 22.39 | 1361 | 94 | 1.328 | 同一环境，无安装 |

MT3 首轮 uv_cuda_local 从 03:14:37.835206 到 03:14:40.236448，离线安装 507,980,811 字节的 cu132 包用时 2.40 秒。依赖规划另用 55.9 秒。两轮均返回“你好，世界。”。MT2 英文指令两轮均保留“Hello world。”，只能证明推理链路正常。改用中文指令翻译 The train will arrive tomorrow morning. 后得到“火车将于明天早上到达。”。指令和输入同时变化，不能单独归因。

每次卸载后 1 秒检查副本及其子进程，残留均为零。原始记录位于 audit 下 .llama43-test-mt3/night-51849.json 和 .llama43-test-mt2/night-63475.json、night-62538.json 及同名日志。远端下载超时只做模拟计时验证，本机命中本地包，未实跑长时间公网下载。未操作 9997。
