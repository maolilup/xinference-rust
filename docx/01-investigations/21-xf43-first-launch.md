# 4.3 首次环境依赖规划耗时

## 用户现场与可归因范围

基线 29f78940。此前 MT3 首次启动中，环境进程创建到模型就绪为 148.67 秒，其中 dependency_plan 101.484 秒，本地 CUDA wheel 安装 2.919 秒。现场的日志只在函数入口和出口打点，无法事后恢复每条语句的现场用时。第二次直接复用了已完成的环境。本轮没有访问运行中的服务。

## 如何定位

用独立 4.3.0 Python 3.12 底座、测试目录内的 MT3 下载卡、隔离 XINFERENCE_HOME、禁用 GPU 和 HF 网络，使用 -S -B。直接执行 initialize_venv_and_abi、_install_lazy_model_pkg_shim，再执行 venv_provisioner._resolve_packages_from_v420（保留的旧函数名）。目标是 Hy-MT3-7B、llama.cpp、ggufv2、7、Q4_K_M、modelscope。用 time.perf_counter 包住调用，配合 [CPython -X importtime](https://docs.python.org/3.12/using/cmdline.html#cmdoption-X) 查看父子关系。启动包加载和 CUDA 安装均不算作 dependency_plan。

旧路径跟踪样本总计 213.05 秒。以下各行不重复计算嵌套调用。跟踪、文件缓存和机器负载会改变绝对值，不能用其比例倒推现场 101 秒。

| 环节 | 隔离秒数 | 依据 |
|---|---:|---|
| 导入 xinference.model.utils | 77.37 | 其中 torch 34.66、anthropic 42.28，后者经 model.core、types 引入 |
| _ensure_builtin_registered | 120.27 | 上游 LLM _install 导入六种引擎、加载目录、构建引擎及版本表。包计时包含整个调用，未逐个拆分 |
| 其余 | 15.41 | 其中 core.utils 导入 15.05 |
| 合计 | 213.05 | _resolve_model_family 的 197.64 已含前两行 |

规划前的 shim 另耗时 18.15 秒，包含 Xoscar 初始化。本轮不改变这段。跟踪原始日志位于本机 audit/.firstlaunch43 的 before.log 和 after.log。

## 为什么能省掉这些工作

对照 4.2.0 的 model/llm/__init__.py 和 4.3.0 的 _load_model_metadata、_install、core/model_catalog.py。4.3 的目录决策包括 GitHub 完整与增量覆盖、旧下载表、时间戳和自定义注册。不能沿用旧版优先级猜测最终模型。依赖规划只消费命中家族的 virtualenv，未匹配时使用引擎默认占位符。

新模块 llm_plan_catalog 使用官方 load_model_catalog、read_github_catalog 读取候选全集。若所有同名候选经官方 filter_virtualenv_packages_by_markers 过滤都只剩该引擎默认占位符，或本就采用默认，最终安装计划与目录优先级无关。此时直接复用原有默认分支，保留额外依赖、索引选择、约束、ABI 排除、CUDA 及安装后设备验证。没有缓存跨请求结果，也不改变实际加载的注册和校验。

只适用于 4.3.0 LLM。存在同名自定义模型、无法判定名称的条目、引擎钩子、不同的包或源、目录不可读或未知模型时走原解析。代价是每次要读取目录及自定义卡片。回退只需恢复无条件调用 _resolve_model_family。没有修改上游源码或已安装的二进制。

## 验证

test_llm_plan_catalog 五项通过。覆盖用户追加包、保护 ABI、条件包、版本和模型类别、注册钩子、自定义注册、下载覆盖、GitHub 两种覆盖与异常数据。

无导入跟踪的定向对拍。两个独立子进程，旧路径进程禁用新判断，优化路径进程按正常条件判定。每个进程都先运行 MT3 再运行 MT2，分别单样本，系统文件缓存未清空。MT2 是进程内第二次解析，不能当作独立冷启动。

| 规划阶段 | 原完整解析 | 优化后 |
|---|---:|---:|
| MT3 下载卡 | 93.599 s | 5.709 s |
| MT2 内置卡 | 59.684 s | 0.255 s |

两者的安装规格均为 xllamacpp>=0.2.6，排除 torch 和 torchvision，附加约束为空，参数均为 --index-strategy first-index --torch-backend cu130。脚本逐项比较四组返回值通过，检查优化进程未载入 torch、anthropic 或 xinference.model.llm。未执行安装、模型加载、GPU 或端到端计时，不推算首次就绪秒数。

## 自定义模型冲突与跨引擎回归

最初只要自定义目录非空就回退，导入一个 HF 模型也会影响其他模型首次启动。对照 4.2 和 4.3 的 model/llm/llm_family.py::match_llm、4.3 的 model/custom.py::migrate_from_v1_to_v2 和 model/llm/__init__.py::register_custom_model。按卡片内部 model_name 精确比较，不依赖文件名或扩展名。v2 已有同文件名时忽略旧目录对应项，旧目录其余文件仍检查。这里只读取，不执行迁移或修改目录。无法解析名称、读取失败或不是普通文件时回退。其他模型不会因一张名称明确且无关的自定义卡而失去优化。

按 pathlib.Path.iterdir 和 read_text 的文件操作语义，允许目录不存在，枚举后文件消失或读失败时交回上游。未新增常驻缓存，防止编辑模型卡后使用过期结果。参考 [Python pathlib](https://docs.python.org/3.12/library/pathlib.html)。

定向执行 test_llm_plan_catalog 的 custom 与 migrated 用例，4/4 通过，含 v1、v2 的异名与同名、文件名与内部名称不一致、迁移遮盖、损坏 JSON、非法名称、读取失败与注册钩子。

test_llm_plan_parity 使用 XF_V430_PYTHON 指定独立 4.3 解释器。离线临时目录放入一张带固定依赖的自定义卡，完整注册一次后复用不变的注册表，替换重复注册调用。每组先确认上游实际匹配家族，随后强制完整解析并与正常策略比较安装包、排除项、约束、源参数四组有序清单，同时断言是否回退。共 12/12 一致，耗时 93.648 秒。

| 引擎 | 走默认依赖 | 走完整解析 |
|---|---|---|
| Transformers | Qwen2.5 0.5B 的 PyTorch、AWQ Int4、GPTQ Int8 | Hy-MT2 PyTorch、自定义模型固定 example-addon==1.2 |
| llama.cpp | Qwen2.5 Q4_K_M、Llama 3.1 Q5_K_M | — |
| MLX | Llama 3.1 4bit | — |
| SGLang | Qwen3 FP8 | — |
| TRT-LLM | Qwen3 PyTorch | — |
| vLLM | — | Qwen3 FP8、Llama 3.1 AWQ Int4 |

覆盖 6 种引擎的依赖计划，不代表 Windows 能执行这些推理引擎。未下载权重、安装模型依赖、访问生产服务或执行 GPU 测试。

## efca6ca6 的 MT3 全新环境 GPU 验证

Release 构建 efca6ca6aaa014d9ad0c8736804973c3e2d49c6b，SHA256 为 3D867C9DA652803A5D06D77A0FEA1494B24D738CD43D095EF9EE531F08914743。RTX 4060 Laptop，回环 53361，独立 XINFERENCE_HOME、空模型环境根和新 UV_CACHE_DIR，复用隔离 4.3.0 py312 底座、测试 GGUF 权重与本地 CUDA wheel。未访问 9997。Hy-MT3-7B，llama.cpp，Q4_K_M，8192 上下文，n_parallel=1，gpu_idx=[0]，n_gpu=auto。启动计时为 HTTP POST /v1/models 到 wait_ready=true 成功响应，不包含服务启动、权重及 CUDA 包公网下载。卸载计时为 DELETE 请求往返，另等 1 秒核对进程树。

| 指标 | 首轮 | 第二轮 |
|---|---:|---:|
| HTTP 启动 | 39.797 s | 63.328 s |
| dependency_plan | 1.729 s | 跳过 |
| uv_cuda_local | 2.267 s | 跳过 |
| model_load | 25.254 s | 61.560 s |
| 加载后整卡已用显存 | 7519 MiB | 7460 MiB |
| 翻译耗时 | 235 ms | 250 ms |
| HTTP 卸载 | 2.047 s | 3.453 s |
| 卸载后整卡已用显存 | 1473 MiB | 1258 MiB |
| 残留子进程 | 0 | 0 |

两轮 chat/completions 对 Hello world. 均返回“你好，世界。”。首轮产生 venv_provisioner 日志，第二轮无此阶段。副本 PID 从 29416 变为 6488，实际使用同一个测试目录的 3.12.5 解释器，xllamacpp.pyd 路径、修改时间及文件大小（142816768 字节）一致。第二次耗时主要在 model_load，该日志没有进一步划分注册、导入、权重映射和设备加载，不能认定某一项为原因。两轮卸载均超过原定严格小于 2 秒指标，进程清理成功。样本各一次，不据此宣称稳定加速。不可将以前现场的环境进程计时与本次 HTTP 时间直接换算固定加速比例。

本机原始记录见 audit/.mt3-efca6ca6-bug3ktyc/night-53361.json 和 night-53361.log。测试服务正常退出，退出码 0。

## MT3 二次启动波动的分段核查

### 旧记录可以确定什么

复核 night-53361.log 与同名 JSON。首轮 HTTP 启动 39.797 秒，model_load 25.254 秒。第二轮 HTTP 启动 63.328 秒，进入 model_load 之前和结束后合计仅 1.768 秒，model_load 本身 61.560 秒。后一段增加了 36.306 秒。模型进程重新创建，复用了 Python 环境，没有再次安装。旧日志不包含该段内部时间。Python 在 model_engine.py 返回 register_ms、create_ms、model_load_ms，但旧测试没有保存这些字段。不能用后来的分段比例推算历史内部耗时。

以 adapter succeeded 到 exit 的日志差值近似进程退出尾段。首次 1.134 秒，二次 1.576 秒。HTTP 卸载总共多 1.406 秒，退出尾段只解释约 0.442 秒，剩余约 0.964 秒在其他环节。exit 到 Model terminated 仅约 11 和 8 毫秒，均为正常退出码。首次握手 0.365 秒，第二次 0.680 秒。多个环节同时变慢，上次没有同步 CPU、磁盘及调度采样。事后查该时间段未见指定的 Windows 供电切换或限频事件，不足以排除系统负载影响。

### 分段方法与探针对结果的影响

在独立测试目录中复制 xf_adapter，用 --adapter-dir 指向临时副本。未改业务源码、运行中的服务或正式模型目录。沿用 efca6ca6 Release、相同 GGUF、上下文与 GPU 0，使用新虚拟环境、测试权重和本地 wheel。参考 [Python time](https://docs.python.org/3/library/time.html)、[gc.callbacks](https://docs.python.org/3/library/gc.html#gc.callbacks) 和 [atexit](https://docs.python.org/3/library/atexit.html)，在 Windows 同机用 perf_counter_ns 跨进程对时，process_time_ns 只在同一进程相减。导入只记录目标模块首次调用。参考上游 4.3 model/llm/__init__.py 的 _install、_ensure_model_metadata 和遍历全部家族构建引擎与版本表的调用顺序。检查本项目 replica_supervisor.rs 的 terminate_model，卸载命令完成后还有会话关闭和整树退出。

初版 64941 探针对缓存的 transformers 导入也写文件，记录 52362 次，明显干扰注册，剔除首轮。修正为只记录首次导入，该组第二轮启动 25.922 秒，卸载 1.969 秒。另用 60053 两轮都使用相同的低频探针，增加元数据与 GC 边界。以下只比较 60053 的配对结果。独立测试目录 audit/.mt3-trace-dbamqskk 下的 phases.jsonl 按行记录系统纳秒、单调时钟纳秒、进程 CPU 纳秒、PID、事件名，另有 cpu.txt、night-60053.json 和 night-60053.log。

| 秒 | 首次 | 二次 |
|---|---:|---:|
| HTTP 启动总计 | 40.172 | 27.703 |
| 请求至进入加载函数，含环境与握手 | 14.259 | 1.038 |
| Xinference 初始化与适配 | 2.990 | 2.924 |
| LLM 模块导入 | 8.235 | 8.410 |
| 引擎注册至开始元数据初始化 | 3.541 | 4.076 |
| 元数据初始化 | 0.922 | 1.003 |
| 后续引擎和版本表构建等 | 6.086 | 6.542 |
| 创建实例及加载上下文 | 0.006 | 0.005 |
| 实际 model.load() 含原生引擎与权重 | 4.138 | 3.708 |
| 翻译 | 0.188 | 0.204 |
| HTTP 卸载 | 1.954 | 1.922 |
| 其中显式 gc.collect() | 0.963 | 0.931 |
| 其中 Torch CUDA 清理 | 0.003 | 0.003 |
| 其中 atexit 探针到 HTTP 返回 | 0.965 | 0.976 |

第二轮初始化、导入、注册合计约 22.96 秒，其中进程 CPU 时间约 22.00 秒。上游 LLM 包导入包含 torch 4.22 秒、OpenAI 1.40 秒、Anthropic 2.30 秒。注册的引擎导入包含 Transformers 3.36 秒。均为嵌套时间，不应重复求和。环境复用不复用进程内的模块和注册表。第二轮实际 model.load() 比首轮更快。两轮排空到释放模型引用都小于 1 毫秒；显式 GC 包含可能的原生对象析构，无法把整段都归因给 Python 扫描。atexit 后包含解释器后续清理、系统回收及 Rust 确认，不等价于 Job 轮询。两轮模型正确翻译，退出后无残留副本，服务正常退出。

结论是正常加载以重复导入和全量注册为主，正常卸载以显式回收和进程退出为主。没有复现历史 63 秒，不认定某个组件或 CPU 降频是历史异常的唯一原因。建议保留阶段日志用于下一次异常关联，在实验证明前不要删除 gc.collect()、依赖校验或整树退出确认。

## 4.3 单引擎注册与 SDK 导入优化

**历史异常标为偶发，未复现，根因未确认。** 早前 63.328 秒启动及 3.453 秒卸载的样本继续保留。本次优化针对已经复现的常规耗时，不能证明偶发异常消失。

### 路径与边界

对照 4.2.0 的 model/llm/__init__.py 与 4.3.0 的 _install、_ensure_model_metadata、generate_engine_config_by_model_family 以及 llm_family.py 的 check_engine_by_spec_parameters_with_virtual_env。4.3.0 仍执行官方 _ensure_model_metadata(refresh=True)，让原锁、GitHub 完整与单卡覆盖、内置来源标记、自定义注册、模板和父家族信息继续生效。仅实际 LLM 加载进程明确传入 model_worker=True，按上游顺序导入指定引擎的类，使用官方函数生成目标家族的引擎表及版本表。保留空的家族引擎条目，以便上游继续判定仅在子环境可安装的引擎。这里没有减少元数据覆盖范围。未知引擎、钩子、已有引擎表或目标不存在时交给完整注册；4.3 下载和环境规划不主动选择该路径。

4.3 的 xinference.types 对可选 anthropic.types 提供 ImportError 分支。复用 4.2 已有的模块局部导入控制，只在类型模块初始化期间使用，保留 SDK 后续按需导入能力。参考 [CPython importlib 加载器](https://docs.python.org/3/library/importlib.html#importlib.abc.Loader.exec_module)。llama.cpp 不再顺带注册 Transformers 引擎，真正选择 Transformers 仍正常加载。_compat.py 和 types.py 使用 OpenAI 类型构造 Pydantic 请求模型，保留其必需导入和校验。没有替换全局导入函数、禁用垃圾回收、删减设备验证或改变退出机制。

### 定向验证

- test_llm_worker_43 在独立子进程中设置完整 GitHub 目录，修改 qwen3 上下文并保留 Hy-MT2 内置卡。比较所选家族、引擎候选与版本表，确认变更卡和内置卡的信任标记、钩子回退以及 OpenAI 请求字段。4.3 底座未安装 xllamacpp 时两条路径均无可用 llama.cpp 规格，Transformers 20 条一致。另在已装 CUDA wheel 的模型环境验证 llama.cpp 8 条规格一致。WorkerTypesImportTests 验证导入控制的作用域和恢复，1/1 通过。
- 复用前次的 Rust Release efca6ca6，--adapter-dir 显式指向本次 Python 源码的隔离计时副本。测试环境复制自上次 60053 实测的 3.12.5 环境，使用独立目录和端口 50808，未接触生产服务。验证的是本次适配器代码，旧程序内嵌资源没有更新。证据在本机 audit/.mt3-trace-7hcigmc_ 的 phases.jsonl、night-50808.json、night-50808.log。
- MT3-7B Q4_K_M、8192 上下文、GPU 0。无安装，整卡显存 1930 → 7331 MiB。OpenAI 聊天 203 ms 正确翻译 Hello world.；Anthropic /v1/messages 普通与 SSE 均 200，普通文本非空，流式有 content_block_delta 和 message_stop。卸载后 1243 MiB，无残留副本，服务退出码 0。

| 复用环境，单位秒 | 旧版 60053 第二轮 | 优化版 50808 |
|---|---:|---:|
| HTTP 启动 | 27.703 | 18.078 |
| 请求到进入加载 | 1.038 | 4.060 |
| Xinference 初始化 | 2.924 | 3.044 |
| LLM 模块导入 | 8.410 | 6.015 |
| 引擎注册与元数据处理 | 11.621 | 1.140 |
| 其中元数据初始化 | 1.003 | 1.026 |
| 原生 model.load | 3.708 | 3.808 |
| HTTP 卸载 | 1.922 | 1.687 |

优化后未观察到 anthropic 或 transformers 的首次导入，OpenAI 导入 1.333 秒。新旧均为单次复用环境样本，启动前置耗时不同，仅作阶段定位，不承诺稳定提速比例。未重复全新环境规划、全模态测试，未验证其余四个引擎的实模。回退时撤销 4.3 模型加载调用的 model_worker=True 即可。

## 正式 runtime.log 的阶段记录

现场的 model_load 只有起止行，事后无法判断是 Python 导入、注册还是模型自身耗时。沿用原有 Python load_model 和 unload_model 的 JSON 回包，临时增加 _xf_timing。Rust 在保存模型元数据前取走该字段，仅输出固定字段、非负有限数值及枚举。不记录载荷、安装源、环境路径或输入文本。旧适配器无诊断时显示 unknown，不推断为未命中。参考 [Rust Instant](https://doc.rust-lang.org/std/time/struct.Instant.html)、[tracing 结构化事件](https://docs.rs/tracing/latest/tracing/macro.info.html)、[Python perf_counter](https://docs.python.org/3/library/time.html#time.perf_counter)。不再使用临时探针的导入钩子和逐次文件写入。记录在原有 worker_progress 目标，服务日志与终端共用。原有 4.2 协议帧、超时、调度和上游加载调用不变。

按 model_uid 或 worker_id 与 generation 辨认各次请求，计时单位为毫秒。

- Model environment ready 显示 environment_ms 和 venv_reused。Existing 表示已有独立环境，ExistingUnderLock 表示取得安装锁后发现环境已经可用。Created、CreatedSide 分别为新建、旁路新建，Base 为关闭模型虚拟环境后使用底座。这个布尔值仅代表独立环境复用，不能由本地 wheel 命中推断。
- Model load timing 按副本输出 spawn_hello_ms 和 load_rpc_ms。registration 为 single_engine、full、single_embedding 或 unknown，single_engine_hit 由实际注册分支给出。register_ms 包含 bootstrap_ms、llm_import_ms、engine_import_ms、metadata_ms、registry_finish_ms，完整回退时另有 fallback_import_ms。只显示发生的阶段。4.2 的注册内部不再细分。create_ms 包含模型创建和可能的缓存及下载操作，model_load_ms 是模型自身 load 调用，post_load_ms 为之后的设备与元数据处理。load_rpc_ms 包含这些阶段，不重复相加。
- Model ready 的 launch_total_ms 从准备好的启动任务开始至副本就绪，不含网关鉴权和排队。已经存在的 HTTP 审计 latency_ms 才是整个请求耗时。
- Model unload timing 在普通删除模型时输出。unload_rpc_ms 含 drain_ms、release_ms、gc_ms、cuda_cleanup_ms，另列 shutdown_ms、forced_terminate 及两个操作是否成功。进程关闭含控制通信、解释器退出和 Job 回收。失败或取消沿用阶段失败日志，没有成功回包时不编造内部分段。

隔离定向单测通过。Python 验证单引擎与回退标识、临时计时不落模型元数据和卸载字段；Rust 验证缺字段与异常值兼容、锁后复用真实环境分支。锁后复用用例显式提供 XF_TEST_PLAN_VENV 并执行 ignored 单项。

## 2027-01-01 两个 7B 模型的分段排查（7c04175a）

### 如何比较

只读查看 runtime.log 及启动历史，排除 1.8B 的 API 记录。两次 MT2-7B 的 model_load_ms 为 13.51 / 13.10 秒，MT3-7B 为 4.74 / 3.65 秒。两者都是 Q4_K_M，并已命中环境复用及单引擎注册。这个字段计时涵盖整个 model.load()，包含 GPU 层数估算。MT2 的文件为 4,624,648,896 字节，MT3 为 5,145,531,232 字节。

隔离进程用原模型环境以 -S -B 启动，独立 HOME、离线、显式读取已有 GGUF，按历史参数调用 ModelEngineHost。首轮隔离目录漏了下载目录的 llm_models.json，MT3 未找到规格，该轮作废。复制同一目录清单到测试实例后两者均命中 single_engine。按实际传给 Server 的参数，MT2 为 n_ctx 4096、并行 1、no_kv_offload 真，MT3 为 n_ctx 8192、并行 8、no_kv_offload 假（前端每路 1024）。保留这些差异做同一 MT3 跨环境对照。未操作 9997，未全量回归。原始计时位于工作区 audit/.p1-mt-7c04175a/ 下对应目录的 log、err 与 fields.log。

### P1 估算成本随环境变化

| 目录 | 权重及环境 | GPU 层数估算 | 其中 GGUFReader 构造 | 原生 Server 构造 |
|---|---|---:|---:|---:|
| 2real | MT2 / MT2 | 7.983 s | 7.653 s | 3.517 s |
| 3real | MT3 / MT3 | 0.001 s 异常返回 | 未执行 | 3.332 s |
| 3swap | MT3 / MT2 | 7.988 s | 7.681 s | 3.568 s |

三轮均正常卸载。4.3 的 model/llm/llama_cpp/core.py 在创建 Server 前调用 model/_llamacpp.py 的 configure_gpu_layers。两个环境均为 xllamacpp 2026.10.11549。旧接口先设 INT32_MAX，再由 xllamacpp/memory.py 的 estimate_gpu_layers 调用 GGUFReader。MT3 环境没有可选 gguf，估算抛错后被上游捕获，保留全层尝试值。MT2 安装 gguf 0.19.0，会逐项解码元数据。单独对 MT2 做字段计时，gguf_reader.py 的数组循环耗时主要落在 tokens 128167 项 1.912 秒、token_type 128167 项 1.055 秒、merges 264306 项 4.172 秒，总计占 7.168 秒构造中的 7.139 秒。该耗时不属于权重传输。建议按不可变文件身份缓存估算需要的静态元数据，保留每次显存和上下文动态估算，解析失败退回原逻辑。不要卸载 gguf 或强制全层。另需补充估算失败的可见性。

### P1 首轮 38.107 秒仍未复现

2importnormal 的导入跟踪显示，xinference.model.llm.__init__:22 经 model/utils.py:50 引入 torch，torch 累计 4.558 秒，openai 累计 1.655 秒，整个 llm 包 6.727 秒。4.3 types.py:479 仍依赖 OpenAI 类型。2importempty 用空 pycache_prefix 配合 -B，LLM 包 7.883 秒，torch 5.303 秒、openai 1.889 秒。子导入已包含在父项内。空字节码目录不能模拟冷磁盘，也不足以解释 38 秒。线上那次没有逐包 CPU、硬缺页或文件等待记录，无法判定额外约 31 秒的去向。建议下次自然冷启动时按阶段保留进程 CPU、墙钟、I/O 及 torch/openai 子导入耗时，再针对慢段采样。没有清理系统缓存或变更安全扫描策略。

## 2027-01-01 四项优化的定向验收

取 7c04175a 的 xf_adapter 作为基线，新旧均用独立进程、独立测试 HOME、同卡 RTX 4060、原 4.3 ABI 与两个模型各自的既有虚拟环境、Q4_K_M 本地文件和上述历史参数。测量 ModelEngineHost.load_model() 墙钟，不含网关、虚拟环境准备、HELLO 和进程退出。使用非流式 model.chat() 翻译 Hello world，所有列入比较的请求均得到「你好，世界。」并完成 unload_model。测试没有访问 9997。设计与失效条件见 [启动优化决策](../02-decisions/xf43-llama-worker.md)。

| 原始记录目录 | Worker 加载 s | 注册 s | LLM 导入 s | model.load s | 翻译 s |
|---|---:|---:|---:|---:|---:|
| 2basepaired | 24.218 | 12.153 | 7.167 | 12.056 | 0.210 |
| 2cachemiss | 16.855 | 5.200 | 0.710 | 11.646 | 0.236 |
| 2cachehit | 9.068 | 5.479 | 0.601 | 3.580 | 0.196 |
| 3basewarm | 16.231 | 12.591 | 7.203 | 3.631 | 0.171 |
| 3optfinal | 10.273 | 6.384 | 0.646 | 3.880 | 0.162 |

原始记录在 audit/.mt-p1-ab-7c04175a 各子目录的 log、err。MT2 最后一组按新未命中、旧版、新命中顺序；MT3 按旧版、新版顺序。每项单样本，存在明显系统波动，不能视作服务启动 SLA。更早的基线 2base、2basewarm 分别用时 68.94、42.56 秒，3base 为 36.61 秒。旧版曾再次出现 LLM 导入 39.234 秒，原有计时无法分离当次等待和 CPU。本轮没有据此推断磁盘或实时扫描是根因。

新版本两个模型均在加载和首次 chat 后确认 torch、openai 未加载。实际需要 SDK 时，定向验证了上游 CreateCompletion、CreateChatCompletion、torch 版本与设备函数，llama.cpp 的 8 个规格与完整注册一致。热态 MT2 记录的 llm_import_ms 为 600.913，llm_import_cpu_ms 为 546.875，read_ops 为 294，read_bytes 为 2731210。新日志增加两阶段 CPU、读操作与读字节，SDK 状态与执行耗时，gguf_cache_hit、gpu_estimate_ok、gpu_estimate_ms。缺少对应阶段时不编造数值。

MT2 静态缓存约 12 KiB，动态估算首次 7686.740 ms，命中 75.398 ms。使用真实 MT2 文件与原估算器，另传入模拟可用显存和上下文组合（6000 MiB / 4096 与 2800 MiB / 8192），原版与命中缓存的完整 MemoryEstimate 对象均相等，层数从 33 变为 9。MT3 环境缺 gguf，原估算异常由 4.3 捕获，gpu_estimate_ok=false，仍可加载和推理。未将其算为缓存命中。

中间修正了 AST 变量名读取和引入读取器指纹后缓存写入前身份比较不一致的问题。最终用新的缓存键重测 MT2，强制断言首次未命中、再次命中、两次均继续估算。8 项 Python 定向测试、Rust 旧 worker 与私有字段测试通过，另通过上述 llama.cpp 上游注册对照。Rust 增量编译硬链接失败后自动复制。没有运行全量、HTTP 端到端或更换 9997 的安装文件。
