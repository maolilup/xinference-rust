# 主线部署与 Xinference 4.3 首批兼容性验证

## 两条独立的交付线

远端默认分支 rust-control-plane 为 af4cbfbb。用该提交的 Cargo.lock 和嵌入资源离线编译 Release，耗时 148 秒。替换本机 Cargo bin 中的 da8bc45d 前保留同目录备份 xf-server.exe.da8bc45d.bak。核对 build-info 和 SHA-256，已安装文件与构建结果均为 0AE36FD40BC117A2CF67F67F1F470228D4B3D286F89AAF6EF46C24CD8AF4F2CB。启动前没有监听者，沿用本机用户的 XINFERENCE_HOME、XF_RUNTIME_ROOT 和默认鉴权，回环 9997 的主页、状态、未登录模型列表分别返回 200、200、401。要回退程序，先排空并关闭实例，恢复同目录备份并沿用原配置。此操作不回滚业务数据。

新分支 feat/xinference-v4.3-parity 单独验证上游 02e362e3 到 7bba5e5d。保持 4.2.0 HTTP 契约标识，不覆盖主线安装，不改生产 Python。这里只吸收已逐项检查的接口，不能由版本识别推断所有模型可用。

## 按调用链检查

1. 对照上游 xinference/api/restful_api.py、test_qwen_image21_edits.py 与 Pillow Image.convert、Image.paste 文档。原适配器把图片列表当作单个 image，有蒙版时仅取第一张。现在从服务端模型描述获取真实名称，Qwen-Image-2.1 与 Turbo、Ming-Image-0.1-Design 与 Layer 保留 RGBA，其他模型把透明像素合成在白底。首图独立传入，后续图作为 reference_images，蒙版和表单张数不再被扩展参数覆盖。显式关闭 use_lightning 也能透传，后端是否支持由模型决定。普通 variations 保持原分发。
2. 对照上游 _apply_multiple_choice_count。聊天 n 大于 1 时排除流式、工具和不支持的引擎。按部署元数据判断 vLLM 和 llama.cpp，不依赖客户端自报。这里验证请求约束，未证明特定引擎实际产出了多个候选。
3. 对比 xinference/model/llm/__init__.py。4.3 改用 read_model_records、GitHub 目录优先级和刷新锁。旧快路径依赖 4.2 的 load_model_catalog。4.3 走官方完整注册，启动开销可能升高。环境识别与 HELLO 同时接受 4.2.0、4.3.0，安装目录同时有两个版本的元数据时拒绝。保留原有 ABI、可信根和 xoscar 校验。

## 定向证据

Release 路由测试 6 项通过，managed_bases 测试 2 项通过。Python test_image_edits 的 6 种组合与 test_extended_modality_handlers 的 13 项均通过。测试在 CPU 上以 Pillow 生成图像，模拟模型调用并核对参数，未执行 GPU 推理。未对新版观测配置、Realtime、推理预算、全量前端和模型目录做端到端验收。

## 官方包验证及复核方法

通过 uv pip install --target 指向独立临时目录，仅解包 PyPI xinference==4.3.0 的 wheel，使用已有 Python 3.12 底座读取依赖。验证时设置单独的 XINFERENCE_HOME、HF_HUB_OFFLINE=1、TRANSFORMERS_OFFLINE=1、CUDA_VISIBLE_DEVICES=-1，禁写字节码。确认 package_provenance 与实际 import 都指向临时包且版本为 4.3.0。4.2 专用 LLM 注册返回 False，随后按顺序调用 _ensure_builtin_registered，LLM、image、embedding、rerank、audio 的注册调用均正常返回。全量导入耗时达数分钟，不能据此承诺实际服务就绪时间或保证每个模型可用。

另用 Python ast 分别读取上游 4.2 检出和 4.3 wheel 下各模态 core.py，比较八个 create_*_model_instance 的位置参数名及顺序、仅限关键字的参数名与是否接收额外关键字。前五类及 video、world、flexible 均一致。此检查不覆盖默认值或函数内部行为。参考上游 [v4.3.0 源码](https://github.com/xorbitsai/inference/tree/7bba5e5d320c38fc81c1825b7e2d249cdeb6444a/xinference)、[官方包](https://pypi.org/project/xinference/4.3.0/) 和 [Pillow 图像操作](https://pillow.readthedocs.io/en/stable/reference/Image.html)。

已清理集成测试状态、两处 Cargo target 和三份前端构建目录。环境复用分支的提交仍可从 HF 卡片分支追溯。保留后者及 .hf-test 和其他工作树。新分支回退只需继续使用已部署主线，未修改生产底座。

## 第二批兼容性改动

从 fb5eec7a 继续。下面只描述差异增量，不重复第一批模型注册。主线的安装与服务保持原状。

### 实时音频的准入时机

上游 7bba5e5d 中 api/realtime.py 从按模型查一次端点改为向 supervisor 请求可用端点。对照 core/supervisor.py 的 get_realtime_endpoint 和 core/realtime/runtime.py 的 issue_ticket 可以看出，只统计已连接数量会低估已经发出凭据、尚未握手的并发请求。

Rust 在一次握手中只推进一次轮询游标，按这个起点复制健康副本句柄，再释放模型锁。使用 Tokio timeout_at 共享截止时间，避免副本数乘以单次超时。忙或排空时尝试下一副本，任务不支持立即返回 1008，容量用尽返回 1013。交接后整条流固定在同一后端，沿用单个 select 循环与有界关闭，避免额外转发任务残留。参考 Tokio time::timeout_at、tokio::select! 及 tungstenite WebSocketConfig 的消息大小语义，未照搬 aiohttp 的排他上限加一。

Python 检测 issue_ticket 的 reserve 参数，4.3 预留待握手名额，4.2 只能在签发前检查当前活动数，无法封住同时到达的握手竞争。应用层按忙状态选择副本，不包含上游的跨机伸缩策略。

### 聊天推理控制

对照上游 api/restful_api.py、model/llm/reasoning_controls.py 和 core.py 的 prepare_reasoning_request。在 /v1/chat/completions 识别顶层及 chat_template_kwargs 中的 reasoning_effort 和 thinking_budget，嵌套对象也接受 JSON 字符串。显式 0 和 none 不应被当成未配置。没有控制参数时不增加预检 IPC；有控制参数时在同一副本先调用模型的原生方法，将规范化配置交给生成，避免 SSE 已返回 200 后才发现参数错误。参数冲突返回 400，模型不支持返回 501。4.3 的 Seed-OSS 零预算规则由实际运行的上游包决定，未强制改变 4.2 的引擎行为。

### 监控配置的保存与生效

对照上游 api/routers/observability_settings.py、core/observability_settings_store.py。新增 GET、PUT /v1/cluster/observability_settings 和 POST /v1/cluster/observability_settings/reset，分别使用 settings:read 和 settings:write。按既有解析路径在 system-settings.json 的 observability.opentelemetry 下存储。系统设置和监控设置共用进程内写锁，重新读取文件后只替换负责的节，先写临时文件再更名。两者均为空且无其他节时才移除文件。密钥在 API 回显时掩码，回传星号保留旧值。落盘与上游一样包含真实值，必须保护状态目录。

通过新建模型进程的环境映射传递配置，不在多线程网关修改全局环境。配置变更不追溯已有进程。第二批当时仅实现配置；实际导出已在下节补齐。

### 定向验证记录

- xf-store settings:: 两项通过，覆盖原系统设置和新配置的掩码、配额校验、保存、重新打开和双向重置。
- xf-server 新增推理参数单测通过。Python test_reasoning_preflight.py 三项通过，覆盖协程、参数异常和缺失后端能力。
- 隔离 4.3.0 官方 wheel，使用其实际 normalize_reasoning_controls 与模拟能力声明，验证 none、模板允许零值、普通零值拒绝、预算不得达到 max_tokens、正值启用思考和上下层冲突。官方 RealtimeRuntime 配合模拟音频模型签发首个会话后，第二次申请在握手前得到 capacity_exceeded。未加载模型或使用 GPU。
- 最终 p4_oidc_benchmark_realtime_contracts 1/1（23.68 秒）。临时回环 HTTP 测试通过管理员读取、无效采样率 422、掩码回显、恢复启动基线以及普通和流式聊天在握手前返回 JSON 501。使用两个 4.2 模拟音频副本，主动推进游标使忙副本优先，第二个连接成功，第三个返回容量错误及关闭码 1013，首个会话仍完成 PCM16 收发。未验证真实麦克风、FunASR、vLLM 或真实推理质量。

## 第三批 · Rust 网关实际导出 OTLP

### 为什么需要独立的导出生命周期

上游 7bba5e5d 的 xinference/api/restful_api.py 将 HTTP 跟踪挂在 API 服务，core/supervisor.py 负责节点采集，core/otel.py 定义协议、时间参数和仪表名称。单机 Rust 进程兼任两者。第二批已能落盘和传递环境变量，但只有设置并不会创建采集器。现在由服务启动读取不可变配置快照，启用时才创建两个独立的 SDK provider。关闭时不挂中间件、不采集硬件。运行中修改仍需重启 API，不会把新端点和旧密钥混用。

采用 [OpenTelemetry Rust OTLP](https://docs.rs/opentelemetry-otlp/0.31.1/opentelemetry_otlp/) 的 protobuf 和 tonic 客户端，配合 [SDK 异步批处理](https://docs.rs/opentelemetry_sdk/0.31.0/opentelemetry_sdk/trace/span_processor_with_async_runtime/struct.BatchSpanProcessor.html) 和周期读取器。复用 Tokio 多线程运行时。批量队列、批次、采样率、周期及 trace/metric 超时使用既有配置。关停时先等 HTTP 排空，停止采集，再在阻塞线程并行关闭两个 provider，让 Tokio 网络任务有机会完成发送。

- HTTP/protobuf 默认基于 otlp_base_endpoint 补 /v1/traces 和 /v1/metrics，也可分别覆盖完整 URL；gRPC 使用服务地址，由 tonic 生成标准 RPC 路径。两者支持 Bearer，HTTP 禁止重定向。初始化失败保留 API 可用并在配置中返回 restart_error。初始化成功不保证远端一直可用，仍应在接收方检查到达情况。
- 参考 Axum MatchedPath 和 http_body::Body 的逐帧语义。在请求进入时开始服务端 span，转发响应帧、结束标志、大小提示和 trailers，完成或提前断开时结束计时。仅记录方法、模板路由、状态等低基数字段，不读取请求内容、请求头或完整 URL。请求指标为 http.server.request.duration 和 xinference.api.requests。
- 复用 hardware_probe 的 sysinfo 与 NVML 快照，每轮只采集一次，在阻塞池执行。上报 xinference.worker 下 CPU 数与利用率、内存使用与总量、GPU 利用率和显存使用、总量、空闲，共八项。GPU 使用整卡读数，不能直接等同于单模型分配量。此处仅导出 traces 和 metrics，不包含日志。

### 独立验收

在 Windows 上对本分支 debug xf-server 运行 xf-control/python/tests/otel_collector_probe.py。依赖 grpcio 和 opentelemetry-proto 仅安装到临时目录。脚本要求 --binary、--venv 和 --protocol（http/protobuf 或 grpc），由临时服务和本机接收器各自分配独立端口，独立 XINFERENCE_HOME。实际解析 OTLP protobuf，检查服务名、鉴权、时间、路由和敏感内容哨兵。未调用 9997。

| 单独运行的场景 | 接收端结论 |
|---|---|
| HTTP/protobuf 自定义 trace 路径与默认 metric 路径 | 3 类路由、10 项指标，Bearer 正确。批次周期 60 秒，提前正常停服仍收到关停请求自身的 span |
| gRPC 两个标准 Export RPC | 同样收到 trace、10 项指标和正确的鉴权元数据 |
| --mode off | 服务正常，接收器未收到数据 |
| --mode invalid | 无效端点未阻止 API 就绪，配置显示错误和待重启，接收器无数据 |
| --mode metrics-only | 采样率 0 时无 span，指标仍有 10 项 |
| --gpu，HTTP/protobuf | 复用本机只读 Hy-MT2-1.8B GGUF Q4_K_M 与 llama.cpp 虚拟环境。只跑一次流式聊天，4,727 字节，含 content 和 [DONE]。收到加载、聊天、卸载模板路由。显存样本最低 1,828 MiB，最高 3,190 MiB。事后整卡占用 1,714 MiB，未看到相关推理计算进程 |

未重复旧版模型注册、推理矩阵和全量测试。未实测外部 TLS 收集器、远端断网重试、长期高负载、托管重启或跨服务 trace 上下文传播。构建环境曾提示增量缓存无法硬链接，Cargo 回退复制后编译成功。没有替换主线安装。
