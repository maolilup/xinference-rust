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

通过新建模型进程的环境映射传递配置，不在多线程网关修改全局环境。配置变更不追溯已有进程。Rust API 暂无 OTLP 导出器，启用后报告 restart_error，不能把保存成功等同于已经发送遥测。未测试远程收集器、托管重启或 OTLP 网络传输。

### 定向验证记录

- xf-store settings:: 两项通过，覆盖原系统设置和新配置的掩码、配额校验、保存、重新打开和双向重置。
- xf-server 新增推理参数单测通过。Python test_reasoning_preflight.py 三项通过，覆盖协程、参数异常和缺失后端能力。
- 隔离 4.3.0 官方 wheel，使用其实际 normalize_reasoning_controls 与模拟能力声明，验证 none、模板允许零值、普通零值拒绝、预算不得达到 max_tokens、正值启用思考和上下层冲突。官方 RealtimeRuntime 配合模拟音频模型签发首个会话后，第二次申请在握手前得到 capacity_exceeded。未加载模型或使用 GPU。
- 最终 p4_oidc_benchmark_realtime_contracts 1/1（23.68 秒）。临时回环 HTTP 测试通过管理员读取、无效采样率 422、掩码回显、恢复启动基线以及普通和流式聊天在握手前返回 JSON 501。使用两个 4.2 模拟音频副本，主动推进游标使忙副本优先，第二个连接成功，第三个返回容量错误及关闭码 1013，首个会话仍完成 PCM16 收发。未验证真实麦克风、FunASR、vLLM 或真实推理质量。
