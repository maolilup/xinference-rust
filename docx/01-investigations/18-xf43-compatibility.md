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
