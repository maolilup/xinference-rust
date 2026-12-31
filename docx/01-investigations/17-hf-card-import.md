# 17 从 Hugging Face 仓库到 Xinference 模型卡

## 目标和选择

基于 `feat/venv-lock-reuse` 的 `da8bc45d`。用户需要减少查配置和手工录入的工作，也需要保留选择引擎、设备、量化和是否部署的权利。入口放在启动模型页。沿用已有注册表单和启动弹窗，复用搁置分支中可独立验证的地址、目录和分片处理逻辑。未合入旧发现页、搜索、自动下载或部署编排。

## 一条链接的处理过程

1. 用户输入 `owner/repo` 或官方 HTTPS 链接。前端向 `POST /v1/models/huggingface/preview` 发送 `reference`。服务端与手动注册共用 `models:register` 权限。预览只读，尚无持久化副作用。
2. `xf-registry/src/hf_card/catalog_match.rs` 枚举已有目录规格，解析 model_src、量化占位、显式版本和文件名。已有卡片直接定位，例如 `THUDM/CogVideoX-5b` 会打开视频卡。相同卡片的不同规格由原启动弹窗供用户选择。命中目录不必联网，也不保证用户有下载仓库权重的权限。
3. 未命中时，`hf_client.rs` 读取公开仓库元数据，以返回的完整提交 SHA 固定后续配置文件和草稿版本。只读官方站点，不发送登录令牌，不读取权重内容。每个文档上限 2 MiB。访问失败时保留手动注册入口。
4. 发现多个完整 GGUF 时先选文件，再按固定 SHA 请求。仅支持根目录的完整单文件 GGUF，排除投影文件与分片。常规文本模型核对 checkpoint 索引和实际文件列表。配置或任务类型有歧义时要求选类型或人工补齐。多模态仓库仅复用已有卡片。
5. 从配置、参数总数和模板创建 LLM 草稿。Embedding 检查池化和 Dense 维度，并优先读取句向量最大长度。Rerank 核对分类头与标签数。识别不完整的字段留给用户核对。卡片上的参数量是显示用近似值。模型兼容性和引擎可用性仍由真实运行时决定。
6. 草稿通过当前页面内存交给注册表单。刷新页面会丢弃未提交草稿。用户点击注册后才写入自定义目录，再打开原启动卡。启动和模型权重下载仍需用户另行触发。

## 排查和参考

- 上游基线 `02e362e3` 的 `xinference/model/custom.py` 校验非空本地 URI。远程规格保留 model_id、model_revision、model_hub，GGUF 另保留 model_file_name_template。参照 `llm/llm_family.py` 的 CustomLLMFamilyV2 以及 embedding、rerank 的 custom.py。不根据仓库名字猜测视觉、工具调用等能力。
- 参考 [Hugging Face 固定 revision](https://huggingface.co/docs/huggingface_hub/en/guides/download) 和 [reqwest 的系统代理说明](https://docs.rs/reqwest/latest/reqwest/#proxies)。本机 curl 能访问公开仓库，但服务端预览首次返回 502。启用 reqwest 的 system-proxy 功能后同一仓库成功，未改机器代理配置。Cargo 会在同一依赖图内合并该特性，其他使用默认 reqwest 客户端的请求也可能采用系统代理。
- 首次 Edge 验收发现 FormList 只初始化已挂载字段，隐藏的仓库标识在 JSON 中消失，随后触发本地路径必填。改为一次性写入完整草稿。跨标签导航还需将目标传给当前组件，避免同一组件被复用时只切换列表。

## 聊天模型的可选停止预设

注册表单在聊天模板之后提供一次性选填。ChatML、Llama 3、Gemma、EOS 只代表常见文本约定，选用时清空旧的数字 ID。不同分词器可以为同一字符串分配不同 ID，直接照搬会提前结束生成。确认分词器一致时可在同一框搜索具体内置模型，从已有的 `/v1/models/prompts` 同时复制两项。参考上游 `xinference/model/llm/__init__.py` 的提示样式注册和本项目 `RegistryFacade::builtin_prompts_map`，不另存一份模型编号表。

该操作只覆盖 `stop` 和 `stop_token_ids`，保留原仓库、模板和模型族。可以继续编辑，不选则沿用原值。适用于 HF 与普通聊天模型注册。Edge 隔离实测从 SmolLM2 草稿逐项选择四种预设，切到 qwen2.5-instruct 后看到三项 ID 与字符串，再切回 ChatML。实际注册请求保留 SmolLM2 模板和模型族，ID 为空数组，字符串为 `<|im_end|>` 和 `<|endoftext|>`。重新构建前端并打包 182 个文件。未测试生成效果。

## 主线整合与真实 CPU 验收

以远端 rust-control-plane 的 544cfa56 为基线，提取 5780d4bf 到 bac8aa8f 之间两个功能的增量，排除先前 25 个无关提交。沿用主线的 Windows 依赖探针签名。自定义卡片只有全部规格均指向 HF 时才开放“仅下载”，保留本地路径卡片原有行为。

### 从报错到修复

1. MiniLM 下载成功，部署仍报文件不存在。先确认下载和加载指向同一实例可写目录。安装布局与源码布局的默认目录不同，验收时必须保持布局和 HOME 一致。对同一份 model.safetensors，Python 可以读取链接，模型环境中 safetensors 0.8.0 用链接路径调用 safe_open 报错，解析到 blob 后读到 56 个张量。仅添加扩展路径前缀不能稳定解决。现在仅在 Windows 的文本、向量、排序模型加载窗口内，对包含链接权重的目录将 Transformers 的 safe_open 文件参数解析到真实路径，finally 恢复读取器。保留目录内配置和符号链接，不复制文件。
2. SmolLM2 GGUF 已完整下载，但启动时报缺少依赖。追到上游 llama_cpp/core.py 的导入列表，实际是 xllamacpp 2026.12.13499 不提供 estimate_gpu_layers。Windows 新建环境的默认约束选用实测通过的 2026.10.11549，显式额外包声明除外。旧环境不会被就地替换。此次失败的测试环境保留，另建隔离环境验证。
3. 环境复用接入主线后，部分安装回退曾引用未定义的 create。建立环境与失败重建现复用同一参数。依赖清单枚举使用 Python site.getsitepackages 的显式前缀。主线仅对安装 Diffusers 的环境启动兼容性探针，回退测试相应建立独立的模拟 dist-info。

### 实际证据

- Windows 随机回环端口，独立 HOME，CPU 推理。MiniLM 从 Edge 注册，SmolLM2 从预览 API 注册。通过服务端下载 API 拉取公开仓库，HF_HUB_OFFLINE=1 下部署、调用、卸载并再次部署。
- sentence-transformers/paraphrase-MiniLM-L3-v2 两轮启动 166.625 s 和 23.812 s，批量向量 93 ms 和 63 ms，卸载 1.313 s 和 1.343 s。两条不同输入各返回 384 维有限值，重复输入逐值一致，21 个缓存文件的文件身份、大小与修改时间保持一致。首轮明显偏慢，不能作为稳定性能基准。
- bartowski/SmolLM2-135M-Instruct-GGUF Q4_K_M 首次含建环境 64.281 s，聊天 156 ms，再次启动 9.406 s，聊天 188 ms。权重 105454432 字节，文件身份、修改时间与 SHA-256 一致。另以不同注册名创建独立环境，uv_replay 成功且清单 reused 为 true，启动 20.437 s，聊天 157 ms。
- 定向回归通过 HF 解析 7 项，Rust 环境安装器 10 项，启动默认值 8 项，Python 权重路径、依赖锁和安装器 24 项。Next.js 静态导出打包 182 文件。验收不涵盖 GPU、所有第三方模型、私有仓或生产服务。

最终调试构建移除外部前端和适配器路径参数后再测内嵌版本。GGUF 启动 9.828 s，聊天 187 ms，卸载 766 ms。MiniLM 启动 24.813 s，向量 46 ms，卸载 1.422 s。两次均使用隔离状态目录及已经下载的权重，服务正常退出。

## 原始卡片分支定向验收（仅预览和注册阶段）

使用随机端口、临时 XINFERENCE_HOME、禁用 CUDA 的隔离服务。仅在测试目录持久化临时注册，退出时清理。未操作 9997、登录凭据或生产模型。

| 公开仓库 | Edge 实际结果 |
|---|---|
| THUDM/CogVideoX-5b | 在 LLM 页输入后跳转视频页并打开原有配置弹窗，无重复注册 |
| HuggingFaceTB/SmolLM2-135M-Instruct | 回填英文、8192 上下文和对话模板。确认注册后 LLM 数从 171 变为 172，打开自定义模型启动弹窗 |
| sentence-transformers/paraphrase-MiniLM-L3-v2 | 回填 384 维、128 tokens。元数据缺语言，手选 English 后注册并打开卡片 |
| cross-encoder/ms-marco-MiniLM-L-6-v2 | 回填 Rerank、512 tokens，确认后打开卡片 |
| bartowski/Llama-3.2-1B-Instruct-GGUF | 在多文件列表选 Q4_K_M，实际提交的规格保留完整文件名、量化、仓库和固定版本 |

检查浏览器 POST 记录，只有预览与显式注册，未提交启模和下载。仅调用预览前后 LLM 列表逐字节一致。4 种新草稿分别通过已安装 Xinference 4.2.0 的自定义类型 parse_raw 并保留原始仓库和 SHA。直接导入上游全模态包在 160 秒超时，改为仅跳过顶层 model 初始化，实际类型定义、各子包和校验器均用原版。该验证不覆盖全量注册初始化、下载权限、引擎依赖、GPU 推理。

Rust `cargo test --locked --offline -p xf-registry --lib hf_card` 7 项通过，覆盖链接、版本、分片、量化、视觉误判、编码与排序模型、注册重载。调试构建通过，增量缓存无法硬链接时 Cargo 回退复制。Next.js 生产构建成功，打包 182 个文件。额外的独立 tsc 全项目检查在既有 integration.test.tsx 中报类型错误，涉及 software-update、realtime-options、reload 等，未改这些文件。网页测试使用 no-auth，未验不同权限角色。未做私有仓或自动部署。
