# Xinference 4.3.0 的单机升级与核验

## 交付范围

开发分支 `feat/xf43-stack` 从 `rust-control-plane@06923a57` 分出。此前 [18 号记录](18-xf43-compatibility.md) 包含实时音频、推理控制、图像编辑与 OTLP 实测。此轮只验证增量，不把旧结果当成 4.3 全栈验收。

以官方 [v4.3.0 源码](https://github.com/xorbitsai/inference/tree/7bba5e5d320c38fc81c1825b7e2d249cdeb6444a) 为参照，用 02e362e3 到 7bba5e5d 的差异三方合入仓库自带的 xinference/ 和 frontend/。独立只读上游检出不变。xinference/ 与该标签的 Git 差异为空。前端保留本仓 HF 模型卡等改动，合并请求错误处理测试时同时保留二进制响应和新版结构化错误用例。Next.js 构建产物通过 bundle-web-ui.py 打入 Rust 资源。

## 怎样确认运行时真的升级

只看版本接口会漏掉旧的 Python 底座或嵌入式页面。依次检查安装包元数据、实际导入位置、模型 JSON 内容、页面字节和 HTTP 响应。安装模式按契约版本发现底座，拒绝 4.2 与 4.3 的元数据混装。服务版本与 full-revisionid 对应同一官方标签，历史 4.2 性能数字不变。

隔离目录为工作区下 audit/.xf43-runtime，服务用 XF_RUNTIME_ROOT 指向它。py312 复用独立复制的依赖，py311 原临时副本依赖系统包，脱离系统后有 70 项检查失败。因此新建 py311 核心环境，复制匹配 ABI 的 torch 和 torchvision 后由 uv 解算其余依赖，不迁移模型的全部可选库。两个解释器均实际导入 4.3.0，uv pip check 分别通过 98 包和 91 包。各底座的 397 份 JSON 分别与分支目录逐文件解析比较，均为零差异。模型的可选依赖与显存需求仍须另验。

## 目录为何分成两层

[上游快照实现](https://github.com/xorbitsai/inference/blob/7bba5e5d320c38fc81c1825b7e2d249cdeb6444a/xinference/core/model_catalog.py) 把一次刷新固定在同一个提交。默认从 GitHub 取得 main 的 SHA，按该 SHA 拉取目录及模型文件，最多八路并发，先校验文件名、所属模型与格式再发布。World 子型号需要查所属家族。快照记录在 model/v2/github/<类型>/<类型>_models.json，发布沿用目标文件锁、同目录临时文件和原子替换。异步锁覆盖取版本到发布，避免慢请求覆盖较新的结果。显式配置旧目录服务器时仍可读写 v2/builtin。完整 GitHub 快照覆盖该类型，局部快照仅替换相应模型，独立自定义注册继续保留。

参照 [futures StreamExt::buffered](https://docs.rs/futures-util/latest/futures_util/stream/trait.StreamExt.html#method.buffered) 限制并发并保留文件顺序。首次安装自带的目录属于 4.3.0。用户主动在线刷新取得上游 main 的数据，版本可比标签更新，不会下载权重。

## 运行态差异

旧集群详情只有汇总值，前端按 worker.gpus 画逐卡面板。现在输出字符串索引、名称、利用率和以字节计的总量、已用与可用显存。简略视图维持原格式。Benchmark 校验优先使用稳定拓扑下各副本的最小可用上下文，缺少测量时回退模型卡，避免提交超过实际容量的任务。

## 定向实测

- 前端构建成功，九组相关用例 138/138 通过。构建及测试仍有既有 lint 和样式警告。
- Rust 目录两项、环境发现两项、逐卡字段和 Benchmark 上限各一项通过。Cargo 增量硬链接受限时自动回退复制。
- Windows 临时安装与临时状态必须为平级目录。最初把状态放入模拟安装根目录时，资产隔离检查拒绝启动。改正测试布局后在 63692 上校验首页与内嵌 zip 的 index.html 完全一致，版本与提交正确。音频 67、图像 69、重排 21 项，七张新增卡片齐全。详情含一个 GPU 条目，监控配置可读，退出码 0。
- 65415 上通过 update_spec 在线刷新 Yuanbao-Reranker-0.6B，落盘 complete=false，提交 57ff49f04c55331a78becda289a4d4fa7273549c，隔离 4.3.0 的 read_github_catalog 通过默认路径回读一条，退出码 0。
- 59996 上通过 update_type 刷新 world，提交与单卡更新相同。Python 默认路径回读 complete=true 共四条家族记录，正常退出。
- 集群详细信息与托管升级回退两条定向集成测试通过。第一次运行找不到旧版测试底座，测试工具已优先读取 XF_V430_PYTHON，未指定时兼容旧变量。版本平移后，原来的缺失目标与模拟可用目标重合，实际返回 202。将模拟缺失版本独立设为 4.5.0，模拟可用目标为 4.4.0，当前版本为 4.3.0。保留缺失时 503、候选版本不符时回退的断言，单独重跑通过。
- 开发二进制直接执行时可优先找到 Python 包的原版网页。需要验证仓库定制页面时指定 --frontend-dist 指向当前工作树的 frontend/out，安装模式默认提取内嵌版本。

本轮为 debug 定向检查，未做 Release 打包发布、全量回归、新模型 GPU 推理、浏览器全流程或生产替换。现有模型专用虚拟环境没有迁移。4.3 上游加载器负责目录合并，未将 4.2 专有快速注册强行应用到 4.3。尚未对比新版本加载时延。回退开发环境只需撤销测试进程的 XF_RUNTIME_ROOT 覆盖。不要在已运行的实例上直接切换目录。
