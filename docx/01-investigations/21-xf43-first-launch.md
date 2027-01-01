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

只适用于 4.3.0 LLM。存在自定义目录条目、引擎钩子、不同的包或源、目录不可读或未知模型时走原解析。代价是每次要读取目录，以及无关自定义模型也会触发保守回退。回退只需恢复无条件调用 _resolve_model_family。没有修改上游源码或已安装的二进制。

## 验证

test_llm_plan_catalog 五项通过。覆盖用户追加包、保护 ABI、条件包、版本和模型类别、注册钩子、自定义注册、下载覆盖、GitHub 两种覆盖与异常数据。

无导入跟踪的定向对拍。两个独立子进程，旧路径进程禁用新判断，优化路径进程按正常条件判定。每个进程都先运行 MT3 再运行 MT2，分别单样本，系统文件缓存未清空。MT2 是进程内第二次解析，不能当作独立冷启动。

| 规划阶段 | 原完整解析 | 优化后 |
|---|---:|---:|
| MT3 下载卡 | 93.599 s | 5.709 s |
| MT2 内置卡 | 59.684 s | 0.255 s |

两者的安装规格均为 xllamacpp>=0.2.6，排除 torch 和 torchvision，附加约束为空，参数均为 --index-strategy first-index --torch-backend cu130。脚本逐项比较四组返回值通过，检查优化进程未载入 torch、anthropic 或 xinference.model.llm。未执行安装、模型加载、GPU 或端到端计时，不推算首次就绪秒数。
