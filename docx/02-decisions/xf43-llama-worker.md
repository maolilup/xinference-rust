
# 4.3 单进程 llama.cpp 启动优化的适用范围

## 保留原估算器

上游 v4.2.0 的 llama_cpp/core.py 直接调用 estimate_gpu_layers，4.3.0 改由 model/_llamacpp.py 的 configure_gpu_layers 处理新版原生自动适配和旧接口。后者仍负责设备枚举、初始默认值、失败回退。仅对已核对的 xllamacpp 2026.10.11549 memory.py 内容启用缓存。对照 graph_size 和 estimate_gpu_layers，可确认需要架构字段、词表长度、张量名与字节数。逐个 tokenizer 字符串对估算没有贡献。

不缓存层数、单卡余量或 tensor_split。用 Python FunctionType 给原函数提供独立 globals，替换两处只读元数据入口，保留原算法、投影器处理和本次调用全部动态参数。仅在单模型独占加载区暂时包装 xllamacpp 入口，退出恢复。遇到未知实现或没有配置实例 HOME 则按原路径执行。旧版需要 gguf 但环境没有安装时仍由上游接住异常；不删除 gguf，不伪造成功，不强制全层。若上游改版，先重新核对元数据读取字段并做估算结果对照，再更新源码摘要。

缓存位于实例 XINFERENCE_HOME/xf-gguf-estimates。按解析后的路径、文件身份、字节数、纳秒修改和创建/变更时间以及读取器源码区分版本。校验 JSON 内容摘要，单条上限 8 MiB；同目录临时文件经 [os.replace](https://docs.python.org/3/library/os.html#os.replace) 发布，读端无需持锁。首次并发允许重复计算。文件损坏或替换时重新解析；拒写时保留计算结果。依赖本地文件元数据可信，不对数 GB 权重逐次重新散列。停用优化或清掉实例的该派生目录即可回到首次解析。不会向权重目录写入。

## 延迟导入与观测

只在 4.3 单引擎 llama.cpp 工作者初次导入 LLM 包时短暂安装 finder。核对三个上游源码摘要后，从 AST 按原始定义拆分 SDK 依赖，保留原模块 globals、类名和源码位置。使用 [PEP 562](https://peps.python.org/pep-0562/) 的模块属性查找，在实际请求 OpenAI 类型时才构造原 Pydantic 类。显式访问 torch 属性或调用设备函数才加载真实库。没有全局 torch 假模块，设备工具源码及 dtype 表保持原样。其他版本或不匹配的模块走原加载路径。代价是首次真正使用 SDK 的代码才会遇到缺依赖等问题；升级需复核源码和类型契约。旧版单引擎逻辑和自定义引擎回退仍保留。

计时按进程统计，墙钟与 CPU 不能相加。Windows [GetProcessIoCounters](https://learn.microsoft.com/en-us/windows/win32/api/processthreadsapi/nf-processthreadsapi-getprocessiocounters) 返回进程逻辑读操作和字节数，不能直接当作物理磁盘读取或缺页次数。Linux 读取 /proc/self/io。计数不可用时省略，不影响启动。SDK 导入耗时覆盖注册期间被观察到的模块执行，不含已存在的模块。数据只经 worker 私有计时字段进入 Rust 白名单日志。
