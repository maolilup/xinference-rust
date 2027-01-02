# 23 · MT3 五处冷启动开销与独立对照

## 什么算冷启动

基线为 rust-control-plane 的 31c7ae28。此前隔离测试的 47.09 秒已命中显存估算输入，不能用它代表首次运行。正式环境曾出现 91.56 秒，包含旧环境旁路修复。本次用全新模型环境对照，和旁路迁移分别看待。

2027-01-02，Windows RTX 4060 Laptop，Hy-MT3-7B、Q4_K_M、GPU 0、单副本、context_length 1024。两个独立回环端口 55902 和 60460，各有新建的 HOME，未复制模型环境，独立空 uv 缓存、CUDA 缓存和 GGUF 输入目录。各自使用同一份只读本地权重、底座、模型目录快照、CUDA wheel 和测试用 PyPI 镜像。保留 Windows 文件缓存，未计下载权重和安装底座。两组只各做一次首次启动和一次复用，不能推断长期分位数。未操作 9997。

## 分段数据与判断

| 指标 | 主线 | 优化分支 |
|---|---:|---:|
| 首轮 HTTP 返回 | 79.594 s | 40.094 s |
| 首轮内部就绪 | 79.512 s | 40.022 s |
| 环境准备 | 35.436 s | 21.681 s |
| 其中 CUDA 选源 | 10.314 s | 0.097 s |
| 其中依赖规划 | 3.954 s | 4.121 s |
| 其中 uv_install 完成至 venv_provision 成功 | 1.624 s | 0.005 s |
| 单引擎注册 | 11.272 s | 9.436 s |
| 其中目录元数据阶段 | 4.176 s | 2.669 s |
| 模型加载 | 31.889 s | 8.054 s |
| 其中动态显存估算 | 23.303 s | 0.469 s |
| 二次内部就绪 | 22.193 s | 20.623 s |
| 二次环境复用 | 2.051 s | 2.098 s |
| HTTP 卸载（首次 / 复用） | 2.156 / 2.266 s | 2.407 / 2.375 s |

首轮内部就绪减少 39.49 秒，约 49.7%。表中子项包含在父项内。两组环境均从 Created 到 Existing，显存估算均成功且首次未命中、二次命中。四次聊天均返回「你好，世界。」。四次完整退出，未强杀，无残留。卸载均超出原 2 秒目标，优化组 gc_ms 为 1913 / 1835，shutdown_ms 为 473 / 538。基线主要耗时在 release_ms。只看两轮无法分辨时间转移与真实退化，本次保留严格清理，不把卸载计作达标。

## 五处修改为什么可行

1. **估算**。核对 xllamacpp 2026.10.11549 的 memory.py 和 gguf 0.19.0 的 gguf_reader.py。原实现逐条构造 tokenizer 的数组元素，并重复遍历 tensor。已核验的估算器只使用词表长度、架构字段和张量字节数。gguf_projection.py 继承原读取器，按编码长度跳过 tokenizer 数组元素，保留原张量和其他字段解析。外层估算器及读取器源码指纹双重约束，未知版本仍走原读取，投影失败重试原函数。静态输入相同也重新计算当前显存和上下文对应的放置。两组生成文件均为 12,278 字节，逐字节相等，SHA-256 为 3439d093ad41c93476847fdff1daf30804e2d1493f7f32b4c22eead367b1f604。
2. **环境检查**。原来 gguf_dependencies.py 补包后单独启动目标解释器，Rust 发布前又在同一目标环境验证。现由受管请求显式指定 Rust 负责最终探针。保留首次判定、装后实际导入、CUDA backend 校验、锁、就绪标志和失败清理。独立 Python 调用默认保留复查。
3. **CUDA 选源**。对照 4.2 和 4.3 的 core/virtual_env_manager.py，保留索引映射和显式源优先级。Windows 在相同设备掩码下通过系统目录的 NVIDIA 驱动 cuInit 和 cuDeviceGetCount 做候选判断。失败或无设备仍走 Torch，最终以目标 xllamacpp 实际枚举为准。驱动判断不决定实际显存分配。
4. **注册**。4.3 的 model/llm/__init__.py 对每条候选调用 model/utils.py 的 family_identity_key，序列化整份模型规格。llm_catalog_keys.py 利用 CPython 集合按哈希缩小相等比较范围，名称不同不可能有相同上游 JSON，同名仍调用原始序列化比较。仅在 4.3 单模型 worker 使用独立函数命名空间，保留刷新锁、全部模型、GitHub/下载目录优先级、信任标记与自定义注册，未知加载器退回原逻辑。
5. **虚拟环境列表**。Rust cache_index.rs 在 Windows 利用 std::fs::DirEntry::metadata 的枚举结果，普通目录不再逐级 canonicalize。遇到 reparse point 或读取错误重新走原链接感知遍历，未缓存目录大小。隔离端口 49497、58699 各查两次，4.469 / 4.391 秒降至 1.938 / 1.687 秒。10 个环境总计 3,770,268,756 字节，除随机端口对应的 actor_ip_address 外完全一致。

## 证据

工作区 audit/.engine-deps-2d3dc438 下的 cold.py、list.py、server-55902.log、server-60460.log、beforelist 和 afterlist。GPU 对照通过 --adapter-dir 指向同一工作树当时的 Python 代码，结束后重新构建内嵌适配器的 Release。未执行全量回归。

定向结果：Rust inventory_ 2 项通过（Windows 符号链接测试在无创建权限时允许提前返回），Python 14 项通过。另跑 test_llm_worker_43，底座对拍 Transformers 20 条、llama.cpp 0 条，随后指定本轮带 xllamacpp 的子环境单独对拍 llama.cpp 8 条也一致。测试构建时增量缓存不能硬链接，Cargo 自动改用复制。最终 Release 构建通过。未在其他 CUDA 驱动版本或 Linux 上验证。
