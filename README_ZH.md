# Xinference Rust Control Plane

[English](./README.md) · [简体中文](./README_ZH.md)

基于上游 [Xorbits Inference (Xinference) `v4.2.0`](https://github.com/xorbitsai/inference)（`02e362e3`）的单机控制平面 Rust 重写版本，主要面向 Windows 本地部署。

这个项目没有额外加新功能，目标很单纯：**尽量 1:1 兼容原版 v4.2.0 的单机接口、Web UI、Python SDK 和本地数据**，把原来常驻后台的 Python 控制平面换成 Rust，解决单机使用时的几个痛点：启动慢、空载占内存高、卸载模型慢、偶尔残留子进程。

## 和原版 Xinference v4.2.0 的区别

### 主要改动

- **控制平面改用 Rust**：API 网关、鉴权、模型目录、配置存储、下载任务管理和前端静态页面托管都由单个 Rust 程序（`xf-server`）负责。没有加载模型时，后台不常驻 Python 进程，也不再启动 Xoscar。
- **推理继续复用原版模型生态**：加载模型时再按需拉起对应的 Python 模型进程，直接跑原版 Xinference 的模型实现。Rust 和模型进程之间用本地 TCP 通信（数据和取消信号分开传，避免流式输出慢时取消卡住），Python 适配层只用标准库，不需要往各个模型的虚拟环境里额外装依赖。
- **Windows 子进程清理更彻底**：每个模型对应的进程树交给 Windows Job Object 管理，卸载模型或服务退出时会把相关子进程一起清掉，避免残留。同时支持只重启本机 Worker 而不中断已经加载的模型。
- **缓存与虚拟环境隔离**：可以直接只读复用你原来 Xinference 的模型缓存和 `v4` 虚拟环境，新下载的权重和新创建的虚拟环境写入独立目录，不污染原有目录；首次启动找不到模型环境时，支持自动用 `uv` 创建。
- **同副本并发取消与权限收敛**：同一模型副本同时处理多个请求时，取消其中一个不会误伤另一个；接口不再允许客户端自己传入 Python 解释器路径或内部调试开关。
- **内置备份与回退命令**：提供 `xf-server state snapshot / verify / restore` 命令，升级切换前可以先备份鉴权库、历史记录、配置和自定义模型，也实测过和原版 `v4.2.0` 之间互相切换与恢复。

### 单机兼容范围

单机常用能力基本都保留了，原版 Web UI、官方 Python SDK 和 OpenAI / Anthropic 客户端都可以直接连：

- **推理接口**：OpenAI 兼容接口（Chat、Completions、Responses、Embedding、Rerank、Audio、Image、Video、World、OCR）、Anthropic 兼容接口（`/v1/messages`、`count_tokens` 等）、请求进度查询与中止（`/v1/requests/{id}/progress`、`/abort`）、Realtime WebSocket。
- **模型管理**：异步启动（`wait_ready=false`）、进度与启动取消、`n_gpu`/`gpu_idx` 分配、运行中增删副本、热重载（`/reload`）、开机自启、自定义模型注册、目录在线刷新、下载暂停与断点续传。
- **鉴权与运维**：兼容原版 `auth.db`、密钥文件、模型收藏、启动历史、监控配置和系统设置；支持高级鉴权、Refresh Token 轮换、登录限流封禁、OIDC 登录、Prometheus 指标、Benchmark 任务、本机 Worker 重启和 `--hosted` 自重启模式。

### 刻意删掉的功能和已知差异

- **不做的部分**：多机 Xoscar 集群、Xavier / P-D 分离、分布式 Token Router、远程 Worker 管控、Elasticsearch 审计检索、外部 Grafana 连通性检查。
- **单机下的几处差异**：
  - Benchmark 任务在单机默认一次只跑一个，后面的排队，防止同时压测把显存撑爆。
  - 直接运行 `xf-server` 时，API/Supervisor 的自重启接口会按原版无托管模式返回 `409`；加上 `--hosted` 启动才会开启受管热重启。本机 Worker 重启不受影响。
  - 客户端不能在请求里指定外部 Python 路径或虚拟环境目录。

## 实测性能对比

下面数据全部在**同一台机器**上测得（Windows 11，RTX 4060 Laptop 8 GB，24 逻辑核）。两套服务按顺序单独跑，都开启高级鉴权，用同一份只读模型权重和相同测试请求。

### 控制平面（空载与接口响应）

| 测试项 | 原版 Python `v4.2.0` | Rust 版 (`xf-server`) | 对比 |
|---|---:|---:|---|
| 首次冷启动就绪（含初始化、登录、`/v1/models`） | `76.95 s` | **`0.98 s`** | 快 `78.2×` |
| 已有数据库重启就绪（含登录、`/v1/models`、首次目录） | `72.08 s` | **`0.81 s`** | 快 `88.8×` |
| 300 秒空载内存（Private Bytes） | `3,722 MiB`（5 进程） | **`18.9 MiB`**（2 进程） | 降 `197×`（省约 `3.62 GiB`） |
| 300 秒空载内存（Working Set） | `1,530 MiB` | **`34.0 MiB`** | 降 `45×` |
| 300 秒空载稳态 CPU（后 285 秒） | `8.48 s`（单核 `2.98%`） | **`0.00 s`** | 采样窗口内无明显 CPU 占用 |
| 16 并发 `GET /status` | `930 RPS`（p50 `16 ms`） | **`3,404 RPS`**（p50 `0 ms`） | `3.66×` |
| 16 并发 `GET /v1/models`（带 JWT） | `144 RPS`（p50 `109 ms`） | **`394 RPS`**（p50 `31 ms`） | `2.73×`，p50 降 `71.6%` |
| 16 并发 `GET /v1/model_registrations/LLM`（带 JWT） | `131 RPS`（p50 `125 ms`） | **`341 RPS`**（p50 `32 ms`） | `2.60×`，p50 降 `74.4%` |

### 真实 GPU 模型加载、推理与卸载

| 测试项 | 原版 Python `v4.2.0` | Rust 版 (`xf-server`) | 对比 |
|---|---:|---:|---|
| `whisper-small` 加载后 30 秒稳态内存 | Private `7,828 MiB` / WS `3,045 MiB` | **Private `4,106 MiB` / WS `1,517 MiB`** | Private 省约 `3.63 GiB`（`-47.5%`） |
| `whisper-small` 加载后稳态 CPU（20 秒窗口） | `1.56 s`（单核 `7.82%`） | **`0.0625 s`**（单核 `0.31%`） | 降约 `25×` |
| `whisper-small` GPU 卸载耗时 | `32.11 s` | **`0.97 s`**（5 轮 `0.89–0.99 s`） | 快 `33.2×`，无残留进程 |
| `whisper-small` 音频转写（热请求） | `468–469 ms` | **`328–360 ms`** | 快 `23%–30%`（结果一致） |
| `Hy-MT2-1.8B` GPU 加载耗时 | `43.11 s` | 首次 `29.52 s`，热盘 `19.5–22.7 s`（最新实测 `14.43 s`） | 快 `1.9–2.2×` |
| `Hy-MT2-1.8B` SSE 流式推理（42 chunks） | TTFT `47 ms` / `85.29 tok/s` | **TTFT `47 ms` / `91.32 tok/s`** | 首字无额外延迟，速度 `+7.1%` |
| `Hy-MT2-1.8B` GPU 卸载耗时 | `32.19 s` | **`2.00 s`**（5 轮 `1.61–2.09 s`） | 快 `16.1×`，无残留进程 |

说明两处不占优势或未达早期理想值的细节：
- `whisper-small` 第一次冷盘加载，Rust 这边测得 `58.17 s`（那次配对原版是 `49.20 s`），后面 5 轮热盘稳定在 `18.20–21.86 s`。
- `whisper-small` 加载后空载单核 CPU 降到了 `0.313%`（24 核合计 `0.013%`），比原版低 25 倍，但比早期设想的 `<0.1%` 单核目标略高一点。

### 稳定性与已验证模型

- **10 轮连续加载/推理/卸载**（交替跑 `whisper-small` 和 `Hy-MT2-1.8B`，混入慢消费和中途断流）：控制平面内存一直在 `20–22 MiB`，每次卸载后显存正常回落，0 残留子进程。
- **RTX 4060 已跑通的 12 个真实模型**：
  - LLM / VLM：`Hy-MT2-1.8B`、`gemma-4`、`Qwen2.5-VL-3B-Instruct-AWQ`
  - 音频：`whisper-small`、`CosyVoice2-0.5B`、`F5-TTS`、`IndexTTS-2.5`、`speech_campplus_sv_zh-cn_16k-common`
  - 向量 / 重排：`bge-small-zh-v1.5`（含首次自动建 venv）、`bge-reranker-base`
  - 图像 / OCR：`stable-diffusion-v1.5`（含真实进度、中止返回 `409` 与重试）、`PaddleOCR-VL`
- **已验证的单机运维流程**：在 `Hy-MT2-1.8B` 运行中重启本机 Worker，Worker PID 更换、模型 PID 不变且推理和 `xinference` Benchmark 正常完成；与原版 `v4.2.0` 的双向数据切换与快照回滚也已完成实测。
- **未做 Windows 实卡验证的部分**：`vLLM` / `SGLang` 热重载和 `FunASR` / `vLLM` 原生 Realtime 音频后端因为当前 Windows 测试机上没有对应部署环境，只跑了非 GPU 契约测试，还没在真卡上实测。

## 目录结构

```text
xf-control/
├── Cargo.toml
├── crates/
│   ├── xf-config/      # 启动配置、环境变量与路径解析
│   ├── xf-protocol/    # Rust/Python 本地 TCP 通信协议
│   ├── xf-process/     # Windows Job Object 与子进程启动管理
│   ├── xf-store/       # SQLite 鉴权、历史、下载、配置与快照恢复
│   ├── xf-registry/    # 内置与自定义模型目录
│   ├── xf-runtime/     # 模型副本管理、GPU 分配、自启、热重载与 venv 管理
│   └── xf-server/      # HTTP/WebSocket 服务、前端托管、OIDC/Benchmark 与 CLI
└── python/xf_adapter/  # 轻量 Python 模型宿主（仅依赖标准库）
```

## 快速开始（Windows）

### 安装

准备 Rust 1.91 或更新版本，以及支持 `--torch-backend` 的 [uv](https://docs.astral.sh/uv/getting-started/installation/)。在仓库根目录运行以下命令。

```text
uv tool install --python 3.12 --torch-backend auto "xinference==4.2.0"
cargo install --path xf-control/crates/xf-server --locked
```

`uv` 安装上游 Python 运行环境和模型目录。Cargo 安装 `xf-server`，其中包含 Python 适配器和 Web UI。更新已安装的 `xf-server` 时，在 Cargo 命令末尾加 `--force`。

如果要保留现有的其他 Xinference 版本，请在运行 `uv tool install` 前将 `UV_TOOL_DIR` 和 `UV_TOOL_BIN_DIR` 分别设为新的绝对路径，并在启动 `xf-server` 的终端保留同一个 `UV_TOOL_DIR`。

### 启动

安装完成后，打开新的终端，在任意目录启动。

```text
xf-server
```

默认监听 `127.0.0.1:9997`，数据目录为 `~/.xinference`。

常用可选参数与环境变量：
- `-H`、`-p`、`--log-level` 与上游 `xinference-local` 对应。服务就绪后，启动终端会显示鉴权状态。待初始化时会同时显示 `setup_token=` 和管理员设置页面的地址。
- 如需在另一台机器上使用自己的构建，可在仓库根目录用 `.\xf-control\scripts\build-portable.ps1` 编译，重映射构建机的源码和依赖路径。迁移时显式配置目标机器的 `--model-dir`、`--adapter-dir` 和 Python 环境，或让程序从源码检出及已激活的环境发现这些资源。
- `--xinference-home` / `XINFERENCE_HOME`：指定数据根目录（默认 `~/.xinference`）。
- `--fallback-venv <VENV_DIR>`：显式覆盖安装时准备的 Python 底座，需要是兼容的 Xinference `v4.2.0` 环境。
- `--cache-dir <EXISTING_CACHE_V2_DIR>` 与 `XINFERENCE_VIRTUAL_ENV_DIR=<EXISTING_V4_VENV_DIR>`：指定用于只读复用的模型缓存与虚拟环境。安装版默认从 `XINFERENCE_HOME` 下原有的 `cache/v2` 和 `virtualenv/v4` 读取，新缓存和虚拟环境写入 `XINFERENCE_HOME/xf-server/`。
- `--hosted`：启用受管子进程自重启。`xf-server build-info` 查看构建信息。
- 切换前备份与恢复：

```powershell
xf-server.exe state snapshot --xinference-home <HOME> --snapshot-dir <SNAPSHOT_DIR> --check-stopped-addr 127.0.0.1:9997
xf-server.exe state verify   --xinference-home <HOME> --snapshot-dir <SNAPSHOT_DIR>
xf-server.exe state restore  --xinference-home <HOME> --snapshot-dir <SNAPSHOT_DIR> --check-stopped-addr 127.0.0.1:9997
```

## 协议

基于 [Xorbits Inference (Xinference)](https://github.com/xorbitsai/inference) 修改，继续采用 **Apache-2.0** 协议（见 [LICENSE](./LICENSE)）。
