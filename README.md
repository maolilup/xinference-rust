# Xinference Rust Control Plane

[English](./README.md) · [简体中文](./README_ZH.md)

A lightweight, Windows-native Rust control plane for single-node [Xinference v4.2.0](https://github.com/xorbitsai/inference). It runs upstream models and supports the upstream Web UI, Python SDK, and OpenAI-compatible APIs.

| Windows 11 benchmark | Rust `xf-server` | Upstream Python `v4.2.0` |
|---|---:|---:|
| Cold start to API ready | **0.98 s** | 76.95 s |
| Idle memory (Private Bytes) | **18.9 MiB** | 3,722 MiB |
| `whisper-small` GPU unload | **0.97 s** | 32.11 s |

[Full results and test setup](#measured-performance-benchmarks)

[![Download source ZIP](https://img.shields.io/badge/Download-Source%20ZIP-0969da?style=for-the-badge)](https://github.com/maolilup/xinference-rust/archive/refs/tags/v4.2.0-rust.3.zip)
[Release notes](https://github.com/maolilup/xinference-rust/releases/tag/v4.2.0-rust.3)

### Start in three steps

1. **Install.** Extract the source ZIP. From the extracted directory, use [uv and Rust 1.91+](#install) to run these commands.

   ```powershell
   uv tool install --python 3.12 --torch-backend auto "xinference==4.2.0"
   cargo install --path xf-control/crates/xf-server --locked
   ```

2. **Start.** Open a new terminal and run `xf-server`.
3. **Open the Web UI.** Visit [`127.0.0.1:9997`](http://127.0.0.1:9997). For first-time admin setup, follow the setup URL and use the token printed in the terminal.

![Xinference Web UI showing the Launch Model catalog](./assets/screenshot.png)

## What Changed vs. Upstream Xinference v4.2.0

### Main Changes

- **Rust control plane instead of resident Python**: The HTTP/WebSocket server, auth, model catalog, settings, download manager, and static Web UI hosting all run inside one Rust binary (`xf-server`). When no models are loaded, no Python processes are running and Xoscar is not started.
- **Model inference still uses upstream Python engines**: When you launch a model, `xf-server` starts an isolated Python worker that runs the original Xinference model code. Rust and Python talk over local TCP using separate data and cancel channels (so cancelling a slow stream doesn't get stuck behind buffered output). The Python adapter only uses the standard library, so you don't need to install extra packages into your model venvs.
- **Clean Windows process cleanup**: Model process trees are managed with Windows Job Objects so unloading a model or shutting down the server cleans up child processes reliably. You can also relaunch the local Worker process without taking down already-loaded models.
- **Read-only reuse of existing caches and venvs**: You can point `xf-server` at your existing Xinference model cache and `v4` virtualenvs in read-only mode. New downloads and newly provisioned venvs go into a separate writable directory without modifying your existing setup. On first launch, missing model venvs can be created automatically with `uv`.
- **Safer concurrency and request boundaries**: Cancelling one request on a busy model replica won't cancel another request running on the same replica. Client requests cannot pass arbitrary Python executable paths, external venv paths, or internal test flags.
- **Built-in backup and rollback CLI**: Includes `xf-server state snapshot / verify / restore` to back up auth databases, launch history, settings, and custom models before switching over, with tested rollback back to upstream `v4.2.0`.

### Single-Node Compatibility

Designed to work directly with the upstream Web UI, official Python SDK, and OpenAI / Anthropic clients:

- **Inference APIs**: OpenAI-compatible routes (Chat, Completions, Responses, Embeddings, Rerank, Audio, Image, Video, World, OCR), Anthropic-compatible routes (`/v1/messages`, `count_tokens`, etc.), request progress and abort (`/v1/requests/{id}/progress`, `/abort`), and Realtime WebSocket.
- **Model Lifecycle**: Async launch (`wait_ready=false`), launch progress and cancel, `n_gpu`/`gpu_idx` assignment, adding/removing replicas online, hot reload (`/reload`), autostart scheduler, custom model registration, online catalog updates, and resumable downloads.
- **Auth & Ops**: Compatible with upstream `auth.db`, key files, favorites, launch history, monitor config, and system settings; supports advanced auth, refresh-token rotation, IP/key rate-limit bans, OIDC login, Prometheus metrics, Benchmark jobs, local Worker relaunch, and `--hosted` self-relaunch mode.

### Intentionally Dropped Features & Known Differences

- **Dropped (out of single-node scope)**: Multi-node Xoscar clusters, Xavier / P-D disaggregation, distributed Token Router, remote Worker control, Elasticsearch audit search, and external Grafana connectivity checks.
- **Differences from upstream**:
  - Single-node Benchmark jobs run one at a time in a queue to avoid saturating local GPU memory.
  - Running `xf-server` directly returns `409` on API/Supervisor self-relaunch endpoints (matching upstream unmanaged mode); pass `--hosted` to enable managed self-relaunch. Local Worker relaunch works either way.
  - Clients cannot supply external Python executables or venv directories in API requests.

## Measured Performance Benchmarks

All results below were measured on the **same machine** (Windows 11, RTX 4060 Laptop 8 GB, 24 logical cores). Upstream `v4.2.0` and `xf-server` were run sequentially in isolation with identical advanced auth, the same read-only model weights, and identical requests.

### Control Plane (Startup, Idle, API Throughput)

| Benchmark | Upstream Python `v4.2.0` | Rust (`xf-server`) | Difference |
|---|---:|---:|---|
| First cold start ready (setup + login + `/v1/models`) | `76.95 s` | **`0.98 s`** | `78.2×` faster |
| Restart ready with existing `auth.db` (login + `/v1/models` + catalog) | `72.08 s` | **`0.81 s`** | `88.8×` faster |
| 300s idle memory (Private Bytes) | `3,722 MiB` (5 procs) | **`18.9 MiB`** (2 procs) | `197×` lower (~`3.62 GiB` saved) |
| 300s idle memory (Working Set) | `1,530 MiB` | **`34.0 MiB`** | `45×` lower |
| 300s idle steady CPU (285s window) | `8.48 s` (`2.98%` 1-core) | **`0.00 s`** | No measurable idle CPU |
| 16-concurrency `GET /status` | `930 RPS` (p50 `16 ms`) | **`3,404 RPS`** (p50 `0 ms`) | `3.66×` |
| 16-concurrency `GET /v1/models` (JWT) | `144 RPS` (p50 `109 ms`) | **`394 RPS`** (p50 `31 ms`) | `2.73×`, p50 `-71.6%` |
| 16-concurrency `GET /v1/model_registrations/LLM` (JWT) | `131 RPS` (p50 `125 ms`) | **`341 RPS`** (p50 `32 ms`) | `2.60×`, p50 `-74.4%` |

### Real GPU Model Load, Inference & Unload

| Benchmark | Upstream Python `v4.2.0` | Rust (`xf-server`) | Difference |
|---|---:|---:|---|
| `whisper-small` post-load 30s memory | Private `7,828 MiB` / WS `3,045 MiB` | **Private `4,106 MiB` / WS `1,517 MiB`** | ~`3.63 GiB` Private saved (`-47.5%`) |
| `whisper-small` post-load steady CPU (20s window) | `1.56 s` (`7.82%` 1-core) | **`0.0625 s`** (`0.31%` 1-core) | ~`25×` lower |
| `whisper-small` GPU unload | `32.11 s` | **`0.97 s`** (`0.89–0.99 s` over 5 runs) | `33.2×` faster, 0 leftover procs |
| `whisper-small` WAV transcription (warm) | `468–469 ms` | **`328–360 ms`** | `23%–30%` faster (matching text) |
| `Hy-MT2-1.8B` GPU load | `43.11 s` | `29.52 s` cold / `19.5–22.7 s` warm (`14.43 s` latest) | `1.9–2.2×` faster |
| `Hy-MT2-1.8B` SSE streaming (42 chunks) | TTFT `47 ms` / `85.29 tok/s` | **TTFT `47 ms` / `91.32 tok/s`** | Same TTFT, `+7.1%` tok/s |
| `Hy-MT2-1.8B` GPU unload | `32.19 s` | **`2.00 s`** (`1.61–2.09 s` over 5 runs) | `16.1×` faster, 0 leftover procs |

Two caveats worth noting:
- On the very first cold-disk load of `whisper-small`, the Rust run took `58.17 s` compared to `49.20 s` in the paired upstream run; subsequent warm loads took `18.20–21.86 s`.
- Post-load idle CPU for `whisper-small` dropped ~25× to `0.313%` of one core (`0.013%` across 24 logical cores), slightly above an earlier `<0.1%` single-core stretch goal.

### Stability & Verified Models

- **10-cycle load/infer/unload soak** (alternating `whisper-small` and `Hy-MT2-1.8B`, including slow-consumer streaming and mid-stream disconnects): control-plane memory stayed at `20–22 MiB`, GPU memory returned to baseline every cycle, and `0` child processes remained.
- **12 real models verified on RTX 4060**:
  - LLM / VLM: `Hy-MT2-1.8B`, `gemma-4`, `Qwen2.5-VL-3B-Instruct-AWQ`
  - Audio: `whisper-small`, `CosyVoice2-0.5B`, `F5-TTS`, `IndexTTS-2.5`, `speech_campplus_sv_zh-cn_16k-common`
  - Embedding / Rerank: `bge-small-zh-v1.5` (including auto-venv creation), `bge-reranker-base`
  - Image / OCR: `stable-diffusion-v1.5` (including live progress, `/abort` returning `409`, and retry), `PaddleOCR-VL`
- **Verified ops flows**: Relaunching the local Worker while `Hy-MT2-1.8B` was loaded swapped the Worker PID cleanly without changing the model PID, followed by normal inference and a completed `xinference` benchmark run. Bidirectional cutover and snapshot rollback with upstream `v4.2.0` also passed end-to-end.
- **Not yet tested on live Windows GPUs**: `vLLM` / `SGLang` hot reload and `FunASR` / `vLLM` native Realtime audio backends are covered by non-GPU contract tests only, as those backends are not installed on the Windows test host.

## Repository Layout

```text
xf-control/
├── Cargo.toml
├── crates/
│   ├── xf-config/      # Config, env vars, and path resolution
│   ├── xf-protocol/    # Local TCP protocol between Rust and Python
│   ├── xf-process/     # Windows Job Object & child process management
│   ├── xf-store/       # SQLite auth, history, downloads, settings & snapshots
│   ├── xf-registry/    # Built-in and custom model catalog
│   ├── xf-runtime/     # Replicas, GPU assignment, autostart, reload & venvs
│   └── xf-server/      # HTTP/WebSocket server, static Web UI, OIDC/Benchmark & CLI
└── python/xf_adapter/  # Lightweight Python model host (stdlib only)
```

## Quick Start (Windows)

### Install

Install Rust 1.91 or newer and a version of [uv](https://docs.astral.sh/uv/getting-started/installation/) that supports `--torch-backend`. Run these commands from the repository root.

```text
uv tool install --python 3.12 --torch-backend auto "xinference==4.2.0"
cargo install --path xf-control/crates/xf-server --locked
```

`uv` installs the upstream Python runtime and model catalog. Cargo installs `xf-server` with its embedded Python adapter and Web UI. To update an existing `xf-server` installation, append `--force` to the Cargo command.

To keep another installed version of Xinference, set `UV_TOOL_DIR` and `UV_TOOL_BIN_DIR` to separate new absolute paths before running `uv tool install`. Use the same `UV_TOOL_DIR` in the terminal where you start `xf-server`.

### Start

After installation, open a new terminal and run this command from any directory.

```text
xf-server
```

The default address is `127.0.0.1:9997` and the default state root is `~/.xinference`.

Optional overrides:
- The `-H`, `-p`, and `--log-level` flags match `xinference-local`. The startup terminal shows the authentication state once the server is ready. When admin setup is pending, it shows `setup_token=` and the address of the setup page.
- To build for another machine, run `.\xf-control\scripts\build-portable.ps1` from the repository root to remap source and dependency paths. On the target machine, set `--model-dir`, `--adapter-dir`, and the Python environment, or let the server discover them from the source checkout and the active environment.
- `--xinference-home` / `XINFERENCE_HOME`: custom state root (defaults to `~/.xinference`).
- `--fallback-venv <VENV_DIR>` overrides the installed Python environment with a compatible Xinference `v4.2.0` environment.
- Use `--cache-dir <EXISTING_CACHE_V2_DIR>` and `XINFERENCE_VIRTUAL_ENV_DIR=<EXISTING_V4_VENV_DIR>` for read-only reuse. By default the installed server reads from the existing `cache/v2` and `virtualenv/v4` under `XINFERENCE_HOME` and writes new caches and virtualenvs under `XINFERENCE_HOME/xf-server/`.
- `--hosted` enables API-triggered self-relaunch. Run `xf-server build-info` to inspect the build.
- Back up or restore state before switching over:

```powershell
xf-server.exe state snapshot --xinference-home <HOME> --snapshot-dir <SNAPSHOT_DIR> --check-stopped-addr 127.0.0.1:9997
xf-server.exe state verify   --xinference-home <HOME> --snapshot-dir <SNAPSHOT_DIR>
xf-server.exe state restore  --xinference-home <HOME> --snapshot-dir <SNAPSHOT_DIR> --check-stopped-addr 127.0.0.1:9997
```

## License

Modified from [Xorbits Inference (Xinference)](https://github.com/xorbitsai/inference) under the **Apache-2.0** license (see [LICENSE](./LICENSE)).
