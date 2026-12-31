# 模型独立环境如何复用依赖版本

## 范围与判断依据

基于 Windows 集成版 `5780d4bf`，上游契约为 Xinference v4.2.0（`02e362e3`）。本机调查见工作区第 15 篇。uv 已能让同卷的大文件共享存储，但这不能避免为另一个模型求解依赖。共享整个可写 venv 又会把升级和删除耦合起来。本次保留每个模型的独立目录，只借用已成功安装的一组版本。

上游 `xinference/core/virtual_env_manager.py` 的 `build_uv_source_options` 保留源优先级，模型的条件依赖仍由上游展开。参考 [uv 缓存](https://docs.astral.sh/uv/concepts/cache/) 和 [uv pip install 参数](https://docs.astral.sh/uv/reference/cli/#uv-pip-install)，同卷链接由 uv 负责，跨卷复制允许成功。锁定版本和文件是否共享是两个独立结果。

## 从请求到就绪

1. `xf-config/abi_base_config.rs` 解析 XF_RUNTIME_ROOT，缺省为实例 home 下的 runtime。服务启动只读检查 py312、py311、py310、py313 的解释器、ABI、Xinference 版本和模型目录。显式 fallback 和已配置的 ABI 映射优先。普通 Cargo 安装在没有显式 fallback 时先找受管底座，再找 uv tool。旧安装包保留原先入口。发现阶段不安装依赖。
2. `xf-runtime/src/venv_provisioner.rs` 继续按目标目录加锁，在创建前写同级安装标记。Python `dependency_plan.py` 对解释器、平台、uv、ABI 路径及底座版本、引擎、模态、源、约束、排除项和展开依赖计算指纹。模型名不参与。明文索引凭据和路径不写入清单。直接引用、VCS、非隔离构建和显式刷新等保留正常求解路径。
3. 在同一实例可写根查找就绪的同指纹清单。已有环境缺清单不改写。不读半安装或未就绪的修复环境。首装产生 `.xf-dependency-plan.json`，记录直接和传递包版本、基于 RECORD 的摘要及安装时硬链接字节数。校验针对发行包清单，不能证明每个文件内容或所有动态库都能工作。
4. 命中时用 uv 的 `--offline --no-deps --no-build` 装精确版本，仍需本机选轮子并安装。失败或 RECORD 不一致时清理本次未发布的目标，重新建环境正常求解。Rust 装后探针拒绝复用时，在同一截止时间内禁用复用再试一次。保留取消、清理和就绪检查。不同模型同时首次创建时可能各解一次，不共写同一个环境。
5. 管理页显示版本来源和安装时已硬链接的包文件字节数，统计 RECORD 中有哈希且至少 64 KiB 的文件，按文件身份去重。数值不代表当前实际节省空间。老环境无记录则不显示。清单随其 venv 删除。设置 `XF_SKIP_PLAN_REPLAY=1` 可强制新建环境走普通求解；不修改已就绪环境。

## 定向证据

- Rust 的 xf-runtime 过滤 venv_provisioner、worker_diagnostics 和 list_virtualenvs_hides，15 项通过。含显式启用的 rejected_replay_retries_once_before_publication，用临时 Python 模块模拟探针拒绝，观察到先复用、再重建、最终发布。xf-server 的 startup_defaults 9 项通过。
- Python 的 test_venv_provisioner 16 项通过，1 项仅适用 POSIX。test_dependency_plan 6 项通过。真实 uv 使用临时本地 wheel 和临时缓存，包含传递依赖、错误摘要、部分安装清理、复制与硬链接两种模式。沙箱内硬链接退回复制，实际链接身份在独立 NTFS 临时目录复核。删掉第一个环境后第二个仍能读到包。
- Next.js 静态导出及类型检查通过。隔离端口验证 API 的两个环境分别返回 resolved、reused，各 140000 字节。校验 182 项内嵌 ZIP 的 CRC，管理页 HTML 和使用新字段的 JS 与 HTTP 响应相同。不是浏览器交互或 GPU 性能测试。Rust 增量构建有沙箱复制回退警告，前端构建仍有原有 lint 警告。
- 未跑全量回归，未替换生产模型环境。对非隔离构建（包括当前 FLUX 目录中的配置）不承诺加速。复用效果需要按实际安装、导入、推理分别观察。
