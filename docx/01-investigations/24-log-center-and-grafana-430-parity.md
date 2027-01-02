# 日志中心与 Grafana 六个接口对齐 Xinference 4.3.0

- **分支**：`feat/log-center-grafana-parity`（基于 `rust-control-plane` `bb5c1c49`）
- **上游对照基线**：本机官方 `xinference==4.3.0`（`xinference/api/routers/admin.py` 与 `xinference/api/oauth2/advanced/auth_service.py`）
- **生产实例影响**：无（未触碰 `9997`，全部测试在独立临时 `XINFERENCE_HOME` 与随机回环端口完成）

## 一、补齐的六个接口与契约对齐

| 接口 | 方法 | 权限要求 | 核心对齐点 |
|---|---|---|---|
| `/v1/cluster/monitor_config/check-grafana` | `POST` | `admin` | 去除尾部 `/`；空串返回 `400 {"ok": false, "error": "Grafana URL is empty"}`；10 秒超时禁止重定向请求 `{grafana_url}/api/health`，2xx 返回 `{"ok": true, "body": ...}`，失败返回 `200 {"ok": false, "error": ...}` |
| `/v1/cluster/logs` | `GET` | `logs:list` | `Query<Vec<(String, String)>>` 支持重复 `filters=+field:val` / `-field:val`；相对时间统一按单次 `Utc::now()` 冻结；`node` 精确过滤兼容 `node` 与 `node.keyword`；`message`/`error.message` 走 `match_phrase`；采用 PIT + 双向 `search_after` 分页（单向深度上限 50,000，超限返回 `400`），成功与异常路径均关闭 PIT |
| `/v1/cluster/logs/nodes` | `GET` | `logs:list` | 按 `address` → `address.keyword` → `node` → `node.keyword` 顺序探测非空聚合桶，同时记录首个 200 结果兜底；从 `latest_identity` top_hits 推断 `supervisor`/`worker`/`local`/`unknown` 角色 |
| `/v1/cluster/logs/context` | `GET` | `logs:list` | 缺失 `timestamp` 返回 `400`；`size` 限幅 `1..=50`；并发查询 `lt`/`desc` 与 `gt`/`asc`（`size + 1`）并输出 `older`/`newer`/`anchor_timestamp`/`has_more_older`/`has_more_newer` |
| `/v1/cluster/logs/correlated` | `GET` | `logs:list` | 校验 `request_id`（长度与控制字符）与时间窗（最长 7 天且 `time_to >= time_from`）；UUID 自动兼容裸 UUID 与 `xinf-<uuid>`；排除 `uvicorn.access`；按 `(_index, _id)` 或规范化 `_source` 去重并按 `(@timestamp, _index, _id)` 排序，返回 `truncated` 标志 |
| `/v1/cluster/model-requests/:request_id/body` | `GET` | `logs:list` + `model_requests:read_body` | 关闭鉴权时固定返回 `403 {"detail": "Request body access is disabled"}`；查询 `XINFERENCE_MODEL_REQUEST_ES_INDEX`（默认 `xinference-model-request-*`），无命中或缺少 `request_body`/`request_body_raw`/`request_body_omitted` 字段返回 `404` |

同步修复：`GET /v1/cluster/ui_config` 的 `es_enabled` 不再硬编码 `false`，改为按集中配置 `ElasticsearchConfig::is_enabled()`（即 `XINFERENCE_ES_URL` 非空）动态返回，使前端日志中心能够正确切换至历史 ES 检索模式。

## 二、配置与模块边界

- `xf-control/crates/xf-config/src/elasticsearch_config.rs`：集中解析 `XINFERENCE_ES_URL`、`XINFERENCE_ES_INDEX`（默认 `xinference-logs-*`）、`XINFERENCE_MODEL_REQUEST_ES_INDEX`（默认 `xinference-model-request-*`）、`XINFERENCE_ES_AUTH`（支持 `ApiKey ...` 与 `user:pass` Basic Auth）；`auth` 字段标记 `#[serde(skip_serializing)]` 并在 `Debug` 中脱敏，四个变量均纳入 `ISOLATED_STATE_ENV_VARS`。
- `xf-control/crates/xf-server/src/routes/monitor_routes.rs`：新增 `check_grafana` 并将 `ui_config.es_enabled` 接入 `state.paths.elasticsearch_config.is_enabled()`。
- `xf-control/crates/xf-server/src/routes/log_center_routes/`：拆分为路由层 `log_center_routes.rs`、ES HTTP/PIT 客户端 `elasticsearch.rs + elasticsearch/pit.rs`、纯查询构建与去重模块 `query_builder.rs`。

## 三、定向验证记录

1. **Rust 单元测试**：
   - `cargo test -p xf-config --lib`：**6/6 通过**（含 `ElasticsearchConfig` 默认值、覆盖与 `Debug` 脱敏）。
   - `cargo test -p xf-server --lib log_center_routes`：**3/3 通过**（相对时间冻结、UUID/`xinf-` 候选扩展、重复 `filters` 查询构造）。
2. **Rust 契约集成测试**：
   - `cargo test -p xf-server --test log_center_grafana_contracts`：**3/3 通过**（覆盖 `admin`/`logs:list`/`model_requests:read_body`/API Key 权限边界、无鉴权 403 保护、未配置 ES 503、Grafana 健康检查成功/失败/空 URL 400、PIT 打开/反向分页/超深 400/必然关闭、节点字段回退、上下文并发查询、关联日志 7 天校验与去重排序、模型请求体 200/403/404）。
   - `cargo test -p xf-server --test p3_monitoring_ops_contracts`：**4/4 通过**（确认监控配置与运行时日志既有契约无回归）。
3. **前端定向测试**：
   - `frontend` 日志中心四套测试（`runtime-log-utils.test.ts`、`audit-link-utils.test.ts`、`correlation-utils.test.ts`、`elastic-logs.integration.test.tsx`）：**29/29 通过**。
4. **前后端联调验证（隔离实例）**：
   - 启动本分支编译出的 `xf-server.exe`（临时 `XINFERENCE_HOME`、随机端口、开启鉴权、`XINFERENCE_ES_URL` 指向本地 mock ES、`ApiKey` 鉴权）与本地 mock Grafana，直接使用前端真实 `request.ts` 客户端与 `ContextDialog`、`CorrelatedDialog`、`RequestBodyDialog`、`MonitorConfigDialog` 完成全链路联调：**1/1 通过**（含 `logs:list` 仅读用户在 `RequestBodyDialog` 正确触发 403 提示，管理员正常展示请求体，Grafana 测试连接按钮显示成功）。
- **未覆盖范围**：未连接真实外部 Elasticsearch / Grafana 集群（仅用本地 HTTP mock 验证协议与鉴权头），未改动或重启生产 `9997`。

## 四、合并前复审整改（基于 8263924f）

对照官方 4.3.0 的 `api/model_request_logging.py`、`api/streaming_outcome.py`、`api/routers/admin.py` 和 `constants.py`。前三节为初版验证记录，本节说明本次差异与验证范围。

| 复审项 | 原因与处理 |
| --- | --- |
| P1 请求记录没有生产端 | 只查 ES 无法产生请求事件。按上游 25 个推理 POST 路径采集，在外层审计分配请求 ID 后复用该 ID。借助 http_body 观察下游实际读取的帧，避免提前读完整个上传。收到处理器响应后记录 started，普通响应结束或流式 EOF、错误、断连写入唯一终态。 |
| P1 审计只查本地 | 配置 ES 后，搜索和筛选项都查询审计索引。搜索共享 PIT 和分页逻辑，筛选项根据 field caps 按映射分组，兼容原字段和 .keyword，合并去重后每字段最多 500 项。未配置 ES 保留原文件查询。已配置 ES 出错时不切回本地制造不完整的成功结果。 |
| P2 Grafana 重定向 | 禁止自动跳转，只有 2xx 且返回合法 JSON 才记成功。3xx 即使有 JSON 也返回 ok=false。 |
| P2 分页取消 | PIT 标识可能随查询改变。正常路径主动关闭，future 被取消时由 Drop 通过 Tokio 尝试关闭已收到的最新标识。进程强退或运行时关闭仍依赖 ES 的 1 分钟过期机制。 |
| P2 客户端初始化失败 | 共用一份有超时且禁止跳转的 reqwest 客户端。建连组件初始化失败按连接失败处理，禁止临时换用默认客户端。 |
| P2 伪成功 | 校验 ES JSON、超时、失败分片、命中结构、总数和聚合桶。非法成功响应报 502。节点探测遇到非 200 仍按契约尝试下一字段。 |
| P2 Grafana 校验 | 缺字段、错误类型、缺正文及 JSON 解析失败返回 422 detail 数组，空地址仍为 400。JSON 解析器的错误描述文字可能与 Python 不同。 |
| P3 文件拆分 | ES HTTP 与 PIT 分层，拆出日志详情、时间解析、关联查询、审计索引查询、请求捕获和流终态。原契约用例按主题迁移，保留统一测试入口。 |
| P3 ISO 时间 | 关联日志时间支持纯日期、无秒的分钟格式及带时区的时间，无时区按 UTC 处理，保留七天跨度限制。 |

### 采集与索引接线

1. 默认不保存正文。确需排查时在实例配置中启用 `XINFERENCE_MODEL_REQUEST_LOG_ENABLED=true`。默认写入日志目录下的 `model_request.log`，可用 `XINFERENCE_MODEL_REQUEST_LOG_FILE` 指定单独位置。默认单条正文上限 16 MiB，按日或 1 GiB 轮转，保留 7 天、最多 7 份归档。对应变量后缀为 BODY_MAX_BYTES、MAX_BYTES、RETENTION_DAYS、BACKUP_COUNT。
2. 未知长度、过大、无效 JSON 或不支持的媒体类型只写省略原因。表单文件只写文件名，递归遮盖 cache_salt。401、403、413 不记正文。普通运行日志只输出拒绝状态、路径和关联标识。流错误识别覆盖当前 Axum 每帧完整 SSE 事件的输出约定。异步终态写盘在进程强退时不保证送达。
3. 按上游分工，由外部采集器转发。示例见 `xf-control/examples/log-center/`。先向 ES 的 `PUT /_index_template/xf-log-center` 安装 index-template.json。为 Logstash 配置 XF_LOG_DIR（绝对路径，用正斜线）、XF_ES_URL（HTTPS）、XF_ES_API_KEY（写入身份），加载 logstash.conf。使用非默认文件名时同步修改文件输入。不要把写入凭据放进仓库。
4. runtime.log 为文本，audit.log 和 model_request.log 为 JSONL。分开写入 xinference-logs-*、xinference-audit-*、xinference-model-request-*。保留 @timestamp 或由 timestamp 转换，request_id 和 event_type 使用 keyword。正文只保留在 _source，避免任意输入扩展映射。日志文件和 ES 中的原始正文仍可能含用户输入，必须限制读取权限并独立设置 ES 留存周期。
5. 服务端配置 XINFERENCE_ES_URL 和只读 XINFERENCE_ES_AUTH。XINFERENCE_ES_INDEX 默认仅查运行日志，如需关联请求事件可设为 `xinference-logs-*,xinference-model-request-*`。XINFERENCE_AUDIT_ES_INDEX 和 XINFERENCE_MODEL_REQUEST_ES_INDEX 分别指定审计与正文索引。普通查询排除正文，专用接口要求开启鉴权且具备 logs:list 和 model_requests:read_body。开启 ES 查询本身不会启动采集器。

### 本轮新增定向验证

- `cargo test --offline --locked -p xf-server --test log_center_grafana_contracts followups` 在追加最后一个用例前运行，5/5 通过（8.71 秒）。覆盖重定向与 422、审计双映射、非法 ES 响应与纯日期、翻页取消、真实 Rust 路由产生的 JSONL 经模拟 ES 返回并校验正文权限。
- `cargo test --offline --locked -p xf-server --lib log_followup` 4/4 通过（0.12 秒）。覆盖初始化失败、大小与表单脱敏、轮转隔离、流终态和 SSE 内嵌错误。
- 单独过滤 `log_guard_denied`，1/1 通过（3.69 秒），核对默认关闭和 401 拒绝。未重跑初版已通过的用例。Cargo 增量缓存硬链接失败后自动复制，构建成功。
- 索引模板已通过 JSON 解析。未运行真实 Logstash、ES 或 Grafana，模拟服务直接读取隔离目录事件，不覆盖外部投递、真实索引映射和投递延迟。未使用 GPU 或访问生产端口。
