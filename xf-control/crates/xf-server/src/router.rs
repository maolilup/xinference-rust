use std::collections::HashSet;

use axum::extract::DefaultBodyLimit;
use axum::middleware;
use axum::routing::{delete, get, post, put};
use axum::Router;
use tower_http::cors::CorsLayer;

use crate::api_key_metrics_middleware::record_api_key_metrics;
use crate::app_state::SharedState;
use crate::audit_middleware::record_audit;
use crate::frontend::ShellStaticRouter;
use crate::routes::{
    admin_user_routes, api_key_update_routes, audio_routes, audit_routes, auth_routes, autostart_routes,
    benchmark_routes, cache_download_routes, cluster_routes, embedding_rerank_routes,
    image_routes, llm_routes, log_center_routes, metrics_routes, model_lifecycle_routes, model_routes,
    monitor_routes, observability_routes, oidc_routes, ops_routes, realtime_routes, request_routes,
    runtime_log_routes, sdapi_routes, security_routes, settings_routes,
    video_world_flexible_routes, virtualenv_routes,
};

pub fn build_router(state: SharedState) -> Router {
    let frontend_dist = state.paths.frontend_dist.clone();

    let mut app = Router::new();
    if state.oidc.is_enabled() {
        app = app
            .route("/api/oidc/authorize", get(oidc_routes::oidc_authorize))
            .route("/api/oidc/callback", get(oidc_routes::oidc_callback));
    }
    let mut app = app
        // Health & Prometheus metrics
        .route("/status", get(cluster_routes::get_status))
        .route("/v1/address", get(ops_routes::get_address))
        .route("/metrics", get(metrics_routes::get_metrics))
        .merge(audit_routes::router(&state))
        // Auth, setup, keys & users
        .route("/token", post(auth_routes::login_token))
        .route("/v1/cluster/auth", get(auth_routes::get_cluster_auth))
        .route("/v1/admin/setup/status", get(auth_routes::setup_status))
        .route("/v1/admin/setup", post(auth_routes::setup_admin))
        .route("/v1/auth/refresh", post(auth_routes::refresh_token))
        .route("/v1/auth/logout", post(auth_routes::logout))
        .route("/v1/auth/me", get(auth_routes::current_account))
        .route(
            "/v1/admin/keys",
            get(auth_routes::list_api_keys).post(auth_routes::create_api_key),
        )
        .route(
            "/v1/admin/keys/:key_id",
            get(admin_user_routes::get_api_key)
                .delete(auth_routes::delete_api_key)
                .put(api_key_update_routes::update_api_key),
        )
        .route(
            "/v1/admin/keys/:key_id/reveal",
            get(auth_routes::reveal_api_key),
        )
        .route(
            "/v1/admin/keys/:key_id/permissions",
            get(admin_user_routes::get_key_permissions)
                .put(admin_user_routes::update_key_permissions),
        )
        .route(
            "/v1/admin/users",
            get(auth_routes::list_users).post(admin_user_routes::create_user),
        )
        .route(
            "/v1/admin/users/:user_id",
            get(admin_user_routes::get_user)
                .put(admin_user_routes::update_user)
                .delete(admin_user_routes::delete_user),
        )
        .route(
            "/v1/admin/users/:user_id/permissions",
            get(admin_user_routes::get_user_permissions)
                .put(admin_user_routes::update_user_permissions),
        )
        .route(
            "/v1/admin/users/:user_id/password",
            put(auth_routes::change_user_password),
        )
        // Single-node rate-limit / ban security routes (v4.2.0 security_routes.py)
        .route(
            "/v1/admin/security/rate-limit",
            get(security_routes::get_rate_limit_config)
                .put(security_routes::update_rate_limit_config),
        )
        .route(
            "/v1/admin/security/banned-ips",
            get(security_routes::get_banned_ips),
        )
        .route(
            "/v1/admin/security/unban-ip",
            post(security_routes::unban_ip),
        )
        .route(
            "/v1/admin/security/unban-all-ips",
            post(security_routes::unban_all_ips),
        )
        .route(
            "/v1/admin/security/banned-keys",
            get(security_routes::get_banned_keys),
        )
        .route(
            "/v1/admin/security/unban-key",
            post(security_routes::unban_key),
        )
        .route(
            "/v1/admin/security/unban-all-keys",
            post(security_routes::unban_all_keys),
        )
        .route(
            "/v1/admin/keys/:key_id/banned",
            get(security_routes::get_key_banned),
        )
        .route(
            "/v1/admin/keys/:key_id/unban",
            post(security_routes::unban_key_ip),
        )
        .route(
            "/v1/admin/keys/:key_id/unban-all",
            post(security_routes::unban_key_all),
        )
        // Cluster, hardware, monitoring & ops
        .route("/v1/cluster/version", get(cluster_routes::get_cluster_version))
        .route("/v1/cluster/ui_config", get(monitor_routes::get_ui_config))
        .route(
            "/v1/cluster/monitor_config",
            get(monitor_routes::get_monitor_config).put(monitor_routes::update_monitor_config),
        )
        .route(
            "/v1/cluster/monitor_config/check-grafana",
            post(monitor_routes::check_grafana),
        )
        .route(
            "/v1/cluster/monitor_config/reset",
            post(monitor_routes::reset_monitor_config),
        )
        .route("/v1/cluster/info", get(cluster_routes::get_cluster_info))
        .route("/v1/cluster/devices", get(cluster_routes::get_cluster_devices))
        .route("/v1/workers", get(cluster_routes::get_workers))
        .route("/v1/supervisor", get(ops_routes::get_supervisor_info))
        .route("/v1/clusters", delete(ops_routes::abort_cluster))
        .route("/v1/api/updates", get(ops_routes::get_api_updates))
        .route("/v1/api/relaunch", post(ops_routes::relaunch_api))
        .route("/v1/api-relaunches", get(ops_routes::list_api_relaunches))
        .route(
            "/v1/api-relaunches/:operation_id",
            get(ops_routes::get_api_relaunch),
        )
        .route(
            "/v1/supervisor/updates",
            get(ops_routes::get_supervisor_updates),
        )
        .route(
            "/v1/supervisor/relaunch",
            post(ops_routes::relaunch_supervisor),
        )
        .route(
            "/v1/supervisor-relaunches",
            get(ops_routes::list_supervisor_relaunches),
        )
        .route(
            "/v1/supervisor-relaunches/:operation_id",
            get(ops_routes::get_supervisor_relaunch),
        )
        .route(
            "/v1/workers/:worker_address/updates",
            get(ops_routes::get_worker_updates),
        )
        .route(
            "/v1/workers/:worker_address/relaunch",
            post(ops_routes::relaunch_worker),
        )
        .route(
            "/v1/worker-relaunches",
            get(ops_routes::list_worker_relaunches),
        )
        .route(
            "/v1/worker-relaunches/:operation_id",
            get(ops_routes::get_worker_relaunch),
        )
        .route(
            "/v1/cluster/runtime-logs/sources",
            get(runtime_log_routes::list_runtime_log_sources),
        )
        .route(
            "/v1/cluster/runtime-logs",
            get(runtime_log_routes::read_runtime_logs),
        )
        .merge(log_center_routes::router(&state))
        // Model static routes MUST come before `/v1/models/:model_uid`
        .route(
            "/v1/models",
            get(model_lifecycle_routes::list_running_models)
                .post(model_lifecycle_routes::launch_model),
        )
        .route("/v1/models/families", get(model_routes::get_model_families))
        .route(
            "/v1/models/huggingface/preview",
            post(model_routes::preview_hf_card),
        )
        .route(
            "/v1/models/llm/auto-register",
            post(model_routes::auto_register_llm),
        )
        .route(
            "/v1/models/update_type",
            post(model_routes::update_model_type),
        )
        .route(
            "/v1/models/update_spec",
            post(model_routes::update_model_spec),
        )
        .route(
            "/v1/models/vllm-supported",
            get(model_routes::get_vllm_supported),
        )
        .route(
            "/v1/models/prompts",
            get(model_lifecycle_routes::get_builtin_prompts),
        )
        .route(
            "/v1/models/recommend",
            post(model_lifecycle_routes::recommend_model),
        )
        .route(
            "/v1/models/instances",
            get(model_lifecycle_routes::list_model_instances),
        )
        .route(
            "/v1/models/instance",
            post(model_lifecycle_routes::launch_model_by_version),
        )
        .route(
            "/v1/models/:model_uid",
            get(model_lifecycle_routes::describe_model)
                .delete(model_lifecycle_routes::terminate_model),
        )
        .route(
            "/v1/models/:model_uid/runtime",
            get(model_lifecycle_routes::get_model_runtime),
        )
        .route(
            "/v1/models/:model_uid/cache_sessions",
            post(model_lifecycle_routes::update_cache_session),
        )
        .route(
            "/v1/models/:model_uid/requests/:request_id/abort",
            post(request_routes::abort_model_request),
        )
        .route(
            "/v1/requests/:request_id/progress",
            get(request_routes::get_request_progress),
        )
        .route(
            "/v1/models/:model_uid/progress",
            get(model_lifecycle_routes::get_launch_progress),
        )
        .route(
            "/v1/models/:model_uid/cancel",
            post(model_lifecycle_routes::cancel_launch_model),
        )
        .route(
            "/v1/models/:model_uid/events",
            get(model_lifecycle_routes::get_model_events),
        )
        .route(
            "/v1/models/:model_uid/replicas",
            get(model_lifecycle_routes::get_model_replicas)
                .post(model_lifecycle_routes::add_model_replicas),
        )
        .route(
            "/v1/models/:model_uid/replicas/:replica_id",
            delete(model_lifecycle_routes::remove_model_replica),
        )
        .route(
            "/v1/models/:model_uid/reload",
            get(model_lifecycle_routes::get_reload_status)
                .post(model_lifecycle_routes::reload_model),
        )
        .route(
            "/v1/models/:model_uid/reload/config",
            get(model_lifecycle_routes::get_reload_config),
        )
        .route(
            "/v1/models/:model_uid/audio/capabilities",
            get(audio_routes::get_audio_capabilities),
        )
        .route(
            "/v1/models/:model_uid/realtime",
            get(realtime_routes::realtime_ws),
        )
        .route(
            "/v1/models/:model_type/:model_name/versions",
            get(model_routes::get_model_versions),
        )
        .route(
            "/v1/engines/:model_name",
            get(model_routes::query_engines_default),
        )
        .route(
            "/v1/engines/:model_type/:model_name",
            get(model_routes::query_engines_typed),
        )
        .route(
            "/v1/model_registrations/:model_type",
            get(model_routes::list_model_registrations).post(model_routes::register_model),
        )
        .route(
            "/v1/model_registrations/:model_type/:model_name",
            get(model_routes::get_model_registration).delete(model_routes::unregister_model),
        )
        // OpenAI LLM, Responses & Anthropic complete 6-route set
        .route(
            "/v1/chat/completions",
            post(llm_routes::create_chat_completion),
        )
        .route("/v1/completions", post(llm_routes::create_completion))
        .route("/v1/responses", post(llm_routes::create_response))
        .route("/v1/messages", post(llm_routes::create_anthropic_message_v1))
        .route(
            "/anthropic/v1/messages",
            post(llm_routes::create_anthropic_message_prefixed),
        )
        .route(
            "/v1/messages/count_tokens",
            post(llm_routes::count_anthropic_tokens_v1),
        )
        .route(
            "/anthropic/v1/messages/count_tokens",
            post(llm_routes::count_anthropic_tokens_prefixed),
        )
        .route(
            "/anthropic/v1/models",
            get(model_lifecycle_routes::anthropic_list_models),
        )
        .route(
            "/anthropic/v1/models/:model_id",
            get(model_lifecycle_routes::anthropic_get_model),
        )
        // Audio routes
        .route(
            "/v1/audio/transcriptions",
            post(audio_routes::create_transcriptions),
        )
        .route(
            "/v1/audio/translations",
            post(audio_routes::create_translations),
        )
        .route(
            "/v1/audio/embeddings",
            post(audio_routes::create_audio_embedding),
        )
        .route("/v1/audio/speech", post(audio_routes::create_speech))
        // Embedding & Rerank routes
        .route(
            "/v1/embeddings",
            post(embedding_rerank_routes::create_embedding),
        )
        .route(
            "/v1/convert_ids_to_tokens",
            post(embedding_rerank_routes::convert_ids_to_tokens),
        )
        .route("/v1/rerank", post(embedding_rerank_routes::rerank))
        // Image & OCR routes
        .route("/v1/images/generations", post(image_routes::create_images))
        .route("/v1/images/edits", post(image_routes::create_image_edits))
        .route(
            "/v1/images/variations",
            post(image_routes::create_variations),
        )
        .route(
            "/v1/images/inpainting",
            post(image_routes::create_inpainting),
        )
        .route("/v1/images/ocr", post(image_routes::create_ocr))
        .route(
            "/v1/images/docanalyze",
            post(image_routes::create_doc_analyze),
        )
        // Extended modalities (M4): SD WebUI, ControlNet, Video, Worlds, Flexible
        .route("/sdapi/v1/options", post(sdapi_routes::sdapi_options))
        .route("/sdapi/v1/sd-models", get(sdapi_routes::sdapi_sd_models))
        .route("/sdapi/v1/samplers", get(sdapi_routes::sdapi_samplers))
        .route("/sdapi/v1/upscalers", get(sdapi_routes::sdapi_upscalers))
        .route("/sdapi/v1/loras", get(sdapi_routes::sdapi_loras))
        .route("/sdapi/v1/progress", get(sdapi_routes::sdapi_progress))
        .route("/sdapi/v1/interrupt", post(sdapi_routes::sdapi_interrupt))
        .route("/sdapi/v1/txt2img", post(sdapi_routes::sdapi_txt2img))
        .route("/sdapi/v1/img2img", post(sdapi_routes::sdapi_img2img))
        .route(
            "/controlnet/model_list",
            get(sdapi_routes::controlnet_model_list),
        )
        .route(
            "/controlnet/module_list",
            get(sdapi_routes::controlnet_module_list),
        )
        .route(
            "/controlnet/control_types",
            get(sdapi_routes::controlnet_control_types),
        )
        .route("/controlnet/detect", post(sdapi_routes::controlnet_detect))
        .route(
            "/v1/video/generations",
            post(video_world_flexible_routes::create_videos),
        )
        .route(
            "/v1/video/generations/image",
            post(video_world_flexible_routes::create_videos_from_images),
        )
        .route(
            "/v1/video/generations/flf",
            post(video_world_flexible_routes::create_videos_from_flf),
        )
        .route(
            "/v1/worlds/generations",
            post(video_world_flexible_routes::create_world),
        )
        .route(
            "/v1/flexible/infers",
            post(video_world_flexible_routes::create_flexible_infer),
        )
        // Web UI Maintenance: virtualenvs, cache, 9-state downloads, autostart
        .route(
            "/v1/virtualenvs",
            get(virtualenv_routes::list_virtual_envs)
                .delete(virtualenv_routes::remove_virtual_env),
        )
        .route(
            "/v1/virtualenvs/packages",
            get(virtualenv_routes::list_virtual_env_packages),
        )
        .route(
            "/v1/cache/models",
            get(cache_download_routes::list_cached_models)
                .post(cache_download_routes::cache_model)
                .delete(cache_download_routes::confirm_and_remove_model),
        )
        .route(
            "/v1/cache/models/files",
            get(cache_download_routes::list_model_files),
        )
        .route(
            "/v1/cache/models/:cache_uid/progress",
            get(cache_download_routes::get_cache_model_progress),
        )
        .route(
            "/v1/cache/models/:cache_uid/cancel",
            post(cache_download_routes::cancel_cache_model),
        )
        .route(
            "/v1/downloads",
            get(cache_download_routes::list_model_downloads),
        )
        .route(
            "/v1/downloads/:cache_uid/pause",
            post(cache_download_routes::pause_download),
        )
        .route(
            "/v1/downloads/:cache_uid/resume",
            post(cache_download_routes::resume_download),
        )
        .route(
            "/v1/downloads/:cache_uid",
            delete(cache_download_routes::delete_download),
        )
        .route(
            "/v1/autostart/models",
            get(autostart_routes::get_autostart_models)
                .post(autostart_routes::upsert_autostart_model),
        )
        .route(
            "/v1/autostart/models/summary",
            get(autostart_routes::get_autostart_summary),
        )
        .route(
            "/v1/autostart/models/:model_uid",
            delete(autostart_routes::remove_autostart_model),
        )
        // Single-node benchmark runner
        .route(
            "/v1/benchmarks",
            get(benchmark_routes::list_benchmarks).post(benchmark_routes::create_benchmark),
        )
        .route(
            "/v1/benchmarks/:job_id",
            get(benchmark_routes::get_benchmark).delete(benchmark_routes::delete_benchmark),
        )
        .route(
            "/v1/benchmarks/:job_id/stop",
            post(benchmark_routes::stop_benchmark),
        )
        .route(
            "/v1/benchmarks/:job_id/export",
            get(benchmark_routes::export_benchmark),
        )
        .route(
            "/v1/benchmarks/:job_id/logs",
            get(benchmark_routes::benchmark_logs),
        )
        // Supporting UI state stores
        .route(
            "/v1/launch_history",
            get(settings_routes::list_launch_history).post(settings_routes::create_launch_history),
        )
        .route(
            "/v1/launch_history/:model_name/:model_uid",
            delete(settings_routes::delete_launch_history_with_uid),
        )
        .route(
            "/v1/launch_history/:model_name",
            delete(settings_routes::delete_launch_history_no_uid),
        )
        .route(
            "/v1/model_favorites",
            get(settings_routes::list_model_favorites)
                .put(settings_routes::add_model_favorite)
                .delete(settings_routes::remove_model_favorite),
        )
        .route(
            "/v1/cluster/observability_settings",
            get(observability_routes::get_observability_settings).put(observability_routes::put_observability_settings),
        )
        .route(
            "/v1/cluster/observability_settings/reset",
            post(observability_routes::reset_observability_settings),
        )
        .route(
            "/v1/cluster/system_settings",
            get(settings_routes::get_system_settings).put(settings_routes::put_system_settings),
        )
        .route(
            "/v1/cluster/system_settings/reset",
            post(settings_routes::reset_system_settings),
        );

    if state.auth.config().auth_enabled {
        app = app.route_layer(middleware::from_fn_with_state(state.clone(), record_api_key_metrics));
    }
    app = app
        .layer(middleware::from_fn_with_state(
            state.clone(),
            crate::model_request_log::record,
        ))
        .layer(middleware::from_fn_with_state(state.clone(), record_audit))
        .layer(axum::Extension(std::sync::Arc::new(
            crate::elasticsearch::EsLogClient::new(state.paths.elasticsearch_config.clone()),
        )))
        .layer(DefaultBodyLimit::max(64 * 1024 * 1024))
        .layer(CorsLayer::permissive());

    if let Some(dist_dir) = frontend_dist.as_deref() {
        let backend_prefixes: HashSet<String> = [
            "api",
            "v1",
            "token",
            "status",
            "metrics",
            "anthropic",
            "sdapi",
            "controlnet",
        ]
        .into_iter()
        .map(String::from)
        .collect();
        if let Some(shell_router) = ShellStaticRouter::try_load(dist_dir, backend_prefixes) {
            app = shell_router.attach(app);
        }
    }

    app.with_state(state)
}
