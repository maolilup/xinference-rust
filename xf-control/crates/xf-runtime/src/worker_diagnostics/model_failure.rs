pub(crate) fn model_failure_detail(code: &str) -> Option<&'static str> {
    if let Some((_, detail)) = launch_diagnostic(code) {
        return Some(detail);
    }
    Some(match code {
        "download_invalid_parameters" => "The cache worker rejected the download parameters. Check the model and format selected for this download.",
        "download_mirror_file_missing" => "Model files were not found in server local mirror.",
        "download_failed" => "The model cache download failed. Check the server logs for details.",
        _ => return None,
    })
}

pub(crate) fn model_launch_failure_status(code: &str) -> Option<u16> {
    launch_diagnostic(code).map(|(status, _)| status)
}

fn launch_diagnostic(code: &str) -> Option<(u16, &'static str)> {
    Some(match code {
        "hub_access_denied" => (503, "Model Hub denied download access. Accept the repository terms if required and configure an authorized token for the selected Hub."),
        "hub_repository_unavailable" => (503, "The selected Model Hub repository or revision was unavailable. Check the download source and repository access. Gated repositories may return 404 until access is granted."),
        "hub_connection_failed" => (503, "Could not connect to the selected Model Hub. Check network and proxy settings."),
        "hub_download_failed" => (503, "Model Hub download failed after retrying. Check the selected download source, repository access, and the network."),
        "launch_engine_mismatch" => (400, "The selected engine does not support this model configuration. Check the engine and the selected model format or quantization."),
        "launch_invalid_parameters" => (400, "The model runtime rejected a launch setting. Check the engine, model format, and advanced settings."),
        "launch_engine_arguments" => (500, "The engine could not accept the supplied launch arguments. Check the advanced settings and engine version."),
        "launch_missing_dependency" => (500, "The model engine could not import a dependency. Check the model's Python virtualenv and package versions."),
        "launch_llamacpp_cuda" => (503, "xllamacpp cannot see the assigned CUDA device. Check the driver and GPU wheel source or explicitly select CPU."),
        "launch_llamacpp_dependency" => (500, "llama.cpp cannot load xllamacpp in the selected Python environment. Enable the model virtual environment, or provide a Python environment with a compatible xllamacpp installation."),
        "launch_io_error" => (500, "The model runtime could not access a required file. Check the model location, cache, and file permissions."),
        "launch_out_of_memory" => (503, "The model engine ran out of memory while loading the model."),
        "launch_dependency_resolution" => (503, "The model environment's Python requirements could not be resolved. Check the model packages, Python version, and package index settings."),
        "launch_flash_attention_build" => (503, "Building flash-attn for this model environment failed. Provide a compatible wheel or check the CUDA and C++ build tools."),
        "launch_package_build" => (503, "Building a Python package for the model environment failed. Check the build dependencies and platform support."),
        "launch_environment_setup" => (503, "The model's Python virtualenv could not be prepared. Check the Python installation and package sources."),
        "launch_runtime_error" => (503, "Model launch failed. Check the server logs for details."),
        "launch_failed" => (500, "Model launch failed. Check the server logs for details."),
        _ => return None,
    })
}
