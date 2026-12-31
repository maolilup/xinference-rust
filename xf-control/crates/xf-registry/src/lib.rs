mod asset_specs;
pub mod auto_register_llm;
mod builtin_catalog;
mod github_catalog;
pub mod catalog_updater;
mod catalog_validation;
mod custom_storage;
mod engine_resolver;
pub mod hf_card;
pub mod model_type;
mod multimodal_engines;
pub mod registry_facade;
mod version_builder;
pub mod vllm_supported;

pub use builtin_catalog::CatalogEntry;
pub use model_type::ModelType;
pub use registry_facade::{CatalogStats, RegistryError, RegistryFacade};
pub use version_builder::extract_quantizations;
pub use vllm_supported::{installed_vllm_version, vllm_supported_response};

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::path::Path;
    use tempfile::tempdir;
    use xf_config::ResolvedStatePaths;

    #[test]
    fn loads_390_v420_json_files_and_supports_v2_plus_legacy_custom_storage() {
        let primary = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../../../xinference/model"));
        let fallback = Path::new(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../../../xinference-v4.2.0/xinference/model"
        ));
        let catalog_dir = if primary.is_dir() { primary } else { fallback };
        assert!(catalog_dir.is_dir());

        let tmp = tempdir().unwrap();
        // Seed a legacy v1 custom model under `<home>/model/llm/legacy-model.json`.
        let legacy_dir = tmp.path().join("model").join("llm");
        fs::create_dir_all(&legacy_dir).unwrap();
        fs::write(
            legacy_dir.join("legacy-model.json"),
            r#"{"model_name":"legacy-model","model_specs":[{"model_format":"ggufv2"}]}"#,
        )
        .unwrap();

        let paths = ResolvedStatePaths::resolve(tmp.path(), catalog_dir, None, None);
        let reg = RegistryFacade::load(&paths).unwrap();
        let stats = reg.stats();
        assert_eq!(stats.json_files_loaded, 390);
        assert!(stats.raw_entries_loaded >= 390);
        assert!(reg.get_model_registration("LLM", "legacy-model").is_ok());

        // Persist new custom model -> must write to `<home>/model/v2/llm/`
        reg.register_custom_model(
            "LLM",
            r#"{"model_name":"custom-v2-llm","model_specs":[{"model_format":"ggufv2"}]}"#,
            true,
        )
        .unwrap();
        assert!(tmp
            .path()
            .join("model")
            .join("v2")
            .join("llm")
            .join("custom-v2-llm.json")
            .is_file());

        // Reload and verify survival + builtin unregister protection
        let reloaded = RegistryFacade::load(&paths).unwrap();
        assert_eq!(
            reloaded
                .get_model_registration("LLM", "custom-v2-llm")
                .unwrap()["is_builtin"],
            false
        );
        assert!(matches!(
            reloaded.unregister_custom_model("audio", "whisper-small"),
            Err(RegistryError::CannotUnregisterBuiltin(_))
        ));
        reloaded
            .unregister_custom_model("LLM", "custom-v2-llm")
            .unwrap();
        assert!(matches!(
            reloaded.get_model_registration("LLM", "custom-v2-llm"),
            Err(RegistryError::ModelNotFound(_))
        ));
    }
}
