use super::*;

fn repo() -> HubRepository {
    HubRepository::parse(&json!({"sha":"a".repeat(40),"siblings":[{"rfilename":"model.safetensors"}],"safetensors":{"total": 1500000000}})).unwrap()
}

#[test]
fn only_official_links_and_complete_files() {
    for bad in [
        "http://huggingface.co/a/b",
        "https://example.org/a/b",
        "a/b/extra",
        "a/..",
        "https://huggingface.co/a/b?token=unknown",
    ] {
        assert!(HubReference::parse(bad).is_err());
    }
    let r =
        HubReference::parse("https://huggingface.co/Org/Test/blob/main/test-Q4_K_M.gguf").unwrap();
    assert_eq!(r.file.as_deref(), Some("test-Q4_K_M.gguf"));
    for file in ["part-00001-of-00002.gguf", "mmproj-Q8.gguf", "sub/f.gguf"] {
        assert!(!is_single_file_gguf(file));
    }
    assert!(HubRepository::parse(&json!({"sha":"main","siblings":[]})).is_err());
}

#[test]
fn standard_and_quantized_cards_round_trip() {
    let tmp = tempfile::tempdir().unwrap();
    let models = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../../xinference/model");
    let paths = xf_config::ResolvedStatePaths::resolve(tmp.path(), &models, None, None);
    let registry = RegistryFacade::load(&paths).unwrap();
    let r = HubReference::parse("community/test-model").unwrap();
    let cfg = json!({"max_position_embeddings":4096,"quantization_config":{"quant_method":"awq","bits":4}});
    let model = make_draft(
        &r,
        &repo(),
        ModelType::Llm,
        &cfg,
        (None, None),
        Some("hello".to_owned()),
    )
    .unwrap();
    assert_eq!(model["model_specs"][0]["model_revision"], "a".repeat(40));
    assert_eq!(model["model_specs"][0]["quantization"], "Int4");
    assert_eq!(model["model_specs"][0]["model_format"], "awq");
    assert_eq!(model["model_ability"], json!(["chat"]));
    assert!(existing(&registry, &r).is_none());
    registry
        .register_custom_model("LLM", &model.to_string(), true)
        .unwrap();
    let loaded = RegistryFacade::load(&paths).unwrap();
    assert_eq!(loaded.match_hf_card(&r).len(), 1);
    let builtin = HubReference::parse("THUDM/CogVideoX-5b").unwrap();
    assert!(loaded
        .match_hf_card(&builtin)
        .iter()
        .any(|m| m.model_name == "CogVideoX-5b"));
}

#[test]
fn retain_gguf_filename_and_leave_missing_values_empty() {
    let r =
        HubReference::parse("https://huggingface.co/a/b/resolve/main/demo-Q4_K_M.gguf").unwrap();
    let model = make_draft(&r, &repo(), ModelType::Llm, &json!({}), (None, None), None).unwrap();
    assert_eq!(
        model["model_specs"][0]["model_file_name_template"],
        "demo-Q4_K_M.gguf"
    );
    assert_eq!(model["model_specs"][0]["quantization"], "Q4_K_M");
    assert!(model["context_length"].is_null());
    assert!(model["model_specs"][0]["model_size_in_billions"].is_null());
}

#[test]
fn distinguish_encoder_and_ranker() {
    let r = HubReference::parse("org/encoder").unwrap();
    let cfg = json!({"architectures":["BertModel"]});
    assert!(make_draft(&r, &repo(), ModelType::Rerank, &cfg, (None, None), None).is_err());
    let embedding = make_draft(
        &r,
        &repo(),
        ModelType::Embedding,
        &cfg,
        (Some(512), Some(256)),
        None,
    )
    .unwrap();
    assert_eq!(embedding["dimensions"], 512);
    assert_eq!(embedding["max_tokens"], 256);
    let clf = json!({"architectures":["BertForSequenceClassification"],"num_labels":1});
    assert_eq!(
        make_draft(&r, &repo(), ModelType::Rerank, &clf, (None, None), None).unwrap()["type"],
        "normal"
    );
}

#[test]
fn no_invented_bit_width_and_no_implicit_vision_support() {
    let r = HubReference::parse("org/quantized").unwrap();
    let cfg = json!({"quantization_config":{"quant_method":"gptq"}});
    let card = make_draft(&r, &repo(), ModelType::Llm, &cfg, (None, None), None).unwrap();
    assert_eq!(card["model_specs"][0]["model_format"], "gptq");
    assert_eq!(card["model_specs"][0]["quantization"], "");
    let files = vec!["model.safetensors".to_owned()];
    assert!(checkpoint::validate_text_checkpoint(&json!({"vision_config":{}}), &files).is_err());
}

#[test]
fn require_every_checkpoint_shard() {
    let index = json!({"weight_map":{"a":"one.safetensors","b":"two.safetensors"}});
    let check = |files: &[String]| {
        checkpoint::validate_checkpoint_index("model.safetensors.index.json", &index, files)
    };
    assert!(check(&["one.safetensors".into()]).is_err());
    assert!(check(&["one.safetensors".into(), "two.safetensors".into()]).is_ok());
}
