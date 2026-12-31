use std::path::Path;

use subtle::ConstantTimeEq;
use thiserror::Error;
use xf_protocol::{ChannelRole, HelloPayload};

#[derive(Debug, Clone)]
pub struct HelloExpectation {
    pub expected_token: String,
    pub expected_runtime_id: String,
    pub expected_generation: u64,
    pub expected_role: ChannelRole,
    pub expected_venv_root: Option<String>,
    pub expected_abi: String,
    pub require_xinference_v420: bool,
    pub allowed_xinference_roots: Vec<String>,
}

#[derive(Debug, Error)]
pub enum HelloValidationError {
    #[error("HELLO token mismatch")]
    InvalidToken,
    #[error("runtime_id mismatch: expected `{expected}`, got `{actual}`")]
    RuntimeIdMismatch { expected: String, actual: String },
    #[error("generation mismatch: expected {expected}, got {actual}")]
    GenerationMismatch { expected: u64, actual: u64 },
    #[error("channel role mismatch: expected {expected:?}, got {actual:?}")]
    RoleMismatch {
        expected: ChannelRole,
        actual: ChannelRole,
    },
    #[error("sys.prefix `{actual}` does not match target venv `{expected}`")]
    PrefixMismatch { expected: String, actual: String },
    #[error("sys.exec_prefix `{actual}` does not match target venv `{expected}`")]
    ExecPrefixMismatch { expected: String, actual: String },
    #[error("Python ABI mismatch: expected `{expected}`, got `{actual}`")]
    AbiMismatch { expected: String, actual: String },
    #[error("native extension `{module}` at `{origin}` violates Python {abi} ABI")]
    NativeAbiViolation {
        module: String,
        origin: String,
        abi: String,
    },
    #[error("xinference version mismatch: expected `4.2.0` or `4.3.0`, got `{actual:?}` (file={file:?})")]
    XinferenceVersionMismatch {
        actual: Option<String>,
        file: Option<String>,
    },
    #[error("xinference imported from untrusted path `{actual}` (allowed: {allowed:?})")]
    UntrustedXinferenceOrigin {
        actual: String,
        allowed: Vec<String>,
    },
    #[error("xoscar version mismatch: expected `>= 0.12.2`, got `{actual:?}` (file={file:?})")]
    XoscarVersionMismatch {
        actual: Option<String>,
        file: Option<String>,
    },
    #[error("xoscar imported from untrusted path `{actual}` (allowed: {allowed:?})")]
    UntrustedXoscarOrigin {
        actual: String,
        allowed: Vec<String>,
    },
}

fn parse_version_triple(v: &str) -> Option<(u32, u32, u32)> {
    let mut nums = v.split('.').map(|part| {
        let digits: String = part.chars().take_while(|c| c.is_ascii_digit()).collect();
        digits.parse::<u32>().ok()
    });
    Some((nums.next()??, nums.next()??, nums.next().flatten().unwrap_or(0)))
}

fn norm_win_path(p: &str) -> String {
    let clean = p.trim().trim_end_matches(['\\', '/']);
    clean.replace('/', "\\").to_ascii_lowercase()
}

pub fn validate_hello(
    hello: &HelloPayload,
    exp: &HelloExpectation,
) -> Result<(), HelloValidationError> {
    let tok_ok: bool = hello
        .token
        .as_bytes()
        .ct_eq(exp.expected_token.as_bytes())
        .into();
    if !tok_ok {
        return Err(HelloValidationError::InvalidToken);
    }
    if hello.runtime_id != exp.expected_runtime_id {
        return Err(HelloValidationError::RuntimeIdMismatch {
            expected: exp.expected_runtime_id.clone(),
            actual: hello.runtime_id.clone(),
        });
    }
    if hello.generation != exp.expected_generation {
        return Err(HelloValidationError::GenerationMismatch {
            expected: exp.expected_generation,
            actual: hello.generation,
        });
    }
    if hello.role != exp.expected_role {
        return Err(HelloValidationError::RoleMismatch {
            expected: exp.expected_role,
            actual: hello.role,
        });
    }
    if hello.python_abi != exp.expected_abi {
        return Err(HelloValidationError::AbiMismatch {
            expected: exp.expected_abi.clone(),
            actual: hello.python_abi.clone(),
        });
    }

    if let Some(ref venv_root) = exp.expected_venv_root {
        let want = norm_win_path(venv_root);
        if norm_win_path(&hello.sys_prefix) != want {
            return Err(HelloValidationError::PrefixMismatch {
                expected: venv_root.clone(),
                actual: hello.sys_prefix.clone(),
            });
        }
        if norm_win_path(&hello.sys_exec_prefix) != want {
            return Err(HelloValidationError::ExecPrefixMismatch {
                expected: venv_root.clone(),
                actual: hello.sys_exec_prefix.clone(),
            });
        }
    }

    // Verify native extension tags never cross-contaminate Python ABIs (e.g., cp312 inside 3.11).
    let expected_cp = format!("cp{}", exp.expected_abi.replace('.', ""));
    let forbidden_cps: Vec<String> = ["3.10", "3.11", "3.12", "3.13"]
        .into_iter()
        .filter(|&abi| abi != exp.expected_abi)
        .map(|abi| format!("cp{}", abi.replace('.', "")))
        .collect();

    for (module, origin) in &hello.native_modules {
        let lower = origin.to_ascii_lowercase();
        for bad in &forbidden_cps {
            let tag = format!(".{bad}-");
            if lower.contains(&tag) && !lower.contains(&format!(".{expected_cp}-")) {
                return Err(HelloValidationError::NativeAbiViolation {
                    module: module.clone(),
                    origin: origin.clone(),
                    abi: exp.expected_abi.clone(),
                });
            }
        }
    }

    if exp.require_xinference_v420 {
        if !matches!(hello.xinference_version.as_deref(), Some("4.2.0" | "4.3.0")) {
            return Err(HelloValidationError::XinferenceVersionMismatch {
                actual: hello.xinference_version.clone(),
                file: hello.xinference_file.clone(),
            });
        }
        if !exp.allowed_xinference_roots.is_empty() {
            let actual_file = hello
                .xinference_file
                .as_deref()
                .map(norm_win_path)
                .unwrap_or_default();
            let trusted = exp.allowed_xinference_roots.iter().any(|root| {
                let norm_root = norm_win_path(root);
                Path::new(&actual_file).starts_with(Path::new(&norm_root))
            });
            if !trusted {
                return Err(HelloValidationError::UntrustedXinferenceOrigin {
                    actual: hello.xinference_file.clone().unwrap_or_default(),
                    allowed: exp.allowed_xinference_roots.clone(),
                });
            }
        }

        // Verify xoscar satisfies v4.2.0 `xoscar>=0.12.2` and originates from trusted ABI/venv roots.
        let xoscar_ok = hello
            .xoscar_version
            .as_deref()
            .and_then(parse_version_triple)
            .map(|ver| ver >= (0, 12, 2))
            .unwrap_or(false);
        if !xoscar_ok {
            return Err(HelloValidationError::XoscarVersionMismatch {
                actual: hello.xoscar_version.clone(),
                file: hello.xoscar_file.clone(),
            });
        }
        if !exp.allowed_xinference_roots.is_empty() {
            let actual_xoscar = hello
                .xoscar_file
                .as_deref()
                .map(norm_win_path)
                .unwrap_or_default();
            let mut allowed_xoscar = exp.allowed_xinference_roots.clone();
            if let Some(ref vr) = exp.expected_venv_root {
                allowed_xoscar.push(vr.clone());
            }
            let trusted = allowed_xoscar.iter().any(|root| {
                let norm_root = norm_win_path(root);
                Path::new(&actual_xoscar).starts_with(Path::new(&norm_root))
            });
            if !trusted {
                return Err(HelloValidationError::UntrustedXoscarOrigin {
                    actual: hello.xoscar_file.clone().unwrap_or_default(),
                    allowed: allowed_xoscar,
                });
            }
        }
    }

    Ok(())
}
