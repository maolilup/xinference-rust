use aes_gcm::{
    aead::{Aead, KeyInit},
    Aes256Gcm, Nonce,
};
use base64::{engine::general_purpose, Engine as _};
use rand::{distributions::Alphanumeric, Rng, RngCore};
use sha2::{Digest, Sha256};
use subtle::ConstantTimeEq;

const AES_GCM_NONCE_BYTES: usize = 12;
const BCRYPT_MAX_PASSWORD_BYTES: usize = 72;
const API_KEY_RANDOM_LEN: usize = 48;

pub fn sha256_hex(data: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(data.as_bytes());
    hex::encode(hasher.finalize())
}

pub fn derive_encryption_key(key_str: &str) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(key_str.as_bytes());
    let digest = hasher.finalize();
    let mut out = [0u8; 32];
    out.copy_from_slice(&digest);
    out
}

pub fn aes_encrypt_base64(plaintext: &str, key: &[u8; 32]) -> anyhow::Result<String> {
    let cipher = Aes256Gcm::new_from_slice(key)
        .map_err(|e| anyhow::anyhow!("Invalid AES-256-GCM key: {e}"))?;
    let mut nonce_bytes = [0u8; AES_GCM_NONCE_BYTES];
    rand::thread_rng().fill_bytes(&mut nonce_bytes);
    let nonce = Nonce::from_slice(&nonce_bytes);
    let ciphertext = cipher
        .encrypt(nonce, plaintext.as_bytes())
        .map_err(|e| anyhow::anyhow!("AES-GCM encryption failed: {e}"))?;
    let mut raw = Vec::with_capacity(AES_GCM_NONCE_BYTES + ciphertext.len());
    raw.extend_from_slice(&nonce_bytes);
    raw.extend_from_slice(&ciphertext);
    Ok(general_purpose::STANDARD.encode(raw))
}

pub fn aes_decrypt_base64(encoded: &str, key: &[u8; 32]) -> Option<String> {
    let raw = general_purpose::STANDARD.decode(encoded).ok()?;
    if raw.len() < AES_GCM_NONCE_BYTES {
        return None;
    }
    let cipher = Aes256Gcm::new_from_slice(key).ok()?;
    let (nonce_bytes, data) = raw.split_at(AES_GCM_NONCE_BYTES);
    let plaintext = cipher.decrypt(Nonce::from_slice(nonce_bytes), data).ok()?;
    String::from_utf8(plaintext).ok()
}

fn prepare_bcrypt_password(password: &str) -> Vec<u8> {
    let bytes = password.as_bytes();
    if bytes.len() > BCRYPT_MAX_PASSWORD_BYTES {
        let mut hasher = Sha256::new();
        hasher.update(bytes);
        hasher.finalize().to_vec()
    } else {
        bytes.to_vec()
    }
}

pub fn hash_password(password: &str) -> anyhow::Result<String> {
    let prepared = prepare_bcrypt_password(password);
    let hashed = bcrypt::hash_with_result(prepared, bcrypt::DEFAULT_COST)?
        .format_for_version(bcrypt::Version::TwoB);
    Ok(hashed)
}

pub fn verify_password(password: &str, hashed: &str) -> bool {
    let prepared = prepare_bcrypt_password(password);
    bcrypt::verify(prepared, hashed).unwrap_or(false)
}

pub fn constant_time_eq(a: &str, b: &str) -> bool {
    a.as_bytes().ct_eq(b.as_bytes()).into()
}

pub fn generate_api_key() -> String {
    let suffix: String = rand::thread_rng()
        .sample_iter(&Alphanumeric)
        .take(API_KEY_RANDOM_LEN)
        .map(char::from)
        .collect();
    format!("xf-{suffix}")
}

pub fn generate_urlsafe_token(nbytes: usize) -> String {
    let mut buf = vec![0u8; nbytes];
    rand::thread_rng().fill_bytes(&mut buf);
    general_purpose::URL_SAFE_NO_PAD.encode(buf)
}

pub fn generate_hex_token(nbytes: usize) -> String {
    let mut buf = vec![0u8; nbytes];
    rand::thread_rng().fill_bytes(&mut buf);
    hex::encode(buf)
}
