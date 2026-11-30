/// Auth outcome metadata that can be written to the audit log.
/// The full credential and stored key material never enter this type.
#[derive(Debug, Default)]
pub struct AuthenticationAudit {
    pub auth_type: &'static str,
    pub status: &'static str,
    pub user: String,
    pub api_key_name: String,
    pub api_key_prefix: String,
    pub(super) key_owner_id: Option<i64>,
}
