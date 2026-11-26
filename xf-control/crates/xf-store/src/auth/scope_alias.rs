use std::collections::HashSet;

/// Full permission set granted to the initial admin (`auth_service.py::INITIAL_ADMIN_PERMISSIONS`).
pub const INITIAL_ADMIN_PERMISSIONS: &[&str] = &[
    "admin",
    "models:list",
    "models:read",
    "models:write",
    "models:register",
    "keys:create",
    "keys:manage",
    "users:manage",
    "cache:list",
    "cache:delete",
    "virtualenv:list",
    "virtualenv:delete",
    "logs:list",
    "model_requests:read_body",
    "monitor:view",
    "settings:read",
    "settings:write",
    "routers:list",
    "routers:read",
    "routers:write",
    "routers:operate",
];

/// Scopes permitted when authenticating with an API key (`auth_service.py:703`).
pub const API_KEY_ALLOWED_SCOPES: &[&str] = &["models:read", "models:list"];

/// Mirrors `v4.2.0` `scope_aliases.py::_normalize_scopes`.
pub fn normalize_scopes<'a>(scopes: impl IntoIterator<Item = &'a str>) -> HashSet<String> {
    let mut expanded = HashSet::new();
    for s in scopes {
        expanded.insert(s.to_string());
        match s {
            "models:start" | "models:stop" => {
                expanded.insert("models:write".to_string());
            }
            "models:add" | "models:unregister" => {
                expanded.insert("models:register".to_string());
            }
            _ => {}
        }
    }
    expanded
}
