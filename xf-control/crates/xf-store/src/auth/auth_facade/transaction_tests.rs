use rusqlite::Connection;
use tempfile::{tempdir, TempDir};

use super::{ApiKeyUpdatePatch, AuthError, AuthFacade, ModelPermission};
use xf_config::{AuthRuntimeConfig, ResolvedStatePaths};

fn auth_fixture() -> (TempDir, AuthFacade, Connection, i64) {
    let dir = tempdir().unwrap();
    let paths = ResolvedStatePaths::resolve(dir.path(), dir.path(), None, None);
    let auth = AuthFacade::open(&paths, AuthRuntimeConfig::from_env(true)).unwrap();
    let connection = Connection::open(&paths.auth_db).unwrap();
    let admin_id = auth
        .db
        .create_user("admin", None, "local", true, false, &["admin".into()])
        .unwrap();
    (dir, auth, connection, admin_id)
}

#[test]
fn user_update_rolls_back_enable_when_permission_write_fails() {
    let (_dir, auth, connection, admin_id) = auth_fixture();
    let admin = auth.get_user_by_id(admin_id).unwrap().unwrap();
    let old_permissions = ["models:list".into(), "models:read".into()];
    let user_id = auth
        .db
        .create_user("target", None, "local", false, false, &old_permissions)
        .unwrap();
    connection
        .execute_batch(
            "CREATE TRIGGER reject_user_permissions BEFORE INSERT ON user_permissions
             BEGIN SELECT RAISE(ABORT, 'test permission write failure'); END;",
        )
        .unwrap();
    let narrowed_permissions = ["models:list".into()];

    assert!(matches!(
        auth.update_user_for_caller(&admin, user_id, Some(true), Some(&narrowed_permissions)),
        Err(AuthError::Internal(detail)) if detail.contains("test permission write failure")
    ));
    let unchanged = auth.get_user_by_id(user_id).unwrap().unwrap();
    assert!(!unchanged.enabled);
    assert_eq!(unchanged.permissions, old_permissions);

    connection
        .execute_batch("DROP TRIGGER reject_user_permissions")
        .unwrap();
    auth.update_user_for_caller(&admin, user_id, Some(true), Some(&narrowed_permissions))
        .unwrap();
    let updated = auth.get_user_by_id(user_id).unwrap().unwrap();
    assert!(updated.enabled);
    assert_eq!(updated.permissions, narrowed_permissions);
}

#[test]
fn api_key_update_rolls_back_fields_when_permission_write_fails() {
    let (_dir, auth, connection, admin_id) = auth_fixture();
    let key = auth
        .create_api_key_for_user(
            admin_id,
            Some("original"),
            None,
            None,
            None,
            None,
            None,
            None,
        )
        .unwrap();
    assert!(auth.set_api_key_enabled(key.id, false).unwrap());
    connection
        .execute_batch(
            "CREATE TRIGGER reject_key_permissions BEFORE INSERT ON api_key_model_permissions
             BEGIN SELECT RAISE(ABORT, 'test permission write failure'); END;",
        )
        .unwrap();
    let patch = ApiKeyUpdatePatch {
        name: Some("narrowed".into()),
        enabled: Some(true),
        ..ApiKeyUpdatePatch::default()
    };
    let narrowed_permissions = [ModelPermission {
        permission_type: "model_id".into(),
        permission_value: Some("model-a".into()),
    }];

    assert!(matches!(
        auth.update_api_key(key.id, &patch, Some(&narrowed_permissions)),
        Err(AuthError::Internal(detail)) if detail.contains("test permission write failure")
    ));
    let unchanged = auth.get_api_key_by_id(key.id).unwrap().unwrap();
    assert!(!unchanged.enabled);
    assert_eq!(unchanged.name, "original");
    assert_eq!(unchanged.model_permissions[0].permission_type, "all");

    connection
        .execute_batch("DROP TRIGGER reject_key_permissions")
        .unwrap();
    assert!(auth
        .update_api_key(key.id, &patch, Some(&narrowed_permissions))
        .unwrap());
    let updated = auth.get_api_key_by_id(key.id).unwrap().unwrap();
    assert!(updated.enabled);
    assert_eq!(updated.name, "narrowed");
    assert_eq!(updated.model_permissions, narrowed_permissions);
}
