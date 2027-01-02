use chrono::{DateTime, NaiveDateTime, SecondsFormat, TimeDelta, Utc};
fn is_relative_time_expr(expr: &str) -> bool {
    if expr == "now" {
        return true;
    }
    let Some(rest) = expr.strip_prefix("now-") else {
        return false;
    };
    let Some((digits, unit)) = rest.split_at_checked(rest.len().saturating_sub(1)) else {
        return false;
    };
    !digits.is_empty()
        && digits.bytes().all(|b| b.is_ascii_digit())
        && matches!(unit, "m" | "h" | "d" | "w")
}

pub fn parse_relative_time(expr: &str, now: DateTime<Utc>) -> Option<DateTime<Utc>> {
    if expr == "now" {
        return Some(now);
    }
    if let Some(relative) = expr.strip_prefix("now-") {
        let (amount_str, unit) = relative.split_at_checked(relative.len().checked_sub(1)?)?;
        if amount_str.is_empty() || !amount_str.bytes().all(|b| b.is_ascii_digit()) {
            return None;
        }
        let amount = amount_str.parse::<i64>().ok()?;
        let delta = match unit {
            "m" => TimeDelta::try_minutes(amount),
            "h" => TimeDelta::try_hours(amount),
            "d" => TimeDelta::try_days(amount),
            "w" => TimeDelta::try_weeks(amount),
            _ => None,
        }?;
        return now.checked_sub_signed(delta);
    }
    if !expr.is_empty() && expr.bytes().all(|b| b.is_ascii_digit()) {
        let ms = expr.parse::<i64>().ok()?;
        return DateTime::from_timestamp_millis(ms);
    }
    if let Ok(dt) = DateTime::parse_from_rfc3339(expr) {
        return Some(dt.with_timezone(&Utc));
    }
    for fmt in [
        "%Y-%m-%dT%H:%M:%S%.f",
        "%Y-%m-%dT%H:%M:%S",
        "%Y-%m-%d %H:%M:%S%.f",
        "%Y-%m-%d %H:%M:%S",
    ] {
        if let Ok(naive) = NaiveDateTime::parse_from_str(expr, fmt) {
            return Some(naive.and_utc());
        }
    }
    if let Ok(d) = chrono::NaiveDate::parse_from_str(expr, "%Y-%m-%d") {
        return d.and_hms_opt(0, 0, 0).map(|dt| dt.and_utc());
    }
    for fmt in ["%Y-%m-%dT%H:%M", "%Y-%m-%d %H:%M", "%Y%m%dT%H%M%S"] {
        if let Ok(dt) = NaiveDateTime::parse_from_str(expr, fmt) {
            return Some(dt.and_utc());
        }
    }
    for fmt in [
        "%Y-%m-%d %H:%M:%S%.f%#z",
        "%Y-%m-%dT%H:%M%#z",
        "%Y-%m-%d %H:%M%#z",
    ] {
        if let Ok(dt) = DateTime::parse_from_str(expr, fmt) {
            return Some(dt.with_timezone(&Utc));
        }
    }
    None
}

pub fn format_utc_z(dt: DateTime<Utc>) -> String {
    dt.to_rfc3339_opts(SecondsFormat::AutoSi, true)
}

pub fn freeze_es_time_bounds(
    time_from: &str,
    time_to: &str,
    now: DateTime<Utc>,
) -> (String, String) {
    let freeze = |value: &str| -> String {
        if !is_relative_time_expr(value) {
            return value.to_string();
        }
        parse_relative_time(value, now)
            .map(format_utc_z)
            .unwrap_or_else(|| value.to_string())
    };
    (freeze(time_from), freeze(time_to))
}
