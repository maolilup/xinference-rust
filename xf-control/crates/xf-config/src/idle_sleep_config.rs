use serde::{Deserialize, Serialize};

pub const DEFAULT_IDLE_UNLOAD_SECONDS: u64 = 15 * 60;
pub const DEFAULT_IDLE_EXIT_SECONDS: u64 = 30 * 60;
pub const MAX_IDLE_TIMEOUT_SECONDS: u64 = 7 * 24 * 60 * 60;
pub const DEFAULT_IDLE_REAPER_POLL_MS: u64 = 1000;

fn default_idle_unload_seconds() -> u64 {
    DEFAULT_IDLE_UNLOAD_SECONDS
}

fn default_idle_exit_seconds() -> u64 {
    DEFAULT_IDLE_EXIT_SECONDS
}

/// Per-model lifecycle policy for two-stage idle sleep (READY -> WARM -> COLD)
/// and request-triggered auto-wake. Disabled by default for backwards compatibility.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct IdleSleepPolicy {
    #[serde(default)]
    pub enabled: bool,
    /// Seconds of idle time after the last in-flight request completes before unloading weights
    /// while keeping the Python worker alive (READY -> WARM). `0` skips WARM.
    #[serde(default = "default_idle_unload_seconds")]
    pub idle_unload_seconds: u64,
    /// Cumulative seconds of idle time after the last in-flight request completes before
    /// exiting the Python worker (WARM/READY -> COLD). `0` disables automatic worker exit.
    #[serde(default = "default_idle_exit_seconds")]
    pub idle_exit_seconds: u64,
    /// When persisted to autostart, restore as COLD (on-demand) on server restart instead of
    /// eagerly loading model weights onto the GPU.
    #[serde(default)]
    pub restore_on_demand: bool,
}

impl Default for IdleSleepPolicy {
    fn default() -> Self {
        Self {
            enabled: false,
            idle_unload_seconds: DEFAULT_IDLE_UNLOAD_SECONDS,
            idle_exit_seconds: DEFAULT_IDLE_EXIT_SECONDS,
            restore_on_demand: false,
        }
    }
}

impl IdleSleepPolicy {
    pub fn validate(&self) -> Result<(), String> {
        if !self.enabled {
            return Ok(());
        }
        if self.idle_unload_seconds > MAX_IDLE_TIMEOUT_SECONDS {
            return Err(format!(
                "idle_unload_seconds must not exceed {MAX_IDLE_TIMEOUT_SECONDS}"
            ));
        }
        if self.idle_exit_seconds > MAX_IDLE_TIMEOUT_SECONDS {
            return Err(format!(
                "idle_exit_seconds must not exceed {MAX_IDLE_TIMEOUT_SECONDS}"
            ));
        }
        if self.idle_unload_seconds > 0
            && self.idle_exit_seconds > 0
            && self.idle_exit_seconds < self.idle_unload_seconds
        {
            return Err(
                "idle_exit_seconds must be greater than or equal to idle_unload_seconds"
                    .to_string(),
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_disabled_with_15m_warm_and_30m_cold() {
        let p = IdleSleepPolicy::default();
        assert!(!p.enabled);
        assert_eq!(p.idle_unload_seconds, 900);
        assert_eq!(p.idle_exit_seconds, 1800);
        assert!(!p.restore_on_demand);
        assert!(p.validate().is_ok());
    }

    #[test]
    fn rejects_exit_shorter_than_unload_when_both_positive() {
        let bad = IdleSleepPolicy {
            enabled: true,
            idle_unload_seconds: 600,
            idle_exit_seconds: 300,
            restore_on_demand: false,
        };
        assert!(bad.validate().is_err());

        let skip_warm = IdleSleepPolicy {
            enabled: true,
            idle_unload_seconds: 0,
            idle_exit_seconds: 300,
            restore_on_demand: false,
        };
        assert!(skip_warm.validate().is_ok());

        let warm_only = IdleSleepPolicy {
            enabled: true,
            idle_unload_seconds: 300,
            idle_exit_seconds: 0,
            restore_on_demand: false,
        };
        assert!(warm_only.validate().is_ok());
    }
}
