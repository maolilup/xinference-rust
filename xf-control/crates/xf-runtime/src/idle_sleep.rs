use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use xf_config::IdleSleepPolicy;

/// Stable lifecycle state of a deployed model when idle sleep & auto-wake is used.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "UPPERCASE")]
pub enum ModelSleepState {
    Ready,
    Warm,
    Cold,
}

impl ModelSleepState {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Ready => "READY",
            Self::Warm => "WARM",
            Self::Cold => "COLD",
        }
    }
}

/// Tracks active in-flight inference/realtime requests and the last idle timestamp for one model.
#[derive(Debug)]
pub struct ModelActivityTracker {
    active_requests: AtomicUsize,
    last_activity: Mutex<Instant>,
}

impl Default for ModelActivityTracker {
    fn default() -> Self {
        Self::new()
    }
}

impl ModelActivityTracker {
    pub fn new() -> Self {
        Self {
            active_requests: AtomicUsize::new(0),
            last_activity: Mutex::new(Instant::now()),
        }
    }

    pub fn enter(self: &Arc<Self>) -> ModelActivityGuard {
        self.active_requests.fetch_add(1, Ordering::SeqCst);
        *self.last_activity.lock().unwrap() = Instant::now();
        ModelActivityGuard {
            tracker: Arc::clone(self),
        }
    }

    pub fn touch(&self) {
        *self.last_activity.lock().unwrap() = Instant::now();
    }

    pub fn active_count(&self) -> usize {
        self.active_requests.load(Ordering::SeqCst)
    }

    pub fn idle_elapsed(&self) -> Duration {
        self.last_activity.lock().unwrap().elapsed()
    }
}

/// RAII guard held for the duration of an inference call, SSE stream, or Realtime WebSocket session.
/// Resets `last_activity` when dropped so idle timers strictly start after the last request ends.
#[derive(Debug)]
pub struct ModelActivityGuard {
    tracker: Arc<ModelActivityTracker>,
}

impl Drop for ModelActivityGuard {
    fn drop(&mut self) {
        *self.tracker.last_activity.lock().unwrap() = Instant::now();
        self.tracker.active_requests.fetch_sub(1, Ordering::SeqCst);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum IdleSleepDecision {
    None,
    UnloadToWarm,
    ExitToCold,
}

/// Pure transition evaluator for the two-stage idle sleep policy (`READY -> WARM -> COLD`).
pub fn evaluate_idle_transition(
    state: ModelSleepState,
    policy: &IdleSleepPolicy,
    tracked_active: usize,
    session_active: usize,
    idle_elapsed: Duration,
) -> IdleSleepDecision {
    if !policy.enabled || tracked_active > 0 || session_active > 0 {
        return IdleSleepDecision::None;
    }
    let exit_due = policy.idle_exit_seconds > 0
        && idle_elapsed >= Duration::from_secs(policy.idle_exit_seconds);
    let unload_due = policy.idle_unload_seconds > 0
        && idle_elapsed >= Duration::from_secs(policy.idle_unload_seconds);

    match state {
        ModelSleepState::Ready => {
            if exit_due && policy.idle_unload_seconds == 0 {
                IdleSleepDecision::ExitToCold
            } else if unload_due {
                IdleSleepDecision::UnloadToWarm
            } else if exit_due {
                IdleSleepDecision::ExitToCold
            } else {
                IdleSleepDecision::None
            }
        }
        ModelSleepState::Warm => {
            if exit_due {
                IdleSleepDecision::ExitToCold
            } else {
                IdleSleepDecision::None
            }
        }
        ModelSleepState::Cold => IdleSleepDecision::None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn never_sleeps_when_disabled_or_requests_in_flight() {
        let disabled = IdleSleepPolicy::default();
        assert_eq!(
            evaluate_idle_transition(
                ModelSleepState::Ready,
                &disabled,
                0,
                0,
                Duration::from_secs(9999)
            ),
            IdleSleepDecision::None
        );

        let enabled = IdleSleepPolicy {
            enabled: true,
            idle_unload_seconds: 900,
            idle_exit_seconds: 1800,
            restore_on_demand: false,
        };
        assert_eq!(
            evaluate_idle_transition(
                ModelSleepState::Ready,
                &enabled,
                1,
                0,
                Duration::from_secs(9999)
            ),
            IdleSleepDecision::None
        );
        assert_eq!(
            evaluate_idle_transition(
                ModelSleepState::Ready,
                &enabled,
                0,
                1,
                Duration::from_secs(9999)
            ),
            IdleSleepDecision::None
        );
    }

    #[test]
    fn transitions_ready_to_warm_at_15m_and_warm_to_cold_at_30m() {
        let policy = IdleSleepPolicy {
            enabled: true,
            idle_unload_seconds: 900,
            idle_exit_seconds: 1800,
            restore_on_demand: true,
        };
        assert_eq!(
            evaluate_idle_transition(
                ModelSleepState::Ready,
                &policy,
                0,
                0,
                Duration::from_secs(899)
            ),
            IdleSleepDecision::None
        );
        assert_eq!(
            evaluate_idle_transition(
                ModelSleepState::Ready,
                &policy,
                0,
                0,
                Duration::from_secs(900)
            ),
            IdleSleepDecision::UnloadToWarm
        );
        assert_eq!(
            evaluate_idle_transition(
                ModelSleepState::Warm,
                &policy,
                0,
                0,
                Duration::from_secs(1799)
            ),
            IdleSleepDecision::None
        );
        assert_eq!(
            evaluate_idle_transition(
                ModelSleepState::Warm,
                &policy,
                0,
                0,
                Duration::from_secs(1800)
            ),
            IdleSleepDecision::ExitToCold
        );
        assert_eq!(
            evaluate_idle_transition(
                ModelSleepState::Cold,
                &policy,
                0,
                0,
                Duration::from_secs(9999)
            ),
            IdleSleepDecision::None
        );
    }
}
