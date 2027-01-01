use std::time::Duration;
use xf_config::ProvisionTimeouts;

/// One stopwatch for the entire operation, including an offline replay retry.
/// Only time observed in the dedicated GPU wheel installer is charged to
/// the second budget. Repeated diagnostics cannot extend either deadline.
pub(crate) struct ProvisionDeadline {
    limits: ProvisionTimeouts,
    previous: Duration,
    cuda: Duration,
    cuda_active: bool,
}

impl ProvisionDeadline {
    pub(crate) fn new(limits: ProvisionTimeouts) -> Self {
        Self {
            limits,
            previous: Duration::ZERO,
            cuda: Duration::ZERO,
            cuda_active: false,
        }
    }

    pub(crate) fn expired(
        &mut self,
        elapsed: Duration,
        stage: &str,
    ) -> Option<(&'static str, Duration)> {
        if self.cuda_active {
            self.cuda += elapsed.saturating_sub(self.previous);
        }
        self.previous = elapsed;
        self.cuda_active = stage == "uv_cuda_install";
        if self.cuda >= self.limits.cuda_wheel {
            Some(("CUDA wheel", self.limits.cuda_wheel))
        } else if elapsed.saturating_sub(self.cuda) >= self.limits.setup {
            Some(("environment setup", self.limits.setup))
        } else {
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn seconds(n: u64) -> Duration {
        Duration::from_secs(n)
    }

    fn deadline() -> ProvisionDeadline {
        ProvisionDeadline::new(ProvisionTimeouts {
            setup: seconds(600),
            cuda_wheel: seconds(1800),
        })
    }

    #[test]
    fn slow_cuda_install_does_not_consume_setup_budget() {
        let mut d = deadline();
        assert_eq!(d.expired(seconds(163), "uv_cuda_install"), None);
        assert_eq!(d.expired(seconds(601), "uv_cuda_install"), None);
        assert_eq!(d.expired(seconds(1300), "venv_provision"), None);
        assert_eq!(d.expired(seconds(1736), "uv_install"), None);
        assert_eq!(
            d.expired(seconds(1737), "uv_install"),
            Some(("environment setup", seconds(600)))
        );
    }

    #[test]
    fn retries_and_milestones_cannot_extend_cuda_deadline() {
        let mut d = deadline();
        assert_eq!(d.expired(seconds(1), "uv_cuda_install"), None);
        assert_eq!(d.expired(seconds(501), "uv_install"), None);
        assert_eq!(d.expired(seconds(502), "uv_cuda_install"), None);
        assert_eq!(d.expired(seconds(1801), "uv_cuda_install"), None);
        assert_eq!(
            d.expired(seconds(1802), "uv_cuda_install"),
            Some(("CUDA wheel", seconds(1800)))
        );
    }

    #[test]
    fn ordinary_provision_still_times_out() {
        let mut d = deadline();
        assert!(d.expired(seconds(599), "dependency_plan").is_none());
        assert_eq!(
            d.expired(seconds(600), "uv_install"),
            Some(("environment setup", seconds(600)))
        );
    }
}
