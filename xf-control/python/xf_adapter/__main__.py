"""Entrypoint for `python.exe -S -u -m xf_adapter`."""

from __future__ import annotations

import os
import sys

# Step 1: Restore venv prefixes, filter stale `_xinference_parent.pth`, and inject ABI base
# BEFORE importing anything else.
from .bootstrap_env import collect_env_probe, initialize_venv_and_abi
from .worker_diagnostics import classify_failure, report

_DEFAULT_SHUTDOWN_GRACE_MS = 2_000


def main() -> int:
    report("bootstrap", "started")
    try:
        bootstrap = initialize_venv_and_abi()
        from .dual_channel_host import DualChannelHost

        adapter_mode = os.environ.get("XF_ADAPTER_MODE", "mock")
        env_probe = collect_env_probe(
            bootstrap,
            probe_xinference=adapter_mode in ("selfcheck", "model"),
            verify_imports=adapter_mode == "selfcheck",
        )
        host = DualChannelHost(
            runtime_id=os.environ["XF_RUNTIME_ID"],
            generation=int(os.environ.get("XF_GENERATION", "1")),
            hello_token=os.environ["XF_HELLO_TOKEN"],
            control_addr=os.environ["XF_CONTROL_ADDR"],
            data_addr=os.environ["XF_DATA_ADDR"],
            env_probe=env_probe,
            adapter_mode=adapter_mode,
            cancel_wait_ms=int(os.environ.get("XF_CANCEL_WAIT_MS", "30000")),
            settled_capacity=int(os.environ.get("XF_SETTLED_CAPACITY", "4096")),
            data_chunk_bytes=int(os.environ.get("XF_DATA_CHUNK_BYTES", "65536")),
            shutdown_grace_ms=int(os.environ.get("XF_SHUTDOWN_GRACE_MS", _DEFAULT_SHUTDOWN_GRACE_MS)),
            max_in_flight=int(os.environ.get("XF_MAX_IN_FLIGHT", "1")),
        )
    except Exception as exc:
        report("bootstrap", "failed", classify_failure(exc))
        return 1

    report("bootstrap", "succeeded")
    report("adapter", "started")
    try:
        host.run()
    except Exception as exc:
        report("adapter", "failed", classify_failure(exc))
        return 1
    report("adapter", "succeeded")
    return 0


if __name__ == "__main__":
    sys.exit(main())
