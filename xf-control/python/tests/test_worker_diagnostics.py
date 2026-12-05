import contextlib
import io
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from xf_adapter import __main__ as adapter_main
from xf_adapter import download_worker
from xf_adapter.dual_channel_host import DualChannelHost
from xf_adapter.framing import FRAME_ERROR, recv_frame


class WorkerDiagnosticsTests(unittest.TestCase):
    def test_worker_launch_oserror_sends_a_safe_failure_frame(self):
        host = DualChannelHost(
            runtime_id="test", generation=1, hello_token="test",
            control_addr="127.0.0.1:1", data_addr="127.0.0.1:2",
            env_probe={}, adapter_mode="mock", cancel_wait_ms=100,
            settled_capacity=8, data_chunk_bytes=1024, shutdown_grace_ms=100,
        )
        wire = io.BytesIO()
        stderr = io.StringIO()
        with contextlib.redirect_stderr(stderr), patch.object(
            host._engine, "load_model", side_effect=OSError("secret model path")
        ):
            host._data_sock = SimpleNamespace(sendall=wire.write)
            host._execute_request(host._ledger.admit_invoke(1), "load_model", {})
        wire.seek(0)
        frame = recv_frame(SimpleNamespace(recv=wire.read))

        self.assertEqual(frame.frame_type, FRAME_ERROR)
        self.assertEqual(
            frame.decode_json(), {"code": "launch_io_error", "message": "Model launch failed"}
        )
        self.assertEqual(stderr.getvalue().splitlines(), [
            "XF_DIAGNOSTIC_V1 model_load started none -",
            "XF_DIAGNOSTIC_V1 model_load failed launch_io_error -",
        ])

    def test_adapter_bootstrap_failure_reports_the_category_without_exception_text(self):
        stderr = io.StringIO()
        with (
            contextlib.redirect_stderr(stderr),
            patch.object(adapter_main, "initialize_venv_and_abi", side_effect=ImportError("fixture detail")),
        ):
            self.assertEqual(adapter_main.main(), 1)
        self.assertEqual(stderr.getvalue().splitlines(), [
            "XF_DIAGNOSTIC_V1 bootstrap started none -",
            "XF_DIAGNOSTIC_V1 bootstrap failed import -",
        ])

    def test_download_bootstrap_failure_reports_the_category_without_exception_text(self):
        stderr = io.StringIO()
        with (
            contextlib.redirect_stderr(stderr),
            patch.object(download_worker, "initialize_venv_and_abi", side_effect=ValueError("fixture detail")),
        ):
            self.assertEqual(download_worker.main(), 1)
        self.assertEqual(stderr.getvalue().splitlines(), [
            "XF_DIAGNOSTIC_V1 download started none -",
            "XF_DIAGNOSTIC_V1 download failed invalid_input -",
        ])
