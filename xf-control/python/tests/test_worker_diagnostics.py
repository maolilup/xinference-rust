import contextlib
import io
import unittest
from unittest.mock import patch

from xf_adapter import __main__ as adapter_main
from xf_adapter import download_worker


class WorkerDiagnosticsTests(unittest.TestCase):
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
