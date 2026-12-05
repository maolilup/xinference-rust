import unittest
from contextlib import redirect_stderr
from io import StringIO
from types import SimpleNamespace

from xf_adapter.launch_diagnostic import hub_launch_error, model_launch_error
from xf_adapter.worker_diagnostics import report_hub_failure


class HubLaunchDiagnosticTests(unittest.TestCase):
    def test_nested_hub_errors_are_classified_without_returning_remote_text(self):
        for name, status, expected in (
            ("GatedRepoError", None, "hub_access_denied"),
            ("HTTPError", 401, "hub_access_denied"),
            ("NotExistError", 404, "hub_repository_unavailable"),
            ("ConnectTimeout", None, "hub_connection_failed"),
        ):
            with self.subTest(name=name):
                cause = type(name, (Exception,), {})("signed-url-with-private-token")
                cause.response = SimpleNamespace(status_code=status)
                outer = RuntimeError("Failed to download model 'test' after multiple retries")
                outer.__cause__ = cause
                self.assertEqual(hub_launch_error(outer), expected)

    def test_unknown_download_errors_get_a_generic_tag(self):
        self.assertEqual(
            hub_launch_error(RuntimeError("Failed to download model 'test' after multiple retries")),
            "hub_download_failed",
        )
        self.assertIsNone(hub_launch_error(ValueError("Unrelated runtime error")))

    def test_access_denial_in_context_takes_priority_over_outer_not_found(self):
        outer = type("RepositoryNotFoundError", (Exception,), {})("private URL")
        outer.response = SimpleNamespace(status_code=404)
        outer.__context__ = type("GatedRepoError", (Exception,), {})("private token")
        self.assertEqual(hub_launch_error(outer), "hub_access_denied")

    def test_hub_failure_reports_the_actual_component_without_url_or_token(self):
        for url, expected in (
            ("https://user:secret@huggingface.co/example/upsampler/resolve/main/config.json?token=secret",
             "XF_HUB_FAILURE_V1 huggingface example/upsampler main 404\n"),
            ("https://modelscope.cn/api/v1/models/Example/Component/repo?Revision=master&token=secret",
             "XF_HUB_FAILURE_V1 modelscope Example/Component master 404\n"),
            ("https://mirror.example/api/models/example/model?token=secret", ""),
        ):
            inner = ValueError("private exception string")
            inner.response = SimpleNamespace(status_code=404, request=SimpleNamespace(url=url))
            outer = RuntimeError("Failed to download model 'fixture'")
            outer.__cause__ = inner
            diagnostic = StringIO()
            with self.subTest(url=url), redirect_stderr(diagnostic):
                report_hub_failure(outer)
                self.assertEqual(diagnostic.getvalue(), expected)

    def test_launch_failures_use_only_fixed_codes(self):
        for error, code in (
            (ValueError("Image model example cannot be run on engine private"), "launch_engine_mismatch"),
            (ValueError("Video model example cannot be run on engine private"), "launch_engine_mismatch"),
            (ValueError("'private' is not a valid option"), "launch_invalid_parameters"),
            (TypeError("private engine argument"), "launch_engine_arguments"),
            (ImportError("private package path"), "launch_missing_dependency"),
            (RuntimeError("private loader output"), "launch_runtime_error"),
            (OSError("private storage path"), "launch_io_error"),
            (Exception("unclassified private details"), "launch_failed"),
        ):
            with self.subTest(code=code):
                self.assertEqual(model_launch_error(error), code)


if __name__ == "__main__":
    unittest.main()
