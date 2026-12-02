import unittest
from types import SimpleNamespace

from xf_adapter.launch_diagnostic import hub_launch_error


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


if __name__ == "__main__":
    unittest.main()
