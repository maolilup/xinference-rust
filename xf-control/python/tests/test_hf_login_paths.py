"""Check login path resolution before site initialization without reading credentials."""
import os
from pathlib import Path
import unittest
from unittest.mock import patch

from xf_adapter import bootstrap_env


class LoginPathTest(unittest.TestCase):
    def test_relative_login_path_uses_invoking_directory(self):
        base = Path.cwd() / "parent"
        for value, expected in [
            ("custom/token", base / "custom/token"),
            ("$LOGIN_HOME/token", base / "expanded/token"),
            (str(Path.cwd() / "token"), Path.cwd() / "token"),
            ("~/token", Path.home() / "token"),
            ("", Path("")),
        ]:
            with self.subTest(value=value), patch.dict(os.environ, {
                    "HF_TOKEN_PATH": value, "XF_HF_TOKEN_BASE_DIR": str(base),
                    "LOGIN_HOME": "expanded"}):
                bootstrap_env._resolve_hf_login_path()
                self.assertEqual(Path(os.environ["HF_TOKEN_PATH"]), expected)
                self.assertNotIn("XF_HF_TOKEN_BASE_DIR", os.environ)
