import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from xf_adapter.model_engine import _windows_checkpoint_links


class CheckpointDirectoryTest(unittest.TestCase):
    def test_plain_directory_is_unchanged(self):
        with tempfile.TemporaryDirectory() as root:
            (Path(root) / "model.safetensors").touch()
            with patch.dict(sys.modules, {"transformers": None}):
                with _windows_checkpoint_links(SimpleNamespace(model_path=root)):
                    pass

    @unittest.skipUnless(os.name == "nt", "Windows path semantics")
    def test_link_keeps_identity_and_reader_restored_on_error(self):
        with tempfile.TemporaryDirectory() as root:
            blob = Path(root) / "weights"
            blob.write_bytes(b"weights")
            link = Path(root) / "model.safetensors"
            try:
                link.symlink_to(blob.name)
            except OSError as exc:
                if exc.winerror == 1314:
                    self.skipTest("Windows symlink privilege unavailable")
                raise
            reader = SimpleNamespace(safe_open=Path)
            module = SimpleNamespace(modeling_utils=reader)
            with patch.dict(sys.modules, {"transformers": module}):
                with self.assertRaises(RuntimeError):
                    with _windows_checkpoint_links(SimpleNamespace(_model_path=root)):
                        self.assertEqual(reader.safe_open(link), blob.resolve())
                        raise RuntimeError("load failed")
            self.assertIs(reader.safe_open, Path)
            self.assertTrue(link.is_symlink())
