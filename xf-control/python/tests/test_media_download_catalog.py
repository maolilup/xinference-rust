"""Offline checks against the installed v4.2.0 catalog. No weight transfers."""
import importlib.util
import os
import unittest
from pathlib import Path
from unittest.mock import patch

from xf_adapter import download_worker as worker
from xf_adapter.model_engine import _install_lazy_model_pkg_shim
from xf_adapter.venv_provisioner import _resolve_model_family, _resolve_packages_from_v420


@unittest.skipUnless(importlib.util.find_spec("xinference") and os.getenv("HF_HUB_OFFLINE") == "1"
                     and os.getenv("XINFERENCE_HOME"), "requires an isolated offline v4.2.0 home")
class MediaDownloadCatalog(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _install_lazy_model_pkg_shim()

    def check_download(self, task, manager_name, method):
        manager, family = worker.resolve_v420_cache_manager(task)
        self.assertEqual(type(manager).__name__, manager_name)
        self.assertEqual(family.model_id, _resolve_model_family(task).model_id)
        with patch.object(worker, "resolve_v420_cache_manager", return_value=(manager, family)), \
                patch.object(worker, "_update_db"), patch.object(worker, "report_model_downloads"), \
                patch.object(type(manager), "cache", side_effect=AssertionError("unexpected fetch")), \
                patch.object(type(manager), method, return_value="cached") as fetch, patch.dict(os.environ):
            info = worker._run_v420_real_download(dict(task, cache_uid="test"),
                                                  Path(os.environ["XINFERENCE_HOME"]) / "cache", "")
            fetch.assert_called_once_with()
            self.assertTrue((info[0] if isinstance(info, list) else info)["cache_status"])

    def test_ocr_gguf(self):
        for name, repo in [("MiniCPM-OCR-1.0", "openbmb/MiniCPM-OCR-1.0-gguf"),
                           ("TeleOCR", "nandraj/NaviDC-OCR-GGUF")]:
            with self.subTest(name=name):
                task = dict(model_type="image", model_name=name, model_format="ggufv2",
                            quantization="Q4_K_M", download_hub="huggingface")
                family = _resolve_model_family(task)
                self.assertEqual(family.model_id, repo)
                self.assertEqual(family.quantization, "Q4_K_M")
                with patch("xf_adapter.venv_provisioner._detect_cuda_version", return_value=None):
                    packages, *_ = _resolve_packages_from_v420(task)
                self.assertTrue(any("xllamacpp" in dep for dep in packages), packages)
                self.check_download(task, "ImageCacheManager", "cache_ocr_gguf")

    def test_regular_media(self):
        for kind, name, manager in [("image", "PaddleOCR-VL", "ImageCacheManager"),
                                    ("video", "CogVideoX-5b", "VideoCacheManager"),
                                    ("world", "LingBot-World-V2-14B-Causal-Fast", "CacheManager")]:
            with self.subTest(kind=kind):
                task = dict(model_type=kind, model_name=name, download_hub="huggingface")
                self.check_download(task, manager, "cache")
