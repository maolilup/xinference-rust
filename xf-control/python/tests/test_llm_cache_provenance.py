"""Offline regression for the two-tier adapter's v4.2.0 LLM cache lookup."""

import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from xf_adapter.model_engine import (
    _install_lazy_model_pkg_shim,
    _wrap_cache_method_two_tier,
)


def snapshot(root):
    return {
        path.relative_to(root): (
            path.stat().st_mtime_ns,
            None if path.is_dir() else path.read_bytes(),
        )
        for path in root.rglob("*")
    }


class LlmCacheProvenanceTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.writable = root / "instance-cache"
        self.shared = root / "shared-cache"
        self.shared.mkdir()
        self.enterContext(
            patch.dict(
                os.environ,
                {
                    "XINFERENCE_HOME": str(root / "home"),
                    "XINFERENCE_CACHE_DIR": "",
                    "XF_READONLY_CACHE_DIR": str(self.shared),
                    "HF_HUB_OFFLINE": "1",
                },
            )
        )
        _install_lazy_model_pkg_shim()

        from xinference import constants
        from xinference.model.llm import cache_manager, custom
        from xinference.model.llm.llm_family import CustomLLMFamilyV2, PytorchLLMSpecV2

        self.enterContext(patch.object(constants, "XINFERENCE_CACHE_DIR", str(self.writable)))
        self.enterContext(patch.object(constants, "XINFERENCE_MODEL_DIR", str(root / "models")))
        self.cache_manager = cache_manager
        self.manager_cls = cache_manager.LLMCacheManager
        self.registry = self.enterContext(patch.object(custom, "get_user_defined_llm_families"))
        self.families = [
            CustomLLMFamilyV2(
                version=2,
                context_length=2048,
                model_name="cache-source-test",
                model_family="test-family",
                model_lang=["en"],
                model_ability=["generate"],
                model_specs=[
                    PytorchLLMSpecV2(
                        model_format="pytorch",
                        model_size_in_billions=1,
                        quantization="none",
                        model_id=repo,
                        model_revision=revision,
                        model_hub="huggingface",
                    )
                ],
            )
            for repo, revision in [("example/model-a", "v1"), ("example/model-b", "v2")]
        ]
        self.enterContext(patch.object(self.manager_cls, "cache", self.manager_cls.cache))
        self.enterContext(
            patch.object(self.manager_cls, "_xf_two_tier_wrapped", False, create=True)
        )
        _wrap_cache_method_two_tier(self.manager_cls)

    def seed_old_cache(self, root):
        old = self.families[0]
        with patch("xinference.constants.XINFERENCE_CACHE_DIR", str(root)):
            manager = self.manager_cls(old)
        cache_dir = Path(manager.get_cache_dir())
        cache_dir.mkdir(parents=True)
        (cache_dir / "weights.bin").write_bytes(b"fixture for model-a")
        record = root / "v2" / self.cache_manager.SOURCE_RECORD_DIR / (cache_dir.name + ".json")
        record.parent.mkdir(parents=True, exist_ok=True)
        record.write_text(
            json.dumps({".": self.cache_manager._source_of(old.model_specs[0])}),
            encoding="utf-8",
        )
        self.registry.return_value = [old]
        return cache_dir

    def test_writable_cache_rejects_old_source_after_reregistration(self):
        self.seed_old_cache(self.writable)
        self.registry.return_value = [self.families[1]]
        with patch.object(self.manager_cls, "cache_from_huggingface") as download:
            with self.assertRaisesRegex(ValueError, "holds files downloaded from"):
                self.manager_cls(self.families[1]).cache()
        download.assert_not_called()

    def test_shared_cache_checks_source_without_writing(self):
        shared_dir = self.seed_old_cache(self.shared)
        before = snapshot(self.shared)
        with patch.object(self.manager_cls, "cache_from_huggingface") as download:
            self.assertEqual(Path(self.manager_cls(self.families[0]).cache()), shared_dir)
            download.assert_not_called()
            self.registry.return_value = [self.families[1]]
            manager = self.manager_cls(self.families[1])
            download.return_value = manager.get_cache_dir()
            try:
                result = manager.cache()
            except ValueError as exc:
                self.assertIn("holds files downloaded from", str(exc))
                download.assert_not_called()
            else:
                self.assertEqual(Path(result), Path(manager.get_cache_dir()))
                download.assert_called_once()
            finally:
                self.assertEqual(snapshot(self.shared), before)
