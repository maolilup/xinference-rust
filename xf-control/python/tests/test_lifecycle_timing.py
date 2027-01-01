"""Worker-only lifecycle timing contracts, without loading a model."""

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from xf_adapter import model_engine as engine


class LifecycleTimingTests(unittest.TestCase):
    def test_llm_timing_and_fallback_are_distinct(self):
        cache = SimpleNamespace(LLMCacheManager=object)
        for hit in (True, False):
            with self.subTest(hit=hit):
                timer = engine._StageTimer()
                register = Mock()
                with (
                    patch.object(engine, "_install_lazy_model_pkg_shim"),
                    patch.object(engine, "_wrap_cache_method_two_tier"),
                    patch.dict(sys.modules, {
                        "xinference.model.llm.cache_manager": cache,
                        "xinference.model.llm": SimpleNamespace(register_builtin_model=register),
                    }),
                    patch("xf_adapter.llm_lazy_registry.register_single_llm_engine_and_family",
                          return_value=hit),
                ):
                    engine._ensure_builtin_registered("LLM", "test", "llama.cpp",
                                                      model_worker=True, timer=timer)
                self.assertEqual(timer.values["registration"], "single_engine" if hit else "full")
                self.assertEqual(register.called, not hit)
                self.assertIn("bootstrap_ms", timer.values)
                self.assertEqual("fallback_import_ms" in timer.values, not hit)

    def test_worker_timing_is_not_model_metadata(self):
        host = engine.ModelEngineHost(max_in_flight=1)
        with (
            patch.object(engine, "_ensure_builtin_registered"),
            patch.object(engine, "_create_single_modality_instance",
                         return_value=SimpleNamespace(load=lambda: None)),
            patch.dict(sys.modules, {"torch": None}),
        ):
            reply = host.load_model(dict(model_uid="sample", model_name="demo", model_type="LLM"))
            self.assertNotIn("_xf_timing", host._meta)
            self.assertIn("post_load_ms", reply["_xf_timing"])
            self.assertIn("registry_finish_ms", reply["_xf_timing"])
            times = host.unload_model()["_xf_timing"]
            self.assertEqual(set(times), {"drain_ms", "release_ms", "gc_ms", "cuda_cleanup_ms"})
            self.assertTrue(all(value >= 0 for value in times.values()))
