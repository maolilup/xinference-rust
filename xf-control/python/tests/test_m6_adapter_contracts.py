"""Targeted CPU-only regression tests for M6 Python adapter contracts."""

import asyncio
import concurrent.futures
import os
import sys
import threading
import unittest
from types import ModuleType, SimpleNamespace
from unittest import mock

from xf_adapter.bootstrap_env import initialize_venv_and_abi
from xf_adapter.inference_handlers import dispatch_real_inference
from xf_adapter.model_engine import ModelEngineHost, RealtimeEndpointError, _create_single_modality_instance
from xf_adapter.request_ledger import RequestRejectedError


class _DummyLlmModel:
    def __init__(self, *, update_parser: bool = True) -> None:
        self.model_family = SimpleNamespace(
            model_ability=["generate", "chat"],
            context_length=8192,
        )
        self.model_spec = SimpleNamespace(
            model_ability=None,
            context_length=None,
        )
        self._device = "cpu"
        self._cfg = {"reasoning_content": False}
        self._update_parser = update_parser
        self.reasoning_parser = SimpleNamespace(reasoning_content=False)

    def load(self) -> None:
        pass

    def get_reload_config(self):
        return {
            "hot_parameters": ["reasoning_content"],
            "model_config": dict(self._cfg),
        }

    def reload(self, model_config, on_stage):
        on_stage("apply")
        self._cfg.update(model_config)
        if self._update_parser:
            self.reasoning_parser.reasoning_content = bool(model_config["reasoning_content"])


class AdapterM6ContractsTests(unittest.TestCase):
    def test_bootstrap_normalizes_virtualenv_flag_before_upstream_imports(self):
        with mock.patch("xf_adapter.bootstrap_env._find_venv_root", return_value=(None, {})):
            for value, expected in (("true", "1"), ("false", "0"), (" ON ", "1"), (" Off ", "0")):
                with self.subTest(value=value), mock.patch.dict(os.environ, {
                    "XINFERENCE_ENABLE_VIRTUAL_ENV": value, "XF_ABI_SITE_PACKAGES": "",
                }):
                    initialize_venv_and_abi()
                    self.assertEqual(os.environ["XINFERENCE_ENABLE_VIRTUAL_ENV"], expected)

    def test_old_media_default_uses_upstream_engine_selection(self):
        utils = ModuleType("xinference.model.utils")
        utils.resolve_download_hub = lambda hub, _: hub
        for kind in ("audio", "image", "video", "world"):
            with self.subTest(kind=kind):
                core = ModuleType(f"xinference.model.{kind}.core")
                setattr(core, f"create_{kind}_model_instance", lambda *args, **kwargs: kwargs)
                with mock.patch.dict(sys.modules, {utils.__name__: utils, core.__name__: core}):
                    result = _create_single_modality_instance({
                        "model_uid": "model-rep0", "model_name": "fixture", "model_type": kind,
                        "model_engine": "default", "quantization": "Q4_K_M",
                        "kwargs": {"trust_remote_code": True, "model_engine": "default"},
                    })
                self.assertIsNone(result.get("model_engine"))
                self.assertNotIn("trust_remote_code", result)
                if kind == "video":
                    self.assertEqual(result["quantization"], "Q4_K_M")

    def test_image_creation_receives_the_selected_engine_format_and_quantization(self):
        utils = ModuleType("xinference.model.utils")
        utils.resolve_download_hub = lambda hub, _: hub
        core = ModuleType("xinference.model.image.core")

        def create_image_model_instance(*args, **kwargs):
            return kwargs

        core.create_image_model_instance = create_image_model_instance
        with mock.patch.dict(sys.modules, {utils.__name__: utils, core.__name__: core}):
            result = _create_single_modality_instance({
                "model_uid": "ocr",
                "model_type": "image",
                "model_name": "example-ocr",
                "model_engine": "llama.cpp",
                "model_format": "ggufv2",
                "quantization": "Q8_0",
                "kwargs": {"model_engine": "transformers", "gguf_model_path": "weights.gguf"},
            })

        self.assertEqual(result, {
            "model_engine": "llama.cpp",
            "model_format": "ggufv2",
            "quantization": "Q8_0",
            "gguf_model_path": "weights.gguf",
        })

    def test_load_model_extracts_ability_and_context_from_model_family(self):
        host = ModelEngineHost(max_in_flight=2)
        dummy = _DummyLlmModel()
        with (
            mock.patch("xf_adapter.model_engine._ensure_builtin_registered"),
            mock.patch("xf_adapter.model_engine._create_single_modality_instance", return_value=dummy),
        ):
            meta = host.load_model(
                {
                    "model_uid": "llm-meta",
                    "model_type": "LLM",
                    "model_name": "qwen2.5-instruct",
                    "model_engine": "llama.cpp",
                }
            )
        self.assertEqual(meta["model_ability"], ["generate", "chat"])
        self.assertEqual(meta["context_length"], 8192)

    def test_apply_hot_reload_invokes_engine_and_verifies_reasoning_parser(self):
        host = ModelEngineHost(max_in_flight=2)
        dummy_ok = _DummyLlmModel(update_parser=True)
        with (
            mock.patch("xf_adapter.model_engine._ensure_builtin_registered"),
            mock.patch("xf_adapter.model_engine._create_single_modality_instance", return_value=dummy_ok),
        ):
            host.load_model({"model_uid": "llm-ok", "model_type": "LLM", "model_name": "demo"})
        res = host.apply_hot_reload({"reasoning_content": True}, drain_timeout=1.0)
        self.assertTrue(res["applied"])
        self.assertTrue(dummy_ok.reasoning_parser.reasoning_content)

        host_bad = ModelEngineHost(max_in_flight=2)
        dummy_bad = _DummyLlmModel(update_parser=False)
        with (
            mock.patch("xf_adapter.model_engine._ensure_builtin_registered"),
            mock.patch("xf_adapter.model_engine._create_single_modality_instance", return_value=dummy_bad),
        ):
            host_bad.load_model({"model_uid": "llm-bad", "model_type": "LLM", "model_name": "demo"})
        with self.assertRaises(RuntimeError):
            host_bad.apply_hot_reload({"reasoning_content": True}, drain_timeout=1.0)

    def test_count_tokens_raises_not_implemented_when_engine_lacks_support(self):
        dummy = _DummyLlmModel()
        with self.assertRaises(RequestRejectedError) as ctx:
            dispatch_real_inference(
                dummy,
                "anthropic_count_tokens",
                {"body": {"model": "demo", "messages": [{"role": "user", "content": "hi"}]}},
                threading.Event(),
                lambda _: None,
                lambda _: None,
            )
        self.assertEqual(ctx.exception.code, "not_implemented")

    def test_realtime_stop_timeout_quarantines_and_keeps_model_until_settled(self):
        class _RealtimeAudio:
            def get_realtime_capabilities(self):
                return {"tasks": {"audio.transcription": {"input_audio": ["pcm16"]}}}

            def create_realtime_session(self, config, runtime):
                return SimpleNamespace()

        host = ModelEngineHost(max_in_flight=1)
        model = _RealtimeAudio()
        host._model = model
        host._meta = {"model_uid": "rt-audio"}

        # Shared quota prevents realtime admission while regular inference holds max_in_flight=1.
        with host.using_model():
            with mock.patch("xf_adapter.model_engine.asyncio.current_task", return_value=SimpleNamespace()):
                self.assertFalse(host._admit_realtime())

        # Simulate a stop timeout during unload: model must stay quarantined and NOT be cleared.
        stuck_future: concurrent.futures.Future = concurrent.futures.Future()
        host._realtime._loop = object()
        host._realtime._runtime = SimpleNamespace(draining=True, issue_ticket=lambda *_: {})
        host._realtime._stop_future = stuck_future

        with mock.patch("xf_adapter.realtime_host.asyncio.run_coroutine_threadsafe", return_value=stuck_future):
            stuck_future.result = mock.Mock(side_effect=TimeoutError("still draining"))
            with self.assertRaises(RealtimeEndpointError) as exc:
                host.unload_model()
        self.assertEqual(exc.exception.code, "endpoint_unavailable")
        self.assertIs(host._model, model)

        # Subsequent endpoint issue & regular inference must reject while quarantined.
        with self.assertRaises(RealtimeEndpointError):
            host.issue_realtime_endpoint("rt-audio", "rt-audio-rep0", "admin", "audio.transcription")
        with self.assertRaises(RequestRejectedError) as req_exc:
            with host.using_model():
                pass
        self.assertEqual(req_exc.exception.code, "replica_busy")
