"""Concurrency isolation & async/audio dispatch regression tests for xf_adapter."""

import base64
import io
import sys
import threading
import unittest

from xf_adapter.cancel_hooks import (
    _MODULE_HOOKS,
    _THREAD_CANCEL_STACKS,
    RequestCancelledError,
    TorchCancelGuard,
)
from xf_adapter.inference_handlers import dispatch_real_inference


class _FakeHookHandle:
    def __init__(self, hooks_list, fn) -> None:
        self._hooks_list = hooks_list
        self._fn = fn

    def remove(self) -> None:
        if self._fn in self._hooks_list:
            self._hooks_list.remove(self._fn)


class _FakeTorchModule:
    def __init__(self) -> None:
        self._modules = {}
        self.hooks = []

    def register_forward_pre_hook(self, fn):
        self.hooks.append(fn)
        return _FakeHookHandle(self.hooks, fn)

    def forward(self, on_step=None) -> str:
        # Copy hooks before iterating like PyTorch nn.Module.__call__
        for fn in list(self.hooks):
            fn(self, ())
        if on_step is not None:
            on_step()
        for fn in list(self.hooks):
            fn(self, ())
        return "ok"


class CancelHookConcurrencyTests(unittest.TestCase):
    def test_concurrent_requests_on_shared_module_never_crosstalk(self):
        fake_mod = _FakeTorchModule()

        class FakeWrapper:
            def __init__(self) -> None:
                self._model = fake_mod

        import torch.nn as nn  # real nn.Module check if available, else monkeypatch

        class SharedTorchModule(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.linear = nn.Linear(4, 4)

            def forward(self, x, mid_step=None):
                out = self.linear(x)
                if mid_step is not None:
                    mid_step()
                return self.linear(out)

        import torch

        shared = SharedTorchModule()

        class Wrapper:
            def __init__(self, m) -> None:
                self._model = m

        wrapper = Wrapper(shared)
        cancel_a = threading.Event()
        cancel_b = threading.Event()
        entered_barrier = threading.Barrier(2, timeout=5.0)
        cancel_done = threading.Event()
        results = {}

        def worker_a() -> None:
            try:
                with TorchCancelGuard(wrapper, cancel_a):
                    entered_barrier.wait()
                    cancel_a.set()
                    cancel_done.set()
                    shared(torch.zeros(1, 4))
                results["a"] = "unexpected_success"
            except RequestCancelledError:
                results["a"] = "cancelled"
            except Exception as exc:  # pragma: no cover
                results["a"] = f"error:{exc}"

        def worker_b() -> None:
            try:
                with TorchCancelGuard(wrapper, cancel_b):
                    entered_barrier.wait()
                    assert cancel_done.wait(timeout=5.0)
                    out = shared(torch.ones(1, 4))
                    results["b"] = ("ok", tuple(out.shape))
            except Exception as exc:  # pragma: no cover
                results["b"] = f"error:{exc}"

        ta = threading.Thread(target=worker_a)
        tb = threading.Thread(target=worker_b)
        ta.start()
        tb.start()
        ta.join(timeout=10.0)
        tb.join(timeout=10.0)

        self.assertEqual(results.get("a"), "cancelled")
        self.assertEqual(results.get("b"), ("ok", (1, 4)))
        self.assertEqual(len(_MODULE_HOOKS), 0)
        self.assertEqual(len(_THREAD_CANCEL_STACKS), 0)
        self.assertEqual(len(shared._forward_pre_hooks), 0)

    def test_async_and_audio_embedding_dispatch_fixes(self):
        class FakeSpeakerEmbedding:
            def create_embedding(self, audio: bytes):
                return {
                    "object": "embedding",
                    "model": "campplus",
                    "dimensions": 192,
                    "embedding": [0.25] * 192,
                }

        class FakeAsyncModels:
            async def create_embedding(self, inp, **kwargs):
                return {"object": "list", "data": [{"index": 0, "embedding": [0.1] * 512}]}

            async def convert_ids_to_tokens(self, inp, **kwargs):
                return ["[CLS]", "测", "[SEP]"]

            async def rerank(self, **kwargs):
                return {"id": "r1", "results": [{"index": 1, "relevance_score": 0.99}]}

            async def text_to_image(self, **kwargs):
                return {"created": 0, "data": [{"b64_json": "T2I="}]}

            async def image_to_image(self, **kwargs):
                return {"created": 0, "data": [{"b64_json": "I2I="}]}

            async def inpainting(self, **kwargs):
                return {"created": 0, "data": [{"b64_json": "INP="}]}

            async def ocr(self, **kwargs):
                return "async-ocr-result"

            async def docanalyze(self, **kwargs):
                return {"pages": 1}

        ev = threading.Event()
        js = []
        bn = []

        r_aud = dispatch_real_inference(
            FakeSpeakerEmbedding(),
            "audio_embeddings",
            {"audio_base64": base64.b64encode(b"RIFF1234").decode("ascii")},
            ev,
            js.append,
            bn.append,
        )
        self.assertEqual(r_aud["dimensions"], 192)

        async_m = FakeAsyncModels()
        r_emb = dispatch_real_inference(
            async_m, "embeddings", {"input": ["a"]}, ev, js.append, bn.append
        )
        self.assertEqual(len(r_emb["data"][0]["embedding"]), 512)
        self.assertEqual(
            dispatch_real_inference(
                async_m, "convert_ids_to_tokens", {"input": [101]}, ev, js.append, bn.append
            ),
            ["[CLS]", "测", "[SEP]"],
        )
        self.assertEqual(
            dispatch_real_inference(
                async_m, "rerank", {"query": "q", "documents": ["d0", "d1"]}, ev, js.append, bn.append
            )["results"][0]["index"],
            1,
        )
        self.assertEqual(
            dispatch_real_inference(
                async_m, "image_generations", {"prompt": "p"}, ev, js.append, bn.append
            )["data"][0]["b64_json"],
            "T2I=",
        )

        from PIL import Image

        buf = io.BytesIO()
        Image.new("RGB", (8, 8)).save(buf, format="PNG")
        png_b64 = base64.b64encode(buf.getvalue()).decode("ascii")

        self.assertEqual(
            dispatch_real_inference(
                async_m,
                "image_variations",
                {"images_base64": [png_b64], "prompt": "p"},
                ev,
                js.append,
                bn.append,
            )["data"][0]["b64_json"],
            "I2I=",
        )
        self.assertEqual(
            dispatch_real_inference(
                async_m,
                "image_inpainting",
                {"image_base64": png_b64, "mask_base64": png_b64, "prompt": "p"},
                ev,
                js.append,
                bn.append,
            )["data"][0]["b64_json"],
            "INP=",
        )
        self.assertEqual(
            dispatch_real_inference(
                async_m, "image_ocr", {"image_base64": png_b64}, ev, js.append, bn.append
            ),
            "async-ocr-result",
        )
        self.assertEqual(
            dispatch_real_inference(
                async_m,
                "image_docanalyze",
                {"file_base64": base64.b64encode(b"%PDF").decode("ascii")},
                ev,
                js.append,
                bn.append,
            ),
            {"pages": 1},
        )


if __name__ == "__main__":
    unittest.main()
