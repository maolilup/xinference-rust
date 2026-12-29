"""Regression coverage for persistent async batching in model adapters."""

import asyncio
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

from xf_adapter.batch_inference_loop import BatchInferenceLoop
from xf_adapter.cancel_hooks import RequestCancelledError
from xf_adapter.inference_handlers import dispatch_real_inference
from xf_adapter.model_engine import ModelEngineHost


class QueueModel:
    def __init__(self):
        self.queue = asyncio.Queue()
        self.loops = []

    def load(self):
        pass

    async def create_embedding(self, inputs, **kwargs):
        loop = asyncio.get_running_loop()
        self.loops.append(loop)
        # Wait on an empty queue before delivery so asyncio binds it to this loop.
        loop.call_soon(self.queue.put_nowait, inputs)
        return await self.queue.get()

    async def rerank(self, documents, **kwargs):
        return await self.create_embedding(documents)


class QueueAudioModel:
    def __init__(self):
        self.queue = asyncio.Queue()
        self.loops = []

    def load(self):
        pass

    async def transcriptions(self, audio, **kwargs):
        loop = asyncio.get_running_loop()
        self.loops.append(loop)
        loop.call_soon(self.queue.put_nowait, {"text": audio.decode("utf-8")})
        return await self.queue.get()


class SyncAudioModel:
    def load(self):
        pass

    def transcriptions(self, audio, **kwargs):
        return {"text": audio.decode("utf-8")}


class DeferredQueueAudioModel:
    def __init__(self):
        self._queue = None
        self.loops = []

    def load(self):
        pass

    def transcriptions(self, audio, **kwargs):
        async def _run():
            loop = asyncio.get_running_loop()
            self.loops.append(loop)
            if self._queue is None:
                self._queue = asyncio.Queue()
            loop.call_soon(self._queue.put_nowait, {"text": audio.decode("utf-8")})
            return await self._queue.get()

        return _run()


class ConcurrentModel(QueueModel):
    def __init__(self):
        super().__init__()
        self.both_entered = threading.Event()
        self.release = threading.Event()
        self.entered = 0

    async def create_embedding(self, inputs, **kwargs):
        if inputs not in {"cancelled", "kept"}:
            return inputs
        self.entered += 1
        if self.entered == 2:
            self.both_entered.set()
        if not await asyncio.to_thread(self.release.wait, 5):
            raise TimeoutError("Test did not release the active batch")
        return inputs


class BatchInferenceLoopTests(unittest.TestCase):
    def load_model(self, host, kind, model):
        with (
            patch("xf_adapter.model_engine._ensure_builtin_registered"),
            patch("xf_adapter.model_engine._create_single_modality_instance", return_value=model),
        ):
            host.load_model({"model_type": kind, "model_uid": "test", "model_name": "test"})

    def dispatch(self, host, method, params, cancel_event=None):
        with host.using_model() as model:
            return dispatch_real_inference(
                model, method, params, cancel_event or threading.Event(),
                lambda _: None, lambda _: None, batch_loop=host.batch_loop,
            )

    def test_repeated_calls_from_different_workers_share_the_model_loop(self):
        for kind, method, field in (
            ("embedding", "embeddings", "input"),
            ("rerank", "rerank", "documents"),
        ):
            with self.subTest(kind=kind):
                host = ModelEngineHost()
                model = QueueModel()
                self.load_model(host, kind, model)
                try:
                    self.assertEqual(self.dispatch(host, method, {field: ["first"]}), ["first"])
                    with ThreadPoolExecutor(max_workers=1) as worker:
                        second = worker.submit(self.dispatch, host, method, {field: ["second"]})
                        self.assertEqual(second.result(timeout=5), ["second"])
                    self.assertIs(model.loops[0], model.loops[1])
                finally:
                    host.unload_model()
                self.assertTrue(model.loops[0].is_closed())

                replacement = QueueModel()
                self.load_model(host, kind, replacement)
                try:
                    self.assertEqual(self.dispatch(host, method, {field: ["reloaded"]}), ["reloaded"])
                    self.assertIsNot(model.loops[0], replacement.loops[0])
                finally:
                    self.assertTrue(host.shutdown(timeout=2))
                self.assertTrue(replacement.loops[0].is_closed())

    def test_cancelling_one_concurrent_request_keeps_sibling_and_next_request(self):
        host = ModelEngineHost(max_in_flight=2)
        model = ConcurrentModel()
        self.load_model(host, "embedding", model)
        cancel = threading.Event()
        try:
            with ThreadPoolExecutor(max_workers=2) as workers:
                first = workers.submit(self.dispatch, host, "embeddings", {"input": "cancelled"}, cancel)
                second = workers.submit(self.dispatch, host, "embeddings", {"input": "kept"})
                try:
                    self.assertTrue(model.both_entered.wait(timeout=5))
                    cancel.set()
                finally:
                    model.release.set()
                with self.assertRaises(RequestCancelledError):
                    first.result(timeout=5)
                self.assertEqual(second.result(timeout=5), "kept")
            self.assertEqual(self.dispatch(host, "embeddings", {"input": "retry"}), "retry")
        finally:
            host.unload_model()

    def test_shutdown_times_out_while_request_is_still_using_model(self):
        host = ModelEngineHost()
        self.load_model(host, "embedding", QueueModel())
        loop = host.batch_loop
        try:
            with ThreadPoolExecutor(max_workers=1) as worker:
                with host.using_model():
                    stopped = worker.submit(host.shutdown, timeout=0.02)
                    self.assertFalse(stopped.result(timeout=1))
                    self.assertIs(host.batch_loop, loop)
        finally:
            host.unload_model()

    def test_shutdown_times_out_while_lifecycle_lock_is_held(self):
        host = ModelEngineHost()
        with ThreadPoolExecutor(max_workers=1) as worker:
            with host._lifecycle_lock:
                stopped = worker.submit(host.shutdown, timeout=0.02)
                self.assertFalse(stopped.result(timeout=1))

    def test_loop_close_can_time_out_then_wait_again(self):
        batch_loop = BatchInferenceLoop()
        allow_cleanup = threading.Event()

        async def start_background_batch():
            async def batch_processor():
                try:
                    await asyncio.Event().wait()
                finally:
                    allow_cleanup.wait(timeout=5)

            asyncio.create_task(batch_processor())
            await asyncio.sleep(0)
            return asyncio.get_running_loop()

        loop = batch_loop.run(QueueModel(), start_background_batch, threading.Event())
        try:
            self.assertFalse(batch_loop.close(timeout=0.02))
            self.assertFalse(loop.is_closed())
        finally:
            allow_cleanup.set()
            self.assertTrue(batch_loop.close())
        self.assertTrue(loop.is_closed())

    def test_audio_batch_model_reuses_loop_and_sync_audio_skips_thread(self):
        import base64

        host = ModelEngineHost()
        model = QueueAudioModel()
        self.load_model(host, "audio", model)
        try:
            first = self.dispatch(
                host, "transcribe", {"audio_base64": base64.b64encode(b"one").decode("ascii")}
            )
            self.assertEqual(first, {"text": "one"})
            with ThreadPoolExecutor(max_workers=1) as worker:
                second = worker.submit(
                    self.dispatch,
                    host,
                    "transcribe",
                    {"audio_base64": base64.b64encode(b"two").decode("ascii")},
                )
                self.assertEqual(second.result(timeout=5), {"text": "two"})
            self.assertIs(model.loops[0], model.loops[1])
        finally:
            host.unload_model()
        self.assertTrue(model.loops[0].is_closed())

        sync_host = ModelEngineHost()
        self.load_model(sync_host, "audio", SyncAudioModel())
        try:
            res = self.dispatch(
                sync_host,
                "transcribe",
                {"audio_base64": base64.b64encode(b"sync").decode("ascii")},
            )
            self.assertEqual(res, {"text": "sync"})
            self.assertIsNotNone(sync_host.batch_loop)
            self.assertIsNone(sync_host.batch_loop._thread)
        finally:
            sync_host.unload_model()

    def test_deferred_queue_sync_audio_wrapper_reuses_loop(self):
        import base64

        host = ModelEngineHost()
        model = DeferredQueueAudioModel()
        self.load_model(host, "audio", model)
        try:
            first = self.dispatch(
                host, "transcribe", {"audio_base64": base64.b64encode(b"first").decode("ascii")}
            )
            self.assertEqual(first, {"text": "first"})
            with ThreadPoolExecutor(max_workers=1) as worker:
                second = worker.submit(
                    self.dispatch,
                    host,
                    "transcribe",
                    {"audio_base64": base64.b64encode(b"second").decode("ascii")},
                )
                self.assertEqual(second.result(timeout=5), {"text": "second"})
            self.assertIs(model.loops[0], model.loops[1])
        finally:
            host.unload_model()
        self.assertTrue(model.loops[0].is_closed())


if __name__ == "__main__":
    unittest.main()
