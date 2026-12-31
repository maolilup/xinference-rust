"""Exercise the pre-SSE IPC method without importing model engines."""
import threading
import unittest
from types import SimpleNamespace

from xf_adapter.inference_handlers import dispatch_real_inference


def prepare(callback, config):
    return dispatch_real_inference(
        SimpleNamespace(prepare_reasoning_request=callback), "prepare_reasoning_request",
        {"generate_config": config}, threading.Event(), lambda _: None, lambda _: None,
    )


class ReasoningTests(unittest.TestCase):
    def test_async_template(self):
        async def normalize(config):
            return {"chat_template_kwargs": {"reasoning_effort": config["reasoning_effort"]}}

        result = prepare(normalize, {"reasoning_effort": "none"})
        self.assertEqual(result["generate_config"], {"chat_template_kwargs": {"reasoning_effort": "none"}})

    def test_error_status_before_stream(self):
        for error, status in [(ValueError, 400), (TypeError, 400), (NotImplementedError, 501)]:
            def reject(config):
                raise error("invalid controls")
            self.assertEqual(prepare(reject, {"stream": True}),
                             {"status": status, "detail": "invalid controls"})

    def test_no_engine_hook(self):
        self.assertEqual(prepare(None, {})["status"], 501)
