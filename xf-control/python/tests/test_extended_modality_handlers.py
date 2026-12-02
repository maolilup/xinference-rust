"""CPU-only regressions for the v4.2.0 raw model dispatch contract."""

import asyncio
import base64
import importlib.util
import sys
import threading
import unittest
from types import ModuleType
from unittest import mock

from xf_adapter.cancel_hooks import RequestCancelledError
from xf_adapter.inference_handlers import dispatch_mock_inference, dispatch_real_inference


PNG = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8"
    "/x8AAwMCAO+jNekAAAAASUVORK5CYII="
)
WIDE_PNG = (
    "iVBORw0KGgoAAAANSUhEUgAAAAIAAAABCAYAAAD0In+KAAAAC0lEQVR4nGNg"
    "gAIAAAkAAftSuKkAAAAASUVORK5CYII="
)


def dispatch(model, method, params, *, cancel_event=None, emit_json=lambda _: None):
    return dispatch_real_inference(
        model, method, params, cancel_event or threading.Event(), emit_json, lambda _: None
    )


class AudioHandlerTests(unittest.TestCase):
    def test_speech_resolves_the_random_seed_before_calling_the_model(self):
        received = []

        class Audio:
            def speech(self, *, seed, stream, **kwargs):
                if seed < 0:
                    raise ValueError("Seed must be between 0 and 2**32 - 1")
                received.append(seed)
                return iter([b"audio"]) if stream else b"audio"

        upstream_utils = ModuleType("xinference.model.utils")
        upstream_utils.resolve_media_seed = lambda seed: 89123 if seed == -1 else seed
        for stream in (False, True):
            with (
                self.subTest(stream=stream),
                mock.patch.dict(sys.modules, {upstream_utils.__name__: upstream_utils}),
            ):
                result = dispatch(
                    Audio(), "audio_speech", {"stream": stream, "kwargs": {"seed": -1}}
                )
                self.assertEqual(result["total_bytes"], 5)
        self.assertEqual(received, [89123, 89123])

    def test_speech_preserves_explicit_seeds_and_leaves_omitted_seeds_absent(self):
        received = []

        class Audio:
            def speech(self, **kwargs):
                received.append(kwargs)
                return b"audio"

        for kwargs in ({"seed": 0}, {"seed": 4294967295}, {}):
            dispatch(Audio(), "audio_speech", {"kwargs": kwargs})

        self.assertEqual([kw["seed"] for kw in received[:2]], [0, 4294967295])
        self.assertNotIn("seed", received[2])


class WorldHandlerTests(unittest.TestCase):
    def test_world_passes_only_raw_fields_and_registers_the_resolved_request(self):
        class World:
            active = None

            def register_request(self, request_id):
                self.active = request_id

            def unregister_request(self, request_id):
                assert self.active == request_id
                self.active = None

            def world_generate(
                self, prompt, image, video, generation_config, model_kwargs, /, *,
                request_id, progressor
            ):
                progressor.set_progress(0.02, "Starting real runner")
                return dict(
                    prompt=prompt,
                    image=image,
                    video=video,
                    config=generation_config,
                    kwargs=model_kwargs,
                    request_id=request_id,
                    registered=self.active == request_id,
                )

        model = World()
        chunks = []
        result = dispatch(
            model,
            "world_generations",
            {
                "model": "world-1",
                "prompt": "ocean cliff",
                "image": f"data:image/png;base64,{PNG}",
                "generation_config": {"seed": 1, "request_id": "config-id"},
                "extra_body": {"seed": 7, "request_id": "extra-id"},
                "user": "client-user",
            },
            emit_json=chunks.append,
        )
        self.assertEqual(result, {
            "prompt": "ocean cliff",
            "image": f"data:image/png;base64,{PNG}",
            "video": None,
            "config": {"seed": 1},
            "kwargs": {"seed": 7},
            "request_id": "extra-id",
            "registered": True,
        })
        self.assertIsNone(model.active)
        self.assertEqual(chunks[0]["progress"], 0.02)

    def test_world_aborts_an_active_runner_and_unregisters_after_cancellation(self):
        class World:
            def register_request(self, request_id):
                self.request_id = request_id

            def unregister_request(self, request_id):
                self.unregistered = request_id

            async def abort_request(self, request_id):
                self.aborted = request_id
                self.abort_complete.set()

            def world_generate(
                self, prompt, image, video, config, model_kwargs, request_id, progressor
            ):
                cancel_event.set()
                if self.abort_complete.wait(2):
                    raise RuntimeError("runner exited")
                return {}

        cancel_event = threading.Event()
        model = World()
        model.abort_complete = threading.Event()
        with self.assertRaises(RequestCancelledError):
            dispatch(
                model,
                "world_generations",
                {"prompt": "waves", "generation_config": {"request_id": "active-world"}},
                cancel_event=cancel_event,
            )
        self.assertEqual(model.aborted, "active-world")
        self.assertEqual(model.unregistered, "active-world")


class VideoAndFlexibleHandlerTests(unittest.TestCase):
    def test_text_to_video_does_not_send_request_id_to_the_raw_backend(self):
        class Video:
            async def text_to_video(self, prompt, n, /, *, fps, progressor):
                assert progressor.request_id == "transport"
                progressor.set_progress(0.25)
                progressor.set_progress(0.75)
                return {"prompt": prompt, "n": n, "fps": fps}

        chunks = []
        result = dispatch(Video(), "video_text_to_video", {
            "prompt": ["wake", "waves"],
            "n": 2,
            "kwargs": {"request_id": "transport", "fps": 12},
        }, emit_json=chunks.append)
        self.assertEqual(result, {"prompt": ["wake", "waves"], "n": 2, "fps": 12})
        self.assertEqual(chunks, [{"progress": 0.25}, {"progress": 0.75}, {"progress": 1.0}])

    @unittest.skipUnless(importlib.util.find_spec("PIL"), "Pillow is needed for image uploads")
    def test_image_to_video_passes_the_uploaded_video_as_bytes(self):
        class Video:
            def image_to_video(self, image, prompt, n, /, *, negative_prompt, video, progressor):
                return {
                    "size": image.size, "prompt": prompt, "n": n,
                    "negative_prompt": negative_prompt, "has_video": video == b"sample video",
                }

        result = dispatch(Video(), "video_image_to_video", {
            "image_base64": PNG,
            "video_base64": base64.b64encode(b"sample video").decode("ascii"),
            "prompt": "wake",
            "negative_prompt": "blur",
            "kwargs": {"request_id": "transport"},
        })
        self.assertEqual(result, {
            "size": (1, 1), "prompt": "wake", "n": 1,
            "negative_prompt": "blur", "has_video": True,
        })

    @unittest.skipUnless(importlib.util.find_spec("PIL"), "Pillow is needed for image uploads")
    def test_flf_to_video_dispatches_to_the_raw_firstlastframe_method(self):
        class Video:
            def firstlastframe_to_video(
                self, first, last, prompt, n, /, *, negative_prompt, progressor
            ):
                return {"frames": [first.size, last.size], "prompt": prompt, "n": n,
                        "negative_prompt": negative_prompt}

        result = dispatch(Video(), "video_flf_to_video", {
            "first_frame_base64": PNG,
            "last_frame_base64": WIDE_PNG,
            "prompt": "sunrise",
            "negative_prompt": "blur",
            "n": 2,
            "kwargs": {"request_id": "transport"},
        })
        self.assertEqual(result, {"frames": [(1, 1), (2, 1)], "prompt": "sunrise", "n": 2,
                                  "negative_prompt": "blur"})

    def test_flexible_does_not_forward_request_id_as_a_model_argument(self):
        class Flexible:
            def infer(self, image, *, confidence):
                return {"image": image, "confidence": confidence}

        result = dispatch(Flexible(), "flexible_infer", {
            "args": ["encoded-image"],
            "kwargs": {"confidence": 0.8, "request_id": "transport"},
        })
        self.assertEqual(result, {"image": "encoded-image", "confidence": 0.8})


class ImageHandlerTests(unittest.TestCase):
    def test_real_image_reports_steps_and_stops_on_user_cancel(self):
        class Image:
            async def text_to_image(self, *, progressor, **kwargs):
                assert progressor.request_id == "tracked"
                progressor.set_progress(0.2)
                progressor.set_progress(0.4)
                self.fail_if_still_running()

            def fail_if_still_running(self):
                raise AssertionError("The runner passed a cancelled step")

        cancel_event = threading.Event()
        chunks = []

        def cancel_after_first_step(chunk):
            chunks.append(chunk)
            cancel_event.set()

        with self.assertRaises(RequestCancelledError):
            dispatch(
                Image(), "image_generations",
                {"request_id": "tracked", "kwargs": {"request_id": "legacy"}},
                cancel_event=cancel_event,
                emit_json=cancel_after_first_step,
            )
        self.assertEqual(chunks, [{"progress": 0.2}])


class SdapiHandlerTests(unittest.TestCase):
    def test_controlnet_detect_passes_request_schema_defaults_and_consumes_alias(self):
        class Controlnet:
            def controlnet_detect(
                self, *, controlnet_module="none", controlnet_input_images=(),
                controlnet_processor_res=-1, controlnet_threshold_a=-1,
                controlnet_threshold_b=-1, controlnet_masks=(), low_vram=False,
            ):
                return dict(module=controlnet_module, images=controlnet_input_images,
                            resolution=controlnet_processor_res, thresholds=[controlnet_threshold_a,
                                                                            controlnet_threshold_b])

        result = dispatch(Controlnet(), "controlnet_detect", {
            "controlnet_module": "canny", "controlnet_input_images": [],
            "controlnet_images": ["encoded-image"], "return_raw": True,
        })
        self.assertEqual(result, {"module": "canny", "images": ["encoded-image"],
                                  "resolution": 512, "thresholds": [64, 64]})

    def test_real_sdapi_emits_progress_from_the_raw_model(self):
        class Sdapi:
            async def txt2img(self, *, request_id, progressor):
                progressor.split_stages(1)
                with progressor:
                    progressor.set_progress(0.5)
                return {"images": [request_id]}

            img2img = txt2img

        for method in ("sdapi_txt2img", "sdapi_img2img"):
            with self.subTest(method=method):
                chunks = []
                result = dispatch(Sdapi(), method, {"request_id": "active"}, emit_json=chunks.append)
                self.assertIn({"progress": 0.5}, chunks)
                self.assertEqual(result, {"images": ["active"]})

    def test_sdapi_cancels_the_raw_async_call_during_a_step_without_progress(self):
        class Sdapi:
            stopped = False

            async def txt2img(self, **kwargs):
                cancel_event.set()
                try:
                    await asyncio.sleep(0.3)
                except asyncio.CancelledError:
                    self.stopped = True
                    raise

        model = Sdapi()
        cancel_event = threading.Event()
        with self.assertRaises(RequestCancelledError):
            dispatch(model, "sdapi_txt2img", {"request_id": "active"}, cancel_event=cancel_event)
        self.assertTrue(model.stopped)

    def test_mock_sdapi_yields_progress_and_observes_cancel_event(self):
        cancel_event = threading.Event()
        chunks = []

        def cancel_after_a_step(chunk):
            chunks.append(chunk)
            cancel_event.set()

        with self.assertRaises(RequestCancelledError):
            dispatch_mock_inference(
                "sdapi_txt2img",
                {"steps": 4, "mock_step_delay_ms": 1},
                cancel_event,
                cancel_after_a_step,
                lambda _: None,
            )
        self.assertEqual(chunks, [{"progress": 0.25}])


if __name__ == "__main__":
    unittest.main()
