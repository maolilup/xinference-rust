"""Core multimodal inference handlers (Audio, LLM/VLM, Anthropic, Responses, Embedding, Rerank, Image/OCR).

Calls `v4.2.0` model instances directly without Xoscar actors and reuses `v4.2.0`'s
`xinference.api.protocols.anthropic` and `openai_responses` converters so external wire
payloads and SSE event sequences match upstream 1:1.
"""

from __future__ import annotations

import asyncio
import base64
import inspect
import io
import json
import logging
import struct
import threading
import time
import uuid
from collections.abc import Iterator
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional

from .cancel_hooks import (
    RequestCancelledError,
    TorchCancelGuard,
    build_transformers_stopping_criteria,
    iter_cancellable,
)
from .framing import HARD_MAX_DATA_CHUNK_BYTES
from .sdapi_progressor import SdapiProgressor

if TYPE_CHECKING:
    from .batch_inference_loop import BatchInferenceLoop

EmitJsonFn = Callable[[Dict[str, Any]], None]
EmitBinaryFn = Callable[[bytes], None]
logger = logging.getLogger(__name__)
_CANCEL_POLL_SECONDS = 0.025


def _emit_bytes_in_chunks(
    data: bytes, cancel_event: threading.Event, emit_binary: EmitBinaryFn
) -> int:
    total = 0
    step = HARD_MAX_DATA_CHUNK_BYTES
    for offset in range(0, len(data), step):
        if cancel_event.is_set():
            raise RequestCancelledError("Cancelled while streaming binary payload")
        piece = data[offset : offset + step]
        emit_binary(piece)
        total += len(piece)
    return total


def _encode_embeddings_base64(resp: Dict[str, Any]) -> Dict[str, Any]:
    data = resp.get("data")
    if not isinstance(data, list):
        return resp
    new_data = []
    for item in data:
        if isinstance(item, dict) and isinstance(item.get("embedding"), list):
            vec = item["embedding"]
            raw = struct.pack(f"<{len(vec)}f", *(float(x) for x in vec))
            new_item = dict(item)
            new_item["embedding"] = base64.b64encode(raw).decode("ascii")
            new_data.append(new_item)
        else:
            new_data.append(item)
    out = dict(resp)
    out["data"] = new_data
    return out


def _resolve_awaitable(res: Any) -> Any:
    """Resolve a coroutine/awaitable returned by async v4.2.0 model methods (e.g. Gemma4/VLM)."""
    if inspect.isawaitable(res):
        return asyncio.run(res)
    return res


def _uses_batch_loop(model: Any, fn: Any) -> bool:
    return inspect.iscoroutinefunction(fn) or "_queue" in getattr(model, "__dict__", {})


def _call_batch_inference(
    model: Any, call: Callable[[], Any], cancel_event: threading.Event,
    batch_loop: BatchInferenceLoop | None,
) -> Any:
    if batch_loop is not None:
        return batch_loop.run(model, call, cancel_event)
    with TorchCancelGuard(model, cancel_event):
        return _resolve_awaitable(call())


def _is_stream_result(res: Any) -> bool:
    if isinstance(res, (dict, list, str, bytes, bytearray)):
        return False
    return isinstance(res, Iterator) or inspect.isasyncgen(res) or hasattr(res, "__aiter__")


def _to_async_iter(stream_obj: Any, cancel_event: threading.Event):
    if inspect.isasyncgen(stream_obj) or hasattr(stream_obj, "__aiter__"):
        async def _agen():
            async for item in stream_obj:
                if cancel_event.is_set():
                    aclose = getattr(stream_obj, "aclose", None)
                    if callable(aclose):
                        try:
                            await aclose()
                        except Exception:
                            pass
                    raise RequestCancelledError("Request cancelled during async stream")
                yield item

        return _agen()

    async def _gen():
        for item in iter_cancellable(stream_obj, cancel_event):
            yield item

    return _gen()


def _drain_stream_to_sse(
    stream_obj: Any, cancel_event: threading.Event, emit_json: EmitJsonFn
) -> int:
    if inspect.isasyncgen(stream_obj) or hasattr(stream_obj, "__aiter__"):
        async def _pump() -> int:
            count = 0
            async for chunk in _to_async_iter(stream_obj, cancel_event):
                emit_json({"sse_data": chunk})
                count += 1
            return count

        return asyncio.run(_pump())

    chunks_emitted = 0
    for chunk in iter_cancellable(stream_obj, cancel_event):
        emit_json({"sse_data": chunk})
        chunks_emitted += 1
    return chunks_emitted


def _call_llm_chat(
    model: Any,
    messages: List[Dict[str, Any]],
    generate_config: Dict[str, Any],
    cancel_event: threading.Event,
) -> Any:
    cfg = dict(generate_config)
    sig = inspect.signature(model.chat)
    params = sig.parameters
    if "stopping_criteria" not in cfg:
        sc = build_transformers_stopping_criteria(cancel_event)
        if sc is not None and (
            "stopping_criteria" in params or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
        ):
            # Only inject stopping_criteria for Transformers-backed chat models
            cls_name = type(model).__name__.lower()
            if "pytorch" in cls_name or "transformers" in cls_name:
                cfg["stopping_criteria"] = sc
    return _resolve_awaitable(model.chat(messages=messages, generate_config=cfg))


def _call_world_generation(
    model: Any, params: Dict[str, Any], cancel_event: threading.Event, emit_json
) -> Any:
    generation_config = dict(params.get("generation_config", {}))
    model_kwargs = dict(params.get("extra_body", {}))
    kwargs_request_id = model_kwargs.pop("request_id", None)
    config_request_id = generation_config.pop("request_id", None)
    request_id = params.get("request_id") or kwargs_request_id or config_request_id or uuid.uuid4().hex

    finished = threading.Event()
    abort_request = getattr(model, "abort_request", None)

    def relay_cancel() -> None:
        # World's synchronous engine waits on a subprocess. Its raw abort method
        # marks a registered request and terminates its process if already started.
        while not finished.wait(_CANCEL_POLL_SECONDS):
            if cancel_event.is_set():
                try:
                    _resolve_awaitable(abort_request(request_id))
                except Exception:
                    logger.exception("Failed to abort World request %s", request_id)
                return

    register_request = getattr(model, "register_request", None)
    unregister_request = getattr(model, "unregister_request", None)
    watcher = None
    if callable(register_request):
        register_request(request_id)
    try:
        if callable(abort_request):
            watcher = threading.Thread(target=relay_cancel, name="world-cancel")
            watcher.start()
        with SdapiProgressor(request_id, cancel_event, emit_json) as progressor:
            result = _resolve_awaitable(
                model.world_generate(
                    params["prompt"],
                    params.get("image"),
                    params.get("video"),
                    generation_config,
                    model_kwargs,
                    request_id=request_id,
                    progressor=progressor,
                )
            )
    except (Exception, asyncio.CancelledError) as exc:
        if isinstance(exc, asyncio.CancelledError) or cancel_event.is_set():
            raise RequestCancelledError(
                f"World request {request_id} was cancelled"
            ) from exc
        raise
    finally:
        finished.set()
        if watcher is not None and watcher.ident is not None:
            watcher.join()
        if callable(unregister_request):
            unregister_request(request_id)
    if cancel_event.is_set():
        raise RequestCancelledError(f"World request {request_id} was cancelled")
    return result


def _media_progress(params, kwargs, cancel_event, emit_json):
    request_id = kwargs.pop("request_id", None)
    return SdapiProgressor(params.get("request_id") or request_id, cancel_event, emit_json)


async def _await_sdapi_generation(operation: Any, cancel_event: threading.Event) -> Any:
    task = asyncio.ensure_future(operation)
    while not task.done():
        if cancel_event.is_set():
            # The raw SDAPI coroutine handles task cancellation by signalling its
            # per-step engine event and waiting for the offloaded work to stop.
            task.cancel()
            break
        await asyncio.wait((task,), timeout=_CANCEL_POLL_SECONDS)
    try:
        return await task
    except asyncio.CancelledError as exc:
        raise RequestCancelledError("SDAPI generation cancelled") from exc


def dispatch_real_inference(
    model: Any,
    method: str,
    params: Dict[str, Any],
    cancel_event: threading.Event,
    emit_json: EmitJsonFn,
    emit_binary: EmitBinaryFn,
    *,
    batch_loop: BatchInferenceLoop | None = None,
) -> Dict[str, Any]:
    """Execute a real loaded `v4.2.0` model method with cooperative cancellation."""
    if cancel_event.is_set():
        raise RequestCancelledError("Cancelled before dispatch")

    # ---------------- AUDIO ----------------
    if method == "transcribe":
        audio_bytes = base64.b64decode(params.get("audio_base64", ""))
        kwargs = dict(params.get("kwargs") or {})
        if batch_loop is not None and _uses_batch_loop(model, model.transcriptions):
            return _call_batch_inference(
                model,
                lambda: model.transcriptions(audio_bytes, **kwargs),
                cancel_event,
                batch_loop,
            )
        with TorchCancelGuard(model, cancel_event):
            return _resolve_awaitable(model.transcriptions(audio_bytes, **kwargs))

    if method == "audio_translations":
        audio_bytes = base64.b64decode(params.get("audio_base64", ""))
        kwargs = dict(params.get("kwargs") or {})
        if batch_loop is not None and _uses_batch_loop(model, model.translations):
            return _call_batch_inference(
                model,
                lambda: model.translations(audio_bytes, **kwargs),
                cancel_event,
                batch_loop,
            )
        with TorchCancelGuard(model, cancel_event):
            return _resolve_awaitable(model.translations(audio_bytes, **kwargs))

    if method == "audio_embeddings":
        audio_bytes = base64.b64decode(params.get("audio_base64", ""))
        kwargs = dict(params.get("kwargs") or {})
        embed_fn = getattr(model, "create_embedding", None) or getattr(
            model, "create_audio_embedding"
        )
        if batch_loop is not None and _uses_batch_loop(model, embed_fn):
            return _call_batch_inference(
                model,
                lambda: embed_fn(audio_bytes, **kwargs),
                cancel_event,
                batch_loop,
            )
        with TorchCancelGuard(model, cancel_event):
            return _resolve_awaitable(embed_fn(audio_bytes, **kwargs))

    if method == "audio_capabilities":
        result: Dict[str, Any] = {}
        get_rt = getattr(model, "get_realtime_capabilities", None)
        if callable(get_rt):
            realtime = _resolve_awaitable(get_rt()) or {}
            transcription = (realtime.get("tasks") or {}).get("audio.transcription")
            if transcription:
                result["asr"] = {"streaming": True, **transcription}
        get_sp = getattr(model, "get_speech_capabilities", None)
        if callable(get_sp):
            speech = _resolve_awaitable(get_sp())
            if speech:
                result["tts"] = speech
        return result

    if method == "audio_speech":
        text_input = params.get("input", "")
        voice = params.get("voice")
        response_format = params.get("response_format", "mp3")
        speed = float(params.get("speed", 1.0))
        stream = bool(params.get("stream", False))
        kwargs = dict(params.get("kwargs") or {})
        seed = kwargs.get("seed")
        if isinstance(seed, int) and seed == -1:
            from xinference.model.utils import resolve_media_seed

            # Some v4.2.0 speech engines pass the seed directly to NumPy.
            kwargs["seed"] = resolve_media_seed(seed)
        if params.get("prompt_speech_base64"):
            kwargs["prompt_speech"] = base64.b64decode(params["prompt_speech_base64"])
        if params.get("prompt_latent_base64"):
            kwargs["prompt_latent"] = base64.b64decode(params["prompt_latent_base64"])
        if params.get("emo_prompt_speech_base64"):
            kwargs["emo_prompt_speech"] = base64.b64decode(
                params["emo_prompt_speech_base64"]
            )

        t0 = time.perf_counter()
        total_bytes = 0
        chunk_count = 0
        if batch_loop is not None and inspect.iscoroutinefunction(model.speech):
            res = _call_batch_inference(
                model,
                lambda: model.speech(
                    input=text_input,
                    voice=voice,
                    response_format=response_format,
                    speed=speed,
                    stream=stream,
                    **kwargs,
                ),
                cancel_event,
                batch_loop,
            )
            with TorchCancelGuard(model, cancel_event):
                if isinstance(res, (bytes, bytearray)):
                    total_bytes = _emit_bytes_in_chunks(
                        bytes(res), cancel_event, emit_binary
                    )
                    chunk_count = (total_bytes + HARD_MAX_DATA_CHUNK_BYTES - 1) // HARD_MAX_DATA_CHUNK_BYTES
                else:
                    for raw_chunk in iter_cancellable(res, cancel_event):
                        if isinstance(raw_chunk, (bytes, bytearray)) and raw_chunk:
                            n = _emit_bytes_in_chunks(
                                bytes(raw_chunk), cancel_event, emit_binary
                            )
                            total_bytes += n
                            chunk_count += 1
        else:
            with TorchCancelGuard(model, cancel_event):
                res = model.speech(
                    input=text_input,
                    voice=voice,
                    response_format=response_format,
                    speed=speed,
                    stream=stream,
                    **kwargs,
                )
                if isinstance(res, (bytes, bytearray)):
                    total_bytes = _emit_bytes_in_chunks(
                        bytes(res), cancel_event, emit_binary
                    )
                    chunk_count = (total_bytes + HARD_MAX_DATA_CHUNK_BYTES - 1) // HARD_MAX_DATA_CHUNK_BYTES
                else:
                    for raw_chunk in iter_cancellable(res, cancel_event):
                        if isinstance(raw_chunk, (bytes, bytearray)) and raw_chunk:
                            n = _emit_bytes_in_chunks(
                                bytes(raw_chunk), cancel_event, emit_binary
                            )
                            total_bytes += n
                            chunk_count += 1
        return {
            "streamed_binary": True,
            "response_format": response_format,
            "total_bytes": total_bytes,
            "chunk_count": chunk_count,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    # ---------------- LLM / VLM ----------------
    if method == "prepare_reasoning_request":
        prepare = getattr(model, "prepare_reasoning_request", None)
        if not callable(prepare):
            return {"status": 501, "detail": "This model has no declared reasoning support"}
        try:
            # Use the loaded model's capability, parser and engine hooks. In 4.3
            # this also handles Seed-OSS template-only zero budgets.
            config = _resolve_awaitable(prepare(params["generate_config"]))
        except NotImplementedError as exc:
            return {"status": 501, "detail": str(exc)}
        except (TypeError, ValueError) as exc:
            return {"status": 400, "detail": str(exc)}
        if not isinstance(config, dict):
            raise RuntimeError("Invalid reasoning preflight response")
        return {"generate_config": config}

    if method == "llm_chat":
        messages = params.get("messages") or []
        gen_cfg = dict(params.get("generate_config") or {})
        stream = bool(gen_cfg.get("stream", False))
        with TorchCancelGuard(model, cancel_event):
            res = _call_llm_chat(model, messages, gen_cfg, cancel_event)
            if stream or _is_stream_result(res):
                chunks_emitted = _drain_stream_to_sse(res, cancel_event, emit_json)
                return {"streamed_sse": True, "chunks_emitted": chunks_emitted}
            return res

    if method == "llm_completions":
        prompt = params.get("prompt", "")
        gen_cfg = dict(params.get("generate_config") or {})
        stream = bool(gen_cfg.get("stream", False))
        with TorchCancelGuard(model, cancel_event):
            res = _resolve_awaitable(
                model.generate(prompt=prompt, generate_config=gen_cfg)
            )
            if stream or _is_stream_result(res):
                chunks_emitted = _drain_stream_to_sse(res, cancel_event, emit_json)
                return {"streamed_sse": True, "chunks_emitted": chunks_emitted}
            return res

    if method == "llm_responses":
        from xinference.api.protocols.openai_responses import (  # type: ignore
            chat_to_response,
            parse_responses_request,
            responses_stream_events,
        )

        raw_body = params.get("body") or {}
        req = parse_responses_request(raw_body)
        chat_body = dict(req.chat_body)
        messages = chat_body.pop("messages", [])
        chat_body.pop("model", None)
        gen_cfg = {
            k: v
            for k, v in chat_body.items()
            if not k.startswith("_") and v is not None
        }
        gen_cfg["stream"] = req.stream
        with TorchCancelGuard(model, cancel_event):
            res = _call_llm_chat(model, messages, gen_cfg, cancel_event)
            if req.stream:
                async def _pump_responses() -> int:
                    count = 0
                    async for ev in responses_stream_events(
                        _to_async_iter(res, cancel_event), req
                    ):
                        emit_json({"sse_event": ev["event"], "sse_data_raw": ev["data"]})
                        count += 1
                    return count

                emitted = asyncio.run(_pump_responses())
                return {"streamed_sse": True, "events_emitted": emitted}
            return chat_to_response(res, req)

    if method == "anthropic_messages":
        from xinference.api.protocols.anthropic import (  # type: ignore
            anthropic_stream_events,
            openai_to_anthropic,
            parse_anthropic_request,
        )

        raw_body = params.get("body") or {}
        request_id = str(params.get("request_id") or f"req_{uuid.uuid4().hex}")
        canonical = parse_anthropic_request(raw_body)
        openai_body = canonical.to_openai_body()
        messages = openai_body.pop("messages", [])
        openai_body.pop("model", None)
        gen_cfg = {
            k: v
            for k, v in openai_body.items()
            if not k.startswith("_") and v is not None
        }
        gen_cfg["stream"] = canonical.stream
        include_thinking = bool(canonical.thinking_enabled)
        with TorchCancelGuard(model, cancel_event):
            res = _call_llm_chat(model, messages, gen_cfg, cancel_event)
            if canonical.stream:
                async def _pump_anthropic() -> int:
                    count = 0
                    async for ev in anthropic_stream_events(
                        _to_async_iter(res, cancel_event),
                        model=canonical.requested_model,
                        request_id=request_id,
                        include_thinking=include_thinking,
                        stop_sequences=canonical.stop,
                    ):
                        emit_json({"sse_event": ev["event"], "sse_data_raw": ev["data"]})
                        count += 1
                    return count

                emitted = asyncio.run(_pump_anthropic())
                return {"streamed_sse": True, "events_emitted": emitted}
            return openai_to_anthropic(
                res,
                model=canonical.requested_model,
                include_thinking=include_thinking,
                stop_sequences=canonical.stop,
            )

    if method == "anthropic_count_tokens":
        from xinference.api.protocols.anthropic import parse_anthropic_request  # type: ignore
        from .request_ledger import RequestRejectedError

        raw_body = dict(params.get("body") or {})
        raw_body["stream"] = False
        raw_body.setdefault("max_tokens", 1)
        canonical = parse_anthropic_request(raw_body)
        cfg = canonical.to_openai_body()
        cfg.pop("model", None)
        cfg.pop("messages", None)
        messages = canonical.messages
        try:
            prepare = getattr(model, "async_prepare_anthropic_request", None) or getattr(
                model, "prepare_anthropic_request", None
            )
            if callable(prepare):
                prepared = _resolve_awaitable(prepare(messages, cfg))
                if prepared["input_tokens"] != 0:
                    return {"input_tokens": prepared["input_tokens"]}
                messages = prepared["messages"]
                cfg = prepared["generate_config"]

            count = getattr(model, "async_count_tokens", None) or getattr(
                model, "count_tokens", None
            )
            if not callable(count):
                raise NotImplementedError("This engine does not expose chat token counting")
            return {"input_tokens": _resolve_awaitable(count(messages, cfg))}
        except NotImplementedError as exc:
            # Benchmark calibration falls back to chat usage on HTTP 501.
            raise RequestRejectedError("not_implemented", str(exc)) from exc

    # ---------------- EMBEDDING / RERANK ----------------
    if method == "embeddings":
        inp = params.get("input")
        encoding_format = params.get("encoding_format")
        kwargs = dict(params.get("kwargs") or {})
        res = _call_batch_inference(
            model, lambda: model.create_embedding(inp, **kwargs), cancel_event, batch_loop,
        )
        if encoding_format == "base64" and isinstance(res, dict):
            return _encode_embeddings_base64(res)
        return res

    if method == "convert_ids_to_tokens":
        inp = params.get("input")
        kwargs = dict(params.get("kwargs") or {})
        return _resolve_awaitable(model.convert_ids_to_tokens(inp, **kwargs))

    if method == "rerank":
        kwargs = dict(params.get("kwargs") or {})
        return _call_batch_inference(
            model,
            lambda: model.rerank(
                documents=params.get("documents") or [],
                query=params.get("query"),
                top_n=params.get("top_n"),
                max_chunks_per_doc=params.get("max_chunks_per_doc"),
                return_documents=bool(params.get("return_documents", False)),
                return_len=bool(params.get("return_len", False)),
                **kwargs,
            ),
            cancel_event,
            batch_loop,
        )

    # ---------------- IMAGE / OCR ----------------
    if method == "image_generations":
        kwargs = dict(params.get("kwargs") or {})
        with TorchCancelGuard(model, cancel_event), _media_progress(params, kwargs, cancel_event, emit_json) as progressor:
            kwargs["progressor"] = progressor
            return _resolve_awaitable(
                model.text_to_image(
                    prompt=params.get("prompt", ""),
                    n=int(params.get("n", 1)),
                    size=params.get("size", "1024*1024"),
                    response_format=params.get("response_format", "url"),
                    **kwargs,
                )
            )

    if method in ("image_variations", "image_edits"):
        from PIL import Image  # type: ignore

        raw_imgs = params.get("images_base64") or []
        pil_imgs = [Image.open(io.BytesIO(base64.b64decode(b))) for b in raw_imgs]
        img_arg: Any = pil_imgs[0] if len(pil_imgs) == 1 else pil_imgs
        mask_b64 = params.get("mask_base64")
        kwargs = dict(params.get("kwargs") or {})
        negative_prompt = params.get("negative_prompt")
        if method == "image_edits":
            from .image_edits import edit_arguments

            img_arg, negative_prompt = edit_arguments(pil_imgs, params, kwargs)
        with TorchCancelGuard(model, cancel_event), _media_progress(params, kwargs, cancel_event, emit_json) as progressor:
            kwargs["progressor"] = progressor
            if mask_b64:
                mask_img = Image.open(io.BytesIO(base64.b64decode(mask_b64)))
                return _resolve_awaitable(
                    model.inpainting(
                        image=img_arg if method == "image_edits" else pil_imgs[0],
                        mask_image=mask_img,
                        prompt=params.get("prompt"),
                        negative_prompt=negative_prompt,
                        n=int(params.get("n", 1)),
                        size=params.get("size"),
                        response_format=params.get("response_format", "url"),
                        **kwargs,
                    )
                )
            return _resolve_awaitable(
                model.image_to_image(
                    image=img_arg,
                    prompt=params.get("prompt"),
                    negative_prompt=negative_prompt,
                    n=int(params.get("n", 1)),
                    size=params.get("size"),
                    response_format=params.get("response_format", "url"),
                    **kwargs,
                )
            )

    if method == "image_inpainting":
        from PIL import Image  # type: ignore

        img = Image.open(io.BytesIO(base64.b64decode(params["image_base64"])))
        mask = Image.open(io.BytesIO(base64.b64decode(params["mask_base64"])))
        kwargs = dict(params.get("kwargs") or {})
        with TorchCancelGuard(model, cancel_event), _media_progress(params, kwargs, cancel_event, emit_json) as progressor:
            kwargs["progressor"] = progressor
            return _resolve_awaitable(
                model.inpainting(
                    image=img,
                    mask_image=mask,
                    prompt=params.get("prompt"),
                    negative_prompt=params.get("negative_prompt"),
                    n=int(params.get("n", 1)),
                    size=params.get("size") or f"{img.width}*{img.height}",
                    response_format=params.get("response_format", "url"),
                    **kwargs,
                )
            )

    if method == "image_ocr":
        from PIL import Image  # type: ignore

        raw_bytes = base64.b64decode(params["image_base64"])
        kwargs = dict(params.get("kwargs") or {})
        img = Image.open(io.BytesIO(raw_bytes))
        with TorchCancelGuard(model, cancel_event):
            return _resolve_awaitable(model.ocr(image=img, **kwargs))

    if method == "image_docanalyze":
        raw_bytes = base64.b64decode(params["file_base64"])
        filename = params.get("filename", "doc.pdf")
        kwargs = dict(params.get("kwargs") or {})
        with TorchCancelGuard(model, cancel_event):
            return _resolve_awaitable(
                model.docanalyze(file_bytes=raw_bytes, filename=filename, **kwargs)
            )

    # ---------------- Extended Modalities (M4): SDAPI / ControlNet / Video / World / Flexible ----------------
    if method in ("sdapi_txt2img", "sdapi_img2img"):
        generate = model.txt2img if method == "sdapi_txt2img" else model.img2img
        with SdapiProgressor(
            params.get("request_id"), cancel_event, emit_json
        ) as progressor:
            res = generate(**{**params, "progressor": progressor})
            if inspect.isawaitable(res):
                res = asyncio.run(_await_sdapi_generation(res, cancel_event))
            if cancel_event.is_set():
                raise RequestCancelledError("SDAPI generation cancelled")
        return json.loads(res) if isinstance(res, (str, bytes, bytearray)) else res

    if method == "controlnet_model_list":
        res = _resolve_awaitable(model.controlnet_model_list())
        return json.loads(res) if isinstance(res, (str, bytes, bytearray)) else res

    if method == "controlnet_module_list":
        res = _resolve_awaitable(model.controlnet_module_list())
        return json.loads(res) if isinstance(res, (str, bytes, bytearray)) else res

    if method == "controlnet_control_types":
        res = _resolve_awaitable(model.controlnet_control_types())
        return json.loads(res) if isinstance(res, (str, bytes, bytearray)) else res

    if method == "controlnet_detect":
        with TorchCancelGuard(model, cancel_event):
            res = _resolve_awaitable(
                model.controlnet_detect(
                    controlnet_module=params.get("controlnet_module", "none"),
                    controlnet_input_images=params.get("controlnet_input_images")
                    or params.get("controlnet_images")
                    or [],
                    controlnet_processor_res=params.get("controlnet_processor_res", 512),
                    controlnet_threshold_a=params.get("controlnet_threshold_a", 64),
                    controlnet_threshold_b=params.get("controlnet_threshold_b", 64),
                    controlnet_masks=params.get("controlnet_masks", []),
                    low_vram=params.get("low_vram", False),
                )
            )
            return json.loads(res) if isinstance(res, (str, bytes, bytearray)) else res

    if method == "video_text_to_video":
        kwargs = dict(params.get("kwargs") or {})
        with TorchCancelGuard(model, cancel_event), _media_progress(params, kwargs, cancel_event, emit_json) as progressor:
            kwargs["progressor"] = progressor
            res = _resolve_awaitable(
                model.text_to_video(
                    params["prompt"],
                    int(params.get("n", 1)),
                    **kwargs,
                )
            )
            return json.loads(res) if isinstance(res, (str, bytes, bytearray)) else res

    if method == "video_image_to_video":
        from PIL import Image  # type: ignore

        img = Image.open(io.BytesIO(base64.b64decode(params["image_base64"])))
        kwargs = dict(params.get("kwargs") or {})
        if (video_base64 := params.get("video_base64")) is not None:
            kwargs["video"] = base64.b64decode(video_base64)
        with TorchCancelGuard(model, cancel_event), _media_progress(params, kwargs, cancel_event, emit_json) as progressor:
            kwargs["progressor"] = progressor
            res = _resolve_awaitable(
                model.image_to_video(
                    img,
                    params.get("prompt"),
                    int(params.get("n", 1)),
                    negative_prompt=params.get("negative_prompt"),
                    **kwargs,
                )
            )
            return json.loads(res) if isinstance(res, (str, bytes, bytearray)) else res

    if method == "video_flf_to_video":
        from PIL import Image  # type: ignore

        first_img = Image.open(io.BytesIO(base64.b64decode(params["first_frame_base64"])))
        last_img = Image.open(io.BytesIO(base64.b64decode(params["last_frame_base64"])))
        kwargs = dict(params.get("kwargs") or {})
        with TorchCancelGuard(model, cancel_event), _media_progress(params, kwargs, cancel_event, emit_json) as progressor:
            kwargs["progressor"] = progressor
            res = _resolve_awaitable(
                model.firstlastframe_to_video(
                    first_img,
                    last_img,
                    params.get("prompt"),
                    int(params.get("n", 1)),
                    negative_prompt=params.get("negative_prompt"),
                    **kwargs,
                )
            )
            return json.loads(res) if isinstance(res, (str, bytes, bytearray)) else res

    if method == "world_generations":
        res = _call_world_generation(model, params, cancel_event, emit_json)
        return json.loads(res) if isinstance(res, (str, bytes, bytearray)) else res

    if method == "flexible_infer":
        args = params.get("args") or []
        kwargs = dict(params.get("kwargs") or {})
        kwargs.pop("request_id", None)
        if not isinstance(args, list):
            args = [args]
        with TorchCancelGuard(model, cancel_event):
            res = _resolve_awaitable(model.infer(*args, **kwargs))
            return json.loads(res) if isinstance(res, (str, bytes, bytearray)) else res

    raise ValueError(f"Unsupported inference method: {method}")


def dispatch_mock_inference(
    method: str,
    params: Dict[str, Any],
    cancel_event: threading.Event,
    emit_json: EmitJsonFn,
    emit_binary: EmitBinaryFn,
) -> Optional[Dict[str, Any]]:
    """Deterministic zero-GPU mock implementations for M3 contract & multiplexing tests."""
    if method == "prepare_reasoning_request":
        return {"status": 501, "detail": "Mock engine has no reasoning support"}

    if method == "llm_chat":
        messages = params.get("messages") or []
        last_content = messages[-1].get("content", "") if messages else ""
        if isinstance(last_content, list):
            parts = []
            for p in last_content:
                if isinstance(p, dict):
                    parts.append(p.get("text") or p.get("type") or "")
            last_text = " ".join(parts).strip()
        else:
            last_text = str(last_content)
        model_id = str(params.get("model", "mock-llm"))
        stream = bool((params.get("generate_config") or {}).get("stream", False))
        if stream:
            for tok in ["mock:", last_text or "ok"]:
                if cancel_event.is_set():
                    raise RequestCancelledError("Cancelled mock chat stream")
                emit_json(
                    {
                        "sse_data": {
                            "id": "chatcmpl-mock",
                            "object": "chat.completion.chunk",
                            "created": 0,
                            "model": model_id,
                            "choices": [
                                {"index": 0, "delta": {"role": "assistant", "content": tok}, "finish_reason": None}
                            ],
                        }
                    }
                )
            final_chunk: Dict[str, Any] = {
                "id": "chatcmpl-mock",
                "object": "chat.completion.chunk",
                "created": 0,
                "model": model_id,
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            }
            stream_opts = (params.get("generate_config") or {}).get("stream_options") or {}
            if isinstance(stream_opts, dict) and stream_opts.get("include_usage"):
                final_chunk["usage"] = {
                    "prompt_tokens": 5,
                    "completion_tokens": 3,
                    "total_tokens": 8,
                }
            emit_json({"sse_data": final_chunk})
            return {"streamed_sse": True, "chunks_emitted": 3}
        return {
            "id": "chatcmpl-mock",
            "object": "chat.completion",
            "created": 0,
            "model": model_id,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": f"mock:{last_text}"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
        }

    if method == "llm_completions":
        prompt = str(params.get("prompt", ""))
        model_id = str(params.get("model", "mock-llm"))
        stream = bool((params.get("generate_config") or {}).get("stream", False))
        if stream:
            emit_json(
                {
                    "sse_data": {
                        "id": "cmpl-mock",
                        "object": "text_completion",
                        "created": 0,
                        "model": model_id,
                        "choices": [{"index": 0, "text": f"mock:{prompt}", "finish_reason": "stop"}],
                    }
                }
            )
            return {"streamed_sse": True, "chunks_emitted": 1}
        return {
            "id": "cmpl-mock",
            "object": "text_completion",
            "created": 0,
            "model": model_id,
            "choices": [{"index": 0, "text": f"mock:{prompt}", "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
        }

    if method == "llm_responses":
        body = params.get("body") or {}
        model_id = str(body.get("model", "mock-llm"))
        stream = bool(body.get("stream", False))
        inp = str(body.get("input", ""))
        resp_obj = {
            "id": "resp_mock",
            "object": "response",
            "status": "completed",
            "model": model_id,
            "output": [
                {
                    "id": "msg_mock",
                    "type": "message",
                    "role": "assistant",
                    "status": "completed",
                    "content": [{"type": "output_text", "text": f"mock:{inp}"}],
                }
            ],
            "usage": {"input_tokens": 4, "output_tokens": 2, "total_tokens": 6},
        }
        if stream:
            events = [
                ("response.created", {"type": "response.created", "sequence_number": 0, "response": {**resp_obj, "status": "in_progress", "output": []}}),
                ("response.output_text.delta", {"type": "response.output_text.delta", "sequence_number": 1, "delta": f"mock:{inp}"}),
                ("response.completed", {"type": "response.completed", "sequence_number": 2, "response": resp_obj}),
            ]
            for ev_name, payload in events:
                emit_json({"sse_event": ev_name, "sse_data_raw": json.dumps(payload)})
            return {"streamed_sse": True, "events_emitted": len(events)}
        return resp_obj

    if method == "anthropic_messages":
        body = params.get("body") or {}
        model_id = str(body.get("model", "mock-llm"))
        stream = bool(body.get("stream", False))
        if stream:
            events = [
                ("message_start", {"type": "message_start", "message": {"id": "msg_mock", "type": "message", "role": "assistant", "content": [], "model": model_id}}),
                ("content_block_start", {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}}),
                ("content_block_delta", {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "mock-anthropic"}}),
                ("content_block_stop", {"type": "content_block_stop", "index": 0}),
                ("message_delta", {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 2}}),
                ("message_stop", {"type": "message_stop"}),
            ]
            for ev_name, payload in events:
                emit_json({"sse_event": ev_name, "sse_data_raw": json.dumps(payload)})
            return {"streamed_sse": True, "events_emitted": len(events)}
        return {
            "id": "msg_mock",
            "type": "message",
            "role": "assistant",
            "model": model_id,
            "content": [{"type": "text", "text": "mock-anthropic"}],
            "stop_reason": "end_turn",
            "stop_sequence": None,
            "usage": {"input_tokens": 5, "output_tokens": 2},
        }

    if method == "anthropic_count_tokens":
        body = params.get("body") or {}
        blob = json.dumps(body.get("messages") or [], ensure_ascii=False)
        return {"input_tokens": max(1, (len(blob) + 3) // 4)}

    if method in ("transcribe", "audio_translations"):
        raw = base64.b64decode(params.get("audio_base64", ""))
        return {"text": f"mock-audio-{method}:{len(raw)}"}

    if method == "audio_embeddings":
        raw = base64.b64decode(params.get("audio_base64", ""))
        return {
            "object": "list",
            "model": str(params.get("model", "mock-audio")),
            "data": [{"object": "embedding", "index": 0, "embedding": [0.1, 0.2, float(len(raw))]}],
            "usage": {"prompt_tokens": 1, "total_tokens": 1},
        }

    if method == "audio_capabilities":
        return {
            "asr": {
                "streaming": True,
                "input_audio": ["pcm16"],
                "events": ["transcription.delta", "transcription.completed"],
            },
            "tts": {"streaming": True},
        }

    if method == "audio_speech":
        payload = b"RIFF\x24\x00\x00\x00WAVEfmt " + bytes(params.get("input", "ok"), "utf-8")
        total = _emit_bytes_in_chunks(payload, cancel_event, emit_binary)
        return {
            "streamed_binary": True,
            "response_format": params.get("response_format", "wav"),
            "total_bytes": total,
            "chunk_count": 1,
        }

    if method == "embeddings":
        inp = params.get("input", "")
        items = inp if isinstance(inp, list) else [inp]
        resp = {
            "object": "list",
            "model": str(params.get("model", "mock-emb")),
            "data": [
                {"object": "embedding", "index": i, "embedding": [0.25, 0.5, 0.75, float(i)]}
                for i, _ in enumerate(items)
            ],
            "usage": {"prompt_tokens": len(items), "total_tokens": len(items)},
        }
        if params.get("encoding_format") == "base64":
            return _encode_embeddings_base64(resp)
        return resp

    if method == "convert_ids_to_tokens":
        inp = params.get("input") or []
        return {"tokens": [f"tok_{x}" for x in inp]}

    if method == "rerank":
        docs = params.get("documents") or []
        top_n = params.get("top_n") or len(docs)
        return_docs = bool(params.get("return_documents", False))
        results = []
        for idx, doc in enumerate(docs[: int(top_n)]):
            entry: Dict[str, Any] = {"index": idx, "relevance_score": round(1.0 - idx * 0.1, 4)}
            if return_docs:
                entry["document"] = doc if isinstance(doc, dict) else {"text": str(doc)}
            results.append(entry)
        return {"id": "rerank-mock", "results": results}

    if method in ("image_generations", "image_edits", "image_variations", "image_inpainting"):
        kw = params.get("kwargs") or {}
        if isinstance(kw, dict) and kw.get("mock_step_delay_ms"):
            step_delay_ms = min(max(int(kw.get("mock_step_delay_ms") or 0), 0), 1000)
            steps = min(max(int(kw.get("mock_steps") or 4), 1), 100)
            for step in range(1, steps + 1):
                if cancel_event.wait(step_delay_ms / 1000):
                    raise RequestCancelledError("Cancelled mock image generation")
                emit_json({"progress": step / steps})
        if cancel_event.is_set():
            raise RequestCancelledError("Cancelled mock image generation")
        fmt = params.get("response_format", "b64_json")
        item = {"b64_json": base64.b64encode(b"\x89PNG\r\n\x1a\nmock").decode("ascii")} if fmt == "b64_json" else {"url": "mock://image.png"}
        return {"created": 0, "data": [item]}

    if method == "image_ocr":
        return {"text": "mock-ocr-text"}

    if method == "image_docanalyze":
        return {"filename": params.get("filename", "doc.pdf"), "pages": [{"page": 1, "text": "mock-doc"}]}

    if method in ("sdapi_txt2img", "sdapi_img2img"):
        step_delay_ms = min(max(int(params.get("mock_step_delay_ms") or 0), 0), 1000)
        if step_delay_ms:
            steps = min(max(int(params.get("steps") or 4), 1), 100)
            for step in range(1, steps + 1):
                if cancel_event.wait(step_delay_ms / 1000):
                    raise RequestCancelledError("Cancelled mock SDAPI generation")
                emit_json({"progress": step / steps})
        if cancel_event.is_set():
            raise RequestCancelledError("Cancelled mock SDAPI generation")
        return {
            "images": [base64.b64encode(b"\x89PNG\r\n\x1a\nsdapi").decode("ascii")],
            "parameters": {"prompt": params.get("prompt", "")},
            "info": "{}",
        }

    if method == "controlnet_model_list":
        return {"model_list": ["mock-canny-v1"]}

    if method == "controlnet_module_list":
        return {"module_list": ["none", "canny", "depth"]}

    if method == "controlnet_control_types":
        return {"control_types": {"All": {"module_list": ["none", "canny"], "model_list": ["mock-canny-v1"]}}}

    if method == "controlnet_detect":
        imgs = params.get("controlnet_input_images") or []
        return {"images": imgs if imgs else ["mock-detected-b64"], "info": "Success"}

    if method in ("video_text_to_video", "video_image_to_video", "video_flf_to_video"):
        return {"created": 0, "data": [{"url": f"mock://{method}.mp4"}]}

    if method == "world_generations":
        return {"created": 0, "data": [{"url": "mock://world.mp4"}]}

    if method == "flexible_infer":
        return {"args": params.get("args") or [], "kwargs": params.get("kwargs") or {}}

    return None
