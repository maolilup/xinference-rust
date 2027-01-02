"""Cache static GGUF inputs, never a GPU placement decision."""
from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path
from types import FunctionType

# xllamacpp 2026.10.11549 memory.py. Its estimator uses only len(tokens),
# architecture metadata and tensor byte counts. Other versions stay untouched.
_MEMORY_SHA = "5d330e309ef7d6e36175ae7fb630566393e6c4ce7b8276db7019f3a31b400eb8"
_MAX_BYTES = 8 << 20


def _identity(path):
    path = Path(path).resolve(strict=True)
    stat = path.stat()
    return [os.path.normcase(str(path)), stat.st_dev, stat.st_ino,
            stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def _encode(obj):
    return json.dumps(obj, separators=(",", ":"), allow_nan=False).encode()


def _save(file, identity, data):
    metadata = data["metadata"]
    arch = metadata["general.architecture"]["value"]
    fields = {k: v["value"] for k, v in metadata.items() if k.startswith(arch + ".")}
    payload = _encode([identity, arch, fields, len(metadata["tokenizer.ggml.tokens"]["value"]),
                       {k: int(v["n_bytes"]) for k, v in data["tensors"].items()}])
    if len(payload) > _MAX_BYTES:
        return
    file.parent.mkdir(parents=True, exist_ok=True)
    tmp = tempfile.NamedTemporaryFile(dir=file.parent, delete=False)
    try:
        with tmp:
            tmp.write(_digest(payload).encode() + b"\n" + payload)
        os.replace(tmp.name, file)
    finally:
        Path(tmp.name).unlink(missing_ok=True)


def _read(file, identity):
    with file.open("rb") as stream:
        checksum = stream.read(65)
        payload = stream.read(_MAX_BYTES + 1)
    if len(payload) > _MAX_BYTES or checksum != _digest(payload).encode() + b"\n":
        return None
    saved, arch, fields, vocab, sizes = json.loads(payload)
    if saved != identity:
        return None
    metadata = {k: {"value": v} for k, v in fields.items()}
    metadata["general.architecture"] = {"value": arch}
    metadata["tokenizer.ggml.tokens"] = {"value": range(vocab)}
    return {"metadata": metadata, "tensors": {k: {"n_bytes": v} for k, v in sizes.items()}}


def _estimate(original, root, metrics, **kwargs):
    # Clone the original function's namespace, not the algorithm. Projector
    # reads still use the upstream functions and their own original globals.
    try:
        identity = _identity(kwargs["model_path"])
        ns = original.__globals__.copy()
        reader, kind = ns["_import_gguf"]()
        decoder_hash = None
        schema = [_MEMORY_SHA, identity[0]]
        if hasattr(reader, "_build_fields"):
            decoder = Path(reader._build_fields.__code__.co_filename)
            decoder_hash = _digest(decoder.read_bytes())
            schema.append(decoder_hash)
        file = root / (_digest(_encode(schema)) + ".json")
    except Exception:
        return original(**kwargs)
    try:
        cached = _read(file, identity)
    except (OSError, ValueError, TypeError, AttributeError, RecursionError, OverflowError):
        cached = None
    captured = []
    dump = ns["dump_metadata_json"]

    def capture(obj, path):
        data = dump(obj, path)
        captured.append(data)
        return data

    from .gguf_projection import READER_SHA, projected_reader, project
    projected = cached is None and decoder_hash == READER_SHA
    if projected:
        dump = project
        ns["_import_gguf"] = lambda: (projected_reader(reader, kind), kind)
    if cached is None:
        ns["dump_metadata_json"] = capture
    else:
        ns["_import_gguf"] = lambda: (lambda path, mode: cached, kind)
        ns["dump_metadata_json"] = lambda obj, path: obj
    metrics["gguf_cache_hit"] = cached is not None
    try:
        calculate = FunctionType(original.__code__, ns, original.__name__,
                                 original.__defaults__, original.__closure__)
        result = calculate(**kwargs)
    except Exception:
        if cached is None and not projected:
            raise  # The real parser already ran. Keep the upstream exception.
        metrics["gguf_cache_hit"] = False
        return original(**kwargs)
    if captured:
        try:
            if identity == _identity(kwargs["model_path"]):
                _save(file, identity, captured[0])
        except Exception:
            pass  # Cache persistence must never invalidate a computed placement.
    return result


@contextmanager
def measure_placement(metrics):
    """The worker has exclusive load ownership until model.load returns."""
    backend = sys.modules.get("xllamacpp")
    original = getattr(backend, "estimate_gpu_layers", None)
    home = os.environ.get("XINFERENCE_HOME")
    if not original or not home:
        yield
        return
    try:
        source = Path(original.__code__.co_filename).read_bytes()
        supported = (_digest(source.replace(b"\r\n", b"\n")) == _MEMORY_SHA
                     and original.__module__ == "xllamacpp.memory")
    except (AttributeError, OSError, TypeError):
        supported = False

    def timed(*args, **kwargs):
        start = time.perf_counter()
        try:
            if not supported or args:
                result = original(*args, **kwargs)
            else:
                result = _estimate(original, Path(home) / "xf-gguf-estimates", metrics, **kwargs)
            metrics["gpu_estimate_ok"] = True
            return result
        except Exception:
            metrics["gpu_estimate_ok"] = False
            raise
        finally:
            metrics["gpu_estimate_ms"] = round(1000 * (time.perf_counter() - start), 3)

    backend.estimate_gpu_layers = timed
    try:
        yield
    finally:
        backend.estimate_gpu_layers = original
