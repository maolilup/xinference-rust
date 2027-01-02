"""Select built-in vs external GGUF without importing vLLM or initializing CUDA."""
from __future__ import annotations

import importlib.metadata as metadata
import sys
from pathlib import Path

_NATIVE = "vllm/model_executor/layers/quantization/gguf.py"
_PLUGIN = "vllm-gguf-plugin"


def _dist(name, paths):
    return next(metadata.distributions(name=name, path=paths), None)


def _gguf_requirement(owner):
    from packaging.requirements import Requirement
    for raw in owner.requires or ():
        req = Requirement(raw)
        if req.name.lower() == "gguf" and (not req.marker or req.marker.evaluate()):
            return req
    return Requirement("gguf")


def missing_specs(paths):
    """Keep the selected engine version when adding an out-of-tree plugin."""
    engine = _dist("vllm", paths)
    if engine is None:
        raise metadata.PackageNotFoundError("vllm")
    owner = engine
    if not Path(engine.locate_file(_NATIVE)).is_file():
        owner = _dist(_PLUGIN, paths)
        if owner is None:
            return [f"vllm=={engine.version}", _PLUGIN]
        if not any(ep.group == "vllm.general_plugins" and ep.name == "gguf"
                   for ep in owner.entry_points):
            raise RuntimeError("vLLM GGUF plugin entry point is missing")
    parser = _dist("gguf", paths)
    required = _gguf_requirement(owner)
    if parser is None or not required.specifier.contains(parser.version, prereleases=True):
        return [str(required)]
    return []


def conflict():
    try:
        needed = missing_specs(sys.path)
        if needed:
            return "vllm", _PLUGIN if _PLUGIN in needed else "gguf"
        from gguf import GGUFReader, GGMLQuantizationType  # noqa: F401
    except metadata.PackageNotFoundError:
        return "vllm", "vllm"
    except RuntimeError:
        return "vllm", _PLUGIN
    except Exception:
        return "vllm", "gguf"
    return None
