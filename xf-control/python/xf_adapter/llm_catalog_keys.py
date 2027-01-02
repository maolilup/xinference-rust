"""Keep the full 4.3 catalog, serialize identity only for colliding names."""
from types import FunctionType


def _clone(fn, **overrides):
    clone = FunctionType(fn.__code__, {**fn.__globals__, **overrides}, fn.__name__,
                         fn.__defaults__, fn.__closure__)
    clone.__kwdefaults__ = fn.__kwdefaults__
    return clone


def _by_name(identity):
    class Key:
        __slots__ = ("model",)

        def __init__(self, model):
            self.model = model

        def __hash__(self):
            # Upstream identity includes model_name. Distinct names cannot
            # deduplicate. Equal names still require the full upstream key.
            return hash(self.model.model_name)

        def __eq__(self, other):
            if not isinstance(other, Key):
                return NotImplemented
            return (self.model.model_name == other.model.model_name
                    and identity(self.model) == identity(other.model))

    return Key


def refresh_worker_metadata(llm):
    # 4.3 model worker only. Keep the upstream lock, merge, trust provenance,
    # custom registration and all sibling families. Do not patch module globals.
    original = llm._ensure_model_metadata
    try:
        loader = llm.load_model_family_from_json
        merge = llm._load_model_metadata
        if not all(isinstance(fn, FunctionType) and name in fn.__code__.co_names
                   for fn, name in ((loader, "family_identity_key"),
                                    (merge, "load_model_family_from_json"),
                                    (original, "_load_model_metadata"))):
            return original(refresh=True)
        fast = _clone(loader, family_identity_key=_by_name(llm.family_identity_key))
        refresh = _clone(merge, load_model_family_from_json=fast)
    except (AttributeError, TypeError, ValueError):
        return original(refresh=True)

    with llm._metadata_lock:
        refresh()
        llm._metadata_loaded = True
