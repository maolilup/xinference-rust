"""Cooperative mid-inference cancellation guards (PyTorch forward hooks & generators).

Zero mandatory third-party imports: inspects `sys.modules` for `torch` at runtime so
non-PyTorch / mock adapters stay completely dependency-free.
"""

from __future__ import annotations

import sys
import threading
from typing import Any, Dict, Iterator, List, Optional, Protocol, Tuple


class RequestCancelledError(Exception):
    """Raised cooperatively inside an active inference call when CANCEL arrives."""


class CancellationSignal(Protocol):
    def is_set(self) -> bool: ...


_HOOK_LOCK = threading.Lock()
_THREAD_CANCEL_STACKS: Dict[int, List[CancellationSignal]] = {}
# Keyed by `id(mod)` -> [mod_ref, removable_handle, refcount]
_MODULE_HOOKS: Dict[int, List[Any]] = {}


def _thread_scoped_pre_hook(_module: Any, _inputs: Any) -> None:
    events = _THREAD_CANCEL_STACKS.get(threading.get_ident())
    if not events:
        return
    for ev in events:
        if ev.is_set():
            raise RequestCancelledError("Cancelled mid-inference via PyTorch forward hook")


def _collect_torch_modules(root: Any, max_depth: int = 3) -> List[Any]:
    torch_mod = sys.modules.get("torch")
    if torch_mod is None:
        return []
    nn_module = getattr(getattr(torch_mod, "nn", None), "Module", None)
    if nn_module is None:
        return []

    found: List[Any] = []
    seen_ids: set[int] = set()

    def walk(obj: Any, depth: int) -> None:
        if obj is None or depth > max_depth:
            return
        oid = id(obj)
        if oid in seen_ids:
            return
        seen_ids.add(oid)

        if isinstance(obj, nn_module):
            found.append(obj)
            # Also hook direct child modules (e.g., gpt / s2mel / bigvgan / decoder layers)
            # so a single forward step catches CANCEL quickly without hooking thousands of leaves.
            children = getattr(obj, "_modules", None)
            if isinstance(children, dict):
                for child in children.values():
                    if isinstance(child, nn_module) and id(child) not in seen_ids:
                        seen_ids.add(id(child))
                        found.append(child)
            return

        if depth == max_depth:
            return
        attrs = getattr(obj, "__dict__", None)
        if isinstance(attrs, dict):
            for val in attrs.values():
                if isinstance(val, nn_module):
                    walk(val, depth + 1)
                elif hasattr(val, "__dict__") and not isinstance(val, type):
                    # Descend into thin wrapper objects like `IndexTTS2`, `CosyVoice2`, `model._model`
                    walk(val, depth + 1)

    walk(root, 0)
    return found


class TorchCancelGuard:
    """Context manager attaching refcounted thread-scoped `register_forward_pre_hook` checks to
    PyTorch modules so concurrent requests on a shared model only observe their own thread's
    `cancel_event` and abort cleanly without cancelling sibling threads."""

    def __init__(self, model_wrapper: Any, cancel_event: CancellationSignal) -> None:
        self._model_wrapper = model_wrapper
        self._cancel_event = cancel_event
        self._owner_tid: Optional[int] = None
        self._tracked_mod_ids: List[int] = []

    def __enter__(self) -> "TorchCancelGuard":
        if self._cancel_event.is_set():
            raise RequestCancelledError("Cancelled before inference start")

        modules = _collect_torch_modules(self._model_wrapper)
        owner_tid = threading.get_ident()

        with _HOOK_LOCK:
            self._owner_tid = owner_tid
            _THREAD_CANCEL_STACKS.setdefault(owner_tid, []).append(self._cancel_event)
            for mod in modules:
                mid = id(mod)
                entry = _MODULE_HOOKS.get(mid)
                if entry is not None:
                    entry[2] += 1
                    self._tracked_mod_ids.append(mid)
                    continue
                reg = getattr(mod, "register_forward_pre_hook", None)
                if callable(reg):
                    try:
                        handle = reg(_thread_scoped_pre_hook)
                        _MODULE_HOOKS[mid] = [mod, handle, 1]
                        self._tracked_mod_ids.append(mid)
                    except Exception:
                        pass
        return self

    def __exit__(self, _exc_type: Any, _exc_val: Any, _exc_tb: Any) -> None:
        with _HOOK_LOCK:
            if self._owner_tid is not None:
                stack = _THREAD_CANCEL_STACKS.get(self._owner_tid)
                if stack:
                    for idx in range(len(stack) - 1, -1, -1):
                        if stack[idx] is self._cancel_event:
                            stack.pop(idx)
                            break
                    if not stack:
                        _THREAD_CANCEL_STACKS.pop(self._owner_tid, None)
                self._owner_tid = None

            for mid in self._tracked_mod_ids:
                entry = _MODULE_HOOKS.get(mid)
                if entry is None:
                    continue
                entry[2] -= 1
                if entry[2] <= 0:
                    _MODULE_HOOKS.pop(mid, None)
                    try:
                        entry[1].remove()
                    except Exception:
                        pass
            self._tracked_mod_ids.clear()


def iter_cancellable(
    iterator: Iterator[Any], cancel_event: threading.Event
) -> Iterator[Any]:
    """Iterate any sync generator while checking `cancel_event` before and after each item,
    closing the underlying generator cleanly on cancel."""
    try:
        for item in iterator:
            if cancel_event.is_set():
                raise RequestCancelledError("Cancelled during streaming iteration")
            yield item
            if cancel_event.is_set():
                raise RequestCancelledError("Cancelled during streaming iteration")
    finally:
        close_fn = getattr(iterator, "close", None)
        if callable(close_fn):
            try:
                close_fn()
            except Exception:
                pass


def build_transformers_stopping_criteria(cancel_event: threading.Event) -> Optional[Any]:
    """Return a `transformers.StoppingCriteriaList` if `transformers` is loaded, else None."""
    tf_mod = sys.modules.get("transformers")
    if tf_mod is None:
        return None
    base_cls = getattr(tf_mod, "StoppingCriteria", None)
    list_cls = getattr(tf_mod, "StoppingCriteriaList", None)
    if base_cls is None or list_cls is None:
        return None

    class _CancelCriteria(base_cls):  # type: ignore[misc,valid-type]
        def __call__(self, input_ids: Any, scores: Any, **kwargs: Any) -> bool:
            return cancel_event.is_set()

    return list_cls([_CancelCriteria()])
