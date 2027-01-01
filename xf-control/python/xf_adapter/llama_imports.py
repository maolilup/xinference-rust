"""Defer 4.3 server-only schemas and torch in a single llama.cpp worker."""
from __future__ import annotations

import ast
import builtins
import hashlib
import importlib
import sys
import threading
from contextlib import contextmanager
from importlib.machinery import PathFinder, SourceFileLoader

# Only split the audited upstream sources. Unknown wheels use their normal imports.
_SOURCES = {
    "xinference._compat": "1f9d3c065dc100e3690d6a0dd28c757adacacc9b235e4e801612fed33f00f209",
    "xinference.types": "7c4d35cc82a24921996868e330820b44c24a465891f96f6498be8de6758e7483",
    "xinference.model.utils": "78435741ceaaac36edfd98d306ae2b0c19d6285a32c24d8781234c45739b68cf",
}


class _LazyTorch:
    def __getattr__(self, name):
        return getattr(importlib.import_module("torch"), name)


def _device_call(name):
    def invoke(*args, **kwargs):
        return getattr(importlib.import_module("xinference.device_utils"), name)(*args, **kwargs)
    return invoke


def _defer_schemas(module, tree, filename):
    # Keep all upstream class definitions intact. Execute only their dependency
    # block on first use, with the original module globals and source positions.
    compat = module.__name__ == "xinference._compat"
    start = next(i for i, node in enumerate(tree.body)
                 if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("openai."))
    end = len(tree.body) if compat else next(
        i + 1 for i, node in enumerate(tree.body)
        if isinstance(node, ast.ClassDef) and node.name == "CreateChatCompletion"
    )
    deferred = tree.body[start:end]
    del tree.body[start:end]
    code = compile(ast.Module(body=deferred, type_ignores=[]), filename, "exec", dont_inherit=True)
    exports = set()
    for root in deferred:
        if isinstance(root, (ast.ClassDef, ast.FunctionDef)):
            exports.add(root.name)
        elif isinstance(root, ast.ImportFrom):
            exports.update(alias.asname or alias.name for alias in root.names)
        elif isinstance(root, ast.Assign):
            exports.update(t.id for t in root.targets if isinstance(t, ast.Name))
    lock = threading.RLock()
    ns = vars(module)

    def lookup(name):
        if name not in exports:
            raise AttributeError(name)
        with lock:
            if name not in ns:
                exec(code, ns)
            return ns[name]

    ns["__getattr__"] = lookup
    ns["__dir__"] = lambda: sorted(set(ns) | exports)


class _Loader(SourceFileLoader):
    def exec_module(self, module):
        raw = self.get_data(self.path)
        if hashlib.sha256(raw.replace(b"\r\n", b"\n")).hexdigest() != _SOURCES[self.name]:
            return super().exec_module(module)
        tree = ast.parse(raw, self.path)
        ns = vars(module)
        if self.name == "xinference.model.utils":
            tree.body = [
                node for node in tree.body
                if not (isinstance(node, ast.Import) and node.names[0].name == "torch")
                and not (isinstance(node, ast.ImportFrom) and node.module == "device_utils")
            ]
            ns["torch"] = _LazyTorch()
            for key in ("get_available_device", "is_device_available"):
                ns[key] = _device_call(key)
        else:
            _defer_schemas(module, tree, self.path)
        if self.name == "xinference.types":
            from .worker_type_imports import worker_builtins
            ns["__builtins__"] = worker_builtins()
        try:
            exec(compile(tree, self.path, "exec", dont_inherit=True), ns)
        finally:
            if self.name == "xinference.types":
                ns["__builtins__"]["__import__"] = builtins.__import__


class _Finder:
    def find_spec(self, fullname, path=None, target=None):
        if fullname not in _SOURCES:
            return None
        spec = PathFinder.find_spec(fullname, path, target)
        if spec and isinstance(spec.loader, SourceFileLoader):
            spec.loader = _Loader(fullname, spec.loader.path)
            return spec
        return None


@contextmanager
def llama_imports():
    finder = _Finder()
    sys.meta_path.insert(0, finder)
    try:
        yield
    finally:
        sys.meta_path.remove(finder)
