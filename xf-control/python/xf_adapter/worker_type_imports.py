"""Use Xinference's optional Anthropic type fallback in model worker processes."""

from __future__ import annotations

import builtins
import sys
from importlib.machinery import PathFinder, SourceFileLoader


def worker_builtins():
    normal_import = builtins.__import__

    def import_during_type_setup(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "anthropic.types" and level == 0:
            raise ImportError("Optional Anthropic API types are deferred in model workers")
        return normal_import(name, globals, locals, fromlist, level)

    scoped = vars(builtins).copy()
    scoped["__import__"] = import_during_type_setup
    return scoped


class _WorkerTypesLoader(SourceFileLoader):
    def exec_module(self, module):
        scoped = worker_builtins()
        module.__dict__["__builtins__"] = scoped
        try:
            super().exec_module(module)
        finally:
            # Functions defined by the module retain a reference to this dictionary.
            scoped["__import__"] = builtins.__import__


class _WorkerTypesFinder:
    def find_spec(self, fullname, path=None, target=None):
        if fullname != "xinference.types" or "anthropic.types" in sys.modules:
            return None
        spec = PathFinder.find_spec(fullname, path, target)
        if spec is None or not isinstance(spec.loader, SourceFileLoader):
            return None
        spec.loader = _WorkerTypesLoader(fullname, spec.loader.path)
        return spec


def install_worker_types_finder() -> None:
    if "xinference.types" in sys.modules or any(isinstance(f, _WorkerTypesFinder) for f in sys.meta_path):
        return
    sys.meta_path.insert(0, _WorkerTypesFinder())
