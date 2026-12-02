"""Find installed package and native module origins without importing their parents."""

from __future__ import annotations

import importlib
import importlib.util
import os
import sys
from importlib.machinery import ModuleSpec, PathFinder


def find_module_spec(name: str) -> ModuleSpec | None:
    parts = name.split(".")
    # The top-level lookup honors finders installed by legitimate .pth files.
    spec = importlib.util.find_spec(parts[0])
    qualified = parts[0]
    for part in parts[1:]:
        if spec is None or spec.submodule_search_locations is None:
            return None
        qualified += f".{part}"
        loaded = sys.modules.get(qualified)
        if loaded is not None:
            spec = getattr(loaded, "__spec__", None)
        else:
            spec = PathFinder.find_spec(qualified, spec.submodule_search_locations)
    return spec


def package_provenance(name: str, *, verify_import: bool) -> tuple[str | None, str | None]:
    if not verify_import:
        try:
            from importlib.metadata import Distribution

            spec = find_module_spec(name)
            if spec and spec.origin and spec.submodule_search_locations is not None:
                # Do not label a package shadowed elsewhere on sys.path with the
                # version of a distribution from another site-packages directory.
                package_parent = os.path.dirname(os.path.dirname(spec.origin))
                dist = next(Distribution.discover(name=name, path=[package_parent]), None)
                if dist is not None and dist.version:
                    return spec.origin, dist.version
        except Exception:
            pass

    # Explicit selfcheck still exercises native loading. Editable and source-only
    # packages can also require the import to determine their actual version.
    try:
        module = importlib.import_module(name)
        version = getattr(module, "__version__", None)
        if name == "xoscar" and (not version or version.startswith("0+")):
            from importlib.metadata import PackageNotFoundError, version as distribution_version

            try:
                version = distribution_version(name)
            except PackageNotFoundError:
                pass
        return getattr(module, "__file__", None), version
    except Exception as exc:
        if name == "xinference":
            return None, f"IMPORT_ERROR:{type(exc).__name__}:{exc}"
        return None, None
