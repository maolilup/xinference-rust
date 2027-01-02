"""Verify native CUDA execution and effective model dependency overlays."""

from __future__ import annotations

import importlib.metadata
import json
import sys
from functools import lru_cache
from pathlib import Path
from typing import Sequence

from .bootstrap_env import initialize_venv_and_abi


def find_overlay_conflict(
    child_site: Path, effective_paths: Sequence[str]
) -> tuple[str, str] | None:
    diffusers = next(
        importlib.metadata.distributions(name="diffusers", path=[str(child_site)]), None
    )
    if diffusers is None:
        return None

    from packaging.requirements import InvalidRequirement, Requirement
    from packaging.utils import canonicalize_name

    @lru_cache(maxsize=None)
    def effective_distribution(name: str) -> importlib.metadata.Distribution | None:
        return next(importlib.metadata.distributions(name=name, path=effective_paths), None)

    transformers = effective_distribution("transformers")
    if transformers is None:
        return "diffusers", "transformers"
    pending = [
        ("transformers", transformers, frozenset()),
        ("diffusers", diffusers, frozenset()),
    ]
    visited: set[tuple[str, frozenset[str]]] = set()
    while pending:
        name, distribution, extras = pending.pop()
        if (name, extras) in visited:
            continue
        visited.add((name, extras))
        for raw_requirement in distribution.requires or ():
            try:
                requirement = Requirement(raw_requirement)
            except InvalidRequirement:
                continue
            if requirement.marker and not any(
                requirement.marker.evaluate({"extra": extra}) for extra in extras | {""}
            ):
                continue
            dependency = canonicalize_name(requirement.name)
            installed = effective_distribution(dependency)
            if installed is None or not requirement.specifier.contains(
                installed.version, prereleases=True
            ):
                return name, dependency
            pending.append((dependency, installed, frozenset(requirement.extras)))
    return None


def main() -> None:
    bootstrap = initialize_venv_and_abi()
    venv_root = bootstrap["venv_root"]
    if not isinstance(venv_root, str):
        raise RuntimeError("The dependency probe requires a model virtualenv")
    conflict = find_overlay_conflict(Path(venv_root, "Lib", "site-packages"), sys.path)
    if not conflict and "--gguf-profile" in sys.argv:
        from .gguf_dependencies import conflict as check_gguf

        conflict = check_gguf(sys.argv[sys.argv.index("--gguf-profile") + 1])
    result = {"compatible": conflict is None}
    if conflict:
        result = {
            "compatible": False,
            "distribution": conflict[0],
            "dependency": conflict[1],
        }
    if "--llama-cuda" in sys.argv:
        from .llama_cuda import has_cuda_backend

        if not has_cuda_backend():
            result = {"compatible": False, "distribution": "xllamacpp", "dependency": "CUDA"}
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
