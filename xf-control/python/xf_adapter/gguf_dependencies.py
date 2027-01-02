"""Runtime-specific dependencies not expressed by the basic engine wheel."""
from __future__ import annotations

from importlib import metadata
from pathlib import Path
import subprocess
import sys
import tempfile


def llama_conflict(backend) -> str | None:
    # 4.3 model/_llamacpp.py checks the API, not a version threshold. This
    # handles backports and builds that already fit natively.
    if getattr(backend, "estimate_gpu_layers", None) is None:
        return None
    try:
        from gguf import GGUFReader, GGUFValueType  # noqa: F401
    except Exception:
        return "gguf"
    return None


def conflict(profile: str) -> tuple[str, str] | None:
    if profile == "llama":
        try:
            import xllamacpp
        except Exception:
            return "llama.cpp", "xllamacpp"
        missing = llama_conflict(xllamacpp)
        return ("xllamacpp", missing) if missing else None
    if profile == "vllm":
        from .vllm_gguf import conflict as vllm_conflict
        return vllm_conflict()
    if profile == "diffusers":
        from packaging.version import Version, InvalidVersion

        for name, minimum in IMAGE_MINIMUMS.items():
            try:
                if Version(metadata.version(name)) < Version(minimum):
                    return "diffusers", name
            except (metadata.PackageNotFoundError, InvalidVersion):
                return "diffusers", name
        try:
            import gguf  # noqa: F401
        except Exception:
            return "diffusers", "gguf"
        return None
    raise ValueError("Unknown GGUF dependency profile")


# diffusers/quantizers/gguf/gguf_quantizer.py::validate_environment
IMAGE_MINIMUMS = {"gguf": "0.10.0", "accelerate": "0.26.0"}


def image_requirements(specs, names, constraints):
    for name, minimum in IMAGE_MINIMUMS.items():
        requirement = f"{name}>={minimum}"
        if name in names:
            # Preserve custom pins or direct references; let the solver
            # reject incompatible requests instead of overriding them.
            constraints.append(requirement)
        else:
            specs.append(requirement)


def _needs_gguf(python):
    # Probe the installed target, including the filtered ABI base. Importing
    # the provisioner's xllamacpp would select the wrong build.
    proc = subprocess.run(
        [python, "-P", "-S", "-B", "-m", "xf_adapter.gguf_dependencies"],
        stdin=subprocess.DEVNULL,
    )
    if proc.returncode == _MISSING:
        return True
    if proc.returncode:
        raise RuntimeError("Target xllamacpp capability probe failed")
    return False


def supplement_llama(uv, python, excludes, constraints, source_options, run, *,
                     final_probe_by_supervisor=False):
    if not _needs_gguf(python):
        return False
    # Never use the CUDA wheel index for Python dependencies. Keep explicit
    # package sources, offline policy, ABI exclusions and solver constraints.
    with tempfile.TemporaryDirectory() as tmp:
        command = [uv, "pip", "install", "--python", python]
        for option, items in (("--excludes", excludes), ("--constraints", constraints)):
            if items:
                path = Path(tmp, option[2:] + ".txt")
                path.write_text("".join(item + "\n" for item in items), encoding="utf-8")
                command.extend([option, str(path)])
        run([*command, *source_options, "gguf"], "uv_install")
    if not final_probe_by_supervisor and _needs_gguf(python):
        raise RuntimeError("Installed gguf does not provide the xllamacpp reader")
    return True


_MISSING = 42

if __name__ == "__main__":
    from .bootstrap_env import initialize_venv_and_abi

    initialize_venv_and_abi()
    import xllamacpp

    sys.exit(_MISSING if llama_conflict(xllamacpp) else 0)
