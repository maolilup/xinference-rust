"""Prove an LLM plan is engine-only without importing inference backends."""

import json
from pathlib import Path


def _uses_default(settings, engine, cuda_version, filter_markers):
    if settings is None:
        return True
    # Even identical packages can use different indexes or build options.
    if not isinstance(settings, dict) or set(settings) != {"packages"}:
        return False
    packages = settings["packages"]
    if not isinstance(packages, list) or not all(isinstance(s, str) for s in packages):
        return False
    if not packages:
        return True
    return filter_markers(packages, engine, cuda_version) == [engine_placeholder(engine)]


def engine_placeholder(engine):
    return f"#{engine.lower().replace('-', '_').replace('.', '_')}_dependencies#"


def _candidates(root, bundled):
    from xinference._model_catalog import load_model_catalog
    from xinference.core.model_catalog import github_catalog_path, read_github_catalog

    # Inspect a superset instead of reimplementing timestamp/tie/complete rules.
    # Any conflicting candidate forces the authoritative upstream match.
    yield from load_model_catalog(bundled)
    downloaded = root / "v2" / "builtin" / "llm" / "llm_models.json"
    if downloaded.exists():
        yield from load_model_catalog(downloaded)
    _, github = read_github_catalog(github_catalog_path("llm"))
    yield from github


def _custom_conflict(root, name):
    """Match upstream v1 migration precedence and v2 registration by content."""
    current = root / "v2" / "llm"
    for folder in (current, root / "llm"):
        try:
            entries = list(folder.iterdir())
        except FileNotFoundError:
            continue
        for entry in entries:
            # Upstream skips v1 files already migrated under the same filename.
            if folder != current and (current / entry.name).exists():
                continue
            if entry.is_symlink() or not entry.is_file():
                return True
            record = json.loads(entry.read_text(encoding="utf-8"))
            registered = record.get("model_name") if isinstance(record, dict) else None
            if not isinstance(registered, str) or not registered.strip() or registered == name:
                return True
    return False


def can_use_engine_defaults(payload, cuda_version, filter_markers):
    """Only for dependency planning. Loading still validates the actual model."""
    engine = payload.get("model_engine")
    name = payload.get("model_name")
    if payload.get("model_type") != "LLM" or not engine or not name:
        return False
    import xinference

    if xinference.__version__ != "4.3.0":
        return False
    from xinference.constants import XINFERENCE_MODEL_DIR
    from xinference.engine_hooks import MODEL_TYPE_LLM, _ENGINE_REGISTRATION_HOOKS

    if _ENGINE_REGISTRATION_HOOKS.get(MODEL_TYPE_LLM):
        return False
    root = Path(XINFERENCE_MODEL_DIR)
    bundled = Path(xinference.__file__).parent / "model" / "llm" / "models"
    try:
        if _custom_conflict(root, name):
            return False
        found = False
        for record in _candidates(root, bundled):
            if record["model_name"] != name:
                continue
            found = True
            if not _uses_default(record["virtualenv"], engine, cuda_version, filter_markers):
                return False
        return found
    except (OSError, ValueError, KeyError, TypeError, ImportError, RecursionError):
        return False
