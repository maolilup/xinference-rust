"""Offline parity tests comparing lazy single-engine LLM registration vs full v4.2.0 registration."""

from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest


ADAPTER_PYTHON_DIR = str(Path(__file__).resolve().parents[1])
V420_BUILTIN_HYMT_JSON = (
    Path(__file__).resolve().parents[3]
    / "xinference-v4.2.0"
    / "xinference"
    / "model"
    / "llm"
    / "models"
    / "Hy-MT2-1.8B.json"
)

_PROBE_SCRIPT = r"""
import json
import os
import sys

mode = sys.argv[1]
queries = json.loads(sys.argv[2])

if os.environ.get("XF_TEST_ENABLE_LLM_HOOK") == "1":
    from xinference.engine_hooks import MODEL_TYPE_LLM, register_engine_registration_hook

    class HookMarkerEngine:
        @classmethod
        def match(cls, llm_family, llm_spec, quantization):
            return (
                llm_family.model_name == "Hy-MT2-1.8B"
                and llm_spec.model_format == "pytorch"
                and quantization == "none"
            )

        @classmethod
        def match_json(cls, llm_family, llm_spec, quantization):
            return cls.match(llm_family, llm_spec, quantization)

    def _inject_marker_engine(table):
        existing = list(table.get("Transformers", []))
        table["Transformers"] = [HookMarkerEngine, *existing]

    register_engine_registration_hook(MODEL_TYPE_LLM, _inject_marker_engine)

if mode == "lazy":
    from xf_adapter.model_engine import _ensure_builtin_registered
    for q in queries:
        _ensure_builtin_registered("LLM", model_name=q["model_name"], model_engine=q["model_engine"])
elif mode == "full":
    from xf_adapter.model_engine import _install_lazy_model_pkg_shim
    _install_lazy_model_pkg_shim()
    from xinference.model.llm import register_builtin_model
    register_builtin_model()
else:
    raise ValueError(mode)

from xinference.model.llm.llm_family import (
    BUILTIN_LLM_FAMILIES,
    LLM_ENGINES,
    check_engine_by_spec_parameters,
    match_llm,
)
from xinference.model.llm.custom import get_user_defined_llm_families

out = []
for q in queries:
    model_name = q["model_name"]
    model_engine = q["model_engine"]
    matched = match_llm(
        model_name,
        model_format=q["model_format"],
        model_size_in_billions=q["model_size"],
        quantization=q["quantization"],
    )
    assert matched is not None, f"match_llm returned None for {model_name}"
    spec = matched.model_specs[0]
    eng_cls = check_engine_by_spec_parameters(
        model_engine,
        matched.model_name,
        spec.model_format,
        spec.model_size_in_billions,
        spec.quantization,
    )
    out.append({
        "model_name": matched.model_name,
        "updated_at": getattr(matched, "updated_at", None),
        "is_builtin": getattr(matched, "is_builtin", None),
        "spec_model_id": spec.model_id,
        "spec_model_revision": spec.model_revision,
        "spec_model_format": spec.model_format,
        "spec_size": spec.model_size_in_billions,
        "spec_quantization": spec.quantization,
        "spec_model_hub": spec.model_hub,
        "engine_class": eng_cls.__name__,
        "builtin_count_for_name": sum(1 for f in BUILTIN_LLM_FAMILIES if f.model_name == model_name),
        "custom_count_for_name": sum(1 for f in get_user_defined_llm_families() if f.model_name == model_name),
        "engine_param_classes": [
            p["llm_class"].__name__ for p in LLM_ENGINES.get(model_name, {}).get(model_engine, [])
        ],
    })
print(json.dumps(out, sort_keys=True))
"""


def _run_probe(
    home: Path,
    mode: str,
    model_name: str,
    engine: str,
    fmt: str,
    size: int,
    quant: str,
    extra_env: dict[str, str] | None = None,
) -> dict:
    return _run_probes(
        home,
        mode,
        [{"model_name": model_name, "model_engine": engine, "model_format": fmt, "model_size": size, "quantization": quant}],
        extra_env=extra_env,
    )[0]


def _run_probes(
    home: Path,
    mode: str,
    queries: list[dict],
    extra_env: dict[str, str] | None = None,
) -> list[dict]:
    env = {k: v for k, v in os.environ.items() if not k.startswith("XINFERENCE_")}
    env["XINFERENCE_HOME"] = str(home)
    env["XINFERENCE_MODEL_SRC"] = "huggingface"
    env["PYTHONPATH"] = ADAPTER_PYTHON_DIR
    env["HF_HUB_OFFLINE"] = "1"
    env["TRANSFORMERS_OFFLINE"] = "1"
    if extra_env:
        env.update(extra_env)
    proc = subprocess.run(
        [sys.executable, "-c", _PROBE_SCRIPT, mode, json.dumps(queries)],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        raise AssertionError(
            f"Probe mode={mode} failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    last_line = proc.stdout.strip().splitlines()[-1]
    return json.loads(last_line)


def _load_builtin_hymt_template() -> dict:
    data = json.loads(V420_BUILTIN_HYMT_JSON.read_text(encoding="utf-8"))
    return copy.deepcopy(data[0])


def _write_downloaded_catalog(home: Path, records: list[dict]) -> None:
    target = home / "model" / "v2" / "builtin" / "llm" / "llm_models.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(records), encoding="utf-8")


class LlmLazyRegistrationParityTests(unittest.TestCase):
    def test_builtin_only_matches_full_upstream(self):
        with TemporaryDirectory() as tmp:
            home = Path(tmp) / "home"
            home.mkdir()
            lazy_res = _run_probe(home, "lazy", "Hy-MT2-1.8B", "Transformers", "pytorch", 2, "none")
            full_res = _run_probe(home, "full", "Hy-MT2-1.8B", "Transformers", "pytorch", 2, "none")
            self.assertEqual(lazy_res, full_res)
            self.assertTrue(lazy_res["is_builtin"])
            self.assertEqual(lazy_res["spec_model_id"], "tencent/Hy-MT2-1.8B")

    def test_newer_downloaded_catalog_overrides_same_name_builtin(self):
        with TemporaryDirectory() as tmp:
            home = Path(tmp) / "home"
            record = _load_builtin_hymt_template()
            record["updated_at"] = int(record["updated_at"]) + 1000
            for spec in record["model_specs"]:
                if spec["model_format"] == "pytorch" and "fp8" not in spec.get("quantizations", []):
                    spec["model_src"]["huggingface"]["model_id"] = "downloaded-mirror/Hy-MT2-1.8B-v2"
                    spec["model_src"]["huggingface"]["model_revision"] = "rev-newer-2026"
            _write_downloaded_catalog(home, [record])

            lazy_res = _run_probe(home, "lazy", "Hy-MT2-1.8B", "Transformers", "pytorch", 2, "none")
            full_res = _run_probe(home, "full", "Hy-MT2-1.8B", "Transformers", "pytorch", 2, "none")
            self.assertEqual(lazy_res, full_res)
            self.assertFalse(lazy_res["is_builtin"])
            self.assertEqual(lazy_res["spec_model_id"], "downloaded-mirror/Hy-MT2-1.8B-v2")
            self.assertEqual(lazy_res["spec_model_revision"], "rev-newer-2026")

    def test_equal_timestamp_tie_keeps_vetted_builtin(self):
        with TemporaryDirectory() as tmp:
            home = Path(tmp) / "home"
            record = _load_builtin_hymt_template()
            # Keep exact same `updated_at` as built-in, change model_id in downloaded file
            for spec in record["model_specs"]:
                if spec["model_format"] == "pytorch" and "fp8" not in spec.get("quantizations", []):
                    spec["model_src"]["huggingface"]["model_id"] = "downloaded-tie/should-not-win"
            _write_downloaded_catalog(home, [record])

            lazy_res = _run_probe(home, "lazy", "Hy-MT2-1.8B", "Transformers", "pytorch", 2, "none")
            full_res = _run_probe(home, "full", "Hy-MT2-1.8B", "Transformers", "pytorch", 2, "none")
            self.assertEqual(lazy_res, full_res)
            self.assertTrue(lazy_res["is_builtin"])
            self.assertEqual(lazy_res["spec_model_id"], "tencent/Hy-MT2-1.8B")

    def test_older_downloaded_keeps_builtin_and_custom_coexists(self):
        with TemporaryDirectory() as tmp:
            home = Path(tmp) / "home"
            record = _load_builtin_hymt_template()
            record["updated_at"] = int(record["updated_at"]) - 1000
            for spec in record["model_specs"]:
                if spec["model_format"] == "pytorch" and "fp8" not in spec.get("quantizations", []):
                    spec["model_src"]["huggingface"]["model_id"] = "stale-downloaded/should-lose"
            _write_downloaded_catalog(home, [record])

            # Register an additional custom model alongside built-in + downloaded catalogs
            custom_dir = home / "model" / "v2" / "llm"
            custom_dir.mkdir(parents=True, exist_ok=True)
            custom_payload = {
                "version": 2,
                "context_length": 4096,
                "model_name": "my-custom-pt",
                "model_lang": ["en"],
                "model_ability": ["generate"],
                "model_family": "other",
                "model_specs": [
                    {
                        "model_format": "pytorch",
                        "model_size_in_billions": 1,
                        "quantization": "none",
                        "model_id": "custom/repo-pt",
                        "model_revision": "custom-rev-1",
                        "model_hub": "huggingface",
                    }
                ],
            }
            (custom_dir / "my-custom-pt.json").write_text(json.dumps(custom_payload), encoding="utf-8")

            lazy_builtin = _run_probe(home, "lazy", "Hy-MT2-1.8B", "Transformers", "pytorch", 2, "none")
            lazy_custom = _run_probe(home, "lazy", "my-custom-pt", "Transformers", "pytorch", 1, "none")
            full_builtin, full_custom = _run_probes(
                home,
                "full",
                [
                    {"model_name": "Hy-MT2-1.8B", "model_engine": "Transformers", "model_format": "pytorch", "model_size": 2, "quantization": "none"},
                    {"model_name": "my-custom-pt", "model_engine": "Transformers", "model_format": "pytorch", "model_size": 1, "quantization": "none"},
                ],
            )
            self.assertEqual(lazy_builtin, full_builtin)
            self.assertTrue(lazy_builtin["is_builtin"])
            self.assertEqual(lazy_builtin["spec_model_id"], "tencent/Hy-MT2-1.8B")

            self.assertEqual(lazy_custom, full_custom)
            self.assertEqual(lazy_custom["spec_model_id"], "custom/repo-pt")
            self.assertEqual(lazy_custom["custom_count_for_name"], 1)

    def test_engine_registration_hook_falls_back_to_full_upstream(self):
        with TemporaryDirectory() as tmp:
            home = Path(tmp) / "home"
            home.mkdir()
            hook_env = {"XF_TEST_ENABLE_LLM_HOOK": "1"}
            lazy_res = _run_probe(
                home, "lazy", "Hy-MT2-1.8B", "Transformers", "pytorch", 2, "none", extra_env=hook_env
            )
            full_res = _run_probe(
                home, "full", "Hy-MT2-1.8B", "Transformers", "pytorch", 2, "none", extra_env=hook_env
            )
            self.assertEqual(lazy_res, full_res)
            self.assertEqual(lazy_res["engine_class"], "HookMarkerEngine")
            self.assertIn("HookMarkerEngine", lazy_res["engine_param_classes"])


if __name__ == "__main__":
    unittest.main()
