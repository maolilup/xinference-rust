"""Targeted tests using a 4.3 runtime and disposable catalog overlays."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import xinference
from xf_adapter import venv_provisioner as planner


@unittest.skipUnless(xinference.__version__ == "4.3.0", "4.3 catalog API")
class PlanCatalogTests(unittest.TestCase):
    def setUp(self):
        from xinference import constants
        from xinference.core.utils import filter_virtualenv_packages_by_markers

        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(constants, "XINFERENCE_MODEL_DIR", str(self.root)))
        self.filter = filter_virtualenv_packages_by_markers
        self.payload = dict(model_name="Hy-MT2-1.8B", model_type="LLM",
                            model_engine="llama.cpp", model_format="ggufv2")

    def eligible(self):
        return planner.can_use_engine_defaults(self.payload, "13.0", self.filter)

    def test_default_plan_keeps_user_requirements(self):
        self.assertTrue(self.eligible())
        with patch.object(planner, "_resolve_model_family", side_effect=AssertionError):
            specs, excludes, _, _ = planner._resolve_packages_from_v420(
                dict(self.payload, extra_packages=["example-addon==1.2"])
            )
        self.assertIn("example-addon==1.2", specs)
        self.assertTrue(any(s.startswith("xllamacpp") for s in specs))
        self.assertIn("torch", excludes)

    def write(self, kind, value):
        path = self.root / "v2" / kind / "llm" / "llm_models.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value), encoding="utf-8")

    def test_downloaded_pin_forces_authoritative_resolution(self):
        self.write("builtin", [dict(model_name=self.payload["model_name"],
                                    virtualenv=dict(packages=["xllamacpp==1"]))])
        self.assertFalse(self.eligible())

    def test_github_override_and_invalid_catalog(self):
        entry = dict(model_name=self.payload["model_name"],
                     virtualenv=dict(packages=["#llama_cpp_dependencies#"],
                                     index_strategy="unsafe-best-match"))
        for complete in (False, True):
            self.write("github", dict(complete=complete, models=[entry]))
            self.assertFalse(self.eligible())
        self.write("github", [])
        self.assertFalse(self.eligible())

    def test_custom_and_registration_hook_fall_back(self):
        from xinference import engine_hooks
        with patch.dict(engine_hooks._ENGINE_REGISTRATION_HOOKS, {"LLM": [object()]}):
            self.assertFalse(self.eligible())
        for directory in (self.root / "llm", self.root / "v2" / "llm"):
            directory.mkdir(parents=True)
            file = directory / "custom.json"
            file.write_text("{}")
            self.assertFalse(self.eligible())
            file.unlink()

    def test_custom_name_comes_from_content_not_filename(self):
        for folder in (self.root / "llm", self.root / "v2" / "llm"):
            folder.mkdir(parents=True, exist_ok=True)
            card = folder / "different-filename.json"
            card.write_text(json.dumps({"model_name": "unrelated"}), encoding="utf-8")
            self.assertTrue(self.eligible())
            card.write_text(json.dumps({"model_name": self.payload["model_name"]}),
                            encoding="utf-8")
            self.assertFalse(self.eligible())
            card.unlink()

    def test_migrated_filename_takes_precedence(self):
        legacy = self.root / "llm"
        current = self.root / "v2" / "llm"
        legacy.mkdir()
        current.mkdir(parents=True)
        (legacy / "same.json").write_text(json.dumps(self.payload), encoding="utf-8")
        (current / "same.json").write_text('{"model_name":"other"}', encoding="utf-8")
        self.assertTrue(self.eligible())

    def test_unreadable_or_ambiguous_custom_card_falls_back(self):
        folder = self.root / "v2" / "llm"
        folder.mkdir(parents=True)
        card = folder / "broken.json"
        for content in (b"{", b"[]", b'{"model_name": 1}', b'{"model_name": " "}', b"\xff"):
            with self.subTest(content=content):
                card.write_bytes(content)
                self.assertFalse(self.eligible())
        with patch.object(Path, "read_text", side_effect=PermissionError):
            self.assertFalse(self.eligible())

    def test_unknown_other_engine_and_legacy(self):
        with patch.object(xinference, "__version__", "4.2.0"):
            self.assertFalse(self.eligible())
        for override in (dict(model_name="missing-test-model"),
                         dict(model_engine="Transformers"), dict(model_type="audio")):
            with patch.dict(self.payload, override):
                self.assertFalse(self.eligible())
