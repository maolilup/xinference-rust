"""Offline targeted tests for format-specific install plans and reuse probes."""
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from xf_adapter import dependency_plan, gguf_dependencies, venv_provisioner, vllm_gguf


class OptionalBackendTests(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.paths = [str(self.root)]

    def dist(self, name, version, requires=""):
        info = self.root / f"{name.replace('-', '_')}-{version}.dist-info"
        info.mkdir()
        (info / "METADATA").write_text(
            f"Metadata-Version: 2.1\nName: {name}\nVersion: {version}\n{requires}\n"
        )
        return info

    def test_vllm_built_in_parser_follows_wheel_metadata(self):
        self.dist("vllm", "0.11.2", "Requires-Dist: gguf>=0.13.0")
        native = self.root / vllm_gguf._NATIVE
        native.parent.mkdir(parents=True)
        native.touch()
        self.dist("gguf", "0.12.0")
        self.assertEqual(vllm_gguf.missing_specs(self.paths), ["gguf>=0.13.0"])

    def test_vllm_plugin_needs_entry_point_and_parser(self):
        self.dist("vllm", "1.2.3")
        self.assertEqual(vllm_gguf.missing_specs(self.paths), [
            "vllm==1.2.3", "vllm-gguf-plugin"
        ])
        info = self.dist("vllm-gguf-plugin", "0.0.5", "Requires-Dist: gguf>=0.17.0")
        with self.assertRaises(RuntimeError):
            vllm_gguf.missing_specs(self.paths)
        (info / "entry_points.txt").write_text(
            "[vllm.general_plugins]\ngguf = vllm_gguf_plugin:register\n"
        )
        self.assertEqual(vllm_gguf.missing_specs(self.paths), ["gguf>=0.17.0"])
        self.dist("gguf", "0.19.0")
        self.assertEqual(vllm_gguf.missing_specs(self.paths), [])
        with patch.object(vllm_gguf.sys, "path", self.paths):
            with patch.dict(sys.modules, gguf=None):
                self.assertEqual(gguf_dependencies.conflict("vllm"), ("vllm", "gguf"))
            with patch.dict(sys.modules, gguf=SimpleNamespace(GGUFReader=int, GGMLQuantizationType=str)):
                self.assertIsNone(gguf_dependencies.conflict("vllm"))

    def test_plain_model_cannot_replay_plugin_lock(self):
        data = dict(plan_root=str(self.root), model_type="LLM", model_engine="vllm",
                    base_python=sys.executable, uv_bin=sys.executable)
        args = (["vllm"], [], [], [])
        with patch.dict(os.environ, USERPROFILE=str(self.root), HOME=str(self.root), clear=True):
            plain = dependency_plan.fingerprint(data, *args)
            plugin = dependency_plan.fingerprint(dict(data, gguf_profile="vllm"), *args)
        self.assertTrue(plain and plugin)
        self.assertNotEqual(plain, plugin)

    def test_uv_plugin_solve_keeps_selected_engine_and_index(self):
        from tests.test_dependency_plan import wheel

        for name in ("vllm", "gguf", "vllm_gguf_plugin"):
            wheel(self.root, name, "Requires-Dist: gguf\n" if name.endswith("plugin") else "")
        options = ["--find-links", self.root.as_uri()]
        target = self.root / "target"
        with patch.dict(os.environ, UV_CACHE_DIR=str(self.root / "cache"),
                        UV_NO_INDEX="1", UV_OFFLINE="1", UV_NO_CONFIG="1"), patch.object(
            venv_provisioner, "_resolve_packages_from_v420",
            return_value=(["vllm>=1"], ["torch", "torchvision"], [], options)
        ):
            result = venv_provisioner._provision(dict(
                target_dir=str(target), base_python=sys.executable, gguf_profile="vllm"
            ))
        self.assertIn("vllm==1.0", result["installed_specs"])
        self.assertIn("vllm-gguf-plugin", result["installed_specs"])
        self.assertTrue(list(target.rglob("gguf-1.0.dist-info")))
