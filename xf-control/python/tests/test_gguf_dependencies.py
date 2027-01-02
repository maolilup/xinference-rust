import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from xf_adapter import gguf_dependencies as dep


class GGUFDependencyTests(unittest.TestCase):
    def test_native_fit_does_not_require_parser(self):
        with patch.dict(sys.modules, gguf=None):
            self.assertIsNone(dep.llama_conflict(SimpleNamespace()))

    def test_legacy_requires_real_reader_not_just_distribution(self):
        backend = SimpleNamespace(estimate_gpu_layers=object())
        for module in (None, SimpleNamespace(), SimpleNamespace(GGUFReader=object())):
            with patch.dict(sys.modules, gguf=module):
                self.assertEqual(dep.llama_conflict(backend), "gguf")
        with patch.dict(sys.modules, gguf=SimpleNamespace(GGUFReader=int, GGUFValueType=str)):
            self.assertIsNone(dep.llama_conflict(backend))

    def test_broken_backend_is_not_reported_as_gguf(self):
        with patch.dict(sys.modules, xllamacpp=None):
            self.assertEqual(dep.conflict("llama"), ("llama.cpp", "xllamacpp"))

    def test_index_separation_and_reprobe(self):
        calls = []

        def run(cmd, operation):
            self.assertEqual(operation, "uv_install")
            self.assertEqual(cmd[-1], "gguf")
            self.assertNotIn("--no-deps", cmd)
            self.assertIn("https://example.invalid/simple", cmd)
            self.assertIn("torch", Path(cmd[cmd.index("--excludes") + 1]).read_text())
            self.assertIn("numpy", Path(cmd[cmd.index("--constraints") + 1]).read_text())
            calls.append(operation)

        with patch.object(dep, "_needs_gguf", side_effect=[True, False, False]):
            args = ("uv", "python", ["torch"], ["numpy==2"], ["--index-url", "https://example.invalid/simple"], run)
            self.assertTrue(dep.supplement_llama(*args))
            self.assertFalse(dep.supplement_llama(*args))
        self.assertEqual(len(calls), 1)

    def test_failed_install_never_returns_ready(self):
        with patch.object(dep, "_needs_gguf", return_value=True), self.assertRaises(RuntimeError):
            dep.supplement_llama("uv", "py", [], [], [], lambda *a: None)

    def test_diffusers_gguf_version_and_explicit_pin(self):
        specs, constraints = ["gguf==0.9"], []
        dep.image_requirements(specs, {"gguf"}, constraints)
        self.assertEqual(specs, ["gguf==0.9", "accelerate>=0.26.0"])
        self.assertEqual(constraints, ["gguf>=0.10.0"])
        with patch.object(dep.metadata, "version", side_effect=["0.15.0", "0.23.0"]):
            self.assertEqual(dep.conflict("diffusers"), ("diffusers", "accelerate"))
