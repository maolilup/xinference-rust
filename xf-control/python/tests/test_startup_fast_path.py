"""Focused regressions for worker registry lookup and HELLO provenance."""

import json
from importlib.util import module_from_spec
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from xf_adapter.llm_lazy_registry import _load_matching_builtin_families
from xf_adapter.module_probe import find_module_spec, package_provenance
from xf_adapter.registry_imports import install_lazy_registry_lookup
from xf_adapter.worker_type_imports import _WorkerTypesFinder


class RegistryImportTests(unittest.TestCase):
    def test_registry_imports_only_target_and_retains_existing_instance(self):
        existing = object()

        class RegistryManager:
            _instances = {"audio": existing, "pre_registered": existing}

        custom = ModuleType("xinference.model.custom")
        custom.RegistryManager = RegistryManager
        llm_registry = object()
        registry_class = Mock(return_value=llm_registry)
        with (
            patch.dict(sys.modules, {custom.__name__: custom}),
            patch(
                "xf_adapter.registry_imports.import_module",
                return_value=SimpleNamespace(LLMModelRegistry=registry_class),
            ) as import_target,
        ):
            install_lazy_registry_lookup()
            self.assertIs(RegistryManager.get_registry("audio"), existing)
            self.assertIs(RegistryManager.get_registry("pre_registered"), existing)
            self.assertIs(RegistryManager.get_registry("llm"), llm_registry)
            self.assertIs(RegistryManager.get_registry("llm"), llm_registry)
            with self.assertRaisesRegex(ValueError, "Unknown model type: invalid"):
                RegistryManager.get_registry("invalid")
        import_target.assert_called_once_with("xinference.model.llm.custom")
        registry_class.assert_called_once_with()


class BuiltinLookupTests(unittest.TestCase):
    def _load(self, root, name):
        return _load_matching_builtin_families(
            SimpleNamespace(__file__=str(root / "__init__.py")),
            name,
            llm_family_cls=SimpleNamespace(parse_obj=lambda obj: SimpleNamespace(**obj)),
            flatten_quantizations=lambda spec: [spec],
            family_identity_key=lambda family: family.model_name,
        )

    def test_matching_file_skips_directory_scan(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            models = root / "models"
            models.mkdir()
            (models / "target.json").write_text(json.dumps([{"model_name": "target"}]), encoding="utf-8")
            with patch("xf_adapter.llm_lazy_registry.os.listdir", side_effect=AssertionError("unexpected scan")):
                self.assertTrue(self._load(root, "target")[0].is_builtin)

    def test_missing_or_nonmatching_file_falls_back_to_scan(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            models = root / "models"
            models.mkdir()
            (models / "combined.json").write_text(json.dumps([{"model_name": "target"}]), encoding="utf-8")
            self.assertEqual(self._load(root, "target")[0].model_name, "target")
            (models / "target.json").write_text(json.dumps([{"model_name": "different"}]), encoding="utf-8")
            self.assertEqual(self._load(root, "target")[0].model_name, "target")

    def test_request_name_cannot_open_file_outside_catalog(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "models").mkdir()
            (root / "target.json").write_text(json.dumps([{"model_name": "../target"}]), encoding="utf-8")
            self.assertEqual(self._load(root, "../target"), [])


class ModuleProbeTests(unittest.TestCase):
    PACKAGE = "xf_probe_test_package"

    def tearDown(self):
        sys.modules.pop(self.PACKAGE, None)

    def _package(self, root, *, version=None):
        package = root / self.PACKAGE
        package.mkdir()
        (package / "child.py").write_text("raise AssertionError('child imported')\n", encoding="utf-8")
        init = package / "__init__.py"
        init.write_text(
            "raise AssertionError('package imported')\n" if version is None else f"__version__ = {version!r}\n",
            encoding="utf-8",
        )
        return init

    def _distribution(self, root, version):
        dist = root / f"{self.PACKAGE}-{version}.dist-info"
        dist.mkdir()
        (dist / "METADATA").write_text(f"Name: {self.PACKAGE}\nVersion: {version}\n", encoding="utf-8")

    def test_wheel_and_nested_origins_without_importing_modules(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            init = self._package(root)
            self._distribution(root, "1.2.3")
            with patch.object(sys, "path", [str(root), *sys.path]):
                self.assertEqual(package_provenance(self.PACKAGE, verify_import=False), (str(init), "1.2.3"))
                spec = find_module_spec(f"{self.PACKAGE}.child")
                self.assertEqual(spec.origin, str(init.with_name("child.py")))
                self.assertNotIn(self.PACKAGE, sys.modules)
                self.assertNotIn(f"{self.PACKAGE}.child", sys.modules)

    def test_shadowed_source_does_not_borrow_distribution_version(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            shadow = root / "shadow"
            shadow.mkdir()
            init = self._package(shadow, version="0.9.0")
            self._distribution(root, "1.2.3")
            with patch.object(sys, "path", [str(shadow), str(root), *sys.path]):
                self.assertEqual(package_provenance(self.PACKAGE, verify_import=False), (str(init), "0.9.0"))

    def test_explicit_selfcheck_reads_actual_imported_version(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            init = self._package(root, version="0.9.0")
            self._distribution(root, "1.2.3")
            with patch.object(sys, "path", [str(root), *sys.path]):
                self.assertEqual(package_provenance(self.PACKAGE, verify_import=True), (str(init), "0.9.0"))
                self.assertIn(self.PACKAGE, sys.modules)


class WorkerTypesImportTests(unittest.TestCase):
    def test_only_initialization_uses_the_optional_sdk_fallback(self):
        sdk = ModuleType("anthropic")
        sdk.__path__ = []
        with TemporaryDirectory() as directory, patch.dict(sys.modules, {"anthropic": sdk}):
            source = Path(directory) / "types.py"
            source.write_text(
                "try:\n"
                "    from anthropic.types import Usage\n"
                "except ImportError:\n"
                "    Usage = None\n"
                "def load_usage():\n"
                "    from anthropic.types import Usage\n"
                "    return Usage\n",
                encoding="utf-8",
            )
            finder = _WorkerTypesFinder()
            self.assertIsNone(finder.find_spec("anthropic.types", [directory]))
            spec = finder.find_spec("xinference.types", [directory])
            module = module_from_spec(spec)
            spec.loader.exec_module(module)
            self.assertIsNone(module.Usage)

            sdk_types = ModuleType("anthropic.types")
            sdk_types.Usage = object()
            with patch.dict(sys.modules, {"anthropic.types": sdk_types}):
                self.assertIs(module.load_usage(), sdk_types.Usage)
                self.assertIsNone(finder.find_spec("xinference.types", [directory]))


if __name__ == "__main__":
    unittest.main()
