"""Real uv, synthetic wheels, no network or pre-existing model environments."""
import base64
import hashlib
import json
import os
import shutil
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from xf_adapter import dependency_plan as plan
from xf_adapter import venv_provisioner as vp


def wheel(root, name, requires=""):
    info = f"{name}-1.0.dist-info"
    files = {
        f"{name}.py": b"#" * 70000,
        f"{info}/METADATA": (
            f"Metadata-Version: 2.1\nName: {name}\nVersion: 1.0\n{requires}\n"
        ).encode(),
        f"{info}/WHEEL": b"Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n",
    }
    with zipfile.ZipFile(root / f"{name}-1.0-py3-none-any.whl", "w") as archive:
        rows = []
        for filename, data in files.items():
            archive.writestr(filename, data)
            digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).decode().rstrip("=")
            rows.append(f"{filename},sha256={digest},{len(data)}")
        archive.writestr(f"{info}/RECORD", "\n".join([*rows, f"{info}/RECORD,,", ""]))


class PlanTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.home = Path(tmp.name)
        self.root = self.home / "models"
        self.index = self.home / "wheels"
        self.index.mkdir()
        wheel(self.index, "xfchild")
        wheel(self.index, "xfparent", "Requires-Dist: xfchild>=1\n")
        patcher = patch.dict(os.environ, {
            "UV_CACHE_DIR": str(self.home / "cache"), "UV_NO_INDEX": "1",
            "UV_OFFLINE": "1", "UV_NO_CONFIG": "1", "UV_LINK_MODE": "hardlink",
            "XF_ABI_SITE_PACKAGES": str(self.home / "abi"),
        })
        patcher.start()
        self.addCleanup(patcher.stop)
        self.payload = dict(plan_root=str(self.root), model_type="LLM", model_engine="mock",
                            base_python=sys.executable)
        self.spec = (["xfparent>=1"], ["torch", "torchvision"], [],
                     ["--find-links", self.index.as_uri()])
        self.assertTrue(shutil.which("uv"))

    def create(self, name, fail=False):
        path = self.root / name / "mock" / "3.12"
        calls = []
        run = vp._run_uv

        def recording(cmd, operation, **kwargs):
            calls.append(operation)
            if operation == "uv_replay":
                self.assertIn("--offline", cmd)
                self.assertIn("--no-deps", cmd)
                self.assertIn("xfchild==1.0", cmd)
                if fail:
                    (path / "partial").touch()
                    raise RuntimeError("cache miss")
            run(cmd, operation, **kwargs)

        with patch.object(vp, "_resolve_packages_from_v420", return_value=self.spec), \
             patch.object(vp, "_run_uv", side_effect=recording):
            vp._provision(dict(self.payload, model_name=name, target_dir=str(path)))
        return path, calls

    def test_real_uv_reuses_transitives_but_keeps_independent_venvs(self):
        first, _ = self.create("first")
        second, calls = self.create("second")
        self.assertEqual(calls, ["uv_venv", "uv_replay"])
        receipt = json.loads((second / plan.PLAN_FILE).read_text())
        self.assertTrue(receipt["reused"])
        self.assertGreaterEqual(receipt["linked_package_bytes"], 140000)
        self.assertTrue(next(first.rglob("xfchild.py")).samefile(next(second.rglob("xfchild.py"))))
        shutil.rmtree(first)
        self.assertTrue(next(second.rglob("xfchild.py")).is_file())

    def test_skip_installing_broken_and_corrupt(self):
        first, _ = self.create("first")
        key = plan.fingerprint(self.payload, *self.spec)
        marker = first.with_name(".3.12.xf-installing")
        marker.touch()
        self.assertIsNone(plan.find_plan(self.root, "", key))
        marker.unlink()
        self.assertTrue(plan.find_plan(self.root, "", key))
        (first / plan.PLAN_FILE).write_text("{")
        self.assertIsNone(plan.find_plan(self.root, "", key))

    def test_clean_fallback_on_offline_failure(self):
        self.create("first")
        path, calls = self.create("retry", fail=True)
        self.assertEqual(calls, ["uv_venv", "uv_replay", "uv_venv", "uv_install"])
        self.assertFalse((path / "partial").exists())
        self.assertFalse(json.loads((path / plan.PLAN_FILE).read_text())["reused"])

    def test_copy_and_server_forced_refresh(self):
        with patch.dict(os.environ, {"UV_LINK_MODE": "copy"}):
            first, _ = self.create("first")
            second, calls = self.create("second")
            self.assertIn("uv_replay", calls)
            self.assertEqual(json.loads((second / plan.PLAN_FILE).read_text())["linked_package_bytes"], 0)
            self.assertFalse(next(first.rglob("xfchild.py")).samefile(next(second.rglob("xfchild.py"))))
            with patch.dict(os.environ, {"XF_SKIP_PLAN_REPLAY": "1"}):
                _, calls = self.create("third")
                self.assertEqual(calls, ["uv_venv", "uv_install"])

    def test_pin_identity_changes_trigger_fresh_install(self):
        path, _ = self.create("first")
        file = path / plan.PLAN_FILE
        data = json.loads(file.read_text())
        data["pins"]["xfchild==1.0"] = "different-record"
        data["checksum"] = plan._hash([data["key"], data["pins"]])
        file.write_text(json.dumps(data))
        _, calls = self.create("second")
        self.assertEqual(calls, ["uv_venv", "uv_replay", "uv_venv", "uv_install"])

    def test_invalidation_and_bypass(self):
        key = plan.fingerprint(self.payload, *self.spec)
        self.assertTrue(key)
        for field, value in (("model_engine", "other"), ("model_type", "image")):
            self.assertNotEqual(key, plan.fingerprint({**self.payload, field: value}, *self.spec))
        for i in range(4):
            args = list(self.spec)
            args[i] = [*args[i], "another"]
            self.assertNotEqual(key, plan.fingerprint(self.payload, *args))
        with patch.dict(os.environ, {"UV_INDEX_URL": "https://other.invalid/simple"}):
            self.assertNotEqual(key, plan.fingerprint(self.payload, *self.spec))
        self.assertIsNone(plan.fingerprint(self.payload, ["git+https://example.invalid/pkg"], [], [], []))
        self.assertIsNone(plan.fingerprint(self.payload, ["pkg"], [], [], ["--no-build-isolation"]))
