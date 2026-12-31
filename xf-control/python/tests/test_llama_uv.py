"""Real offline uv with two same-version synthetic wheels. No hardware required."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

from xf_adapter import llama_cuda, venv_provisioner as provisioner


def index(root: Path, backend: str) -> str:
    package = root / "xllamacpp"
    package.mkdir(parents=True)
    wheel = package / "xllamacpp-1.0-py3-none-any.whl"
    dist = "xllamacpp-1.0.dist-info"
    with zipfile.ZipFile(wheel, "w") as archive:
        archive.writestr(f"{dist}/METADATA", "Metadata-Version: 2.1\nName: xllamacpp\nVersion: 1.0\n")
        archive.writestr(f"{dist}/WHEEL", "Wheel-Version: 1.0\nRoot-Is-Purelib: true\nTag: py3-none-any\n")
        archive.writestr("xllamacpp.py", (
            "class ggml_backend_dev_type:\n    GGML_BACKEND_DEVICE_TYPE_GPU = 1\n"
            f"def get_device_info(): return [dict(type={int(backend == 'CUDA0')}, name={backend!r})]\n"
        ))
        archive.writestr(f"{dist}/RECORD", "".join(
            f"{name},,\n" for name in [*archive.namelist(), f"{dist}/RECORD"]
        ))
    (package / "index.html").write_text(f'<a href="{wheel.name}">{wheel.name}</a>', encoding="utf8")
    return root.as_uri()


@unittest.skipUnless(shutil.which("uv"), "requires uv")
class OfflineWheelTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory())).resolve()
        self.cpu = index(self.root / "cpu", "CPU")
        self.gpu = index(self.root / "gpu", "CUDA0")
        self.enterContext(patch.dict(os.environ, UV_CACHE_DIR=str(self.root / "cache"),
                                     UV_OFFLINE="1", UV_INDEX_URL=self.cpu,
                                     UV_PYTHON_DOWNLOADS="never"))
        self.enterContext(patch.object(provisioner, "_resolve_packages_from_v420",
                                       return_value=(["xllamacpp==1.0"], [], [], [])))

    def provision(self, name, channel=None):
        # Stub only the plan and hardware-dependent selection. Both uv operations
        # and subsequent imports execute in separate processes.
        with patch.object(llama_cuda, "exclusive_index", return_value=channel):
            return provisioner._provision(dict(target_dir=str(self.root / name),
                base_python=sys.executable, llama_cuda_devices="0" if channel else None))

    def probe(self, result):
        env = dict(os.environ, PYTHONPATH=str(Path(provisioner.__file__).resolve().parents[1]))
        raw = subprocess.check_output([result["venv_python"], "-B", "-P", "-m",
            "xf_adapter.venv_dependency_probe", "--llama-cuda"], env=env)
        return json.loads(raw)["compatible"]

    def test_same_version_isolation(self):
        cpu = self.provision("original")
        self.assertFalse(self.probe(cpu))
        self.assertTrue(self.probe(self.provision("replacement", self.gpu)))
        self.assertFalse(self.probe(cpu))

    def test_missing_gpu_wheel_does_not_fallback_or_leave_partial_venv(self):
        empty = self.root / "empty"
        empty.mkdir()
        with self.assertRaisesRegex(RuntimeError, "uv_cuda_install failed"):
            self.provision("replacement", empty.as_uri())
        self.assertFalse((self.root / "replacement").exists())

    def test_explicit_cpu_directory_is_never_overwritten(self):
        self.provision("original")
        with self.assertRaisesRegex(RuntimeError, "non-empty"):
            self.provision("original", self.gpu)
