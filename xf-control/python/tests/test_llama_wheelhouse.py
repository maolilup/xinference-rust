"""Only inspect wheel metadata. Never execute the synthetic fixtures."""

import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import Mock, patch

from packaging.tags import Tag

from xf_adapter import llama_cuda


class CudaWheelhouseTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch("packaging.tags.sys_tags", return_value=[Tag("cp310", "abi3", "win_amd64")]))
        self.spec = ["xllamacpp>=1"]
        self.index = "https://example.invalid/cu132"

    def wheel(self, version, cuda="13.2", platform="win_amd64"):
        path = self.root / f"xllamacpp-{version}-cp310-abi3-{platform}.whl"
        with zipfile.ZipFile(path, "w") as z:
            if cuda:
                z.writestr(f"xllamacpp-{version}.dist-info/DELVEWHEEL", f"CUDA/v{cuda}/bin")
                z.writestr(f"xllamacpp.libs/cublas64_{cuda.split('.')[0]}-abc.dll", b"")
        return path

    def select(self):
        return llama_cuda.local_cuda_wheel(self.root, self.index, self.spec)

    def test_local_wheel_precedes_network_and_honors_version(self):
        old = self.wheel("1.1")
        latest = self.wheel("2.0")
        self.assertEqual(self.select(), latest)
        self.spec.append("xllamacpp<2")
        self.assertEqual(self.select(), old)
        run = Mock()
        llama_cuda.install_gpu_wheel("uv", "python", self.index, self.spec, run,
                                     fresh=True, wheel_dir=self.root)
        cmd, stage = run.call_args.args
        self.assertEqual(stage, "uv_cuda_local")
        self.assertEqual(cmd[-1], str(old.resolve()))
        self.assertIn("--offline", cmd)
        self.assertIn("--no-index", cmd)
        self.assertNotIn(self.index, cmd)

    def test_unusable_wheels_leave_gpu_index_intact(self):
        self.wheel("1.0", cuda=None)
        self.wheel("1.1", cuda="12.8")
        self.wheel("1.2", platform="win_arm64")
        self.wheel("1.3").write_bytes(b"incomplete")
        self.assertIsNone(self.select())
        run = Mock()
        llama_cuda.install_gpu_wheel("uv", "python", self.index, self.spec, run,
                                     fresh=True, wheel_dir=self.root)
        cmd, stage = run.call_args.args
        self.assertEqual(stage, "uv_cuda_install")
        self.assertIn(self.index, cmd)

    def test_direct_reference_is_not_replaced(self):
        self.wheel("1.0")
        self.spec = ["xllamacpp @ https://example.invalid/custom.whl"]
        self.assertIsNone(self.select())
