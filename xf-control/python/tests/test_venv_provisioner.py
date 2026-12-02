import contextlib
import io
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from xf_adapter import venv_provisioner


class VenvProvisionerTests(unittest.TestCase):
    def setUp(self):
        versions = {"torch": "2.14.1+cu130", "numpy": "2.5.5"}
        self.enterContext(patch.object(venv_provisioner, "_abi_pkg_version", versions.get))
        self.enterContext(patch.object(venv_provisioner, "_resolve_model_family", return_value=None))
        self.enterContext(patch.dict(venv_provisioner.os.environ))
        for name in tuple(venv_provisioner.os.environ):
            if name.startswith("UV_"):
                del venv_provisioner.os.environ[name]
        self.payload = {"model_type": "embedding", "model_engine": "sentence_transformers"}

    def test_cuda_backend_keeps_numpy_on_normal_index(self):
        _, excludes, constraints, options = venv_provisioner._resolve_packages_from_v420(self.payload)
        self.assertEqual(excludes, ["torch", "torchvision"])
        self.assertIn("numpy==2.5.5", constraints)
        self.assertEqual(options, ["--index-strategy", "first-index", "--torch-backend", "cu130"])

    def test_explicit_package_source_remains_authoritative(self):
        self.payload["index_url"] = "https://packages.example.invalid/simple"
        _, _, _, options = venv_provisioner._resolve_packages_from_v420(self.payload)
        self.assertEqual(options, [
            "--default-index", self.payload["index_url"], "--index-strategy", "first-index",
        ])

    def test_uv_failure_reports_only_stage_class_and_exit_code(self):
        diagnostic = io.StringIO()
        with contextlib.redirect_stderr(diagnostic), self.assertRaisesRegex(RuntimeError, r"uv_install.*17"):
            venv_provisioner._run_uv(
                [sys.executable, "-B", "-c", "import sys; sys.exit(17)"], "uv_install",
            )
        self.assertEqual(diagnostic.getvalue().splitlines(), [
            "XF_DIAGNOSTIC_V1 uv_install started none -",
            "XF_DIAGNOSTIC_V1 uv_install failed uv_exit 17",
        ])

    def test_flux_default_engine_keeps_the_diffusers_requirement(self):
        from xinference.model.image.engine_family import IMAGE_ENGINES

        family = SimpleNamespace(virtualenv=SimpleNamespace(packages=[
            'diffusers>=0.42.0 ; #engine# == "diffusers"',
            'sglang ; #engine# == "sglang"',
        ]))
        with (
            patch.dict(IMAGE_ENGINES, {"flux-3-image-klein": {"diffusers": {}}}),
            patch.object(venv_provisioner, "_resolve_model_family", return_value=family),
        ):
            packages, _, _, _ = venv_provisioner._resolve_packages_from_v420({
                "model_type": "image", "model_name": "flux-3-image-klein",
            })

        self.assertIn("diffusers>=0.42.0", packages)
        self.assertNotIn("sglang", packages)

    def test_image_package_selection_respects_explicit_engines_and_ocr_gguf(self):
        from xinference.model.image.engine_family import IMAGE_ENGINES
        from xinference.model.image.ocr.ocr_family import OCR_ENGINES

        family = SimpleNamespace(virtualenv=SimpleNamespace(packages=[
            'diffusers ; #engine# == "diffusers"',
            'example-gpu-runtime ; #engine# == "vLLM"',
            'example-ocr-runtime ; #engine# == "llama.cpp"',
        ]))
        with (
            patch.dict(IMAGE_ENGINES, {"image-fixture": {"diffusers": {}, "vLLM": {}}}),
            patch.dict(OCR_ENGINES, {"ocr-fixture": {"transformers": {}, "llama.cpp": {}}}),
            patch.object(venv_provisioner, "_resolve_model_family", return_value=family),
        ):
            packages, _, _, _ = venv_provisioner._resolve_packages_from_v420({
                "model_type": "image", "model_name": "image-fixture", "model_engine": "vllm",
            })
            self.assertIn("example-gpu-runtime", packages)
            self.assertNotIn("diffusers", packages)
            packages, _, _, _ = venv_provisioner._resolve_packages_from_v420({
                "model_type": "image", "model_name": "ocr-fixture", "gguf_model_path": "weights.gguf",
            })
            self.assertIn("example-ocr-runtime", packages)
