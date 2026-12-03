"""Compare the worker's targeted route with v4.2.0's full embedding registry."""

import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch


class EmbeddingRegistrationParityTests(unittest.TestCase):
    def test_bundled_spec_and_adapter_match_full_registration(self):
        with TemporaryDirectory() as directory:
            result = subprocess.run(
                [sys.executable, "-S", "-B", str(Path(__file__).resolve()), "--probe"],
                cwd=directory,
                env={
                    **os.environ,
                    "PYTHONPATH": str(Path(__file__).resolve().parents[1]),
                    "XINFERENCE_HOME": directory,
                    "XF_MODEL_REGISTRY_DIR": directory,
                    "CUDA_VISIBLE_DEVICES": "-1",
                    "HF_HUB_OFFLINE": "1",
                },
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=90,
            )
        self.assertEqual(result.returncode, 0, result.stderr)

    def _compare_registries(self):
        from xf_adapter.bootstrap_env import initialize_venv_and_abi
        from xf_adapter.embedding_lazy_registry import register_single_embedding_family
        from xf_adapter.model_engine import _ensure_builtin_registered, _install_lazy_model_pkg_shim

        initialize_venv_and_abi()
        _install_lazy_model_pkg_shim()

        from xinference import engine_hooks
        from xinference.model import embedding
        from xinference.model.embedding.embed_family import match_embedding

        name = "bge-small-zh-v1.5"
        engine = "sentence_transformers"
        with patch.dict(engine_hooks._ENGINE_REGISTRATION_HOOKS, {"embedding": [object()]}):
            self.assertFalse(register_single_embedding_family(name, engine))
        # Existing overlays and unsupported engines must use the upstream installer.
        root = Path(os.environ["XINFERENCE_HOME"])
        overlay = root / "v2" / "builtin" / "embedding" / "embedding_models.json"
        overlay.parent.mkdir(parents=True)
        overlay.write_text("[]", encoding="utf-8")
        self.assertFalse(register_single_embedding_family(name, engine))
        overlay.unlink()
        custom = root / "v2" / "embedding"
        custom.mkdir()
        self.assertFalse(register_single_embedding_family(name, engine))
        custom.rmdir()
        self.assertFalse(register_single_embedding_family(name, "llama.cpp"))
        self.assertFalse(register_single_embedding_family("../bge-small-zh-v1.5", engine))

        _ensure_builtin_registered("embedding", name)
        self.assertEqual(list(embedding.BUILTIN_EMBEDDING_MODELS), [name])
        self.assertEqual(list(embedding.SUPPORTED_ENGINES), [engine])
        targeted = {
            hub: match_embedding(name, "pytorch", "none", hub).dict()
            for hub in ("huggingface", "modelscope")
        }
        targeted_engines = embedding.EMBEDDING_ENGINES[name].get(engine)
        targeted_description = embedding.EMBEDDING_MODEL_DESCRIPTIONS[name]
        self.assertTrue(targeted["huggingface"]["is_builtin"])

        # Full registration remains available in the same process on the next call.
        _ensure_builtin_registered("embedding")
        self.assertGreater(len(embedding.BUILTIN_EMBEDDING_MODELS), 1)
        for hub, spec in targeted.items():
            self.assertEqual(spec, match_embedding(name, "pytorch", "none", hub).dict())
        self.assertEqual(targeted_engines, embedding.EMBEDDING_ENGINES[name].get(engine))
        self.assertEqual(targeted_description, embedding.EMBEDDING_MODEL_DESCRIPTIONS[name])


if __name__ == "__main__":
    if sys.argv[1:] == ["--probe"]:
        EmbeddingRegistrationParityTests()._compare_registries()
    else:
        unittest.main()
