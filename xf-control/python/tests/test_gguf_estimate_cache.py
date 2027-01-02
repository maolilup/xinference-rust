"""Only the parsed GGUF layout survives a worker restart."""
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from xf_adapter import gguf_estimate_cache as cache
from xf_adapter.import_metrics import observe_sdk, record, snapshot


class _Reader:
    def __init__(self, path, mode):
        self.path = path

    def _build_fields(self):
        pass


def _import_gguf():
    return _Reader, None


def dump_metadata_json(reader, path):
    return {
        "metadata": {
            "general.architecture": {"value": "demo"},
            "demo.block_count": {"value": 5},
            "tokenizer.ggml.tokens": {"value": ["private_token"]},
        },
        "tensors": {"blk.0.weight": {"n_bytes": 4}},
    }


def estimator(*, model_path, free, context):
    reader, _ = _import_gguf()
    data = dump_metadata_json(reader(model_path, "r"), model_path)
    return min(data["metadata"]["demo.block_count"]["value"],
               (free - context) // data["tensors"]["blk.0.weight"]["n_bytes"])


class MetadataCacheTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.model = self.root / "model.gguf"
        self.model.write_bytes(b"test")
        self.metrics = {}

    def call(self, free=31, context=10):
        return cache._estimate(estimator, self.root, self.metrics,
                               model_path=str(self.model), free=free, context=context)

    def test_projection_error_retries_real_reader(self):
        from xf_adapter import gguf_projection
        decoder = cache._digest(Path(__file__).read_bytes())
        with patch.object(gguf_projection, "READER_SHA", decoder), patch.object(
            gguf_projection, "projected_reader", side_effect=ValueError
        ) as projected:
            self.assertEqual(self.call(), 5)
            projected.assert_called_once()
            self.assertFalse(self.metrics["gguf_cache_hit"])
            self.assertFalse(list(self.root.glob("*.json")))

    def test_dynamic_input_not_cached(self):
        self.assertEqual(self.call(), 5)
        self.assertFalse(self.metrics["gguf_cache_hit"])
        self.assertNotIn(b"private_token", next(self.root.glob("*.json")).read_bytes())
        with patch(__name__ + ".dump_metadata_json", side_effect=AssertionError):
            self.assertEqual(self.call(18), 2)
            self.assertEqual(self.call(18, 14), 1)
            self.assertTrue(self.metrics["gguf_cache_hit"])

    def test_corruption_and_replaced_file_reparse(self):
        self.call()
        next(self.root.glob("*.json")).write_bytes(b"broken")
        self.assertEqual(self.call(), 5)
        self.assertFalse(self.metrics["gguf_cache_hit"])
        self.model.write_bytes(b"replacement")
        self.assertEqual(self.call(), 5)
        self.assertFalse(self.metrics["gguf_cache_hit"])

    def test_cache_unwritable_and_parse_failure(self):
        with patch.object(cache, "_save", side_effect=PermissionError):
            self.assertEqual(self.call(), 5)
        with patch(__name__ + ".dump_metadata_json", side_effect=ValueError("model")) as fn:
            with self.assertRaisesRegex(ValueError, "model"):
                self.call()
            fn.assert_called_once()

    def test_unknown_backend_and_restore_on_failure(self):
        backend = SimpleNamespace(estimate_gpu_layers=estimator)
        with patch.dict(sys.modules, xllamacpp=backend), patch.dict(
            "os.environ", XINFERENCE_HOME=str(self.root)
        ):
            with self.assertRaises(TypeError), cache.measure_placement(self.metrics):
                backend.estimate_gpu_layers(invalid=True)
            self.assertIs(backend.estimate_gpu_layers, estimator)
            self.assertFalse(self.metrics["gpu_estimate_ok"])
            self.assertNotIn("gguf_cache_hit", self.metrics)

    def test_counters_optional_observer_removed(self):
        before = list(sys.meta_path)
        with patch("xf_adapter.import_metrics._io", side_effect=OSError):
            with self.assertRaises(ValueError), observe_sdk(self.metrics):
                record(self.metrics, "test", snapshot())
                raise ValueError
        self.assertEqual(before, sys.meta_path)
        self.assertIn("test_cpu_ms", self.metrics)
        self.assertNotIn("test_read_bytes", self.metrics)
