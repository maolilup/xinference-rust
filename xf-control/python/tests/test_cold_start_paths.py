"""Narrow regressions for the cold-start shortcuts and their fallbacks."""
import struct
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from xf_adapter import gguf_dependencies, gguf_projection, llama_cuda, llm_catalog_keys


class ColdStartTests(unittest.TestCase):
    def test_lazy_identity_still_compares_same_name_candidates(self):
        identity = Mock(side_effect=lambda x: (x.model_name, x.revision))
        key = llm_catalog_keys._by_name(identity)
        a = key(SimpleNamespace(model_name="a", revision=1))
        b = key(SimpleNamespace(model_name="b", revision=1))
        self.assertEqual(len({a, b}), 2)
        identity.assert_not_called()
        self.assertEqual(a, key(SimpleNamespace(model_name="a", revision=1)))
        self.assertNotEqual(a, key(SimpleNamespace(model_name="a", revision=2)))

    def test_unknown_catalog_loader_uses_upstream_refresh(self):
        loader = SimpleNamespace(_ensure_model_metadata=Mock())
        llm_catalog_keys.refresh_worker_metadata(loader)
        loader._ensure_model_metadata.assert_called_once_with(refresh=True)

    def test_only_supervised_install_delegates_second_probe(self):
        with patch.object(gguf_dependencies, "_needs_gguf", return_value=True) as probe:
            self.assertTrue(gguf_dependencies.supplement_llama(
                "uv", "python", [], [], [], Mock(), final_probe_by_supervisor=True))
            probe.assert_called_once_with("python")

    @unittest.skipUnless(sys.platform == "win32", "Windows CUDA driver")
    def test_driver_fallback_and_fast_path(self):
        probe = Mock(return_value=True)
        torch = SimpleNamespace(cuda=SimpleNamespace(is_available=probe))
        with patch.dict(sys.modules, torch=torch):
            with patch.object(llama_cuda, "_visible_driver_device", return_value=True):
                self.assertTrue(llama_cuda.cuda_available())
                probe.assert_not_called()
            with patch.object(llama_cuda, "_visible_driver_device", side_effect=OSError):
                self.assertTrue(llama_cuda.cuda_available())
                probe.assert_called_once()

    def test_token_array_bounds_byte_order_and_scalar_fallback(self):
        import numpy as np
        from enum import IntEnum

        class Kind(IntEnum):
            STRING = 8
            ARRAY = 9

        class Parent:
            _key = b"tokenizer.ggml.tokens"
            _value_offset = 0

            def _get(self, offset, dtype):
                return np.frombuffer(self.data, dtype=dtype, count=1, offset=offset)

            def _get_field_parts(self, offset, raw_type):
                return "original"

        for swapped in (False, True):
            order = ">" if (sys.byteorder == "big") != swapped else "<"
            reader = gguf_projection.projected_reader(Parent, Kind)()
            reader.byte_order = "S" if swapped else "I"
            reader.data = memoryview(struct.pack("=IQ", Kind.STRING, 2)
                                     + struct.pack(order + "Q3sQ", 3, b"abc", 0))
            self.assertEqual(reader._get_field_parts(0, Kind.ARRAY)[0], len(reader.data))
            self.assertEqual(reader.vocab, 2)
            self.assertEqual(reader._get_field_parts(0, Kind.STRING), "original")
            reader.data = reader.data[:-1]
            with self.assertRaises((ValueError, struct.error)):
                reader._get_field_parts(0, Kind.ARRAY)
