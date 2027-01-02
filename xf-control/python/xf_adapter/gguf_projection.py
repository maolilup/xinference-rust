"""Static inputs consumed by the pinned xllamacpp memory estimator only."""
from __future__ import annotations

import struct
import sys

# gguf 0.19.0 gguf_reader.py. Keep upstream tensor layout and field handling.
READER_SHA = "91cb9e81f1a67f5856f012cf3f526ad9ffdb6b887d2aa66e2593ee6f63764aad"
_TOKENS = "tokenizer.ggml.tokens"


def projected_reader(reader, kind):
    class PlacementReader(reader):
        vocab = None

        def _get_str(self, offset):
            length, data = super()._get_str(offset)
            self._key = data
            self._value_offset = offset + 8 + data.nbytes + 4
            return length, data

        def _get_field_parts(self, offset, raw_type):
            if (raw_type != kind.ARRAY or offset != self._value_offset
                    or not bytes(self._key).startswith(b"tokenizer.")):
                return super()._get_field_parts(offset, raw_type)
            # Skip only top-level tokenizer arrays. No Python objects or
            # NumPy views per token. Other metadata is decoded by gguf.
            import numpy as np

            element = kind(self._get(offset, np.uint32)[0])
            count = int(self._get(offset + 4, np.uint64)[0])
            pos = offset + 12
            end = self.data.nbytes
            if element == kind.STRING:
                big = (sys.byteorder == "big") != (self.byte_order == "S")
                length = struct.Struct(">Q" if big else "<Q")
                if count > (end - pos) // 8:
                    raise ValueError("Truncated tokenizer array")
                for _ in range(count):
                    pos += 8 + length.unpack_from(self.data, pos)[0]
            elif element in self.gguf_scalar_to_np:
                pos += count * np.dtype(self.gguf_scalar_to_np[element]).itemsize
            else:
                return super()._get_field_parts(offset, raw_type)
            if pos > end:
                raise ValueError("Truncated tokenizer data")
            if bytes(self._key) == _TOKENS.encode():
                self.vocab = count
            return pos - offset, [], [], [kind.ARRAY, element]

    return PlacementReader


def project(reader, path):
    arch = reader.fields["general.architecture"].contents()
    metadata = {k: {"value": field.contents()} for k, field in reader.fields.items()
                if k.startswith(arch + ".")}
    metadata["general.architecture"] = {"value": arch}
    metadata[_TOKENS] = {"value": range(reader.vocab)}
    return {"metadata": metadata,
            "tensors": {t.name: {"n_bytes": t.n_bytes} for t in reader.tensors}}
