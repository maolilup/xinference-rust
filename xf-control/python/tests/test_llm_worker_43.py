"""Isolated model-worker registration parity against the official 4.3 loader."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch


def compare(engine, home):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from xf_adapter.bootstrap_env import initialize_venv_and_abi
    initialize_venv_and_abi()
    import xinference
    from xinference import engine_hooks
    from xf_adapter.llm_lazy_registry import register_single_llm_engine_and_family as register
    from xf_adapter.model_engine import _install_lazy_model_pkg_shim

    assert xinference.__version__ == "4.3.0"
    _install_lazy_model_pkg_shim()
    assert not register("qwen3", engine)  # Provisioners still use upstream.
    assert not register("qwen3", "unknown", model_worker=True)
    with patch.dict(engine_hooks._ENGINE_REGISTRATION_HOOKS, {"LLM": [object()]}):
        assert not register("qwen3", engine, model_worker=True)

    # Complete GitHub snapshot with a changed target and a vetted sibling.
    models = Path(xinference.__file__).parent / "model/llm/models"
    entries = json.loads((models / "qwen3.json").read_bytes())
    entries[0]["context_length"] = 12345
    entries.extend(json.loads((models / "Hy-MT2-1.8B.json").read_bytes()))
    folder = home / "model/v2/github/llm"
    folder.mkdir(parents=True)
    (folder / "llm_models.json").write_text(
        json.dumps(dict(complete=True, models=entries)), encoding="utf-8"
    )
    assert register("qwen3", engine, model_worker=True)
    from xinference.model import llm
    assert list(llm.SUPPORTED_ENGINES) == [engine]
    assert set(llm.LLM_ENGINES) == set(llm.LLM_VERSION_INFOS) == {"qwen3"}
    assert "anthropic" not in sys.modules
    if engine == "llama.cpp":
        assert "xinference.model.llm.transformers.core" not in sys.modules
        assert "transformers" not in sys.modules
        assert "torch" not in sys.modules
        assert "openai" not in sys.modules
    from xinference.types import CreateChatCompletion, CreateCompletion
    assert "messages" in CreateChatCompletion.__fields__
    assert "prompt" in CreateCompletion.__fields__
    if engine == "llama.cpp":
        assert "openai" in sys.modules
        from xinference.model import utils
        assert utils.torch.__version__ == sys.modules["torch"].__version__
        from xinference.device_utils import is_device_available
        assert utils.is_device_available("cpu") == is_device_available("cpu")

    def snapshot():
        family = llm.match_llm("qwen3", download_hub="huggingface")
        assert family.context_length == 12345 and not family.is_builtin
        assert any(f.model_name == "Hy-MT2-1.8B" and f.is_builtin
                   for f in llm.BUILTIN_LLM_FAMILIES)
        return (family.dict(), llm.LLM_ENGINES["qwen3"].get(engine, []),
                llm.LLM_VERSION_INFOS["qwen3"])

    from copy import deepcopy
    selected = deepcopy(snapshot())
    if engine == "llama.cpp" and "xllamacpp" in sys.modules:
        assert selected[1], "Installed llama.cpp engine did not match any spec"
    assert not register("qwen3", engine, model_worker=True)
    llm.register_builtin_model()
    assert len(llm.SUPPORTED_ENGINES) == 6
    assert selected == snapshot()
    print(engine, "matches upstream, specs", len(selected[1]), flush=True)


@unittest.skipUnless(os.getenv("XF_V430_PYTHON"), "requires XF_V430_PYTHON")
class WorkerRegistryTests(unittest.TestCase):
    def test_selected_engine_parity(self):
        for engine in ("llama.cpp", "Transformers"):
            with self.subTest(engine=engine), tempfile.TemporaryDirectory() as folder:
                env = {k: v for k, v in os.environ.items()
                       if not k.startswith(("XF_", "XINFERENCE_", "PYTHON", "VIRTUAL_ENV"))}
                env.update(XINFERENCE_HOME=folder, CUDA_VISIBLE_DEVICES="-1",
                           HF_HOME=str(Path(folder) / "hf"), HF_HUB_OFFLINE="1",
                           TRANSFORMERS_OFFLINE="1")
                subprocess.run([os.environ["XF_V430_PYTHON"], "-I", "-S", "-B",
                                str(Path(__file__).resolve()), "--compare", engine],
                               cwd=folder, env=env, check=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--compare"]:
        compare(sys.argv[2], Path(os.environ["XINFERENCE_HOME"]))
    else:
        unittest.main()
