"""Offline 4.3 plan comparisons. No engine execution, installation or weights."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch


# Family, engine, format, size, quantization, expected default-only shortcut.
CASES = (
    ("qwen2.5-instruct", "Transformers", "pytorch", "0_5", "none", True),
    ("qwen2.5-instruct", "Transformers", "awq", "0_5", "Int4", True),
    ("qwen2.5-instruct", "Transformers", "gptq", "0_5", "Int8", True),
    ("qwen2.5-instruct", "llama.cpp", "ggufv2", "0_5", "q4_k_m", True),
    ("llama-3.1-instruct", "llama.cpp", "ggufv2", 8, "Q5_K_M", True),
    ("llama-3.1-instruct", "MLX", "mlx", 8, "4bit", True),
    ("qwen3", "SGLang", "fp8", "0_6", "fp8", True),
    ("qwen3", "TRT-LLM", "pytorch", "0_6", "none", True),
    ("qwen3", "vLLM", "fp8", "0_6", "fp8", False),
    ("llama-3.1-instruct", "vLLM", "awq", 8, "Int4", False),
    ("Hy-MT2-1.8B", "Transformers", "pytorch", 2, "none", False),
    ("local-plan-example", "Transformers", "pytorch", 1, "none", False),
)


def _compare(home):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from xf_adapter import venv_provisioner as planner

    planner.initialize_venv_and_abi()
    planner._install_lazy_model_pkg_shim()
    import xinference

    if xinference.__version__ != "4.3.0":
        raise RuntimeError("Use an isolated Xinference 4.3.0 interpreter")
    custom = home / "model" / "v2" / "llm"
    custom.mkdir(parents=True, exist_ok=True)
    custom.joinpath("unrelated.json").write_text(json.dumps(dict(
        version=2, context_length=4096, model_name="local-plan-example",
        model_lang=["en"], model_ability=["generate"], model_family="other",
        virtualenv={"packages": ["example-addon==1.2"]},
        model_specs=[dict(model_format="pytorch", model_size_in_billions=1,
                          quantization="none", model_id="custom/repo-pt",
                          model_revision="custom-rev-1", model_hub="huggingface")],
    )), encoding="utf-8")

    # Build the real upstream registry once for this immutable fixture.
    planner._ensure_builtin_registered("LLM", model_name="qwen3", model_engine="SGLang")
    with patch.object(planner, "_ensure_builtin_registered"):
        for name, engine, fmt, size, quant, shortcut in CASES:
            query = dict(model_type="LLM", model_name=name, model_engine=engine,
                         model_format=fmt, model_size_in_billions=size,
                         quantization=quant, download_hub="huggingface")
            family = planner._resolve_model_family(query)
            if family is None or family.model_name != name:
                raise AssertionError(f"Unmatched fixture {query}")
            with patch.object(planner, "can_use_engine_defaults", return_value=False):
                expected = planner._resolve_packages_from_v420(query)
            with patch.object(planner, "_resolve_model_family",
                              wraps=planner._resolve_model_family) as resolve:
                actual = planner._resolve_packages_from_v420(query)
            if expected != actual or resolve.called == shortcut:
                raise AssertionError(f"{query}: full={expected} actual={actual} "
                                     f"used_full={resolve.called}")
            if name == "local-plan-example" and "example-addon==1.2" not in actual[0]:
                raise AssertionError("Missing custom pin")
            print(name, engine, fmt, quant, "default" if shortcut else "full", flush=True)


class PlanParityTests(unittest.TestCase):
    @unittest.skipUnless(os.getenv("XF_V430_PYTHON"), "requires XF_V430_PYTHON")
    def test_engine_and_spec_matrix(self):
        with tempfile.TemporaryDirectory() as folder:
            env = {k: v for k, v in os.environ.items()
                   if not k.startswith(("XF_", "XINFERENCE_", "PYTHON", "VIRTUAL_ENV"))}
            env.update(XINFERENCE_HOME=folder, CUDA_VISIBLE_DEVICES="-1",
                       HF_HOME=str(Path(folder) / "hf"), HF_HUB_OFFLINE="1",
                       TRANSFORMERS_OFFLINE="1")
            subprocess.run([os.environ["XF_V430_PYTHON"], "-I", "-S", "-B",
                            str(Path(__file__).resolve()), "--compare"],
                           cwd=folder, env=env, check=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["--compare"]:
        _compare(Path(os.environ["XINFERENCE_HOME"]))
    else:
        unittest.main()
