import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from xf_adapter import llama_cuda, venv_provisioner


class VenvDependencyProbeTests(unittest.TestCase):
    def setUp(self):
        temporary = self.enterContext(tempfile.TemporaryDirectory())
        self.child = Path(temporary, "child")
        self.base = Path(temporary, "base")
        self.child.mkdir()
        self.base.mkdir()
        self.paths = [str(self.child), str(self.base)]

    @staticmethod
    def add_distribution(site, name, version, *dependencies):
        dist = site / f"{name.replace('-', '_')}-{version}.dist-info"
        dist.mkdir()
        requires = "".join(f"Requires-Dist: {requirement}\n" for requirement in dependencies)
        (dist / "METADATA").write_text(
            f"Metadata-Version: 2.4\nName: {name}\nVersion: {version}\n{requires}\n",
            encoding="utf-8",
        )

    def test_detects_child_hub_shadowing_inherited_transformers_dependency(self):
        from xf_adapter.venv_dependency_probe import find_overlay_conflict

        self.add_distribution(self.child, "diffusers", "0.43.0", "huggingface-hub>=1")
        self.add_distribution(self.base, "transformers", "5.17.0", "huggingface-hub>=1.5,<2")
        self.add_distribution(self.base, "huggingface-hub", "1.16.1")
        self.add_distribution(self.child, "huggingface-hub", "2.5.0")

        self.assertEqual(
            find_overlay_conflict(self.child, self.paths),
            ("transformers", "huggingface-hub"),
        )

        self.add_distribution(self.child, "transformers", "5.24.0", "huggingface-hub>=2")
        self.assertIsNone(find_overlay_conflict(self.child, self.paths))

    def test_skips_base_only_diffusers_and_optional_dependencies(self):
        from xf_adapter.venv_dependency_probe import find_overlay_conflict

        self.add_distribution(self.base, "diffusers", "0.43.0")
        self.add_distribution(self.base, "transformers", "5.17.0", "huggingface-hub<2")
        self.add_distribution(self.child, "huggingface-hub", "2.5.0")
        self.assertIsNone(find_overlay_conflict(self.child, self.paths))

        self.add_distribution(self.child, "diffusers", "0.43.0", 'example ; extra == "dev"')
        self.add_distribution(self.child, "transformers", "5.24.0", 'example ; python_version >= "99"')
        self.assertIsNone(find_overlay_conflict(self.child, self.paths))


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

    @unittest.skipUnless(venv_provisioner.sys.platform == "win32", "Windows wheels")
    def test_llama_cpp_defaults_to_v420_compatible_wheel(self):
        request = dict(model_type="LLM", model_engine="llama.cpp", model_format="ggufv2")
        resolve = venv_provisioner._resolve_packages_from_v420
        with patch("xinference.__version__", "4.2.0"):
            self.assertIn("xllamacpp==2026.10.11549", resolve(request)[2])
        with patch("xinference.__version__", "4.3.0"):
            self.assertNotIn("xllamacpp==2026.10.11549", resolve(request)[2])
        request["extra_packages"] = ["xllamacpp==2026.12.13499"]
        self.assertNotIn("xllamacpp==2026.10.11549", resolve(request)[2])

    def test_llama_cuda_provision_separates_wheel_for_all_gguf_engines(self):
        from unittest.mock import Mock

        for kind in ("LLM", "embedding", "rerank"):
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as tmp:
                run = Mock()
                payload = dict(model_type=kind, model_engine="llama.cpp", model_format="ggufv2",
                               target_dir=str(Path(tmp, "model")), base_python=sys.executable,
                               extra_packages=["typing-extensions"], llama_cuda_devices="0")
                with patch.object(venv_provisioner, "_run_uv", run), patch.object(
                    llama_cuda, "cuda_available", return_value=True
                ):
                    venv_provisioner._provision(payload)
                commands = [call.args[0] for call in run.call_args_list if call.args[1] in ("uv_install", "uv_cuda_install")]
                self.assertEqual(len(commands), 2)
                normal, cuda = commands
                self.assertFalse(any(spec.startswith("xllamacpp") for spec in normal))
                self.assertIn("typing-extensions", normal)
                self.assertNotIn("typing-extensions", cuda)
                self.assertTrue(any(spec.startswith("xllamacpp>=") for spec in cuda))
                self.assertTrue(cuda[cuda.index("--index-url") + 1].endswith("/cu132"))

    def test_llama_cuda_index_and_overrides(self):
        payload = {"llama_cuda_devices": "0"}
        with patch.object(llama_cuda, "cuda_available", return_value=True):
            for version, channel in (("12.8", "cu128"), ("13.0", "cu132"), ("13.2", "cu132")):
                self.assertEqual(llama_cuda.exclusive_index(payload, version),
                                 "https://xorbitsai.github.io/xllamacpp/whl/" + channel)
            for version in (None, "12.7", "11.8"):
                self.assertIsNone(llama_cuda.exclusive_index(payload, version))
            for override in ({}, dict(payload, find_links=["local"]), dict(payload, index_url="private"), dict(payload, extra_index_urls=["private"])):
                self.assertIsNone(llama_cuda.exclusive_index(override, "13.0"))
            with patch.dict(llama_cuda.os.environ, XINFERENCE_VIRTUAL_ENV_OFFLINE_INSTALL="1"):
                self.assertIsNone(llama_cuda.exclusive_index(payload, "13.0"))
        with patch.object(llama_cuda, "cuda_available", return_value=False):
            self.assertIsNone(llama_cuda.exclusive_index(payload, "13.0"))

    def test_llama_cuda_index_excludes_inherited_sources(self):
        from unittest.mock import Mock
        env = {"UV_INDEX": "mirror", "PIP_EXTRA_INDEX_URL": "cpu", "UV_FIND_LINKS": "links",
               "UV_CONFIG_FILE": "conf", "UV_CACHE_DIR": "cache"}
        run = Mock()
        with patch.dict(llama_cuda.os.environ, env, clear=True):
            llama_cuda.install_gpu_wheel("uv", "py", "cuda", ["xllamacpp>=0.2.6"], run)
        command = run.call_args.args[0]
        self.assertIn("--no-config", command)
        self.assertEqual(command[command.index("--index-url") + 1], "cuda")
        self.assertIn("--reinstall-package", command)
        self.assertEqual(run.call_args.kwargs["env"], {"UV_CACHE_DIR": "cache"})

    def test_cuda_fresh_venv_reuses_index_cache_and_keeps_legacy_pin(self):
        with tempfile.TemporaryDirectory() as root, patch.object(
            venv_provisioner, "_resolve_packages_from_v420",
            return_value=(["xllamacpp>=0.2.6"], [], ["xllamacpp==2026.10.11549"], []),
        ), patch.object(llama_cuda, "cuda_available", return_value=True), patch.object(
            venv_provisioner, "_run_uv"
        ) as run:
            receipt = venv_provisioner._provision(dict(
                target_dir=str(Path(root, "child")), base_python=sys.executable, llama_cuda_devices="0"))
        self.assertEqual(run.call_args.args[1], "uv_cuda_install")
        self.assertNotIn("--reinstall-package", run.call_args.args[0])
        self.assertIn("xllamacpp==2026.10.11549", run.call_args.args[0])
        self.assertEqual(receipt["installed_specs"], ["xllamacpp>=0.2.6"])

    def test_cuda_mask_restored_on_driver_error(self):
        def broken():
            self.assertEqual(llama_cuda.os.environ["CUDA_VISIBLE_DEVICES"], "2")
            raise RuntimeError("driver")
        with patch.dict(llama_cuda.os.environ, CUDA_VISIBLE_DEVICES="4"), patch.object(
            llama_cuda, "cuda_available", side_effect=broken
        ):
            with self.assertRaisesRegex(RuntimeError, "driver"):
                llama_cuda.exclusive_index({"llama_cuda_devices": "2"}, "12.8")
            self.assertEqual(llama_cuda.os.environ["CUDA_VISIBLE_DEVICES"], "4")

    def test_llama_cuda_checks_actual_backend(self):
        stub = SimpleNamespace(ggml_backend_dev_type=SimpleNamespace(GGML_BACKEND_DEVICE_TYPE_GPU=1))
        with patch.dict(sys.modules, xllamacpp=stub):
            for name, kind, expected in (("CPU", 0, False), ("Vulkan0", 1, False), ("CUDA0", 1, True)):
                stub.get_device_info = lambda: [{"type": kind, "name": name}]
                self.assertEqual(llama_cuda.has_cuda_backend(), expected)
            stub.get_device_info = None
            self.assertFalse(llama_cuda.has_cuda_backend())

    def test_cuda_backend_keeps_other_packages_on_normal_index(self):
        _, excludes, constraints, options = venv_provisioner._resolve_packages_from_v420(self.payload)
        self.assertEqual(excludes, ["torch", "torchvision"])
        self.assertEqual(constraints, [])
        self.assertEqual(options, ["--index-strategy", "first-index", "--torch-backend", "cu130"])

    def test_numpy_follows_explicit_family_requirements_across_versions(self):
        for requirement in ("numpy==1.26.4", "NumPy==2.2.6", "numpy>=1.23.5,<2"):
            with (
                self.subTest(requirement=requirement),
                patch.object(venv_provisioner, "_resolve_model_family", return_value=SimpleNamespace(
                    virtualenv=SimpleNamespace(packages=[requirement]),
                )),
            ):
                packages, _, constraints, _ = venv_provisioner._resolve_packages_from_v420(self.payload)
                self.assertIn(requirement, packages)
                self.assertEqual(constraints, [])

    def test_numpy_system_marker_and_request_override(self):
        family = SimpleNamespace(virtualenv=SimpleNamespace(packages=["#system_numpy#"]))
        with patch.object(venv_provisioner, "_resolve_model_family", return_value=family):
            _, _, constraints, _ = venv_provisioner._resolve_packages_from_v420(self.payload)
            self.assertEqual(constraints, ["numpy==2.5.5"])

            self.payload["extra_packages"] = ["NumPy==1.26.4"]
            packages, _, constraints, _ = venv_provisioner._resolve_packages_from_v420(self.payload)
            self.assertEqual(packages, ["NumPy==1.26.4"])
            self.assertEqual(constraints, [])

    def test_active_conditional_system_marker_preserves_explicit_numpy(self):
        family = SimpleNamespace(virtualenv=SimpleNamespace(packages=[
            "numpy==1.26.4",
            '#system_numpy# ; #engine# == "sentence_transformers"',
        ]))
        with patch.object(venv_provisioner, "_resolve_model_family", return_value=family):
            packages, _, constraints, _ = venv_provisioner._resolve_packages_from_v420(self.payload)
        self.assertEqual(packages, ["numpy==1.26.4"])
        self.assertEqual(constraints, [])

    def test_request_overrides_conditional_family_requirement(self):
        family = SimpleNamespace(virtualenv=SimpleNamespace(packages=[
            'sentence_transformers<5 ; #engine# == "sentence_transformers"',
        ]))
        self.payload["extra_packages"] = ["Sentence-Transformers>=5"]
        with patch.object(venv_provisioner, "_resolve_model_family", return_value=family):
            packages, _, _, _ = venv_provisioner._resolve_packages_from_v420(self.payload)
        self.assertEqual(packages, ["Sentence-Transformers>=5"])

    def test_diffusers_resolves_its_optional_transformers_in_the_same_plan(self):
        family = SimpleNamespace(virtualenv=SimpleNamespace(packages=[
            "diffusers>=0.33.0",
            'transformers==4.56.0 ; python_version >= "99"',
            "#system_numpy#",
        ]))
        with patch.object(venv_provisioner, "_resolve_model_family", return_value=family):
            packages, _, constraints, _ = venv_provisioner._resolve_packages_from_v420(self.payload)
        self.assertIn("diffusers>=0.33.0", packages)
        self.assertIn("transformers", packages)
        self.assertEqual(constraints, ["numpy==2.5.5"])

    def test_diffusers_preserves_active_transformers_requirement(self):
        explicit = "Transformers[accelerate,tiktoken]==4.56.0"
        family = SimpleNamespace(virtualenv=SimpleNamespace(packages=["diffusers==0.35.0", explicit]))
        with patch.object(venv_provisioner, "_resolve_model_family", return_value=family):
            packages, _, _, _ = venv_provisioner._resolve_packages_from_v420(self.payload)
        self.assertEqual(packages, ["diffusers==0.35.0", explicit])

    def test_diffusers_and_transformers_git_urls_participate_in_joint_resolution(self):
        diffusers = "git+https://github.com/huggingface/diffusers"
        pinned = f"{diffusers}.git@refs/pull/14412/head"
        transformers = "git+https://github.com/huggingface/transformers.git@main"
        inactive = f'{transformers} ; python_version >= "99"'
        unrelated = "git+https://github.com/example/diffusers-toolkit"
        subdirectory = f"{diffusers}#subdirectory=examples/toolkit"
        cases = (
            ([diffusers], [diffusers, "transformers"]),
            ([pinned], [pinned, "transformers"]),
            ([diffusers, transformers], [diffusers, transformers]),
            ([diffusers, inactive], [diffusers, inactive, "transformers"]),
            ([f'{diffusers} ; #engine# == "diffusers"'], []),
            ([unrelated, subdirectory], [unrelated, subdirectory]),
        )
        for declared, expected in cases:
            family = SimpleNamespace(virtualenv=SimpleNamespace(packages=declared))
            with self.subTest(declared=declared), patch.object(
                venv_provisioner, "_resolve_model_family", return_value=family
            ):
                packages, _, _, _ = venv_provisioner._resolve_packages_from_v420(self.payload)
                self.assertEqual(packages, expected)

    def test_explicit_package_source_remains_authoritative(self):
        self.payload["index_url"] = "https://packages.example.invalid/simple"
        _, _, _, options = venv_provisioner._resolve_packages_from_v420(self.payload)
        self.assertEqual(options, [
            "--default-index", self.payload["index_url"], "--index-strategy", "first-index",
        ])

    def test_declared_nonisolated_build_sees_abi_without_installing_torch(self):
        family = SimpleNamespace(virtualenv=SimpleNamespace(
            packages=["flash-attn", "#system_torch#"], no_build_isolation=True,
        ))
        versions = {"torch": "2.14.1+cu130", "setuptools": "81.0", "packaging": "26.0"}
        with (
            tempfile.TemporaryDirectory() as root,
            patch.object(venv_provisioner, "_resolve_model_family", return_value=family),
            patch.object(venv_provisioner, "_abi_pkg_version", versions.get),
            patch.object(venv_provisioner, "_run_uv") as run,
            patch.dict(venv_provisioner.os.environ, {"PYTHONPATH": "adapter", "XF_ABI_SITE_PACKAGES": "abi"}),
        ):
            target = Path(root, "isolated")
            plan = venv_provisioner._provision({**self.payload, "base_python": sys.executable, "target_dir": target})
        _, seed, install = run.call_args_list
        self.assertEqual(seed.args[1], "uv_build_dependencies")
        self.assertEqual(seed.args[0][-1], "wheel")
        self.assertNotIn("--no-build-isolation", seed.args[0])
        self.assertIn("--no-build-isolation", install.args[0])
        self.assertEqual(install.kwargs["env"]["PYTHONPATH"], venv_provisioner.os.pathsep.join(("adapter", "abi")))
        self.assertEqual(install.kwargs["env"]["PYTHONDONTWRITEBYTECODE"], "1")
        self.assertEqual(plan["installed_specs"], ["flash-attn"])
        self.assertEqual(plan["excluded_abi_pkgs"], ["torch", "torchvision"])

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
