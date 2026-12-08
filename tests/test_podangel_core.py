# Copyright (c) 2026 Dante Edmiston. All rights reserved.
import importlib
import py_compile
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = PROJECT_ROOT.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from podangel import asr, config


class TestBackendSelectionAndContract(unittest.TestCase):
    def test_select_backend_explicit_overrides(self):
        self.assertEqual(asr.select_backend("whisper"), "whisper")
        self.assertEqual(asr.select_backend("parakeet"), "parakeet")
        self.assertEqual(asr.select_backend(" WHISPER "), "whisper")

    def test_select_backend_invalid_raises(self):
        with self.assertRaises(ValueError):
            asr.select_backend("bogus")

    def test_select_backend_auto_prefers_parakeet_when_gpu_and_binary_present(self):
        with mock.patch.object(asr, "gpu_present", return_value=True), \
             mock.patch.object(asr, "find_parakeet_cli", return_value=Path("/usr/local/bin/parakeet-cli")), \
             mock.patch.object(asr, "find_nemo_speech", return_value=None):
            self.assertEqual(asr.select_backend("auto"), "parakeet")

    def test_select_backend_auto_falls_back_to_whisper_without_gpu(self):
        with mock.patch.object(asr, "gpu_present", return_value=False), \
             mock.patch.object(asr, "find_parakeet_cli", return_value=Path("/usr/local/bin/parakeet-cli")), \
             mock.patch.object(asr, "find_nemo_speech", return_value=None):
            self.assertEqual(asr.select_backend("auto"), "whisper")

    def test_select_backend_auto_falls_back_to_whisper_without_binary(self):
        with mock.patch.object(asr, "gpu_present", return_value=True), \
             mock.patch.object(asr, "find_parakeet_cli", return_value=None), \
             mock.patch.object(asr, "find_nemo_speech", return_value=None):
            self.assertEqual(asr.select_backend("auto"), "whisper")

    def test_hypothesis_to_pipeline_dict_attaches_words_to_segments(self):
        hyp = asr.Hypothesis(
            text="Hello world. Bye.",
            file="sample.wav",
            duration=2.0,
            confidence=1.0,
            languages=["en"],
            words=[
                asr.Word("Hello", 0.0, 0.4, 1.0),
                asr.Word("world.", 0.4, 0.9, 1.0),
                asr.Word("Bye.", 1.1, 1.8, 1.0),
            ],
            segments=[
                {"start": 0.0, "end": 1.0, "segment": "Hello world."},
                {"start": 1.0, "end": 2.0, "segment": "Bye."},
            ],
            engine="parakeet",
        )
        out = asr.hypothesis_to_pipeline_dict(hyp)
        self.assertEqual(out["text"], "Hello world. Bye.")
        self.assertEqual(len(out["segments"]), 2)
        self.assertEqual([w["text"] for w in out["segments"][0]["words"]], ["Hello", "world."])
        self.assertEqual([w["text"] for w in out["segments"][1]["words"]], ["Bye."])


class TestConfigAndHeadlessImports(unittest.TestCase):
    def test_headless_module_imports(self):
        for mod_name in (
            "main",
            "podangel",
            "podangel.asr",
            "podangel.audio",
            "podangel.cleaning",
            "podangel.cli",
            "podangel.config",
            "podangel.hardware",
            "podangel.library",
            "podangel.parakeet_transformers",
            "podangel.pipeline",
            "podangel.search",
            "podangel.state",
        ):
            mod = importlib.import_module(mod_name)
            self.assertIsNotNone(mod)

    def test_config_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "config.json"
            sample = dict(config.DEFAULT_CONFIG)
            sample["file_path"] = tmp
            sample["asr_engine"] = "parakeet"
            config.save_app_config(sample, cfg_path)
            loaded = config.load_app_config(cfg_path)
            self.assertEqual(loaded["asr_engine"], "parakeet")
            self.assertEqual(loaded["file_path"], tmp)


class TestPublicReadiness(unittest.TestCase):
    def test_all_python_files_compile_and_have_copyright(self):
        py_files = sorted(PROJECT_ROOT.glob("*.py")) + sorted((PROJECT_ROOT / "podangel").glob("*.py"))
        self.assertGreaterEqual(len(py_files), 14)
        for py_file in py_files:
            py_compile.compile(str(py_file), doraise=True)
            head = py_file.read_text(encoding="utf-8")[:200]
            self.assertIn("Copyright (c) 2026 Dante Edmiston", head, f"Missing copyright header in {py_file}")

    def test_readme_license_is_consistent(self):
        readme = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
        self.assertNotIn("CC0 1.0 Universal - Public Domain", readme)
        self.assertIn("Proprietary", readme)

    def test_no_secrets_or_local_home_paths_in_podangel_tracked_files(self):
        res = subprocess.run(
            ["git", "ls-files", "PodAngel/"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        secret_pat = re.compile(r"(/home/dante\b|/home/dantes\b|192\.168\.|sk-[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,})")
        this_file = Path(__file__).resolve()
        for rel in res.stdout.splitlines():
            p = REPO_ROOT / rel
            if p.resolve() == this_file:
                continue
            if not p.is_file() or p.suffix in {".pkl", ".png", ".jpg", ".wav", ".mp3"}:
                continue
            content = p.read_text(encoding="utf-8", errors="ignore")
            self.assertIsNone(secret_pat.search(content), f"Sensitive/local pattern found in {rel}")


if __name__ == "__main__":
    unittest.main()
