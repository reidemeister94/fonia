from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fonia.models import (
    BF16_MODEL_ID,
    COHERE_V2_LANGUAGES,
    DEFAULT_LANGUAGE,
    DEFAULT_MODEL_ID,
    DEFAULT_MODEL_PRESET,
    ISO_LANGUAGE_NAMES,
    MODEL_PRESETS,
    format_languages_table,
    format_models_table,
    get_model_preset,
    is_model_cached,
    resolve_model_id,
)


class ModelsCatalogTests(unittest.TestCase):
    def test_constants_and_presets_contract(self) -> None:
        self.assertEqual(DEFAULT_MODEL_PRESET, "default")
        self.assertEqual(DEFAULT_MODEL_ID, "mlx-community/cohere-transcribe-2.0-8bit")
        self.assertEqual(BF16_MODEL_ID, "CohereLabs/cohere-transcribe-2.0")
        self.assertEqual(DEFAULT_LANGUAGE, "auto")
        self.assertEqual(len(COHERE_V2_LANGUAGES), 15)
        self.assertEqual(COHERE_V2_LANGUAGES["auto"], "Auto-detect")
        self.assertEqual(COHERE_V2_LANGUAGES["it"], "Italian")

        for code, name in COHERE_V2_LANGUAGES.items():
            if code == "auto":
                self.assertNotIn("auto", ISO_LANGUAGE_NAMES)
            else:
                self.assertEqual(ISO_LANGUAGE_NAMES[code], name)

        expected_iso_codes = {
            "ar",
            "bg",
            "cs",
            "da",
            "de",
            "el",
            "en",
            "es",
            "et",
            "fi",
            "fr",
            "hi",
            "hr",
            "hu",
            "id",
            "it",
            "ja",
            "ko",
            "lt",
            "lv",
            "mt",
            "nl",
            "no",
            "pl",
            "pt",
            "ro",
            "ru",
            "sk",
            "sl",
            "sv",
            "tr",
            "uk",
            "vi",
            "zh",
        }
        self.assertTrue(expected_iso_codes.issubset(ISO_LANGUAGE_NAMES.keys()))

        names = [preset.name for preset in MODEL_PRESETS]
        self.assertEqual(names, ["default", "bf16", "nano", "parakeet", "qwen", "whisper"])

        for preset in MODEL_PRESETS[:3]:
            self.assertEqual(preset.engine, "Batched MLX")
            self.assertEqual(preset.supported_languages, tuple(COHERE_V2_LANGUAGES))
            self.assertTrue(preset.supports_clean_verbatim)

        for preset in MODEL_PRESETS[3:]:
            self.assertEqual(preset.engine, "MLX-Audio")
            self.assertIsNone(preset.supported_languages)
            self.assertFalse(preset.supports_clean_verbatim)

    def test_resolve_model_id_presets_aliases_and_passthrough(self) -> None:
        self.assertEqual(resolve_model_id("default"), DEFAULT_MODEL_ID)
        self.assertEqual(resolve_model_id("  8BIT  "), DEFAULT_MODEL_ID)
        self.assertEqual(resolve_model_id("Cohere"), DEFAULT_MODEL_ID)
        self.assertEqual(resolve_model_id("bf16"), BF16_MODEL_ID)
        self.assertEqual(resolve_model_id("cohere-bf16"), BF16_MODEL_ID)
        self.assertEqual(resolve_model_id("fast"), "mlx-community/cohere-transcribe-2.0-nano-8bit")
        self.assertEqual(
            resolve_model_id("cohere-nano"), "mlx-community/cohere-transcribe-2.0-nano-8bit"
        )
        self.assertEqual(resolve_model_id("parakeet-v3"), "mlx-community/parakeet-tdt-0.6b-v3")
        self.assertEqual(resolve_model_id("qwen3"), "mlx-community/Qwen3-ASR-1.7B-8bit")
        self.assertEqual(
            resolve_model_id("whisper-turbo"), "mlx-community/whisper-large-v3-turbo-asr-fp16"
        )
        self.assertEqual(resolve_model_id("  org/custom-asr-model  "), "org/custom-asr-model")
        self.assertEqual(resolve_model_id("/tmp/local-model"), "/tmp/local-model")

    def test_get_model_preset_by_name_alias_or_model_id(self) -> None:
        preset_by_name = get_model_preset("nano")
        self.assertIsNotNone(preset_by_name)
        assert preset_by_name is not None
        self.assertEqual(preset_by_name.name, "nano")

        preset_by_alias = get_model_preset("  FAST ")
        self.assertEqual(preset_by_alias, preset_by_name)

        preset_by_id = get_model_preset(BF16_MODEL_ID)
        self.assertIsNotNone(preset_by_id)
        assert preset_by_id is not None
        self.assertEqual(preset_by_id.name, "bf16")

        self.assertIsNone(get_model_preset("org/unknown-model"))
        self.assertIsNone(get_model_preset("   "))


class ModelCacheTests(unittest.TestCase):
    def test_is_model_cached_local_path(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            self.assertTrue(is_model_cached(temp_dir))
            missing = str(Path(temp_dir) / "does-not-exist")
            with patch("huggingface_hub.try_to_load_from_cache", return_value=None):
                self.assertFalse(is_model_cached(missing))

    def test_is_model_cached_empty_string_returns_false(self) -> None:
        self.assertFalse(is_model_cached(""))
        self.assertFalse(is_model_cached("   "))

    def test_is_model_cached_hf_snapshot_with_and_without_safetensors(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            snapshot = Path(temp_dir) / "snapshot"
            snapshot.mkdir()
            config_file = snapshot / "config.json"
            config_file.write_text("{}", encoding="utf-8")

            with patch(
                "huggingface_hub.try_to_load_from_cache",
                return_value=str(config_file),
            ):
                self.assertFalse(is_model_cached("mlx-community/example"))

                (snapshot / "model.safetensors").write_bytes(b"weights")
                self.assertTrue(is_model_cached("mlx-community/example"))

    def test_is_model_cached_handles_sentinel_and_errors(self) -> None:
        with patch("huggingface_hub.try_to_load_from_cache", return_value=object()):
            self.assertFalse(is_model_cached("mlx-community/example"))

        with patch(
            "huggingface_hub.try_to_load_from_cache",
            side_effect=RuntimeError("cache corrupted"),
        ):
            self.assertFalse(is_model_cached("mlx-community/example"))


class ModelsFormattingTests(unittest.TestCase):
    def test_format_models_table_without_cache_check(self) -> None:
        output = format_models_table(active_model_id="nano", check_cache=False)
        lines = output.splitlines()

        self.assertTrue(lines[0].startswith("PRESET"))
        for col in ("PRESET", "MODEL", "LANGUAGES", "RAM", "SPEED", "STATUS"):
            self.assertIn(col, lines[0])
        for line in lines:
            self.assertEqual(line, line.rstrip())

        nano_line = next(line for line in lines if line.startswith("nano "))
        default_line = next(line for line in lines if line.startswith("default "))
        self.assertTrue(nano_line.endswith("active"))
        self.assertTrue(default_line.endswith("-"))
        self.assertIn(
            "Use with: fonia audio.m4a -m <preset>  |  fonia daemon restart -m <preset>",
            output,
        )

    def test_format_models_table_with_cache_and_active_precedence(self) -> None:
        def fake_cached(model_id: str) -> bool:
            return model_id in {DEFAULT_MODEL_ID, BF16_MODEL_ID}

        with patch("fonia.models.is_model_cached", side_effect=fake_cached):
            output = format_models_table(active_model_id=DEFAULT_MODEL_ID, check_cache=True)

        lines = output.splitlines()
        default_line = next(line for line in lines if line.startswith("default "))
        bf16_line = next(line for line in lines if line.startswith("bf16 "))
        qwen_line = next(line for line in lines if line.startswith("qwen "))
        self.assertTrue(default_line.endswith("active"))
        self.assertTrue(bf16_line.endswith("cached"))
        self.assertTrue(qwen_line.endswith("-"))

    def test_format_languages_table_for_cohere_v2_presets(self) -> None:
        default_output = format_languages_table()
        self.assertIn("default", default_output)
        self.assertIn(DEFAULT_MODEL_ID, default_output)
        self.assertIn("CODE", default_output)
        self.assertIn("LANGUAGE", default_output)
        for code, name in COHERE_V2_LANGUAGES.items():
            self.assertIn(code, default_output)
            self.assertIn(name, default_output)

        bf16_output = format_languages_table(BF16_MODEL_ID)
        self.assertIn("bf16", bf16_output)
        self.assertIn("Italian", bf16_output)

    def test_format_languages_table_for_open_and_custom_models(self) -> None:
        parakeet_output = format_languages_table("parakeet")
        self.assertIn("25 European", parakeet_output)
        self.assertIn("fonia audio.m4a -m parakeet", parakeet_output)

        qwen_output = format_languages_table("qwen3")
        self.assertIn("30 + auto", qwen_output)
        self.assertIn("fonia audio.m4a -m qwen", qwen_output)

        whisper_output = format_languages_table("whisper")
        self.assertIn("99 + auto", whisper_output)
        self.assertIn("fonia audio.m4a -m whisper", whisper_output)

        custom_output = format_languages_table("org/custom-asr")
        self.assertIn("org/custom-asr", custom_output)
        self.assertIn("Use with: fonia audio.m4a -m org/custom-asr", custom_output)


if __name__ == "__main__":
    unittest.main()
