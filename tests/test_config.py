from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fonia.config import (
    VALID_CONFIG_KEYS,
    ConfigError,
    FoniaConfig,
    config_path,
    format_config,
    load_config,
    parse_config_value,
    read_config_file,
    reset_config,
    set_config_value,
    unset_config_value,
)
from fonia.models import DEFAULT_LANGUAGE, DEFAULT_MODEL_ID, DEFAULT_MODEL_PRESET

_ALL_FONIA_ENV_VARS = (
    "FONIA_CONFIG",
    "FONIA_LANGUAGE",
    "FONIA_MODEL",
    "FONIA_VERBATIM",
    "FONIA_MAX_NEW_TOKENS",
    "FONIA_ADAPTIVE_SILENCE",
    "FONIA_SILENCE_THRESHOLD",
    "FONIA_LIVE_PAUSE_SECONDS",
)


def _clean_env(**overrides: str) -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k not in _ALL_FONIA_ENV_VARS}
    env.update(overrides)
    return env


class ConfigPathTests(unittest.TestCase):
    def test_default_config_path(self) -> None:
        with patch.dict(os.environ, _clean_env(), clear=True):
            self.assertEqual(config_path(), Path.home() / ".config" / "fonia" / "config.toml")

    def test_env_override_config_path_expands_user(self) -> None:
        with patch.dict(os.environ, _clean_env(FONIA_CONFIG="~/custom/fonia.toml"), clear=True):
            self.assertEqual(config_path(), Path("~/custom/fonia.toml").expanduser())

    def test_blank_env_override_falls_back_to_default(self) -> None:
        with patch.dict(os.environ, _clean_env(FONIA_CONFIG="   "), clear=True):
            self.assertEqual(config_path(), Path.home() / ".config" / "fonia" / "config.toml")


class ParseConfigValueTests(unittest.TestCase):
    def test_valid_keys_tuple(self) -> None:
        self.assertEqual(
            VALID_CONFIG_KEYS,
            (
                "language",
                "model",
                "verbatim",
                "max_new_tokens",
                "adaptive_silence",
                "silence_threshold",
                "live_pause_seconds",
            ),
        )

    def test_parse_booleans(self) -> None:
        for key in ("verbatim", "adaptive_silence"):
            for raw in ("true", "TRUE", "1", "yes", "On", "  yes  "):
                self.assertIs(parse_config_value(key, raw), True)
            for raw in ("false", "FALSE", "0", "no", "Off", "  0  "):
                self.assertIs(parse_config_value(key, raw), False)
            with self.assertRaises(ConfigError):
                parse_config_value(key, "maybe")

    def test_parse_max_new_tokens(self) -> None:
        self.assertEqual(parse_config_value("max_new_tokens", "256"), 256)
        self.assertEqual(parse_config_value("max_new_tokens", " 1024 "), 1024)
        for bad in ("0", "-10", "12.5", "abc", ""):
            with self.assertRaises(ConfigError):
                parse_config_value("max_new_tokens", bad)

    def test_parse_floats(self) -> None:
        self.assertEqual(parse_config_value("silence_threshold", "0"), 0.0)
        self.assertEqual(parse_config_value("silence_threshold", "0.015"), 0.015)
        for bad in ("-0.001", "nan", "inf", "-inf", "abc"):
            with self.assertRaises(ConfigError):
                parse_config_value("silence_threshold", bad)

        self.assertEqual(parse_config_value("live_pause_seconds", "1.5"), 1.5)
        for bad in ("0", "0.0", "-2.0", "nan", "inf", "abc"):
            with self.assertRaises(ConfigError):
                parse_config_value("live_pause_seconds", bad)

    def test_parse_strings_and_unknown_key(self) -> None:
        self.assertEqual(parse_config_value("language", "  it  "), "it")
        self.assertEqual(parse_config_value("model", "  nano  "), "nano")
        with self.assertRaises(ConfigError):
            parse_config_value("language", "   ")
        with self.assertRaises(ConfigError):
            parse_config_value("model", "")
        with self.assertRaises(ConfigError):
            parse_config_value("nonexistent", "val")


class ConfigFileAndEnvTests(unittest.TestCase):
    def test_missing_file_returns_empty_and_defaults(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            cfg_file = Path(temp_dir) / "missing.toml"
            with patch.dict(os.environ, _clean_env(), clear=True):
                self.assertEqual(read_config_file(cfg_file), {})
                cfg = load_config(cfg_file)
                self.assertEqual(
                    cfg,
                    FoniaConfig(
                        language=DEFAULT_LANGUAGE,
                        model=DEFAULT_MODEL_PRESET,
                        verbatim=False,
                        max_new_tokens=512,
                        adaptive_silence=False,
                        silence_threshold=0.008,
                        live_pause_seconds=2.0,
                    ),
                )

    def test_set_round_trip_and_unset_and_reset(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            cfg_file = Path(temp_dir) / "nested" / "dir" / "config.toml"
            with patch.dict(os.environ, _clean_env(), clear=True):
                cfg = set_config_value("language", "it", cfg_file)
                self.assertEqual(cfg.language, "it")
                self.assertTrue(cfg_file.exists())

                cfg = set_config_value("model", 'custom/"quoted"\\model', cfg_file)
                self.assertEqual(cfg.model, 'custom/"quoted"\\model')

                cfg = set_config_value("verbatim", "yes", cfg_file)
                cfg = set_config_value("max_new_tokens", "768", cfg_file)
                cfg = set_config_value("adaptive_silence", "on", cfg_file)
                cfg = set_config_value("silence_threshold", "0.0", cfg_file)
                cfg = set_config_value("live_pause_seconds", "3.25", cfg_file)

                self.assertEqual(
                    cfg,
                    FoniaConfig(
                        language="it",
                        model='custom/"quoted"\\model',
                        verbatim=True,
                        max_new_tokens=768,
                        adaptive_silence=True,
                        silence_threshold=0.0,
                        live_pause_seconds=3.25,
                    ),
                )

                # Reload from disk to verify TOML round-trip
                self.assertEqual(load_config(cfg_file), cfg)

                # Unset reverts single key to default while keeping others
                reloaded = unset_config_value("verbatim", cfg_file)
                self.assertFalse(reloaded.verbatim)
                self.assertEqual(reloaded.language, "it")
                self.assertEqual(reloaded.max_new_tokens, 768)

                # Unset unknown key raises ConfigError
                with self.assertRaises(ConfigError):
                    unset_config_value("bad_key", cfg_file)

                # Reset removes the config file
                reset_config(cfg_file)
                self.assertFalse(cfg_file.exists())

                # Reset and unset on missing file are safe no-ops
                reset_config(cfg_file)
                self.assertEqual(unset_config_value("language", cfg_file), FoniaConfig())
                self.assertFalse(cfg_file.exists())

    def test_env_vars_override_toml_file(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            cfg_file = Path(temp_dir) / "config.toml"
            cfg_file.write_text(
                "\n".join(
                    [
                        'language = "fr"',
                        'model = "nano"',
                        "verbatim = false",
                        "max_new_tokens = 256",
                        "adaptive_silence = false",
                        "silence_threshold = 0.01",
                        "live_pause_seconds = 1.5",
                        'unknown_future_key = "ignored"',
                    ]
                )
                + "\n",
                encoding="utf-8",
            )

            env = _clean_env(
                FONIA_LANGUAGE="es",
                FONIA_MODEL="qwen",
                FONIA_VERBATIM="1",
                FONIA_MAX_NEW_TOKENS="1024",
                FONIA_ADAPTIVE_SILENCE="true",
                FONIA_SILENCE_THRESHOLD="0.02",
                FONIA_LIVE_PAUSE_SECONDS="4.5",
            )
            with patch.dict(os.environ, env, clear=True):
                cfg = load_config(cfg_file)

            self.assertEqual(
                cfg,
                FoniaConfig(
                    language="es",
                    model="qwen",
                    verbatim=True,
                    max_new_tokens=1024,
                    adaptive_silence=True,
                    silence_threshold=0.02,
                    live_pause_seconds=4.5,
                ),
            )

    def test_malformed_toml_and_invalid_values_raise_config_error(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            cfg_file = Path(temp_dir) / "config.toml"
            cfg_file.write_text("language = [unterminated\n", encoding="utf-8")
            with patch.dict(os.environ, _clean_env(), clear=True):
                with self.assertRaises(ConfigError):
                    read_config_file(cfg_file)
                with self.assertRaises(ConfigError):
                    load_config(cfg_file)

            bad_cases = [
                'verbatim = "true"\n',
                "max_new_tokens = true\n",
                "max_new_tokens = 0\n",
                "silence_threshold = -0.1\n",
                "silence_threshold = false\n",
                "live_pause_seconds = 0\n",
                "language = 123\n",
                'model = "   "\n',
            ]
            for toml_body in bad_cases:
                cfg_file.write_text(toml_body, encoding="utf-8")
                with (
                    patch.dict(os.environ, _clean_env(), clear=True),
                    self.assertRaises(ConfigError),
                ):
                    load_config(cfg_file)

            cfg_file.write_text('language = "it"\n', encoding="utf-8")
            with (
                patch.dict(os.environ, _clean_env(FONIA_MAX_NEW_TOKENS="-5"), clear=True),
                self.assertRaises(ConfigError),
            ):
                load_config(cfg_file)

    def test_format_config_shows_path_keys_and_resolved_model_id(self) -> None:
        cfg = FoniaConfig(language="it", model="default", verbatim=True)
        path = Path("/tmp/fonia/config.toml")
        output = format_config(cfg, path)

        self.assertIn("Config file: /tmp/fonia/config.toml", output)
        self.assertIn("language", output)
        self.assertIn("it", output)
        self.assertIn("model_id", output)
        self.assertIn(DEFAULT_MODEL_ID, output)
        self.assertIn("verbatim", output)
        self.assertIn("true", output)
        for line in output.splitlines():
            self.assertEqual(line, line.rstrip())


if __name__ == "__main__":
    unittest.main()
