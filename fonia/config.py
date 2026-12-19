from __future__ import annotations

import json
import math
import os
import tomllib
from dataclasses import dataclass
from pathlib import Path

from fonia.models import DEFAULT_LANGUAGE, DEFAULT_MODEL_PRESET, resolve_model_id

VALID_CONFIG_KEYS: tuple[str, ...] = (
    "language",
    "model",
    "verbatim",
    "max_new_tokens",
    "adaptive_silence",
    "silence_threshold",
    "live_pause_seconds",
)

_TRUE_VALUES = frozenset({"true", "1", "yes", "on"})
_FALSE_VALUES = frozenset({"false", "0", "no", "off"})

_ENV_VAR_BY_KEY: dict[str, str] = {
    "language": "FONIA_LANGUAGE",
    "model": "FONIA_MODEL",
    "verbatim": "FONIA_VERBATIM",
    "max_new_tokens": "FONIA_MAX_NEW_TOKENS",
    "adaptive_silence": "FONIA_ADAPTIVE_SILENCE",
    "silence_threshold": "FONIA_SILENCE_THRESHOLD",
    "live_pause_seconds": "FONIA_LIVE_PAUSE_SECONDS",
}


class ConfigError(ValueError):
    """Raised when Fonia configuration is invalid or malformed."""


@dataclass(frozen=True)
class FoniaConfig:
    language: str = DEFAULT_LANGUAGE
    model: str = DEFAULT_MODEL_PRESET
    verbatim: bool = False
    max_new_tokens: int = 512
    adaptive_silence: bool = False
    silence_threshold: float = 0.008
    live_pause_seconds: float = 2.0


def config_path() -> Path:
    """Return the path to Fonia's TOML config file."""
    override = os.environ.get("FONIA_CONFIG")
    if override and override.strip():
        return Path(override.strip()).expanduser()
    return Path.home() / ".config" / "fonia" / "config.toml"


def _validate_key(key: str) -> None:
    if key not in VALID_CONFIG_KEYS:
        valid = ", ".join(VALID_CONFIG_KEYS)
        raise ConfigError(f"Unknown config key {key!r}. Valid keys: {valid}")


def _parse_bool(key: str, raw: str) -> bool:
    lowered = raw.strip().lower()
    if lowered in _TRUE_VALUES:
        return True
    if lowered in _FALSE_VALUES:
        return False
    raise ConfigError(
        f"Invalid boolean for {key!r}: {raw!r} (use true/false, yes/no, on/off, or 1/0)"
    )


def _parse_positive_int(key: str, raw: str) -> int:
    try:
        value = int(raw.strip())
    except ValueError as exc:
        raise ConfigError(f"Invalid integer for {key!r}: {raw!r}") from exc
    if value <= 0:
        raise ConfigError(f"Config key {key!r} must be > 0, got {value}")
    return value


def _parse_float(key: str, raw: str, *, allow_zero: bool) -> float:
    try:
        value = float(raw.strip())
    except ValueError as exc:
        raise ConfigError(f"Invalid number for {key!r}: {raw!r}") from exc
    if not math.isfinite(value):
        raise ConfigError(f"Config key {key!r} must be finite, got {raw!r}")
    if allow_zero and value < 0.0:
        raise ConfigError(f"Config key {key!r} must be >= 0, got {value}")
    if not allow_zero and value <= 0.0:
        raise ConfigError(f"Config key {key!r} must be > 0, got {value}")
    return value


def _parse_non_empty_str(key: str, raw: str) -> str:
    cleaned = raw.strip()
    if not cleaned:
        raise ConfigError(f"Config key {key!r} must be a non-empty string")
    return cleaned


def parse_config_value(key: str, raw: str) -> object:
    """Validate *key* and parse *raw* string into its typed config value."""
    _validate_key(key)
    if key in ("verbatim", "adaptive_silence"):
        return _parse_bool(key, raw)
    if key == "max_new_tokens":
        return _parse_positive_int(key, raw)
    if key == "silence_threshold":
        return _parse_float(key, raw, allow_zero=True)
    if key == "live_pause_seconds":
        return _parse_float(key, raw, allow_zero=False)
    return _parse_non_empty_str(key, raw)


def _coerce_bool(key: str, value: object) -> bool:
    if isinstance(value, bool):
        return value
    raise ConfigError(f"Config key {key!r} must be a boolean, got {type(value).__name__}")


def _coerce_positive_int(key: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigError(f"Config key {key!r} must be an integer, got {type(value).__name__}")
    if value <= 0:
        raise ConfigError(f"Config key {key!r} must be > 0, got {value}")
    return value


def _coerce_float(key: str, value: object, *, allow_zero: bool) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ConfigError(f"Config key {key!r} must be a number, got {type(value).__name__}")
    result = float(value)
    if not math.isfinite(result):
        raise ConfigError(f"Config key {key!r} must be finite, got {value!r}")
    if allow_zero and result < 0.0:
        raise ConfigError(f"Config key {key!r} must be >= 0, got {result}")
    if not allow_zero and result <= 0.0:
        raise ConfigError(f"Config key {key!r} must be > 0, got {result}")
    return result


def _coerce_non_empty_str(key: str, value: object) -> str:
    if not isinstance(value, str):
        raise ConfigError(f"Config key {key!r} must be a string, got {type(value).__name__}")
    return _parse_non_empty_str(key, value)


def read_config_file(path: Path | None = None) -> dict[str, object]:
    """Read and parse the TOML config file; return {} if the file does not exist."""
    target = config_path() if path is None else path
    if not target.exists():
        return {}
    try:
        text = target.read_text(encoding="utf-8")
        parsed = tomllib.loads(text)
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError) as exc:
        raise ConfigError(f"Failed to read config file {target}: {exc}") from exc
    return dict(parsed)


def load_config(path: Path | None = None) -> FoniaConfig:
    """Load config from TOML file defaults and overlay FONIA_* environment variables."""
    defaults = FoniaConfig()
    data = read_config_file(path)

    language = (
        _coerce_non_empty_str("language", data["language"])
        if "language" in data
        else defaults.language
    )
    model = _coerce_non_empty_str("model", data["model"]) if "model" in data else defaults.model
    verbatim = (
        _coerce_bool("verbatim", data["verbatim"]) if "verbatim" in data else defaults.verbatim
    )
    max_new_tokens = (
        _coerce_positive_int("max_new_tokens", data["max_new_tokens"])
        if "max_new_tokens" in data
        else defaults.max_new_tokens
    )
    adaptive_silence = (
        _coerce_bool("adaptive_silence", data["adaptive_silence"])
        if "adaptive_silence" in data
        else defaults.adaptive_silence
    )
    silence_threshold = (
        _coerce_float("silence_threshold", data["silence_threshold"], allow_zero=True)
        if "silence_threshold" in data
        else defaults.silence_threshold
    )
    live_pause_seconds = (
        _coerce_float("live_pause_seconds", data["live_pause_seconds"], allow_zero=False)
        if "live_pause_seconds" in data
        else defaults.live_pause_seconds
    )

    if env_val := os.environ.get(_ENV_VAR_BY_KEY["language"]):
        language = _parse_non_empty_str("language", env_val)
    if env_val := os.environ.get(_ENV_VAR_BY_KEY["model"]):
        model = _parse_non_empty_str("model", env_val)
    if env_val := os.environ.get(_ENV_VAR_BY_KEY["verbatim"]):
        verbatim = _parse_bool("verbatim", env_val)
    if env_val := os.environ.get(_ENV_VAR_BY_KEY["max_new_tokens"]):
        max_new_tokens = _parse_positive_int("max_new_tokens", env_val)
    if env_val := os.environ.get(_ENV_VAR_BY_KEY["adaptive_silence"]):
        adaptive_silence = _parse_bool("adaptive_silence", env_val)
    if env_val := os.environ.get(_ENV_VAR_BY_KEY["silence_threshold"]):
        silence_threshold = _parse_float("silence_threshold", env_val, allow_zero=True)
    if env_val := os.environ.get(_ENV_VAR_BY_KEY["live_pause_seconds"]):
        live_pause_seconds = _parse_float("live_pause_seconds", env_val, allow_zero=False)

    return FoniaConfig(
        language=language,
        model=model,
        verbatim=verbatim,
        max_new_tokens=max_new_tokens,
        adaptive_silence=adaptive_silence,
        silence_threshold=silence_threshold,
        live_pause_seconds=live_pause_seconds,
    )


def _format_toml_value(value: object) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return repr(value)
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False).replace("\x7f", "\\u007f")
    raise ConfigError(f"Cannot serialize config value of type {type(value).__name__}")


def _write_config_file(path: Path, data: dict[str, object]) -> None:
    ordered_keys = [key for key in VALID_CONFIG_KEYS if key in data]
    lines = [f"{key} = {_format_toml_value(data[key])}" for key in ordered_keys]
    content = "\n".join(lines) + ("\n" if lines else "")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def set_config_value(key: str, raw: str, path: Path | None = None) -> FoniaConfig:
    """Validate and persist a config key to TOML, returning the reloaded FoniaConfig."""
    parsed = parse_config_value(key, raw)
    target = config_path() if path is None else path
    data = read_config_file(target)
    data[key] = parsed
    _write_config_file(target, data)
    return load_config(target)


def unset_config_value(key: str, path: Path | None = None) -> FoniaConfig:
    """Remove a config key from TOML and return the reloaded FoniaConfig."""
    _validate_key(key)
    target = config_path() if path is None else path
    if target.exists():
        data = read_config_file(target)
        if key in data:
            del data[key]
            _write_config_file(target, data)
    return load_config(target)


def reset_config(path: Path | None = None) -> None:
    """Remove the config file if it exists."""
    target = config_path() if path is None else path
    target.unlink(missing_ok=True)


def format_config(cfg: FoniaConfig, path: Path) -> str:
    """Format the effective FoniaConfig for human-readable display."""
    resolved_model_id = resolve_model_id(cfg.model)
    entries: list[tuple[str, str]] = [
        ("language", cfg.language),
        ("model", cfg.model),
        ("model_id", resolved_model_id),
        ("verbatim", "true" if cfg.verbatim else "false"),
        ("max_new_tokens", str(cfg.max_new_tokens)),
        ("adaptive_silence", "true" if cfg.adaptive_silence else "false"),
        ("silence_threshold", str(cfg.silence_threshold)),
        ("live_pause_seconds", str(cfg.live_pause_seconds)),
    ]
    width = max(len(key) for key, _ in entries)
    lines = [f"Config file: {path}", ""]
    lines.extend(f"{key.ljust(width)}  {value}" for key, value in entries)
    return "\n".join(lines)
