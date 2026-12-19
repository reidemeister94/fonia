from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

DEFAULT_MODEL_PRESET = "default"
DEFAULT_MODEL_ID = "mlx-community/cohere-transcribe-2.0-8bit"
BF16_MODEL_ID = "CohereLabs/cohere-transcribe-2.0"
DEFAULT_LANGUAGE = "auto"

COHERE_V2_LANGUAGES: dict[str, str] = {
    "auto": "Auto-detect",
    "ar": "Arabic",
    "de": "German",
    "el": "Greek",
    "en": "English",
    "es": "Spanish",
    "fr": "French",
    "it": "Italian",
    "ja": "Japanese",
    "ko": "Korean",
    "nl": "Dutch",
    "pl": "Polish",
    "pt": "Portuguese",
    "vi": "Vietnamese",
    "zh": "Chinese",
}

ISO_LANGUAGE_NAMES: dict[str, str] = {
    "ar": "Arabic",
    "bg": "Bulgarian",
    "ca": "Catalan",
    "cs": "Czech",
    "da": "Danish",
    "de": "German",
    "el": "Greek",
    "en": "English",
    "es": "Spanish",
    "et": "Estonian",
    "fa": "Persian",
    "fi": "Finnish",
    "fr": "French",
    "he": "Hebrew",
    "hi": "Hindi",
    "hr": "Croatian",
    "hu": "Hungarian",
    "id": "Indonesian",
    "it": "Italian",
    "ja": "Japanese",
    "ko": "Korean",
    "lt": "Lithuanian",
    "lv": "Latvian",
    "mk": "Macedonian",
    "ms": "Malay",
    "mt": "Maltese",
    "nl": "Dutch",
    "no": "Norwegian",
    "pl": "Polish",
    "pt": "Portuguese",
    "ro": "Romanian",
    "ru": "Russian",
    "sk": "Slovak",
    "sl": "Slovenian",
    "sv": "Swedish",
    "th": "Thai",
    "tl": "Filipino",
    "tr": "Turkish",
    "uk": "Ukrainian",
    "vi": "Vietnamese",
    "zh": "Chinese",
}

_COHERE_V2_SUPPORTED_LANGUAGES: tuple[str, ...] = tuple(COHERE_V2_LANGUAGES)


@dataclass(frozen=True)
class ModelPreset:
    name: str
    aliases: tuple[str, ...]
    model_id: str
    engine: str
    languages_label: str
    supported_languages: tuple[str, ...] | None
    active_ram: str
    speed: str
    supports_clean_verbatim: bool
    description: str


MODEL_PRESETS: tuple[ModelPreset, ...] = (
    ModelPreset(
        name="default",
        aliases=("8bit", "cohere"),
        model_id=DEFAULT_MODEL_ID,
        engine="Batched MLX",
        languages_label="14 + auto",
        supported_languages=_COHERE_V2_SUPPORTED_LANGUAGES,
        active_ram="~2.3 GiB",
        speed="~88x RT",
        supports_clean_verbatim=True,
        description="Best quality-to-speed balance; 0% hallucinations on silence.",
    ),
    ModelPreset(
        name="bf16",
        aliases=("cohere-bf16",),
        model_id=BF16_MODEL_ID,
        engine="Batched MLX",
        languages_label="14 + auto",
        supported_languages=_COHERE_V2_SUPPORTED_LANGUAGES,
        active_ram="~4.1 GiB",
        speed="~55x RT",
        supports_clean_verbatim=True,
        description="Full BF16 precision Cohere Transcribe 2.",
    ),
    ModelPreset(
        name="nano",
        aliases=("fast", "cohere-nano"),
        model_id="mlx-community/cohere-transcribe-2.0-nano-8bit",
        engine="Batched MLX",
        languages_label="14 + auto",
        supported_languages=_COHERE_V2_SUPPORTED_LANGUAGES,
        active_ram="~0.7 GiB",
        speed="~113x RT",
        supports_clean_verbatim=True,
        description="Ultra-lightweight 450M model for low-RAM machines.",
    ),
    ModelPreset(
        name="parakeet",
        aliases=("parakeet-v3",),
        model_id="mlx-community/parakeet-tdt-0.6b-v3",
        engine="MLX-Audio",
        languages_label="25 European",
        supported_languages=None,
        active_ram="~1.5 GiB",
        speed="~100x+ RT",
        supports_clean_verbatim=False,
        description="Fast NVIDIA Parakeet TDT covering 25 European languages.",
    ),
    ModelPreset(
        name="qwen",
        aliases=("qwen3",),
        model_id="mlx-community/Qwen3-ASR-1.7B-8bit",
        engine="MLX-Audio",
        languages_label="30 + auto",
        supported_languages=None,
        active_ram="~2.5 GiB",
        speed="~30x RT",
        supports_clean_verbatim=False,
        description="30-language ASR with strong Asian dialect coverage.",
    ),
    ModelPreset(
        name="whisper",
        aliases=("whisper-turbo",),
        model_id="mlx-community/whisper-large-v3-turbo-asr-fp16",
        engine="MLX-Audio",
        languages_label="99 + auto",
        supported_languages=None,
        active_ram="~1.6 GiB",
        speed="~40x RT",
        supports_clean_verbatim=False,
        description="99-language fallback for languages outside Cohere and Parakeet.",
    ),
)

_PRESET_BY_KEY: dict[str, ModelPreset] = {
    key.lower(): preset for preset in MODEL_PRESETS for key in (preset.name, *preset.aliases)
}

_PRESET_BY_MODEL_ID: dict[str, ModelPreset] = {preset.model_id: preset for preset in MODEL_PRESETS}

_OPEN_LANGUAGE_EXAMPLES: dict[str, str] = {
    "parakeet": "fonia audio.m4a -m parakeet",
    "qwen": "fonia audio.m4a -m qwen -l zh",
    "whisper": "fonia audio.m4a -m whisper -l uk",
}


def resolve_model_id(value: str) -> str:
    """Resolve a preset name or alias to its model ID, passing custom paths through verbatim."""
    cleaned = value.strip()
    preset = _PRESET_BY_KEY.get(cleaned.lower())
    return preset.model_id if preset is not None else cleaned


def get_model_preset(value: str) -> ModelPreset | None:
    """Return the ModelPreset matching a preset name, alias, or exact model_id."""
    cleaned = value.strip()
    if not cleaned:
        return None
    preset = _PRESET_BY_KEY.get(cleaned.lower())
    if preset is not None:
        return preset
    return _PRESET_BY_MODEL_ID.get(cleaned)


def is_model_cached(model_id: str) -> bool:
    """Return True if a local path exists or HF cache has config.json and *.safetensors."""
    cleaned = model_id.strip()
    if not cleaned:
        return False
    try:
        if Path(cleaned).exists():
            return True
        from huggingface_hub import try_to_load_from_cache

        cached_config = try_to_load_from_cache(cleaned, "config.json")
        if isinstance(cached_config, str):
            snapshot_dir = Path(cached_config).parent
            return any(snapshot_dir.glob("*.safetensors"))
    except Exception:
        return False
    return False


def _format_aligned_table(headers: tuple[str, ...], rows: Sequence[tuple[str, ...]]) -> str:
    widths = [
        max(len(headers[col]), *(len(row[col]) for row in rows)) for col in range(len(headers))
    ]
    lines = [_format_row(headers, widths)]
    lines.extend(_format_row(row, widths) for row in rows)
    return "\n".join(lines)


def _format_row(cells: tuple[str, ...], widths: list[int]) -> str:
    parts = [cell.ljust(widths[idx]) for idx, cell in enumerate(cells[:-1])]
    parts.append(cells[-1])
    return "  ".join(parts)


def format_models_table(
    active_model_id: str | None = None,
    *,
    check_cache: bool = True,
) -> str:
    """Format an aligned plain-text table of available model presets and their status."""
    resolved_active = resolve_model_id(active_model_id) if active_model_id else None
    headers = ("PRESET", "MODEL", "LANGUAGES", "RAM", "SPEED", "STATUS")
    rows: list[tuple[str, ...]] = []
    for preset in MODEL_PRESETS:
        if resolved_active is not None and preset.model_id == resolved_active:
            status = "active"
        elif check_cache and is_model_cached(preset.model_id):
            status = "cached"
        else:
            status = "-"
        rows.append(
            (
                preset.name,
                preset.model_id,
                preset.languages_label,
                preset.active_ram,
                preset.speed,
                status,
            )
        )
    table = _format_aligned_table(headers, rows)
    hint = "Use with: fonia audio.m4a -m <preset>  |  fonia daemon restart -m <preset>"
    return f"{table}\n\n{hint}"


def format_languages_table(model_value: str | None = None) -> str:
    """Format supported languages for a preset or summarize coverage for open/custom models."""
    target = DEFAULT_MODEL_PRESET if model_value is None else model_value.strip()
    if not target:
        target = DEFAULT_MODEL_PRESET

    preset = get_model_preset(target)
    if preset is not None and preset.supported_languages is not None:
        rows = [(code, COHERE_V2_LANGUAGES[code]) for code in preset.supported_languages]
        table = _format_aligned_table(("CODE", "LANGUAGE"), rows)
        header = f"Supported languages for {preset.name} ({preset.model_id}):"
        hint = f"Use with: fonia audio.m4a -m {preset.name} -l <code|auto>"
        return f"{header}\n\n{table}\n\n{hint}"

    if preset is not None:
        example = _OPEN_LANGUAGE_EXAMPLES.get(
            preset.name, f"fonia audio.m4a -m {preset.name} -l <code|auto>"
        )
        return (
            f"Languages for {preset.name} ({preset.model_id}): {preset.languages_label}\n"
            f"{preset.description}\n\n"
            f"Use with: {example}"
        )

    resolved = resolve_model_id(target)
    return (
        f"Languages for custom model ({resolved}): model-defined\n"
        "Language support depends on the custom model checkpoint.\n\n"
        f"Use with: fonia audio.m4a -m {resolved} -l <code|auto>"
    )
