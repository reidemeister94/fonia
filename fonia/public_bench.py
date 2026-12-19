from __future__ import annotations

import json
import os
import statistics
import subprocess
import sys
import time
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from fonia.audio import load_audio_from_bytes, load_audio_waveform
from fonia.bench import (
    collect_environment_metadata,
    compute_cer,
    compute_wer,
    generate_pink_noise,
    normalize_text,
)
from fonia.models import DEFAULT_MODEL_ID, resolve_model_id

PUBLIC_DATASET = "openslr/librispeech_asr"
PUBLIC_CONFIG = "clean"
PUBLIC_SPLIT = "test"
PUBLIC_SPEAKER_ID = 6930
PUBLIC_CHAPTER_ID = 75918
PUBLIC_CLIP_ID = f"librispeech_test_clean_{PUBLIC_SPEAKER_ID}_{PUBLIC_CHAPTER_ID}"
PUBLIC_LANGUAGE = "en"
PUBLIC_GAP_SECONDS = 0.35
DEFAULT_PUBLIC_ENGINES: tuple[str, ...] = ("fonia", "stock", "whisper", "parakeet")

_HF_ROWS_URL = (
    f"https://datasets-server.huggingface.co/rows"
    f"?dataset={PUBLIC_DATASET}&config={PUBLIC_CONFIG}&split={PUBLIC_SPLIT}&offset=0&length=30"
)
_USER_AGENT = "fonia-bench/0.2"


@dataclass(frozen=True)
class EngineSpec:
    key: str
    label: str
    model_id: str
    mode: str  # "fonia" | "stock_cohere" | "mlx_audio"


ENGINE_SPECS: dict[str, EngineSpec] = {
    "fonia": EngineSpec(
        key="fonia",
        label="Fonia batched MLX (Cohere 2 8-bit)",
        model_id=DEFAULT_MODEL_ID,
        mode="fonia",
    ),
    "stock": EngineSpec(
        key="stock",
        label="Stock mlx-audio (Cohere 2 8-bit)",
        model_id=DEFAULT_MODEL_ID,
        mode="stock_cohere",
    ),
    "bf16": EngineSpec(
        key="bf16",
        label="Fonia batched MLX (Cohere 2 BF16)",
        model_id=resolve_model_id("bf16"),
        mode="fonia",
    ),
    "nano": EngineSpec(
        key="nano",
        label="Fonia batched MLX (Cohere 2 Nano 8-bit)",
        model_id=resolve_model_id("nano"),
        mode="fonia",
    ),
    "whisper": EngineSpec(
        key="whisper",
        label="Whisper Large v3 Turbo (mlx-audio)",
        model_id=resolve_model_id("whisper"),
        mode="mlx_audio",
    ),
    "parakeet": EngineSpec(
        key="parakeet",
        label="Parakeet TDT 0.6B v3 (mlx-audio)",
        model_id=resolve_model_id("parakeet"),
        mode="mlx_audio",
    ),
    "qwen": EngineSpec(
        key="qwen",
        label="Qwen3-ASR 1.7B 8-bit (mlx-audio)",
        model_id=resolve_model_id("qwen"),
        mode="mlx_audio",
    ),
}


def bench_cache_dir() -> Path:
    override = os.environ.get("FONIA_BENCH_CACHE")
    if override and override.strip():
        return Path(override.strip()).expanduser()
    return Path.home() / ".cache" / "fonia" / "bench"


def _http_get_bytes(url: str, *, timeout: float = 30.0) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return bytes(response.read())


def ensure_public_benchmark_clip(cache_dir: Path | None = None) -> tuple[Path, Path]:
    """Download and cache the public LibriSpeech test-clean chapter WAV and reference transcript."""
    target_dir = cache_dir or bench_cache_dir()
    wav_path = target_dir / f"{PUBLIC_CLIP_ID}.wav"
    ref_path = target_dir / f"{PUBLIC_CLIP_ID}.txt"
    if wav_path.is_file() and ref_path.is_file():
        return wav_path, ref_path

    target_dir.mkdir(parents=True, exist_ok=True)
    raw_json = _http_get_bytes(_HF_ROWS_URL)
    payload = json.loads(raw_json.decode("utf-8"))
    rows = payload.get("rows", [])

    utterances: list[tuple[str, str, str]] = []
    for entry in rows:
        rec = entry.get("row", {})
        if (
            rec.get("speaker_id") == PUBLIC_SPEAKER_ID
            and rec.get("chapter_id") == PUBLIC_CHAPTER_ID
        ):
            audio_entries = rec.get("audio") or []
            src_url = audio_entries[0].get("src") if audio_entries else None
            text = str(rec.get("text", "")).strip()
            utt_id = str(rec.get("id", ""))
            if src_url and text:
                utterances.append((utt_id, src_url, text))

    if not utterances:
        raise RuntimeError(
            f"Could not fetch utterances for {PUBLIC_DATASET} "
            f"(speaker {PUBLIC_SPEAKER_ID}, chapter {PUBLIC_CHAPTER_ID})."
        )

    utterances.sort(key=lambda item: item[0])
    gap = np.zeros(round(PUBLIC_GAP_SECONDS * 16000), dtype=np.float32)
    segments: list[np.ndarray] = []
    texts: list[str] = []

    for idx, (_utt_id, src_url, text) in enumerate(utterances):
        audio_bytes = _http_get_bytes(src_url)
        loaded = load_audio_from_bytes(audio_bytes, sample_rate=16000)
        samples = np.asarray(loaded.samples, dtype=np.float32).reshape(-1)
        if idx > 0:
            segments.append(gap)
        segments.append(samples)
        texts.append(text)

    combined = np.concatenate(segments)
    sf.write(str(wav_path), combined, 16000, subtype="PCM_16")
    ref_path.write_text(" ".join(texts) + "\n", encoding="utf-8")
    return wav_path, ref_path


def parse_engine_list(raw: str) -> list[EngineSpec]:
    keys = [item.strip().lower() for item in raw.split(",") if item.strip()]
    if not keys:
        keys = list(DEFAULT_PUBLIC_ENGINES)
    specs: list[EngineSpec] = []
    seen: set[str] = set()
    for key in keys:
        if key not in ENGINE_SPECS:
            valid = ", ".join(ENGINE_SPECS)
            raise ValueError(f"Unknown benchmark engine {key!r}. Valid engines: {valid}")
        if key not in seen:
            seen.add(key)
            specs.append(ENGINE_SPECS[key])
    return specs


def run_engine_worker(
    *,
    engine_key: str,
    audio_path: Path,
    language: str,
    runs: int,
    warmup: int,
    noise_seconds: float,
) -> dict[str, Any]:
    """Run one benchmark engine in the current process and return structured telemetry."""
    import mlx.core as mx

    from fonia.backend import SpeechTranscriber, load_mlx_model
    from fonia.profiling import get_mlx_memory_mb, reset_mlx_peak_memory

    spec = ENGINE_SPECS[engine_key]
    loaded_audio = load_audio_waveform(audio_path)
    waveform = np.asarray(loaded_audio.samples, dtype=np.float32)
    audio_duration_s = loaded_audio.duration_seconds

    t_load = time.perf_counter()
    if spec.mode == "stock_cohere":
        raw_model: Any = load_mlx_model(spec.model_id, keep_alignment_heads=True)
        transcriber: SpeechTranscriber | None = None
    else:
        raw_model = None
        transcriber = SpeechTranscriber(language=language, model_id=spec.model_id)
    load_s = time.perf_counter() - t_load

    def _run_once(samples: np.ndarray) -> str:
        if spec.mode == "stock_cohere":
            assert raw_model is not None
            out = raw_model.generate(
                samples,
                language=language,
                transcript_mode="clean",
                max_tokens=512,
                sample_rate=16000,
            )
            return str(out.text).strip()
        assert transcriber is not None
        return transcriber.transcribe_waveform(samples, sampling_rate=16000, language=language)

    for _ in range(warmup):
        _run_once(waveform)

    run_times: list[float] = []
    transcript = ""
    peak_mbs: list[float] = []
    active_mbs: list[float] = []
    for _ in range(runs):
        mx.clear_cache()
        reset_mlx_peak_memory()
        started = time.perf_counter()
        transcript = _run_once(waveform)
        elapsed = time.perf_counter() - started
        run_times.append(elapsed)
        peak_mb, active_mb = get_mlx_memory_mb()
        if peak_mb is not None:
            peak_mbs.append(peak_mb)
        if active_mb is not None:
            active_mbs.append(active_mb)

    noise_words: int | None = None
    if noise_seconds > 0.0:
        pink = generate_pink_noise(noise_seconds, sample_rate=16000)
        noise_text = _run_once(pink)
        noise_words = len(normalize_text(noise_text))

    median_s = float(statistics.median(run_times))
    rtfx = audio_duration_s / median_s if median_s > 0.0 else 0.0
    return {
        "engine": spec.key,
        "label": spec.label,
        "model_id": spec.model_id,
        "load_s": load_s,
        "runs_s": run_times,
        "median_s": median_s,
        "min_s": float(min(run_times)),
        "max_s": float(max(run_times)),
        "rtfx": rtfx,
        "peak_gib": (max(peak_mbs) / 1024.0) if peak_mbs else None,
        "active_gib": (statistics.median(active_mbs) / 1024.0) if active_mbs else None,
        "noise_words": noise_words,
        "transcript": transcript,
    }


def _run_engine_subprocess(
    python_bin: Path,
    *,
    engine_key: str,
    audio_path: Path,
    language: str,
    runs: int,
    warmup: int,
    noise_seconds: float,
) -> dict[str, Any]:
    cmd = [
        str(python_bin),
        "-m",
        "fonia.public_bench",
        "--engine",
        engine_key,
        "--audio",
        str(audio_path),
        "--language",
        language,
        "--runs",
        str(runs),
        "--warmup",
        str(warmup),
        "--noise-seconds",
        str(noise_seconds),
    ]
    completed = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if completed.returncode != 0:
        detail = completed.stderr.strip() or completed.stdout.strip() or "unknown error"
        raise RuntimeError(f"Benchmark worker for {engine_key!r} failed: {detail}")
    return dict(json.loads(completed.stdout))


def run_public_benchmark(
    *,
    engines: Sequence[EngineSpec],
    audio_path: Path | None = None,
    reference_path: Path | None = None,
    language: str = PUBLIC_LANGUAGE,
    runs: int = 2,
    warmup: int = 1,
    noise_seconds: float = 15.0,
) -> dict[str, Any]:
    if audio_path is None:
        print(
            f"Preparing public clip ({PUBLIC_DATASET} {PUBLIC_CONFIG}/{PUBLIC_SPLIT} "
            f"speaker={PUBLIC_SPEAKER_ID} chapter={PUBLIC_CHAPTER_ID})...",
            file=sys.stderr,
        )
        clip_path, default_ref_path = ensure_public_benchmark_clip()
        ref_file = reference_path or default_ref_path
        clip_source = f"{PUBLIC_DATASET} ({PUBLIC_CONFIG}/{PUBLIC_SPLIT}, speaker {PUBLIC_SPEAKER_ID}, chapter {PUBLIC_CHAPTER_ID})"
    else:
        clip_path = audio_path.expanduser().resolve()
        ref_file = reference_path.expanduser().resolve() if reference_path is not None else None
        clip_source = str(clip_path)

    loaded = load_audio_waveform(clip_path)
    reference_text = (
        ref_file.read_text(encoding="utf-8").strip()
        if ref_file is not None and ref_file.is_file()
        else None
    )

    python_bin = Path(sys.executable)
    results: list[dict[str, Any]] = []
    for idx, spec in enumerate(engines, start=1):
        print(
            f"[{idx}/{len(engines)}] Benchmarking {spec.label} ({spec.model_id})...",
            file=sys.stderr,
        )
        item = _run_engine_subprocess(
            python_bin,
            engine_key=spec.key,
            audio_path=clip_path,
            language=language,
            runs=runs,
            warmup=warmup,
            noise_seconds=noise_seconds,
        )
        if reference_text is not None:
            item["wer"] = compute_wer(reference_text, item["transcript"])
            item["cer"] = compute_cer(reference_text, item["transcript"])
        else:
            item["wer"] = None
            item["cer"] = None
        results.append(item)

    env = collect_environment_metadata(
        model_id=DEFAULT_MODEL_ID,
        language=language,
        verbatim=False,
    )
    return {
        "schema_version": 1,
        "kind": "public_comparison",
        "environment": env,
        "audio": {
            "source": clip_source,
            "path": str(clip_path),
            "duration_s": loaded.duration_seconds,
            "reference_words": len(normalize_text(reference_text)) if reference_text else None,
        },
        "config": {
            "runs": runs,
            "warmup": warmup,
            "language": language,
            "noise_seconds": noise_seconds,
        },
        "results": results,
    }


def _fmt_gib(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.2f} GiB"


def _fmt_pct(value: float | None) -> str:
    return "n/a" if value is None else f"{value * 100.0:.2f}%"


def format_public_benchmark_markdown(report: dict[str, Any]) -> str:
    env = report.get("environment", {})
    audio = report.get("audio", {})
    cfg = report.get("config", {})
    results = report.get("results", [])

    lines = [
        "# Fonia Reproducible Public Benchmark",
        "",
        f"- **Machine:** {env.get('machine', 'unknown')} (macOS {env.get('macos_version', 'unknown')})",
        f"- **Runtime:** Python {env.get('python_version', 'unknown')}, mlx {env.get('mlx_version', 'unknown')}, mlx-audio {env.get('mlx_audio_version', 'unknown')}",
        f"- **Audio:** {audio.get('source', 'unknown')} ({audio.get('duration_s', 0.0):.2f} s"
        + (
            f", {audio['reference_words']} reference words)"
            if audio.get("reference_words") is not None
            else ")"
        ),
        f"- **Protocol:** {cfg.get('warmup', 1)} warmup + {cfg.get('runs', 2)} measured runs per engine (isolated subprocesses)",
        "",
        "| Engine | Median | Speed | Peak RAM | Active RAM | WER | CER | Noise Words |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for item in results:
        noise = "n/a" if item.get("noise_words") is None else str(item["noise_words"])
        lines.append(
            f"| {item['label']} | {item['median_s']:.2f} s | {item['rtfx']:.1f}x RT "
            f"| {_fmt_gib(item.get('peak_gib'))} | {_fmt_gib(item.get('active_gib'))} "
            f"| {_fmt_pct(item.get('wer'))} | {_fmt_pct(item.get('cer'))} | {noise} |"
        )
    lines.append("")
    return "\n".join(lines)


def _worker_main(argv: Sequence[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(prog="python -m fonia.public_bench")
    parser.add_argument("--engine", required=True, choices=list(ENGINE_SPECS))
    parser.add_argument("--audio", type=Path, required=True)
    parser.add_argument("--language", default=PUBLIC_LANGUAGE)
    parser.add_argument("--runs", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--noise-seconds", type=float, default=15.0)
    args = parser.parse_args(argv)

    result = run_engine_worker(
        engine_key=args.engine,
        audio_path=args.audio,
        language=args.language,
        runs=args.runs,
        warmup=args.warmup,
        noise_seconds=args.noise_seconds,
    )
    sys.stdout.write(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(_worker_main())
