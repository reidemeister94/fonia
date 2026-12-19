from __future__ import annotations

import argparse
import difflib
import importlib.metadata
import json
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import unicodedata
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from fonia.audio import prepare_audio
from fonia.daemon import (
    LiveServerError,
    LiveTranscriptionClient,
    read_message,
    wait_until_ready,
    write_message,
)
from fonia.models import DEFAULT_LANGUAGE, DEFAULT_MODEL_ID, resolve_model_id

DEFAULT_SAMPLE_RATE = 16000
DEFAULT_SLICE_DURATIONS: tuple[float, ...] = (3.0, 6.0, 12.0, 25.0)
SPEECH_ONSET_RMS = 0.01
NOISE_RMS = 0.02
NOISE_SEED = 42
BYTES_PER_MB = 1024 * 1024
BYTES_PER_GB = 1024 * 1024 * 1024

_APOSTROPHE_TRANSLATION = str.maketrans({"\u2018": "'", "\u2019": "'", "\u02bc": "'"})
_NON_WORD_PATTERN = re.compile(r"[^\w']+|_+")
_MACOS_RSS_PATTERN = re.compile(r"(\d+)\s+maximum resident set size")


def normalize_text(text: str) -> list[str]:
    normalized = unicodedata.normalize("NFKC", text).translate(_APOSTROPHE_TRANSLATION).lower()
    cleaned = _NON_WORD_PATTERN.sub(" ", normalized)
    return [token for token in cleaned.split() if any(ch != "'" for ch in token)]


def levenshtein_distance(a: Sequence[str], b: Sequence[str]) -> int:
    if len(a) < len(b):
        a, b = b, a
    if not b:
        return len(a)

    previous = list(range(len(b) + 1))
    for i, item_a in enumerate(a, start=1):
        current = [i]
        for j, item_b in enumerate(b, start=1):
            cost = 0 if item_a == item_b else 1
            current.append(min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + cost))
        previous = current
    return previous[-1]


def compute_wer(reference: str, hypothesis: str) -> float:
    ref_words = normalize_text(reference)
    hyp_words = normalize_text(hypothesis)
    if not ref_words:
        return 0.0 if not hyp_words else 1.0
    return levenshtein_distance(ref_words, hyp_words) / len(ref_words)


def compute_cer(reference: str, hypothesis: str) -> float:
    ref_chars = " ".join(normalize_text(reference))
    hyp_chars = " ".join(normalize_text(hypothesis))
    if not ref_chars:
        return 0.0 if not hyp_chars else 1.0
    return levenshtein_distance(ref_chars, hyp_chars) / len(ref_chars)


def word_diff_hunks(
    reference: str,
    hypothesis: str,
    *,
    context: int = 3,
    max_hunks: int = 30,
) -> list[str]:
    ref_words = normalize_text(reference)
    hyp_words = normalize_text(hypothesis)
    matcher = difflib.SequenceMatcher(a=ref_words, b=hyp_words)
    hunks: list[str] = []

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            continue
        if len(hunks) >= max_hunks:
            break
        before = " ".join(ref_words[max(0, i1 - context) : i1])
        after = " ".join(ref_words[i2 : min(len(ref_words), i2 + context)])
        if tag == "replace":
            change = f"[-{' '.join(ref_words[i1:i2])} +{' '.join(hyp_words[j1:j2])}]"
        elif tag == "delete":
            change = f"[-{' '.join(ref_words[i1:i2])}]"
        else:
            change = f"[+{' '.join(hyp_words[j1:j2])}]"
        hunks.append(" ".join(part for part in (before, change, after) if part))

    return hunks


def generate_pink_noise(
    duration_seconds: float,
    *,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    rms: float = NOISE_RMS,
    seed: int = NOISE_SEED,
) -> np.ndarray:
    if duration_seconds < 0:
        raise ValueError("duration_seconds must be >= 0")
    if sample_rate <= 0:
        raise ValueError("sample_rate must be > 0")
    if rms < 0:
        raise ValueError("rms must be >= 0")

    num_samples = round(duration_seconds * sample_rate)
    if num_samples == 0:
        return np.empty(0, dtype=np.float32)

    rng = np.random.default_rng(seed)
    white = rng.standard_normal(num_samples)
    spectrum = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(num_samples, d=1.0 / sample_rate)

    # Zero DC bin and shape positive frequencies by 1/sqrt(f) for 1/f power density.
    scale = np.zeros_like(freqs)
    if len(freqs) > 1:
        scale[1:] = 1.0 / np.sqrt(freqs[1:])
    pink = np.fft.irfft(spectrum * scale, n=num_samples)

    current_rms = float(np.sqrt(np.mean(pink * pink)))
    if current_rms > 0.0 and rms > 0.0:
        pink = pink * (rms / current_rms)
    else:
        pink = np.zeros(num_samples, dtype=np.float64)
    return np.asarray(pink, dtype=np.float32)


def extract_speech_slices(
    samples: np.ndarray,
    *,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    durations: tuple[float, ...] = DEFAULT_SLICE_DURATIONS,
) -> dict[float, np.ndarray]:
    if sample_rate <= 0:
        raise ValueError("sample_rate must be > 0")

    mono = np.asarray(samples, dtype=np.float32).reshape(-1)
    if mono.size == 0:
        return {}

    frame_samples = max(1, round(0.1 * sample_rate))
    onset_index: int | None = None
    for idx in range(0, mono.size, frame_samples):
        frame = mono[idx : idx + frame_samples]
        frame_rms = float(np.sqrt(np.mean(frame * frame)))
        if frame_rms >= SPEECH_ONSET_RMS:
            onset_index = idx
            break

    if onset_index is None:
        return {}

    trimmed = mono[onset_index:]
    slices: dict[float, np.ndarray] = {}
    for duration in durations:
        needed = round(duration * sample_rate)
        if 0 < needed <= trimmed.size:
            slices[duration] = trimmed[:needed].copy()
    return slices


def _run_capture(command: list[str]) -> str | None:
    try:
        result = subprocess.run(command, capture_output=True, text=True, check=False)
    except OSError:
        return None
    if result.returncode != 0:
        return None
    return result.stdout.strip()


def _package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def collect_environment_metadata(
    *,
    model_id: str,
    language: str,
    verbatim: bool,
) -> dict[str, Any]:
    git_sha = _run_capture(["git", "rev-parse", "HEAD"]) or "unknown"
    git_status = _run_capture(["git", "status", "--porcelain"])
    git_dirty = None if git_status is None else bool(git_status)

    if sys.platform == "darwin":
        machine = _run_capture(["sysctl", "-n", "machdep.cpu.brand_string"]) or platform.machine()
        macos_version = platform.mac_ver()[0] or platform.platform()
    else:
        machine = platform.processor() or platform.machine()
        macos_version = platform.platform()

    return {
        "git_sha": git_sha,
        "git_dirty": git_dirty,
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "machine": machine,
        "macos_version": macos_version,
        "python_version": platform.python_version(),
        "mlx_version": _package_version("mlx"),
        "mlx_audio_version": _package_version("mlx-audio"),
        "model_id": model_id,
        "language": language,
        "transcript_mode": "verbatim" if verbatim else "clean",
    }


def _resolve_python_executable() -> Path:
    return Path(sys.executable)


def _parse_macos_max_rss_bytes(stderr_text: str) -> int | None:
    match = _MACOS_RSS_PATTERN.search(stderr_text)
    if match is None:
        return None
    return int(match.group(1))


def _summarize_timings(values: Sequence[float]) -> dict[str, float]:
    return {
        "median_s": float(statistics.median(values)),
        "min_s": float(min(values)),
        "max_s": float(max(values)),
    }


def _extract_metric_float(metrics: dict[str, Any], *keys: str) -> float | None:
    for key in keys:
        value = metrics.get(key)
        if isinstance(value, (int, float)):
            return float(value)
    return None


def run_wrapper_overhead(python_bin: Path, *, repeats: int = 5) -> dict[str, Any]:
    direct_runs: list[float] = []
    for _ in range(repeats):
        start = time.perf_counter()
        subprocess.run([str(python_bin), "-c", ""], check=True, capture_output=True)
        direct_runs.append(time.perf_counter() - start)

    direct_summary = _summarize_timings(direct_runs)
    result: dict[str, Any] = {
        "direct_python": {
            "command": f"{python_bin} -c ''",
            "runs_s": direct_runs,
            **direct_summary,
        }
    }

    uv_bin = shutil.which("uv")
    if uv_bin is not None:
        uv_runs: list[float] = []
        uv_cmd = [uv_bin, "run", "--frozen", "--no-sync", "python", "-c", ""]
        for _ in range(repeats):
            start = time.perf_counter()
            subprocess.run(uv_cmd, check=True, capture_output=True)
            uv_runs.append(time.perf_counter() - start)
        uv_summary = _summarize_timings(uv_runs)
        result["uv_run"] = {
            "command": "uv run --frozen --no-sync python -c ''",
            "runs_s": uv_runs,
            **uv_summary,
        }
        result["uv_overhead_ms"] = (uv_summary["median_s"] - direct_summary["median_s"]) * 1000.0

    return result


def _cli_supported_flags() -> set[str]:
    from fonia.cli import build_parser as build_cli_parser

    parser = build_cli_parser()
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            subparser = action.choices.get("transcribe")
            if isinstance(subparser, argparse.ArgumentParser):
                return set(re.findall(r"--[a-z0-9-]+", subparser.format_help()))
    return set(re.findall(r"--[a-z0-9-]+", parser.format_help()))


def _build_cold_cli_command(
    python_bin: Path,
    audio_path: Path,
    *,
    model_id: str,
    language: str,
    verbatim: bool,
    profile_path: Path,
    supported_flags: set[str],
) -> list[str]:
    cmd = [
        str(python_bin),
        "-m",
        "fonia",
        "transcribe",
        "--model",
        model_id,
        "--language",
        language,
    ]
    if verbatim:
        cmd.append("--verbatim")
    if "--no-daemon" in supported_flags:
        cmd.append("--no-daemon")
    if "--profile-json" in supported_flags:
        cmd.extend(["--profile-json", str(profile_path)])
    cmd.append(str(audio_path))
    if sys.platform == "darwin" and Path("/usr/bin/time").is_file():
        return ["/usr/bin/time", "-l", *cmd]
    return cmd


def _execute_cold_cli_once(
    python_bin: Path,
    audio_path: Path,
    *,
    model_id: str,
    language: str,
    verbatim: bool,
    supported_flags: set[str],
) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="fonia-cold-") as tmp_dir:
        profile_path = Path(tmp_dir) / "profile.json"
        cmd = _build_cold_cli_command(
            python_bin,
            audio_path,
            model_id=model_id,
            language=language,
            verbatim=verbatim,
            profile_path=profile_path,
            supported_flags=supported_flags,
        )
        start = time.perf_counter()
        completed = subprocess.run(cmd, capture_output=True, text=True, check=False)
        wall_s = time.perf_counter() - start
        if completed.returncode != 0:
            raise RuntimeError(
                f"cold_cli failed (exit {completed.returncode}): {completed.stderr.strip()}"
            )
        profile = (
            json.loads(profile_path.read_text(encoding="utf-8")) if profile_path.is_file() else None
        )

    rss_bytes = _parse_macos_max_rss_bytes(completed.stderr)
    transcript = completed.stdout.strip()
    return {
        "wall_s": wall_s,
        "max_rss_mb": None if rss_bytes is None else rss_bytes / BYTES_PER_MB,
        "max_rss_gb": None if rss_bytes is None else rss_bytes / BYTES_PER_GB,
        "profile": profile,
        "transcript": transcript,
        "word_count": len(normalize_text(transcript)),
    }


def run_cold_cli(
    python_bin: Path,
    audio_path: Path,
    *,
    audio_duration_s: float,
    model_id: str,
    language: str,
    verbatim: bool,
    runs: int,
    reference_text: str | None = None,
) -> dict[str, Any]:
    supported_flags = _cli_supported_flags()
    run_records = [
        _execute_cold_cli_once(
            python_bin,
            audio_path,
            model_id=model_id,
            language=language,
            verbatim=verbatim,
            supported_flags=supported_flags,
        )
        for _ in range(runs)
    ]
    wall_summary = _summarize_timings([r["wall_s"] for r in run_records])
    rss_values = [r["max_rss_gb"] for r in run_records if r["max_rss_gb"] is not None]
    infer_values = [
        float(r["profile"]["inference_s"])
        for r in run_records
        if isinstance(r["profile"], dict)
        and isinstance(r["profile"].get("inference_s"), int | float)
    ]
    mlx_peak_values = [
        float(r["profile"]["mlx_peak_mem_mb"])
        for r in run_records
        if isinstance(r["profile"], dict)
        and isinstance(r["profile"].get("mlx_peak_mem_mb"), int | float)
    ]

    transcript = str(run_records[-1]["transcript"])
    wall_median = wall_summary["median_s"]
    infer_median = float(statistics.median(infer_values)) if infer_values else None
    summary: dict[str, Any] = {
        "audio_duration_s": audio_duration_s,
        "runs": run_records,
        "wall_median_s": wall_median,
        "wall_min_s": wall_summary["min_s"],
        "wall_max_s": wall_summary["max_s"],
        "infer_median_s": infer_median,
        "rtfx_total": audio_duration_s / wall_median if wall_median > 0 else 0.0,
        "rtfx_inference": (
            audio_duration_s / infer_median if infer_median and infer_median > 0 else None
        ),
        "max_rss_gb": max(rss_values) if rss_values else None,
        "max_rss_mb": max(rss_values) * 1024.0 if rss_values else None,
        "mlx_peak_mem_mb": max(mlx_peak_values) if mlx_peak_values else None,
        "mlx_peak_mem_gb": max(mlx_peak_values) / 1024.0 if mlx_peak_values else None,
        "transcript": transcript,
        "word_count": len(normalize_text(transcript)),
    }
    if reference_text is not None:
        summary["reference_wer"] = compute_wer(reference_text, transcript)
        summary["reference_cer"] = compute_cer(reference_text, transcript)
    return summary


def _start_isolated_daemon(
    python_bin: Path,
    runtime_dir: Path,
    *,
    model_id: str,
    language: str,
    verbatim: bool,
    timeout_seconds: float = 180.0,
) -> tuple[subprocess.Popen[bytes], Path]:
    socket_path = runtime_dir / "daemon.sock"
    log_path = runtime_dir / "bench-daemon.log"
    env = dict(os.environ)
    env["FONIA_RUNTIME_DIR"] = str(runtime_dir)
    env["FONIA_SOCKET"] = str(socket_path)

    cmd = [
        str(python_bin),
        "-m",
        "fonia.daemon",
        "serve",
        "--model",
        model_id,
        "--language",
        language,
    ]
    if verbatim:
        cmd.append("--verbatim")

    with log_path.open("wb") as log_file:
        proc = subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT, env=env)

    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            log_tail = log_path.read_text(encoding="utf-8", errors="replace")[-1000:]
            raise RuntimeError(
                f"Isolated benchmark daemon exited early ({proc.returncode}): {log_tail}"
            )
        if wait_until_ready(socket_path, timeout_seconds=0.5):
            return proc, socket_path

    _stop_isolated_daemon(proc)
    log_tail = log_path.read_text(encoding="utf-8", errors="replace")[-1000:]
    raise RuntimeError(
        f"Isolated benchmark daemon timed out after {timeout_seconds:.0f}s: {log_tail}"
    )


def _stop_isolated_daemon(proc: subprocess.Popen[bytes]) -> None:
    if proc.poll() is not None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=10.0)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5.0)


def _daemon_call_waveform(
    client: LiveTranscriptionClient,
    samples: np.ndarray,
    *,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
) -> tuple[str, dict[str, Any]]:
    audio_bytes = np.ascontiguousarray(samples, dtype=np.float32).tobytes()
    write_message(
        client.sock,
        {"command": "transcribe", "sampling_rate": sample_rate, "dtype": "float32"},
        audio=audio_bytes,
    )
    response, _ = read_message(client.sock)
    if error := response.get("error"):
        raise LiveServerError(str(error))
    metrics = response.get("metrics")
    return str(response.get("text", "")).strip(), metrics if isinstance(metrics, dict) else {}


def _daemon_call_file(
    client: LiveTranscriptionClient,
    audio_path: Path,
    fallback_samples: np.ndarray,
    *,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
) -> tuple[str, dict[str, Any], str]:
    write_message(client.sock, {"command": "transcribe_file", "path": str(audio_path.resolve())})
    response, _ = read_message(client.sock)
    error = response.get("error")
    if not error:
        metrics = response.get("metrics")
        return (
            str(response.get("text", "")).strip(),
            metrics if isinstance(metrics, dict) else {},
            "transcribe_file",
        )
    error_text = str(error)
    error_lower = error_text.lower()
    if (
        "transcribe_file" in error_lower
        or "invalid command" in error_lower
        or "unknown command" in error_lower
        or "comando non valido" in error_lower
    ):
        text, metrics = _daemon_call_waveform(client, fallback_samples, sample_rate=sample_rate)
        return text, metrics, "transcribe_waveform_fallback"
    raise LiveServerError(error_text)


def _load_audio_16k_mono(audio_path: Path) -> tuple[np.ndarray, int]:
    with prepare_audio(audio_path) as prepared:
        data, sample_rate = sf.read(str(prepared.path), dtype="float32", always_2d=False)
    samples = np.asarray(data, dtype=np.float32)
    if samples.ndim > 1:
        samples = samples.mean(axis=1, dtype=np.float32)
    return samples, int(sample_rate)


def _extract_mlx_peak_mb(metrics: dict[str, Any]) -> float | None:
    peak_mb = _extract_metric_float(metrics, "mlx_peak_mem_mb")
    if peak_mb is not None:
        return peak_mb
    peak_bytes = _extract_metric_float(metrics, "mlx_peak_mem_bytes")
    if peak_bytes is not None:
        return peak_bytes / BYTES_PER_MB
    return None


def _summarize_warm_daemon_runs(
    run_records: list[dict[str, Any]],
    *,
    rpc_mode: str,
    audio_duration_s: float,
    warmup: int,
    reference_text: str | None,
) -> dict[str, Any]:
    wall_summary = _summarize_timings([r["wall_s"] for r in run_records])
    infer_summary = _summarize_timings([r["infer_s"] for r in run_records])
    peak_mbs = [r["mlx_peak_mem_mb"] for r in run_records if r["mlx_peak_mem_mb"] is not None]
    tok_rates = [
        r["generation_tokens"] / r["infer_s"]
        for r in run_records
        if r["generation_tokens"] is not None and r["infer_s"] > 0
    ]
    transcript = str(run_records[-1]["transcript"])
    summary: dict[str, Any] = {
        "rpc_mode": rpc_mode,
        "audio_duration_s": audio_duration_s,
        "warmup": warmup,
        "runs": run_records,
        "wall_median_s": wall_summary["median_s"],
        "wall_min_s": wall_summary["min_s"],
        "wall_max_s": wall_summary["max_s"],
        "infer_median_s": infer_summary["median_s"],
        "infer_min_s": infer_summary["min_s"],
        "infer_max_s": infer_summary["max_s"],
        "rtfx_total": audio_duration_s / wall_summary["median_s"]
        if wall_summary["median_s"] > 0
        else 0.0,
        "rtfx_inference": audio_duration_s / infer_summary["median_s"]
        if infer_summary["median_s"] > 0
        else 0.0,
        "gen_tok_per_s": float(statistics.median(tok_rates)) if tok_rates else None,
        "mlx_peak_mem_mb": max(peak_mbs) if peak_mbs else None,
        "mlx_peak_mem_gb": max(peak_mbs) / 1024.0 if peak_mbs else None,
        "transcript": transcript,
        "word_count": len(normalize_text(transcript)),
    }
    if reference_text is not None:
        summary["reference_wer"] = compute_wer(reference_text, transcript)
        summary["reference_cer"] = compute_cer(reference_text, transcript)
    return summary


def run_warm_daemon_file(
    client: LiveTranscriptionClient,
    audio_path: Path,
    fallback_samples: np.ndarray,
    *,
    sample_rate: int,
    warmup: int,
    runs: int,
    reference_text: str | None = None,
) -> dict[str, Any]:
    audio_duration_s = float(fallback_samples.size) / float(sample_rate)
    for _ in range(warmup):
        _daemon_call_file(client, audio_path, fallback_samples, sample_rate=sample_rate)

    run_records: list[dict[str, Any]] = []
    rpc_mode = "transcribe_file"
    for _ in range(runs):
        start = time.perf_counter()
        text, metrics, rpc_mode = _daemon_call_file(
            client, audio_path, fallback_samples, sample_rate=sample_rate
        )
        wall_s = time.perf_counter() - start
        infer_s = _extract_metric_float(metrics, "model_time_s", "inference_s") or wall_s
        gen_tokens = _extract_metric_float(metrics, "generation_tokens")
        run_records.append(
            {
                "wall_s": wall_s,
                "infer_s": infer_s,
                "generation_tokens": None if gen_tokens is None else int(gen_tokens),
                "mlx_peak_mem_mb": _extract_mlx_peak_mb(metrics),
                "word_count": len(normalize_text(text)),
                "transcript": text,
            }
        )

    return _summarize_warm_daemon_runs(
        run_records,
        rpc_mode=rpc_mode,
        audio_duration_s=audio_duration_s,
        warmup=warmup,
        reference_text=reference_text,
    )


def run_warm_live_slices(
    client: LiveTranscriptionClient,
    samples: np.ndarray,
    *,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    durations: tuple[float, ...] = DEFAULT_SLICE_DURATIONS,
    warmup: int = 1,
    runs: int = 3,
) -> dict[str, Any]:
    slices = extract_speech_slices(samples, sample_rate=sample_rate, durations=durations)
    results: dict[str, Any] = {}
    for duration_s, segment in slices.items():
        for _ in range(warmup):
            _daemon_call_waveform(client, segment, sample_rate=sample_rate)

        latencies: list[float] = []
        last_text = ""
        for _ in range(runs):
            start = time.perf_counter()
            last_text, _ = _daemon_call_waveform(client, segment, sample_rate=sample_rate)
            latencies.append(time.perf_counter() - start)

        timing = _summarize_timings(latencies)
        median_s = timing["median_s"]
        results[f"{duration_s:.1f}"] = {
            "duration_s": duration_s,
            "runs_s": latencies,
            **timing,
            "rtfx": duration_s / median_s if median_s > 0 else 0.0,
            "word_count": len(normalize_text(last_text)),
        }
    return results


def run_noise_hallucination_gate(
    client: LiveTranscriptionClient,
    temp_dir: Path,
    *,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
) -> dict[str, Any]:
    noise_60s = generate_pink_noise(60.0, sample_rate=sample_rate, rms=NOISE_RMS, seed=NOISE_SEED)
    wav_path = temp_dir / "pink_noise_60s.wav"
    sf.write(str(wav_path), noise_60s, sample_rate, subtype="PCM_16")

    start_file = time.perf_counter()
    file_text, _, file_mode = _daemon_call_file(
        client, wav_path, noise_60s, sample_rate=sample_rate
    )
    file_wall_s = time.perf_counter() - start_file
    file_words = len(normalize_text(file_text))

    noise_5s = generate_pink_noise(5.0, sample_rate=sample_rate, rms=NOISE_RMS, seed=NOISE_SEED)
    start_live = time.perf_counter()
    live_text, _ = _daemon_call_waveform(client, noise_5s, sample_rate=sample_rate)
    live_wall_s = time.perf_counter() - start_live
    live_words = len(normalize_text(live_text))

    file_gate = {
        "duration_s": 60.0,
        "rpc_mode": file_mode,
        "wall_s": file_wall_s,
        "text": file_text,
        "word_count": file_words,
        "passed": file_words == 0,
    }
    live_gate = {
        "duration_s": 5.0,
        "wall_s": live_wall_s,
        "text": live_text,
        "word_count": live_words,
        "passed": live_words == 0,
    }
    return {
        "file_60s": file_gate,
        "live_5s": live_gate,
        "passed": bool(file_gate["passed"] and live_gate["passed"]),
    }


def _run_daemon_scenarios(
    report: dict[str, Any],
    *,
    python_bin: Path,
    audio_path: Path | None,
    samples: np.ndarray | None,
    sample_rate: int,
    model_id: str,
    language: str,
    verbatim: bool,
    runs: int,
    warmup: int,
    skip_daemon: bool,
    skip_live: bool,
    skip_noise: bool,
    reference_text: str | None,
) -> None:
    with tempfile.TemporaryDirectory(prefix="fonia-bench-") as tmp_str:
        tmp_dir = Path(tmp_str)
        proc, socket_path = _start_isolated_daemon(
            python_bin, tmp_dir, model_id=model_id, language=language, verbatim=verbatim
        )
        try:
            client = LiveTranscriptionClient.connect(socket_path, timeout_seconds=5.0)
            try:
                if audio_path is not None and samples is not None and not skip_daemon:
                    report["warm_daemon_file"] = run_warm_daemon_file(
                        client,
                        audio_path,
                        samples,
                        sample_rate=sample_rate,
                        warmup=warmup,
                        runs=runs,
                        reference_text=reference_text,
                    )
                if samples is not None and not skip_live:
                    report["warm_live_slices"] = run_warm_live_slices(
                        client, samples, sample_rate=sample_rate, warmup=warmup, runs=runs
                    )
                if not skip_noise:
                    report["noise_hallucination_gate"] = run_noise_hallucination_gate(
                        client, tmp_dir, sample_rate=DEFAULT_SAMPLE_RATE
                    )
            finally:
                client.close()
        finally:
            _stop_isolated_daemon(proc)


def run_benchmark(
    *,
    audio_path: Path | None,
    model_id: str = DEFAULT_MODEL_ID,
    language: str = DEFAULT_LANGUAGE,
    verbatim: bool = False,
    runs: int = 3,
    warmup: int = 1,
    skip_cold: bool = False,
    skip_daemon: bool = False,
    skip_live: bool = False,
    skip_noise: bool = False,
    reference_text: str | None = None,
) -> dict[str, Any]:
    resolved_model_id = resolve_model_id(model_id)
    python_bin = _resolve_python_executable()
    config: dict[str, Any] = {
        "audio": str(audio_path) if audio_path is not None else None,
        "runs": runs,
        "warmup": warmup,
        "reference_provided": reference_text is not None,
    }
    report: dict[str, Any] = {
        "environment": collect_environment_metadata(
            model_id=resolved_model_id, language=language, verbatim=verbatim
        ),
        "config": config,
        "wrapper_overhead": run_wrapper_overhead(python_bin),
    }

    samples: np.ndarray | None = None
    sample_rate = DEFAULT_SAMPLE_RATE
    audio_duration_s = 0.0
    if audio_path is not None:
        samples, sample_rate = _load_audio_16k_mono(audio_path)
        audio_duration_s = float(samples.size) / float(sample_rate)
        config["audio_duration_s"] = audio_duration_s

    if audio_path is not None and not skip_cold:
        report["cold_cli"] = run_cold_cli(
            python_bin,
            audio_path,
            audio_duration_s=audio_duration_s,
            model_id=resolved_model_id,
            language=language,
            verbatim=verbatim,
            runs=runs,
            reference_text=reference_text,
        )

    needs_daemon = (audio_path is not None and (not skip_daemon or not skip_live)) or not skip_noise
    if needs_daemon:
        _run_daemon_scenarios(
            report,
            python_bin=python_bin,
            audio_path=audio_path,
            samples=samples,
            sample_rate=sample_rate,
            model_id=resolved_model_id,
            language=language,
            verbatim=verbatim,
            runs=runs,
            warmup=warmup,
            skip_daemon=skip_daemon,
            skip_live=skip_live,
            skip_noise=skip_noise,
            reference_text=reference_text,
        )
    return report


def _extract_peak_memory_gb(report: dict[str, Any]) -> float | None:
    values: list[float] = []
    for section_name in ("cold_cli", "warm_daemon_file"):
        section = report.get(section_name)
        if not isinstance(section, dict):
            continue
        for key in ("max_rss_gb", "mlx_peak_mem_gb"):
            val = section.get(key)
            if isinstance(val, int | float):
                values.append(float(val))
    return max(values) if values else None


def _extract_transcript(report: dict[str, Any]) -> str | None:
    for section_name in ("warm_daemon_file", "cold_cli"):
        section = report.get(section_name)
        if isinstance(section, dict) and isinstance(section.get("transcript"), str):
            return section["transcript"]
    return None


def _speedup_entry(baseline_s: float | None, candidate_s: float | None) -> dict[str, float] | None:
    if baseline_s is None or candidate_s is None or baseline_s <= 0 or candidate_s <= 0:
        return None
    delta_s = candidate_s - baseline_s
    return {
        "baseline_s": baseline_s,
        "candidate_s": candidate_s,
        "delta_s": delta_s,
        "delta_pct": (delta_s / baseline_s) * 100.0,
        "speedup": baseline_s / candidate_s,
    }


def _collect_speedups(baseline: dict[str, Any], candidate: dict[str, Any]) -> dict[str, Any]:
    speedups: dict[str, Any] = {}
    for key, metric in (("cold_cli", "wall_median_s"), ("warm_daemon_file", "wall_median_s")):
        b_sec = baseline.get(key)
        c_sec = candidate.get(key)
        if isinstance(b_sec, dict) and isinstance(c_sec, dict):
            entry = _speedup_entry(b_sec.get(metric), c_sec.get(metric))
            if entry is not None:
                speedups[key] = entry

    b_warm = baseline.get("warm_daemon_file")
    c_warm = candidate.get("warm_daemon_file")
    if isinstance(b_warm, dict) and isinstance(c_warm, dict):
        infer_entry = _speedup_entry(b_warm.get("infer_median_s"), c_warm.get("infer_median_s"))
        if infer_entry is not None:
            speedups["warm_daemon_infer"] = infer_entry

    b_slices = baseline.get("warm_live_slices")
    c_slices = candidate.get("warm_live_slices")
    if isinstance(b_slices, dict) and isinstance(c_slices, dict):
        slice_speedups: dict[str, Any] = {}
        for dur_key in sorted(set(b_slices).intersection(c_slices), key=lambda item: float(item)):
            entry = _speedup_entry(
                b_slices[dur_key].get("median_s"), c_slices[dur_key].get("median_s")
            )
            if entry is not None:
                slice_speedups[dur_key] = entry
        if slice_speedups:
            speedups["warm_live_slices"] = slice_speedups

    return speedups


def _evaluate_gates(
    candidate: dict[str, Any],
    *,
    cand_mem: float | None,
    drift: dict[str, Any] | None,
    max_drift_wer: float,
    max_memory_gb: float,
) -> tuple[dict[str, Any], list[str]]:
    failures: list[str] = []
    noise_gate = candidate.get("noise_hallucination_gate")
    noise_passed: bool | None = None
    if isinstance(noise_gate, dict):
        noise_passed = bool(noise_gate.get("passed"))
        if not noise_passed:
            failures.append("Noise hallucination gate failed on candidate")

    memory_passed: bool | None = None
    if cand_mem is not None:
        memory_passed = cand_mem <= max_memory_gb
        if not memory_passed:
            failures.append(
                f"Candidate peak memory {cand_mem:.2f} GB exceeds ceiling {max_memory_gb:.2f} GB"
            )

    drift_passed: bool | None = None
    if drift is not None:
        drift_passed = drift["wer"] <= max_drift_wer
        if not drift_passed:
            failures.append(
                f"Transcript drift WER {drift['wer']:.4f} exceeds limit {max_drift_wer:.4f}"
            )

    gates = {
        "noise_hallucination": noise_passed,
        "memory_ceiling": memory_passed,
        "transcript_drift": drift_passed,
        "max_drift_wer": max_drift_wer,
        "max_memory_gb": max_memory_gb,
    }
    return gates, failures


def compare_reports(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    *,
    max_drift_wer: float = 0.02,
    max_memory_gb: float = 6.0,
) -> dict[str, Any]:
    speedups = _collect_speedups(baseline, candidate)
    base_mem = _extract_peak_memory_gb(baseline)
    cand_mem = _extract_peak_memory_gb(candidate)
    mem_delta = None if base_mem is None or cand_mem is None else cand_mem - base_mem

    base_text = _extract_transcript(baseline)
    cand_text = _extract_transcript(candidate)
    drift: dict[str, Any] | None = None
    if base_text is not None and cand_text is not None:
        drift = {
            "wer": compute_wer(base_text, cand_text),
            "cer": compute_cer(base_text, cand_text),
            "baseline_words": len(normalize_text(base_text)),
            "candidate_words": len(normalize_text(cand_text)),
            "hunks": word_diff_hunks(base_text, cand_text, context=3, max_hunks=30),
        }

    gates, failures = _evaluate_gates(
        candidate,
        cand_mem=cand_mem,
        drift=drift,
        max_drift_wer=max_drift_wer,
        max_memory_gb=max_memory_gb,
    )
    return {
        "baseline_env": baseline.get("environment", {}),
        "candidate_env": candidate.get("environment", {}),
        "speedups": speedups,
        "memory": {
            "baseline_peak_gb": base_mem,
            "candidate_peak_gb": cand_mem,
            "delta_gb": mem_delta,
            "limit_gb": max_memory_gb,
        },
        "transcript_drift": drift,
        "gates": gates,
        "failures": failures,
        "passed": not failures,
        "verdict": "PASS" if not failures else "FAIL",
    }


def _fmt_opt(value: float | None, fmt: str, suffix: str = "") -> str:
    if value is None:
        return "n/a"
    return f"{value:{fmt}}{suffix}"


def _format_file_scenario_rows(report: dict[str, Any]) -> list[str]:
    rows: list[str] = []
    for label, key in (("cold_cli", "cold_cli"), ("warm_daemon_file", "warm_daemon_file")):
        sec = report.get(key)
        if not isinstance(sec, dict):
            continue
        peak_gb = sec.get("max_rss_gb")
        if peak_gb is None:
            peak_gb = sec.get("mlx_peak_mem_gb")
        rows.append(
            f"| `{label}` | {sec['wall_median_s']:.2f}s ({sec['wall_min_s']:.2f}-{sec['wall_max_s']:.2f}s) "
            f"| {_fmt_opt(sec.get('infer_median_s'), '.2f', 's')} "
            f"| {sec.get('rtfx_total', 0.0):.1f}x "
            f"| {_fmt_opt(sec.get('gen_tok_per_s'), '.1f', ' tok/s')} "
            f"| {_fmt_opt(peak_gb, '.2f', ' GB')} "
            f"| {sec.get('word_count', 0)} |"
        )
    return rows


def _format_wrapper_section(wrapper: object) -> list[str]:
    if not isinstance(wrapper, dict) or "direct_python" not in wrapper:
        return []
    direct = wrapper["direct_python"]
    lines = [
        "## Wrapper Overhead",
        "",
        "| Runner | Median | Min | Max |",
        "|---|---:|---:|---:|",
        f"| `.venv/bin/python` | {direct['median_s'] * 1000:.1f} ms | {direct['min_s'] * 1000:.1f} ms | {direct['max_s'] * 1000:.1f} ms |",
    ]
    if "uv_run" in wrapper:
        uv = wrapper["uv_run"]
        lines.append(
            f"| `uv run --frozen --no-sync` | {uv['median_s'] * 1000:.1f} ms | {uv['min_s'] * 1000:.1f} ms | {uv['max_s'] * 1000:.1f} ms |"
        )
    lines.append("")
    return lines


def _format_live_and_noise_sections(report: dict[str, Any]) -> list[str]:
    lines: list[str] = []
    slices = report.get("warm_live_slices")
    if isinstance(slices, dict) and slices:
        lines.extend(
            [
                "## Warm Live Slices",
                "",
                "| Slice | Median | Min | Max | RTFx | Words |",
                "|---|---:|---:|---:|---:|---:|",
            ]
        )
        for dur_key in sorted(slices, key=float):
            item = slices[dur_key]
            lines.append(
                f"| {dur_key}s | {item['median_s']:.3f}s | {item['min_s']:.3f}s "
                f"| {item['max_s']:.3f}s | {item['rtfx']:.1f}x | {item['word_count']} |"
            )
        lines.append("")

    noise = report.get("noise_hallucination_gate")
    if isinstance(noise, dict):
        file_g = noise.get("file_60s", {})
        live_g = noise.get("live_5s", {})
        lines.extend(
            [
                "## Noise Hallucination Gate",
                "",
                "| Check | Duration | Wall | Words | Result |",
                "|---|---:|---:|---:|---|",
                f"| File pink noise | 60.0s | {file_g.get('wall_s', 0.0):.2f}s | {file_g.get('word_count', 0)} | {'PASS' if file_g.get('passed') else 'FAIL'} |",
                f"| Live pink noise | 5.0s | {live_g.get('wall_s', 0.0):.2f}s | {live_g.get('word_count', 0)} | {'PASS' if live_g.get('passed') else 'FAIL'} |",
                "",
                f"**Noise Gate:** {'PASS' if noise.get('passed') else 'FAIL'}",
                "",
            ]
        )
    return lines


def format_benchmark_markdown(report: dict[str, Any]) -> str:
    env = report.get("environment", {})
    lines = [
        "# Benchmark Report",
        "",
        "## Environment",
        "",
        f"- **Model:** `{env.get('model_id', 'unknown')}` (`{env.get('transcript_mode', 'clean')}`, lang=`{env.get('language', DEFAULT_LANGUAGE)}`)",
        f"- **Machine:** {env.get('machine', 'unknown')} (macOS {env.get('macos_version', 'unknown')})",
        f"- **Runtime:** Python {env.get('python_version', 'unknown')} | mlx `{env.get('mlx_version')}` | mlx-audio `{env.get('mlx_audio_version')}`",
        f"- **Git:** `{str(env.get('git_sha', 'unknown'))[:10]}` (dirty={env.get('git_dirty')}) | {env.get('timestamp_utc', '')}",
        "",
    ]
    lines.extend(_format_wrapper_section(report.get("wrapper_overhead")))

    file_rows = _format_file_scenario_rows(report)
    if file_rows:
        lines.extend(
            [
                "## File Transcription",
                "",
                "| Scenario | Wall (med / min-max) | Inference | RTFx | Gen Speed | Peak Mem | Words |",
                "|---|---:|---:|---:|---:|---:|---:|",
                *file_rows,
                "",
            ]
        )
        for key in ("cold_cli", "warm_daemon_file"):
            sec = report.get(key)
            if isinstance(sec, dict) and "reference_wer" in sec:
                lines.append(
                    f"- Reference accuracy (`{key}`): WER `{sec['reference_wer']:.4f}`, "
                    f"CER `{sec['reference_cer']:.4f}`"
                )
        if lines[-1] != "":
            lines.append("")
    else:
        config = report.get("config")
        if isinstance(config, dict) and config.get("audio") is None:
            lines.extend(
                [
                    "## File & Live-Slice Benchmarks",
                    "",
                    "Skipped (no audio file provided). Pass --audio <file> to include file transcription and warm live-slice benchmarks.",
                    "",
                ]
            )
    lines.extend(_format_live_and_noise_sections(report))
    return "\n".join(lines).rstrip() + "\n"


def _format_speedup_rows(speedups: dict[str, Any]) -> list[str]:
    rows: list[str] = []
    for label in ("cold_cli", "warm_daemon_file", "warm_daemon_infer"):
        item = speedups.get(label)
        if isinstance(item, dict):
            rows.append(
                f"| `{label}` | {item['baseline_s']:.3f}s | {item['candidate_s']:.3f}s "
                f"| {item['delta_s']:+.3f}s ({item['delta_pct']:+.1f}%) | {item['speedup']:.2f}x |"
            )
    slice_map = speedups.get("warm_live_slices")
    if isinstance(slice_map, dict):
        for dur_key in sorted(slice_map, key=float):
            item = slice_map[dur_key]
            rows.append(
                f"| `live_{dur_key}s` | {item['baseline_s']:.3f}s | {item['candidate_s']:.3f}s "
                f"| {item['delta_s']:+.3f}s ({item['delta_pct']:+.1f}%) | {item['speedup']:.2f}x |"
            )
    return rows


def format_comparison_markdown(comparison: dict[str, Any]) -> str:
    b_env = comparison.get("baseline_env", {})
    c_env = comparison.get("candidate_env", {})
    lines = [
        "# Benchmark Comparison",
        "",
        f"- **Baseline:** `{str(b_env.get('git_sha', 'unknown'))[:10]}` ({b_env.get('model_id', 'unknown')})",
        f"- **Candidate:** `{str(c_env.get('git_sha', 'unknown'))[:10]}` ({c_env.get('model_id', 'unknown')})",
        "",
    ]

    speedup_rows = _format_speedup_rows(comparison.get("speedups", {}))
    if speedup_rows:
        lines.extend(
            [
                "## Latency & Speedup",
                "",
                "| Scenario | Baseline | Candidate | Delta | Speedup |",
                "|---|---:|---:|---:|---:|",
                *speedup_rows,
                "",
            ]
        )

    mem = comparison.get("memory", {})
    lines.extend(
        [
            "## Memory",
            "",
            f"- Baseline peak: {_fmt_opt(mem.get('baseline_peak_gb'), '.2f', ' GB')}",
            f"- Candidate peak: {_fmt_opt(mem.get('candidate_peak_gb'), '.2f', ' GB')} (limit {mem.get('limit_gb', 0.0):.2f} GB)",
            f"- Delta: {_fmt_opt(mem.get('delta_gb'), '+.2f', ' GB')}",
            "",
        ]
    )

    drift = comparison.get("transcript_drift")
    if isinstance(drift, dict):
        lines.extend(
            [
                "## Transcript Drift",
                "",
                f"- WER: `{drift['wer']:.4f}` (limit `{comparison['gates']['max_drift_wer']:.4f}`)",
                f"- CER: `{drift['cer']:.4f}` | Words: {drift['baseline_words']} -> {drift['candidate_words']}",
            ]
        )
        if drift["hunks"]:
            lines.append("- Word diffs:")
            lines.extend(f"  - `{hunk}`" for hunk in drift["hunks"])
        lines.append("")

    if comparison["failures"]:
        lines.append("## Gate Failures")
        lines.append("")
        lines.extend(f"- {reason}" for reason in comparison["failures"])
        lines.append("")

    lines.append(f"VERDICT: {comparison['verdict']}")
    return "\n".join(lines) + "\n"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fonia bench",
        description="Repeatable benchmark and regression harness for fonia.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_p = subparsers.add_parser("run", help="Run benchmark scenarios and emit JSON/Markdown.")
    run_p.add_argument(
        "--audio",
        type=Path,
        default=None,
        help="Audio file to benchmark (enables file and live-slice scenarios).",
    )
    run_p.add_argument(
        "-m",
        "--model",
        default=DEFAULT_MODEL_ID,
        help="Model preset or Hugging Face model ID.",
    )
    run_p.add_argument("--runs", type=int, default=3, help="Measured repeats per scenario.")
    run_p.add_argument("--warmup", type=int, default=1, help="Warmup repeats for daemon scenarios.")
    run_p.add_argument("--verbatim", action="store_true", help="Use verbatim transcript mode.")
    run_p.add_argument(
        "-l",
        "--language",
        default=DEFAULT_LANGUAGE,
        help=f"Language code or 'auto' (default: {DEFAULT_LANGUAGE}).",
    )
    run_p.add_argument("--skip-cold", action="store_true", help="Skip cold CLI benchmark.")
    run_p.add_argument(
        "--skip-daemon", action="store_true", help="Skip warm daemon file benchmark."
    )
    run_p.add_argument("--skip-live", action="store_true", help="Skip warm live slices benchmark.")
    run_p.add_argument(
        "--skip-noise", action="store_true", help="Skip pink noise hallucination gate."
    )
    run_p.add_argument("--reference", type=Path, default=None, help="Reference transcript path.")
    run_p.add_argument("--out", type=Path, default=None, help="Path to write JSON report.")
    run_p.add_argument("--markdown", type=Path, default=None, help="Path to write Markdown report.")

    cmp_p = subparsers.add_parser("compare", help="Compare candidate JSON against baseline JSON.")
    cmp_p.add_argument("baseline", type=Path, help="Baseline benchmark JSON file.")
    cmp_p.add_argument("candidate", type=Path, help="Candidate benchmark JSON file.")
    cmp_p.add_argument(
        "--max-drift-wer", type=float, default=0.02, help="Maximum allowed WER drift."
    )
    cmp_p.add_argument(
        "--max-memory-gb", type=float, default=6.0, help="Maximum allowed peak RAM GB."
    )
    cmp_p.add_argument("--markdown", type=Path, default=None, help="Path to write Markdown diff.")

    pub_p = subparsers.add_parser(
        "public",
        help="Run reproducible head-to-head benchmark on public LibriSpeech test-clean audio.",
    )
    pub_p.add_argument(
        "--engines",
        default="fonia,stock,whisper,parakeet",
        help="Comma-separated engines to compare (fonia,stock,bf16,nano,whisper,parakeet,qwen).",
    )
    pub_p.add_argument(
        "--audio",
        type=Path,
        default=None,
        help="Optional local audio file (defaults to cached LibriSpeech test-clean chapter).",
    )
    pub_p.add_argument(
        "--reference",
        type=Path,
        default=None,
        help="Optional reference transcript path for WER/CER.",
    )
    pub_p.add_argument(
        "-l",
        "--language",
        default="en",
        help="Language code for the benchmark audio (default: en).",
    )
    pub_p.add_argument("--runs", type=int, default=2, help="Measured repeats per engine.")
    pub_p.add_argument("--warmup", type=int, default=1, help="Warmup repeats per engine.")
    pub_p.add_argument(
        "--skip-noise",
        action="store_true",
        help="Skip the 15 s synthetic pink-noise hallucination check.",
    )
    pub_p.add_argument("--out", type=Path, default=None, help="Path to write JSON report.")
    pub_p.add_argument("--markdown", type=Path, default=None, help="Path to write Markdown report.")

    return parser


def _normalize_argv(argv: Sequence[str] | None) -> list[str]:
    tokens = list(sys.argv[1:] if argv is None else argv)
    if not tokens:
        return ["run"]
    if tokens[0] in {"run", "compare", "public", "-h", "--help"}:
        return tokens
    return ["run", *tokens]


def _write_text_file(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")


def _cmd_run(args: argparse.Namespace) -> int:
    if args.runs < 1:
        print("Error: --runs must be >= 1", file=sys.stderr)
        return 2
    if args.warmup < 0:
        print("Error: --warmup must be >= 0", file=sys.stderr)
        return 2

    audio_path: Path | None = args.audio
    if audio_path is not None and not audio_path.is_file():
        print(f"Error: audio file not found: {audio_path}", file=sys.stderr)
        return 1

    reference_text: str | None = None
    if args.reference is not None:
        if not args.reference.is_file():
            print(f"Error: reference file not found: {args.reference}", file=sys.stderr)
            return 1
        reference_text = args.reference.read_text(encoding="utf-8")

    report = run_benchmark(
        audio_path=audio_path,
        model_id=resolve_model_id(args.model),
        language=args.language,
        verbatim=args.verbatim,
        runs=args.runs,
        warmup=args.warmup,
        skip_cold=args.skip_cold,
        skip_daemon=args.skip_daemon,
        skip_live=args.skip_live,
        skip_noise=args.skip_noise,
        reference_text=reference_text,
    )
    markdown = format_benchmark_markdown(report)
    if args.out is not None:
        _write_text_file(args.out, json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    if args.markdown is not None:
        _write_text_file(args.markdown, markdown)
    sys.stdout.write(markdown)
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    for path in (args.baseline, args.candidate):
        if not path.is_file():
            print(f"Error: benchmark report not found: {path}", file=sys.stderr)
            return 1

    baseline = json.loads(args.baseline.read_text(encoding="utf-8"))
    candidate = json.loads(args.candidate.read_text(encoding="utf-8"))
    comparison = compare_reports(
        baseline,
        candidate,
        max_drift_wer=args.max_drift_wer,
        max_memory_gb=args.max_memory_gb,
    )
    markdown = format_comparison_markdown(comparison)
    if args.markdown is not None:
        _write_text_file(args.markdown, markdown)
    sys.stdout.write(markdown)
    return 0 if comparison["passed"] else 1


def _cmd_public(args: argparse.Namespace) -> int:
    from fonia.public_bench import (
        format_public_benchmark_markdown,
        parse_engine_list,
        run_public_benchmark,
    )

    if args.runs < 1:
        print("Error: --runs must be >= 1", file=sys.stderr)
        return 2
    if args.warmup < 0:
        print("Error: --warmup must be >= 0", file=sys.stderr)
        return 2
    if args.audio is not None and not args.audio.is_file():
        print(f"Error: audio file not found: {args.audio}", file=sys.stderr)
        return 1
    if args.reference is not None and not args.reference.is_file():
        print(f"Error: reference file not found: {args.reference}", file=sys.stderr)
        return 1

    try:
        engines = parse_engine_list(args.engines)
        report = run_public_benchmark(
            engines=engines,
            audio_path=args.audio,
            reference_path=args.reference,
            language=args.language,
            runs=args.runs,
            warmup=args.warmup,
            noise_seconds=0.0 if args.skip_noise else 15.0,
        )
    except (ValueError, RuntimeError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    markdown = format_public_benchmark_markdown(report)
    if args.out is not None:
        _write_text_file(args.out, json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    if args.markdown is not None:
        _write_text_file(args.markdown, markdown)
    sys.stdout.write(markdown)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(_normalize_argv(argv))
    if args.command == "run":
        return _cmd_run(args)
    if args.command == "compare":
        return _cmd_compare(args)
    if args.command == "public":
        return _cmd_public(args)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
