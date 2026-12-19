from __future__ import annotations

import json
import logging
import resource
import sys
import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

BYTES_PER_KIB = 1024.0
BYTES_PER_MIB = 1024.0 * 1024.0
LOGGER_NAME = "fonia"


def _coerce_float(value: object, default: float = 0.0) -> float:
    if value is None or isinstance(value, bool):
        return default
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return default
    return default


def _coerce_optional_float(value: object) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return None
    return None


def _coerce_int(value: object, default: int = 0) -> int:
    if value is None or isinstance(value, bool):
        return default
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(value)
    if isinstance(value, str):
        try:
            return int(value)
        except ValueError:
            return default
    return default


def _bytes_to_mib(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value) / BYTES_PER_MIB


@dataclass(frozen=True)
class TranscriptionMetrics:
    audio_duration_s: float = 0.0
    inference_s: float = 0.0
    split_s: float = 0.0
    encode_s: float = 0.0
    decode_s: float = 0.0
    chunks: int = 0
    encoder_batch_size: int = 1
    decoder_batch_size: int = 1
    prompt_tokens: int = 0
    generation_tokens: int = 0
    total_tokens: int = 0
    mlx_peak_mem_mb: float | None = None
    mlx_active_mem_mb: float | None = None

    @property
    def rtfx(self) -> float:
        if self.inference_s <= 0.0:
            return 0.0
        return self.audio_duration_s / self.inference_s

    @property
    def gen_tok_per_s(self) -> float:
        if self.inference_s <= 0.0:
            return 0.0
        return self.generation_tokens / self.inference_s

    def to_dict(self) -> dict[str, object]:
        return {
            "audio_duration_s": self.audio_duration_s,
            "inference_s": self.inference_s,
            "split_s": self.split_s,
            "encode_s": self.encode_s,
            "decode_s": self.decode_s,
            "chunks": self.chunks,
            "encoder_batch_size": self.encoder_batch_size,
            "decoder_batch_size": self.decoder_batch_size,
            "prompt_tokens": self.prompt_tokens,
            "generation_tokens": self.generation_tokens,
            "total_tokens": self.total_tokens,
            "mlx_peak_mem_mb": self.mlx_peak_mem_mb,
            "mlx_active_mem_mb": self.mlx_active_mem_mb,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> TranscriptionMetrics:
        return cls(
            audio_duration_s=_coerce_float(data.get("audio_duration_s"), 0.0),
            inference_s=_coerce_float(data.get("inference_s"), 0.0),
            split_s=_coerce_float(data.get("split_s"), 0.0),
            encode_s=_coerce_float(data.get("encode_s"), 0.0),
            decode_s=_coerce_float(data.get("decode_s"), 0.0),
            chunks=_coerce_int(data.get("chunks"), 0),
            encoder_batch_size=_coerce_int(data.get("encoder_batch_size"), 1),
            decoder_batch_size=_coerce_int(data.get("decoder_batch_size"), 1),
            prompt_tokens=_coerce_int(data.get("prompt_tokens"), 0),
            generation_tokens=_coerce_int(data.get("generation_tokens"), 0),
            total_tokens=_coerce_int(data.get("total_tokens"), 0),
            mlx_peak_mem_mb=_coerce_optional_float(data.get("mlx_peak_mem_mb")),
            mlx_active_mem_mb=_coerce_optional_float(data.get("mlx_active_mem_mb")),
        )


@dataclass(frozen=True)
class ProfileReport:
    mode: str
    execution_path: str
    audio_strategy: str
    model_id: str
    language: str
    transcript_mode: str
    audio_duration_s: float
    audio_prepare_s: float
    connect_or_load_s: float
    ipc_overhead_s: float
    inference_s: float
    split_s: float
    encode_s: float
    decode_s: float
    total_s: float
    chunks: int
    encoder_batch_size: int
    decoder_batch_size: int
    prompt_tokens: int
    generation_tokens: int
    total_tokens: int
    rtfx_inference: float
    rtfx_total: float
    gen_tok_per_s: float
    mlx_peak_mem_mb: float | None
    mlx_active_mem_mb: float | None
    process_max_rss_mb: float

    @classmethod
    def from_metrics(
        cls,
        *,
        mode: str,
        execution_path: str,
        audio_strategy: str,
        model_id: str,
        language: str,
        transcript_mode: str,
        audio_prepare_s: float,
        connect_or_load_s: float,
        ipc_overhead_s: float,
        total_s: float,
        metrics: TranscriptionMetrics,
        process_max_rss_mb: float | None = None,
    ) -> ProfileReport:
        rtfx_total = metrics.audio_duration_s / total_s if total_s > 0.0 else 0.0
        resolved_rss_mb = (
            get_process_max_rss_mb() if process_max_rss_mb is None else process_max_rss_mb
        )
        return cls(
            mode=mode,
            execution_path=execution_path,
            audio_strategy=audio_strategy,
            model_id=model_id,
            language=language,
            transcript_mode=transcript_mode,
            audio_duration_s=metrics.audio_duration_s,
            audio_prepare_s=audio_prepare_s,
            connect_or_load_s=connect_or_load_s,
            ipc_overhead_s=ipc_overhead_s,
            inference_s=metrics.inference_s,
            split_s=metrics.split_s,
            encode_s=metrics.encode_s,
            decode_s=metrics.decode_s,
            total_s=total_s,
            chunks=metrics.chunks,
            encoder_batch_size=metrics.encoder_batch_size,
            decoder_batch_size=metrics.decoder_batch_size,
            prompt_tokens=metrics.prompt_tokens,
            generation_tokens=metrics.generation_tokens,
            total_tokens=metrics.total_tokens,
            rtfx_inference=metrics.rtfx,
            rtfx_total=rtfx_total,
            gen_tok_per_s=metrics.gen_tok_per_s,
            mlx_peak_mem_mb=metrics.mlx_peak_mem_mb,
            mlx_active_mem_mb=metrics.mlx_active_mem_mb,
            process_max_rss_mb=resolved_rss_mb,
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "mode": self.mode,
            "execution_path": self.execution_path,
            "audio_strategy": self.audio_strategy,
            "model_id": self.model_id,
            "language": self.language,
            "transcript_mode": self.transcript_mode,
            "audio_duration_s": self.audio_duration_s,
            "audio_prepare_s": self.audio_prepare_s,
            "connect_or_load_s": self.connect_or_load_s,
            "ipc_overhead_s": self.ipc_overhead_s,
            "inference_s": self.inference_s,
            "split_s": self.split_s,
            "encode_s": self.encode_s,
            "decode_s": self.decode_s,
            "total_s": self.total_s,
            "chunks": self.chunks,
            "encoder_batch_size": self.encoder_batch_size,
            "decoder_batch_size": self.decoder_batch_size,
            "prompt_tokens": self.prompt_tokens,
            "generation_tokens": self.generation_tokens,
            "total_tokens": self.total_tokens,
            "rtfx_inference": self.rtfx_inference,
            "rtfx_total": self.rtfx_total,
            "gen_tok_per_s": self.gen_tok_per_s,
            "mlx_peak_mem_mb": self.mlx_peak_mem_mb,
            "mlx_active_mem_mb": self.mlx_active_mem_mb,
            "process_max_rss_mb": self.process_max_rss_mb,
        }


class _ElapsedDebugFormatter(logging.Formatter):
    def __init__(self, *, start_time: float | None = None) -> None:
        super().__init__()
        self._start_time = time.monotonic() if start_time is None else start_time

    def format(self, record: logging.LogRecord) -> str:
        elapsed = max(0.0, time.monotonic() - self._start_time)
        module = record.name.removeprefix(f"{LOGGER_NAME}.")
        message = record.getMessage()
        if record.exc_info:
            message = f"{message}\n{self.formatException(record.exc_info)}"
        return f"[+{elapsed:.3f}s] {record.levelname} {module}: {message}"


def configure_debug_logging(enabled: bool) -> None:
    logger = logging.getLogger(LOGGER_NAME)
    for handler in list(logger.handlers):
        logger.removeHandler(handler)
    logger.propagate = False

    if not enabled:
        logger.setLevel(logging.WARNING)
        logger.addHandler(logging.NullHandler())
        return

    logger.setLevel(logging.DEBUG)
    handler = logging.StreamHandler(sys.stderr)
    handler.setLevel(logging.DEBUG)
    handler.setFormatter(_ElapsedDebugFormatter())
    logger.addHandler(handler)


def get_process_max_rss_mb() -> float:
    raw_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # macOS reports ru_maxrss in bytes; Linux reports it in KiB.
    divisor = BYTES_PER_MIB if sys.platform == "darwin" else BYTES_PER_KIB
    return float(raw_rss) / divisor


def reset_mlx_peak_memory() -> None:
    try:
        import mlx.core as mx
    except ImportError:
        return

    reset_fn = getattr(mx, "reset_peak_memory", None)
    if callable(reset_fn):
        reset_fn()


def get_mlx_memory_mb() -> tuple[float | None, float | None]:
    try:
        import mlx.core as mx
    except ImportError:
        return (None, None)

    peak_fn = getattr(mx, "get_peak_memory", None)
    active_fn = getattr(mx, "get_active_memory", None)
    peak_bytes = peak_fn() if callable(peak_fn) else None
    active_bytes = active_fn() if callable(active_fn) else None
    return (_bytes_to_mib(peak_bytes), _bytes_to_mib(active_bytes))


def _format_optional_mib(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{value:.1f} MiB"


def format_profile_report(report: ProfileReport) -> str:
    lines = [
        (
            f"[profile] mode={report.mode} path={report.execution_path} "
            f"audio={report.audio_strategy} model={report.model_id} "
            f"lang={report.language} ({report.transcript_mode})"
        ),
        (
            f"[profile] total={report.total_s:.3f}s | audio_dur={report.audio_duration_s:.2f}s | "
            f"prepare={report.audio_prepare_s:.3f}s | load/conn={report.connect_or_load_s:.3f}s | "
            f"ipc={report.ipc_overhead_s:.3f}s | infer={report.inference_s:.3f}s"
        ),
        (
            f"[profile] stages: split={report.split_s:.3f}s encode={report.encode_s:.3f}s "
            f"decode={report.decode_s:.3f}s | chunks={report.chunks} "
            f"batch(enc={report.encoder_batch_size}, dec={report.decoder_batch_size})"
        ),
        (
            f"[profile] speed: rtfx_infer={report.rtfx_inference:.2f}x "
            f"rtfx_total={report.rtfx_total:.2f}x gen={report.gen_tok_per_s:.1f} tok/s | "
            f"tokens: prompt={report.prompt_tokens} gen={report.generation_tokens} "
            f"total={report.total_tokens}"
        ),
        (
            f"[profile] memory: rss_max={report.process_max_rss_mb:.1f} MiB | "
            f"mlx_peak={_format_optional_mib(report.mlx_peak_mem_mb)} | "
            f"mlx_active={_format_optional_mib(report.mlx_active_mem_mb)}"
        ),
    ]
    return "\n".join(lines)


def write_profile_json(report: ProfileReport, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(report.to_dict(), indent=2) + "\n"
    path.write_text(payload, encoding="utf-8")
    return path
