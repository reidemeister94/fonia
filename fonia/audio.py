import logging
import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from types import TracebackType
from typing import Self

logger = logging.getLogger("fonia.audio")

TARGET_SAMPLE_RATE = 16000
_FFMPEG_FALLBACK_PATHS: tuple[Path, ...] = (
    Path("/opt/homebrew/bin/ffmpeg"),
    Path("/usr/local/bin/ffmpeg"),
)
_FAST_PATH_SUFFIXES: frozenset[str] = frozenset({".wav", ".flac"})
_FAST_PATH_FORMATS: frozenset[str] = frozenset({"WAV", "FLAC"})


class AudioPreparationError(RuntimeError):
    """Raised when the input audio cannot be prepared for the model."""


@dataclass
class PreparedAudio:
    path: Path
    temp_dir: tempfile.TemporaryDirectory[str] | None = None

    def cleanup(self) -> None:
        if self.temp_dir is not None:
            temp_dir = self.temp_dir
            self.temp_dir = None
            temp_dir.cleanup()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.cleanup()


@dataclass(frozen=True)
class LoadedAudio:
    samples: object
    sample_rate: int
    duration_seconds: float
    strategy: str


def find_ffmpeg() -> str:
    found = shutil.which("ffmpeg")
    if found is not None:
        return found
    for candidate in _FFMPEG_FALLBACK_PATHS:
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    raise AudioPreparationError("ffmpeg is not installed. Install with: brew install ffmpeg")


def build_ffmpeg_command(input_path: Path, output_path: Path, ffmpeg: str) -> list[str]:
    return [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(input_path),
        "-ac",
        "1",
        "-ar",
        str(TARGET_SAMPLE_RATE),
        "-vn",
        str(output_path),
    ]


def build_ffmpeg_pipe_command(
    input_path: Path | str,
    ffmpeg: str,
    *,
    sample_rate: int = TARGET_SAMPLE_RATE,
) -> list[str]:
    # Select only the first audio stream (handles multi-track Apple Spatial .qta) and
    # keep rematrix_maxval=1.0 so float32 PCM stays within [-1.0, 1.0] without +3 dB clipping.
    return [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(input_path),
        "-map",
        "0:a:0",
        "-vn",
        "-sn",
        "-dn",
        "-af",
        "aresample=rematrix_maxval=1.0",
        "-ac",
        "1",
        "-ar",
        str(sample_rate),
        "-f",
        "f32le",
        "-acodec",
        "pcm_f32le",
        "pipe:1",
    ]


def _validate_source_file(input_path: Path) -> Path:
    source = input_path.expanduser().resolve()
    if not source.exists():
        raise AudioPreparationError(f"Audio file not found: {source}")
    if not source.is_file():
        raise AudioPreparationError(f"Path is not an audio file: {source}")
    return source


def _resolve_keep_wav(source: Path, keep_wav: Path | None) -> Path | None:
    if keep_wav is None:
        return None
    target = keep_wav.expanduser().resolve()
    if target == source:
        raise AudioPreparationError("--keep-wav cannot overwrite the source file.")
    return target


def _try_load_fast_path(source: Path, *, sample_rate: int) -> LoadedAudio | None:
    # Only probe WAV/FLAC with libsndfile; calling it on .ogg or unknown containers can segfault.
    if source.suffix.lower() not in _FAST_PATH_SUFFIXES:
        return None

    import numpy as np
    import soundfile as sf

    try:
        info = sf.info(str(source))
        if (
            info.format not in _FAST_PATH_FORMATS
            or info.samplerate != sample_rate
            or info.channels != 1
        ):
            return None
        data, read_rate = sf.read(str(source), dtype="float32", always_2d=False)
    except sf.LibsndfileError as exc:
        logger.debug(
            "soundfile fast-path failed for %s (%s); falling back to ffmpeg pipe",
            source.name,
            exc,
        )
        return None

    if read_rate != sample_rate:
        return None

    samples = np.ascontiguousarray(data, dtype=np.float32).reshape(-1)
    if samples.size == 0:
        raise AudioPreparationError("Decoded audio stream is empty.")

    strategy = "wav_fast_path" if info.format == "WAV" else "flac_fast_path"
    return LoadedAudio(
        samples=samples,
        sample_rate=sample_rate,
        duration_seconds=float(samples.shape[0]) / float(sample_rate),
        strategy=strategy,
    )


def _decode_pcm_f32le_bytes(
    raw: bytes,
    *,
    sample_rate: int,
    strategy: str,
) -> LoadedAudio:
    import numpy as np

    if len(raw) < 4:
        raise AudioPreparationError("Decoded audio stream is empty.")

    usable_bytes = len(raw) - (len(raw) % 4)
    if usable_bytes != len(raw):
        raw = raw[:usable_bytes]

    samples = np.frombuffer(raw, dtype=np.float32)
    return LoadedAudio(
        samples=samples,
        sample_rate=sample_rate,
        duration_seconds=float(samples.shape[0]) / float(sample_rate),
        strategy=strategy,
    )


def _load_via_ffmpeg_pipe(source: Path, *, sample_rate: int) -> LoadedAudio:
    ffmpeg = find_ffmpeg()
    command = build_ffmpeg_pipe_command(source, ffmpeg, sample_rate=sample_rate)
    result = subprocess.run(command, capture_output=True, check=False)
    if result.returncode != 0:
        detail = (
            result.stderr.decode("utf-8", errors="replace").strip()
            or "ffmpeg returned an error without details"
        )
        raise AudioPreparationError(f"Audio decoding failed: {detail}")

    return _decode_pcm_f32le_bytes(result.stdout, sample_rate=sample_rate, strategy="ffmpeg_pipe")


def load_audio_from_bytes(
    raw_bytes: bytes,
    *,
    keep_wav: Path | None = None,
    sample_rate: int = TARGET_SAMPLE_RATE,
) -> LoadedAudio:
    """Decode audio bytes (e.g. from stdin) into a mono float32 waveform."""
    if sample_rate <= 0:
        raise AudioPreparationError(f"Invalid sample rate: {sample_rate}")
    if not raw_bytes:
        raise AudioPreparationError("No audio data received on stdin.")

    ffmpeg = find_ffmpeg()
    command = build_ffmpeg_pipe_command("pipe:0", ffmpeg, sample_rate=sample_rate)
    result = subprocess.run(command, input=raw_bytes, capture_output=True, check=False)

    if result.returncode == 0:
        loaded = _decode_pcm_f32le_bytes(
            result.stdout,
            sample_rate=sample_rate,
            strategy="stdin_ffmpeg_pipe",
        )
    else:
        # Non-seekable containers (such as .m4a/.mp4 with trailing moov atom) cannot be probed
        # over pipe:0; spool once to a private temporary file so `cat memo.m4a | fonia -` works.
        with tempfile.NamedTemporaryFile(prefix="fonia-stdin-", suffix=".bin") as tmp:
            tmp.write(raw_bytes)
            tmp.flush()
            retry_cmd = build_ffmpeg_pipe_command(Path(tmp.name), ffmpeg, sample_rate=sample_rate)
            retry = subprocess.run(retry_cmd, capture_output=True, check=False)
        if retry.returncode != 0:
            detail = (
                retry.stderr.decode("utf-8", errors="replace").strip()
                or result.stderr.decode("utf-8", errors="replace").strip()
                or "ffmpeg returned an error without details"
            )
            raise AudioPreparationError(f"Audio decoding failed: {detail}")
        loaded = _decode_pcm_f32le_bytes(
            retry.stdout,
            sample_rate=sample_rate,
            strategy="stdin_ffmpeg_spool",
        )

    if keep_wav is not None:
        _write_keep_wav(keep_wav.expanduser().resolve(), loaded.samples, sample_rate)

    logger.debug(
        "Loaded audio from stdin (bytes=%d, strategy=%s, duration=%.3fs)",
        len(raw_bytes),
        loaded.strategy,
        loaded.duration_seconds,
    )
    return loaded


def _write_keep_wav(target: Path, samples: object, sample_rate: int) -> None:
    import numpy as np
    import soundfile as sf

    target.parent.mkdir(parents=True, exist_ok=True)
    waveform = np.asarray(samples, dtype=np.float32)
    try:
        sf.write(str(target), waveform, sample_rate, subtype="PCM_16")
    except (OSError, sf.LibsndfileError) as exc:
        raise AudioPreparationError(f"Could not save WAV file {target}: {exc}") from exc


def load_audio_waveform(
    input_path: Path,
    *,
    keep_wav: Path | None = None,
    sample_rate: int = TARGET_SAMPLE_RATE,
) -> LoadedAudio:
    if sample_rate <= 0:
        raise AudioPreparationError(f"Invalid sample rate: {sample_rate}")

    source = _validate_source_file(input_path)
    keep_target = _resolve_keep_wav(source, keep_wav)

    loaded = _try_load_fast_path(source, sample_rate=sample_rate)
    if loaded is None:
        loaded = _load_via_ffmpeg_pipe(source, sample_rate=sample_rate)

    if keep_target is not None:
        _write_keep_wav(keep_target, loaded.samples, sample_rate)

    sample_count = int(getattr(loaded.samples, "size", 0))
    logger.debug(
        "Loaded audio %s (format=%s, strategy=%s, duration=%.3fs, samples=%d)",
        source.name,
        source.suffix.lower().lstrip(".") or "unknown",
        loaded.strategy,
        loaded.duration_seconds,
        sample_count,
    )
    return loaded


def prepare_audio(input_path: Path, keep_wav: Path | None = None) -> PreparedAudio:
    source = _validate_source_file(input_path)
    keep_target = _resolve_keep_wav(source, keep_wav)
    ffmpeg = find_ffmpeg()

    temp_dir: tempfile.TemporaryDirectory[str] | None = None
    if keep_target is None:
        temp_dir = tempfile.TemporaryDirectory(prefix="fonia-")
        output_path = Path(temp_dir.name) / f"{source.stem}.16k-mono.wav"
    else:
        output_path = keep_target
        output_path.parent.mkdir(parents=True, exist_ok=True)

    command = build_ffmpeg_command(source, output_path, ffmpeg)
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    if result.returncode != 0:
        if temp_dir is not None:
            temp_dir.cleanup()
        detail = result.stderr.strip() or "ffmpeg returned an error without details"
        raise AudioPreparationError(f"Audio decoding failed: {detail}")

    return PreparedAudio(path=output_path, temp_dir=temp_dir)
