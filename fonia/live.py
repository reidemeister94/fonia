import contextlib
import logging
import math
import queue
import re
import sys
import threading
import time
import unicodedata
from collections import deque
from collections.abc import Callable, Generator, Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, TextIO

logger = logging.getLogger("fonia.live")


class LiveTranscriptionError(RuntimeError):
    """Raised when live microphone transcription cannot run."""


def audio_rms(samples: Any) -> float:
    if len(samples) == 0:
        return 0.0

    try:
        import numpy as np

        return float(np.sqrt(np.mean(np.square(samples))))
    except ImportError:
        total = sum(float(sample) * float(sample) for sample in samples)
        return math.sqrt(total / len(samples))


def should_transcribe_chunk(samples: Any, *, threshold: float) -> bool:
    if threshold <= 0:
        return True
    return audio_rms(samples) >= threshold


@dataclass(frozen=True)
class AudioSegment:
    samples: Any
    duration_seconds: float
    speech_seconds: float
    voiced_frames: int
    total_frames: int

    @property
    def voiced_ratio(self) -> float:
        if self.total_frames <= 0:
            return 0.0
        return self.voiced_frames / self.total_frames


@dataclass
class SpeechSegmenter:
    sample_rate: int
    silence_threshold: float
    pause_seconds: float
    min_speech_seconds: float
    max_segment_seconds: float
    pre_roll_seconds: float = 0.25
    no_silence_skip: bool = False
    post_roll_seconds: float = 0.0
    continue_threshold_ratio: float = 0.65
    soft_split_ratio: float = 0.8
    soft_split_pause_seconds: float = 0.5
    adaptive_silence: bool = False
    _active: bool = field(default=False, init=False, repr=False)
    _speech_seconds: float = field(default=0.0, init=False, repr=False)
    _silence_seconds: float = field(default=0.0, init=False, repr=False)
    _segment_seconds: float = field(default=0.0, init=False, repr=False)
    _last_rms: float = field(default=0.0, init=False, repr=False)
    _noise_floor: float | None = field(default=None, init=False, repr=False)
    _frames: list[tuple[Any, bool]] = field(default_factory=list, init=False, repr=False)
    _pre_roll: deque[Any] = field(default_factory=deque, init=False, repr=False)

    _NOISE_FLOOR_ALPHA = 0.15

    def __post_init__(self) -> None:
        if self.sample_rate <= 0:
            raise LiveTranscriptionError("--sample-rate must be greater than zero.")
        if self.pause_seconds <= 0:
            raise LiveTranscriptionError("--live-pause-seconds must be greater than zero.")
        if self.min_speech_seconds <= 0:
            raise LiveTranscriptionError("--live-min-speech-seconds must be greater than zero.")
        if self.max_segment_seconds <= 0:
            raise LiveTranscriptionError("--live-max-segment-seconds must be greater than zero.")
        if self.pre_roll_seconds < 0:
            raise LiveTranscriptionError("--live-pre-roll-seconds cannot be negative.")
        if self.post_roll_seconds < 0:
            raise LiveTranscriptionError("--live-post-roll-seconds cannot be negative.")
        if not (0.0 < self.continue_threshold_ratio <= 1.0):
            raise LiveTranscriptionError("continue_threshold_ratio must be between 0 and 1.")
        if not (0.0 < self.soft_split_ratio <= 1.0):
            raise LiveTranscriptionError("soft_split_ratio must be between 0 and 1.")
        if self.soft_split_pause_seconds < 0:
            raise LiveTranscriptionError("soft_split_pause_seconds cannot be negative.")

    @property
    def is_active(self) -> bool:
        return self._active

    @property
    def segment_seconds(self) -> float:
        return self._segment_seconds

    @property
    def speech_seconds(self) -> float:
        return self._speech_seconds

    @property
    def last_rms(self) -> float:
        return self._last_rms

    @property
    def effective_threshold(self) -> float:
        if not self.adaptive_silence or self._noise_floor is None:
            return self.silence_threshold
        return max(self.silence_threshold, self._noise_floor * 2.5)

    def add_frame(self, samples: Any) -> list[AudioSegment]:
        duration = len(samples) / self.sample_rate
        rms = audio_rms(samples)
        self._last_rms = rms
        voiced = self._is_voiced(rms)

        if not self._active:
            if voiced:
                self._start_segment(samples)
                return self._maybe_finalize(samples)
            self._update_noise_floor(rms)
            self._remember_pre_roll(samples)
            return []

        self._frames.append((samples, voiced))
        self._segment_seconds += duration
        if voiced:
            self._speech_seconds += duration
            self._silence_seconds = 0.0
        else:
            self._silence_seconds += duration

        return self._maybe_finalize(samples)

    def flush(self) -> list[AudioSegment]:
        if not self._active:
            return []

        frames = self._trim_trailing_silence(self._frames)
        if self._speech_seconds < self.min_speech_seconds - 1e-9 or not frames:
            self._reset()
            return []

        segment = AudioSegment(
            samples=concatenate_audio_frames([frame for frame, _ in frames]),
            duration_seconds=sum(len(frame) / self.sample_rate for frame, _ in frames),
            speech_seconds=sum(len(frame) / self.sample_rate for frame, voiced in frames if voiced),
            voiced_frames=sum(1 for _, voiced in frames if voiced),
            total_frames=len(frames),
        )
        self._reset()
        return [segment]

    def _is_voiced(self, rms: float) -> bool:
        if self.no_silence_skip:
            return True
        threshold = self.effective_threshold
        if threshold <= 0:
            return True
        if self._active:
            return rms >= threshold * self.continue_threshold_ratio
        return rms >= threshold

    def _update_noise_floor(self, rms: float) -> None:
        if not self.adaptive_silence:
            return
        if self._noise_floor is None:
            self._noise_floor = rms
            return
        alpha = self._NOISE_FLOOR_ALPHA
        self._noise_floor = (1.0 - alpha) * self._noise_floor + alpha * rms

    def _start_segment(self, samples: Any) -> None:
        self._active = True
        self._frames = [(frame, False) for frame in self._pre_roll]
        self._pre_roll.clear()
        self._frames.append((samples, True))
        self._speech_seconds = len(samples) / self.sample_rate
        self._silence_seconds = 0.0
        self._segment_seconds = sum(len(frame) / self.sample_rate for frame, _ in self._frames)

    def _remember_pre_roll(self, samples: Any) -> None:
        if self.pre_roll_seconds <= 0:
            return
        self._pre_roll.append(samples)
        frame_duration = max(len(samples) / self.sample_rate, 0.001)
        max_frames = max(1, int(self.pre_roll_seconds / frame_duration + 1e-9))
        while len(self._pre_roll) > max_frames:
            self._pre_roll.popleft()

    def _trim_trailing_silence(self, frames: list[tuple[Any, bool]]) -> list[tuple[Any, bool]]:
        last_voiced_index = -1
        for idx in range(len(frames) - 1, -1, -1):
            if frames[idx][1]:
                last_voiced_index = idx
                break
        if last_voiced_index < 0:
            return []

        keep_until = last_voiced_index + 1
        if self.post_roll_seconds > 0:
            kept_post_roll = 0.0
            for idx in range(last_voiced_index + 1, len(frames)):
                frame_duration = len(frames[idx][0]) / self.sample_rate
                if kept_post_roll + frame_duration > self.post_roll_seconds + 1e-9:
                    break
                kept_post_roll += frame_duration
                keep_until = idx + 1
        return list(frames[:keep_until])

    def _finalize_reason(self) -> str | None:
        if self._silence_seconds >= self.pause_seconds - 1e-9:
            return "pause"
        if (
            self.soft_split_pause_seconds > 0
            and self._segment_seconds >= self.max_segment_seconds * self.soft_split_ratio - 1e-9
            and self._silence_seconds >= self.soft_split_pause_seconds - 1e-9
        ):
            return "soft_split"
        if self._segment_seconds >= self.max_segment_seconds - 1e-9:
            return "hard_cut"
        return None

    def _maybe_finalize(self, samples: Any) -> list[AudioSegment]:
        reason = self._finalize_reason()
        if reason is None:
            return []
        segments = self.flush()
        if reason == "hard_cut" and self.pre_roll_seconds > 0:
            self._remember_pre_roll(samples)
        return segments

    def _reset(self) -> None:
        self._active = False
        self._speech_seconds = 0.0
        self._silence_seconds = 0.0
        self._segment_seconds = 0.0
        self._frames = []
        self._pre_roll.clear()


def concatenate_audio_frames(frames: list[Any]) -> Any:
    try:
        import numpy as np

        return np.concatenate(frames)
    except ImportError:
        combined: list[Any] = []
        for frame in frames:
            combined.extend(frame)
        return combined


LATIN_SCRIPT_LANGUAGES = frozenset({"en", "it", "fr", "de", "es", "pt", "nl", "pl", "vi"})

NOISE_HALLUCINATION_PHRASES = {
    "thank you",
    "thanks",
    "see you",
    "goodbye",
    "bye",
    "okay",
    "ok",
    "you",
}


def should_emit_live_text(
    text: str,
    *,
    language: str,
    segment: AudioSegment | None,
    filter_enabled: bool = True,
) -> bool:
    cleaned = text.strip()
    if not cleaned:
        return False
    if not filter_enabled:
        return True

    if (
        language.strip().lower() in LATIN_SCRIPT_LANGUAGES
        and non_latin_letter_ratio(cleaned) > 0.05
    ):
        return False

    normalized = normalize_for_filter(cleaned)
    if normalized in NOISE_HALLUCINATION_PHRASES:
        return False

    words = normalized.split()
    if segment is not None:
        if len(words) <= 1 and segment.speech_seconds < 2.0:
            return False
        if len(words) <= 2 and segment.speech_seconds < 1.5:
            return False

    return True


def non_latin_letter_ratio(text: str) -> float:
    letters = [char for char in text if unicodedata.category(char).startswith("L")]
    if not letters:
        return 0.0
    non_latin = [char for char in letters if "LATIN" not in unicodedata.name(char, "")]
    return len(non_latin) / len(letters)


def normalize_for_filter(text: str) -> str:
    lowered = text.lower()
    without_punctuation = re.sub(r"[^\w\s']", " ", lowered, flags=re.UNICODE)
    return " ".join(without_punctuation.split())


@dataclass
class _AudioDropTracker:
    warn_interval_seconds: float = 5.0
    overflows: int = 0
    dropped: int = 0
    _reported_overflows: int = 0
    _reported_dropped: int = 0
    _last_warning_at: float | None = None

    def maybe_warn(self) -> None:
        if self.overflows <= self._reported_overflows and self.dropped <= self._reported_dropped:
            return
        now = time.monotonic()
        if (
            self._last_warning_at is not None
            and (now - self._last_warning_at) < self.warn_interval_seconds
        ):
            return
        new_overflows = self.overflows - self._reported_overflows
        new_dropped = self.dropped - self._reported_dropped
        self._reported_overflows = self.overflows
        self._reported_dropped = self.dropped
        self._last_warning_at = now
        print(
            f"Audio warning: microphone overflow ({new_overflows}), dropped frames ({new_dropped}).",
            file=sys.stderr,
        )


def _consume_into_buffer(buf: Any, filled: int, payload: Any) -> tuple[list[Any], int]:
    frames_per_chunk = len(buf)
    total = len(payload)
    offset = 0
    completed: list[Any] = []
    while offset < total:
        take = min(frames_per_chunk - filled, total - offset)
        buf[filled : filled + take] = payload[offset : offset + take]
        filled += take
        offset += take
        if filled == frames_per_chunk:
            completed.append(buf.copy())
            filled = 0
    return completed, filled


def iter_microphone_chunks(
    *,
    sample_rate: int,
    chunk_seconds: float,
    input_device: int | str | None = None,
    max_queue_size: int = 256,
) -> Iterator[Any]:
    try:
        import numpy as np
        import sounddevice as sd
    except ImportError as exc:
        raise LiveTranscriptionError(
            "Missing microphone dependencies. Run ./setup.sh from the project directory."
        ) from exc

    frames_per_chunk = int(sample_rate * chunk_seconds)
    if frames_per_chunk <= 0:
        raise LiveTranscriptionError("--live-frame-seconds must be greater than zero.")

    audio_queue: queue.Queue[Any] = queue.Queue(maxsize=max_queue_size)
    drops = _AudioDropTracker()

    def callback(indata: Any, frames: int, time_info: Any, status: Any) -> None:
        del frames, time_info
        if status and getattr(status, "input_overflow", False):
            drops.overflows += 1
        try:
            audio_queue.put_nowait(indata[:, 0].copy())
        except queue.Full:
            drops.dropped += 1

    buf = np.empty(frames_per_chunk, dtype=np.float32)
    filled = 0
    try:
        with sd.InputStream(
            samplerate=sample_rate,
            channels=1,
            dtype="float32",
            device=input_device,
            callback=callback,
        ):
            while True:
                payload = audio_queue.get()
                drops.maybe_warn()
                completed, filled = _consume_into_buffer(buf, filled, payload)
                yield from completed
    except Exception as exc:
        raise LiveTranscriptionError(f"Microphone unavailable: {exc}") from exc


class LiveTranscriptionWorker:
    """Single daemon thread that transcribes completed live segments in FIFO order."""

    def __init__(
        self,
        *,
        transcribe: Callable[[AudioSegment], str],
        on_result: Callable[[AudioSegment, str, float], None],
        max_queue_size: int = 8,
        drop_oldest: bool = True,
    ) -> None:
        if max_queue_size <= 0:
            raise ValueError("max_queue_size must be greater than zero.")
        self._transcribe = transcribe
        self._on_result = on_result
        self._drop_oldest = drop_oldest
        self._queue: queue.Queue[AudioSegment | None] = queue.Queue(maxsize=max_queue_size)
        self._abort = threading.Event()
        self._lock = threading.Lock()
        self._closed = False
        self._pending = 0
        self._last_latency_s: float | None = None
        self._dropped_segments = 0
        self._error: Exception | None = None
        self._thread = threading.Thread(
            target=self._run,
            name="live-transcription-worker",
            daemon=True,
        )
        self._thread.start()

    @property
    def pending_count(self) -> int:
        with self._lock:
            return self._pending

    @property
    def last_latency_s(self) -> float | None:
        with self._lock:
            return self._last_latency_s

    @property
    def dropped_segments(self) -> int:
        with self._lock:
            return self._dropped_segments

    def raise_if_failed(self) -> None:
        with self._lock:
            error = self._error
        if error is not None:
            raise error

    def submit(self, segment: AudioSegment) -> bool:
        self.raise_if_failed()
        if self._closed or self._abort.is_set():
            return False

        if self._try_enqueue(segment, timeout=None):
            return True

        if self._drop_oldest:
            self._drop_oldest_item()
            if self._try_enqueue(segment, timeout=None):
                return True
        elif self._try_enqueue(segment, timeout=0.5):
            return True

        with self._lock:
            self._dropped_segments += 1
        print("Warning: transcription queue full, dropping segment.", file=sys.stderr)
        return False

    def close(self, drain: bool = True, timeout: float | None = None) -> None:
        self._closed = True
        if not drain:
            self._abort.set()
            self._discard_queued()
            with contextlib.suppress(queue.Full):
                self._queue.put_nowait(None)
            self._thread.join(timeout=0.05 if timeout is None else timeout)
            return

        deadline = None if timeout is None else time.monotonic() + timeout
        while self._thread.is_alive():
            with self._lock:
                if self._error is not None:
                    break
            if deadline is not None and time.monotonic() >= deadline:
                break
            try:
                self._queue.put(None, timeout=0.05)
                break
            except queue.Full:
                continue

        remaining = None if deadline is None else max(0.0, deadline - time.monotonic())
        self._thread.join(timeout=remaining)

    def _try_enqueue(self, segment: AudioSegment, *, timeout: float | None) -> bool:
        with self._lock:
            self._pending += 1
        try:
            if timeout is None:
                self._queue.put_nowait(segment)
            else:
                self._queue.put(segment, timeout=timeout)
            return True
        except queue.Full:
            with self._lock:
                self._pending = max(0, self._pending - 1)
            return False

    def _drop_oldest_item(self) -> None:
        try:
            dropped = self._queue.get_nowait()
        except queue.Empty:
            return
        if dropped is None:
            return
        with self._lock:
            self._dropped_segments += 1
            self._pending = max(0, self._pending - 1)
        print(
            "Warning: transcription queue full, dropping oldest segment.",
            file=sys.stderr,
        )

    def _discard_queued(self) -> None:
        discarded = 0
        while True:
            try:
                item = self._queue.get_nowait()
            except queue.Empty:
                break
            if item is not None:
                discarded += 1
        if discarded:
            with self._lock:
                self._pending = max(0, self._pending - discarded)

    def _run(self) -> None:
        while not self._abort.is_set():
            try:
                item = self._queue.get(timeout=0.1)
            except queue.Empty:
                continue
            if item is None:
                return
            try:
                started = time.perf_counter()
                text = self._transcribe(item)
                latency_s = time.perf_counter() - started
                with self._lock:
                    self._last_latency_s = latency_s
                if not self._abort.is_set():
                    self._on_result(item, text, latency_s)
            except Exception as exc:
                with self._lock:
                    self._error = exc
                return
            finally:
                with self._lock:
                    self._pending = max(0, self._pending - 1)


class LiveStatusDisplay:
    """Single-line TTY status bar on stderr for live microphone capture."""

    STATE_LISTENING = "listening"
    STATE_SPEAKING = "speaking"
    STATE_TRANSCRIBING = "transcribing"

    def __init__(
        self,
        stream: TextIO | None = None,
        *,
        enabled: bool = True,
    ) -> None:
        self._stream: TextIO = sys.stderr if stream is None else stream
        self._enabled = enabled and bool(getattr(self._stream, "isatty", lambda: False)())
        self._lock = threading.Lock()
        self._visible = False
        self._last_line: str | None = None

    @property
    def enabled(self) -> bool:
        return self._enabled

    def update(
        self,
        state: str,
        *,
        rms: float,
        threshold: float,
        segment_s: float = 0.0,
        queue_depth: int = 0,
        last_latency_s: float | None = None,
    ) -> None:
        if not self._enabled:
            return
        head = f"{state} {segment_s:.1f}s" if segment_s > 0 else state
        parts = [head, f"RMS {rms:.3f} / {threshold:.3f}"]
        if queue_depth > 0:
            parts.append(f"queue: {queue_depth}")
        if last_latency_s is not None:
            parts.append(f"last: {last_latency_s:.2f}s")
        line = f"[{' | '.join(parts)}]"
        with self._lock:
            if self._visible and line == self._last_line:
                return
            self._stream.write(f"\r{line}\033[K")
            self._stream.flush()
            self._visible = True
            self._last_line = line

    def clear(self) -> None:
        if not self._enabled:
            return
        with self._lock:
            self._clear_locked()

    @contextlib.contextmanager
    def suspend(self) -> Generator[None, None, None]:
        """Clear the status bar and hold its lock while printing terminal lines."""
        if not self._enabled:
            yield
            return
        with self._lock:
            self._clear_locked()
            yield

    def _clear_locked(self) -> None:
        if not self._visible:
            return
        self._stream.write("\r\033[K")
        self._stream.flush()
        self._visible = False
        self._last_line = None


def print_input_devices() -> None:
    try:
        import sounddevice as sd
    except ImportError as exc:
        raise LiveTranscriptionError(
            "Missing microphone dependencies. Run ./setup.sh from the project directory."
        ) from exc

    devices = sd.query_devices()
    for index, device in enumerate(devices):
        if device.get("max_input_channels", 0) > 0:
            print(f"{index}: {device['name']} ({device['max_input_channels']} input channels)")


def write_live_markdown_header(
    output_path: Path,
    *,
    model_id: str,
    language: str,
    chunk_seconds: float,
) -> Path:
    destination = output_path.expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now(UTC).astimezone().isoformat(timespec="seconds")
    destination.write_text(
        "\n".join(
            [
                "# Live Transcript",
                "",
                f"- Model: `{model_id}`",
                f"- Language: `{language}`",
                f"- Max segment seconds: `{chunk_seconds}`",
                f"- Started: `{timestamp}`",
                "",
                "## Text",
                "",
            ]
        ),
        encoding="utf-8",
    )
    return destination


def append_live_markdown_chunk(output_path: Path, text: str) -> None:
    cleaned = text.strip()
    if not cleaned:
        return
    with output_path.expanduser().resolve().open("a", encoding="utf-8") as handle:
        handle.write(cleaned)
        handle.write("\n\n")
