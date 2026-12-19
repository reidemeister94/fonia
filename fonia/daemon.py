from __future__ import annotations

import argparse
import contextlib
import fcntl
import json
import logging
import os
import signal
import socket
import struct
import subprocess
import sys
import threading
import time
from collections.abc import Mapping, Sized
from pathlib import Path
from types import TracebackType
from typing import Any, Self, TextIO

from fonia.audio import AudioPreparationError, load_audio_waveform
from fonia.backend import (
    DEFAULT_MAX_NEW_TOKENS,
    SpeechTranscriber,
    TranscriptionError,
)
from fonia.config import ConfigError, load_config
from fonia.formats import TranscriptSegment
from fonia.models import DEFAULT_LANGUAGE, DEFAULT_MODEL_ID, resolve_model_id
from fonia.profiling import TranscriptionMetrics

logger = logging.getLogger(__name__)

PROTOCOL_VERSION = 2
MAX_HEADER_BYTES = 65_536
MAX_AUDIO_BYTES = 512 * 1024 * 1024
_STOP_POLL_INTERVAL_S = 0.05
_STOP_TIMEOUT_S = 5.0


class LiveServerError(RuntimeError):
    """Raised when the transcription daemon cannot be reached or used."""


class _ClientDisconnectedError(LiveServerError):
    """Raised on clean EOF at a frame boundary."""


def runtime_dir() -> Path:
    base = os.environ.get("FONIA_RUNTIME_DIR")
    if base:
        return Path(base).expanduser()
    return Path.home() / ".cache" / "fonia"


def default_socket_path() -> Path:
    configured = os.environ.get("FONIA_SOCKET")
    if configured:
        return Path(configured).expanduser()
    return runtime_dir() / "daemon.sock"


def default_pid_path() -> Path:
    return runtime_dir() / "daemon.pid"


def default_lock_path() -> Path:
    return runtime_dir() / "daemon.lock"


def default_log_path() -> Path:
    return runtime_dir() / "daemon.log"


def read_exact_into(
    sock: socket.socket,
    buffer: memoryview,
    *,
    eof_on_empty: bool = False,
) -> None:
    total = len(buffer)
    offset = 0
    while offset < total:
        received = sock.recv_into(buffer[offset:])
        if received == 0:
            if eof_on_empty and offset == 0:
                raise _ClientDisconnectedError("Daemon connection closed.")
            raise LiveServerError("Daemon connection closed.")
        offset += received


def read_exact(sock: socket.socket, size: int) -> bytes:
    if size < 0:
        raise LiveServerError(f"Invalid read size: {size}")
    if size == 0:
        return b""
    buf = bytearray(size)
    read_exact_into(sock, memoryview(buf))
    return bytes(buf)


def _read_header(
    sock: socket.socket,
    *,
    max_header_bytes: int,
    max_audio_bytes: int,
) -> tuple[dict[str, object], int]:
    header_buf = bytearray(4)
    read_exact_into(sock, memoryview(header_buf), eof_on_empty=True)
    payload_size = struct.unpack(">I", header_buf)[0]
    if payload_size == 0:
        raise LiveServerError("Empty header.")
    if payload_size > max_header_bytes:
        raise LiveServerError(
            f"Header too large: {payload_size} bytes (maximum {max_header_bytes})."
        )

    raw_payload = read_exact(sock, payload_size)
    try:
        decoded = json.loads(raw_payload.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise LiveServerError(f"Invalid JSON header: {exc}") from exc

    if not isinstance(decoded, dict):
        raise LiveServerError("Invalid JSON header: expected an object.")

    raw_audio_size = decoded.pop("audio_bytes", 0)
    if isinstance(raw_audio_size, bool) or not isinstance(raw_audio_size, int):
        raise LiveServerError(f"Invalid audio_bytes: {raw_audio_size!r}")
    if raw_audio_size < 0:
        raise LiveServerError(f"Negative audio_bytes: {raw_audio_size}")
    if raw_audio_size > max_audio_bytes:
        raise LiveServerError(
            f"Audio payload too large: {raw_audio_size} bytes (maximum {max_audio_bytes})."
        )
    return decoded, raw_audio_size


def read_message(
    sock: socket.socket,
    *,
    max_header_bytes: int = MAX_HEADER_BYTES,
    max_audio_bytes: int = MAX_AUDIO_BYTES,
) -> tuple[dict[str, object], bytes]:
    payload, audio_size = _read_header(
        sock,
        max_header_bytes=max_header_bytes,
        max_audio_bytes=max_audio_bytes,
    )
    audio = read_exact(sock, audio_size) if audio_size else b""
    return payload, audio


def read_audio_message(
    sock: socket.socket,
    *,
    max_header_bytes: int = MAX_HEADER_BYTES,
    max_audio_bytes: int = MAX_AUDIO_BYTES,
) -> tuple[dict[str, object], object]:
    payload, audio_size = _read_header(
        sock,
        max_header_bytes=max_header_bytes,
        max_audio_bytes=max_audio_bytes,
    )
    if audio_size == 0:
        return payload, b""
    if payload.get("dtype", "float32") == "float32":
        if audio_size % 4 != 0:
            raise LiveServerError(
                f"audio_bytes ({audio_size}) must be a multiple of 4 for float32."
            )
        import numpy as np

        samples = np.empty(audio_size // 4, dtype=np.float32)
        read_exact_into(sock, samples.data.cast("B"))
        return payload, samples
    return payload, read_exact(sock, audio_size)


def write_message(
    sock: socket.socket,
    payload: Mapping[str, object],
    audio: bytes | memoryview = b"",
) -> None:
    message: dict[str, object] = dict(payload)
    audio_nbytes = audio.nbytes if isinstance(audio, memoryview) else len(audio)
    if audio_nbytes > 0:
        message["audio_bytes"] = audio_nbytes
    encoded = json.dumps(message, separators=(",", ":")).encode("utf-8")
    sock.sendall(struct.pack(">I", len(encoded)) + encoded)
    if audio_nbytes > 0:
        sock.sendall(audio)


def _parse_optional_str(payload: Mapping[str, object], key: str) -> str | None:
    value = payload.get(key)
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Invalid parameter '{key}'.")
    return value


def _parse_optional_bool(payload: Mapping[str, object], key: str) -> bool | None:
    value = payload.get(key)
    if value is None:
        return None
    if not isinstance(value, bool):
        raise ValueError(f"Invalid parameter '{key}'.")
    return value


def _parse_positive_int(
    payload: Mapping[str, object],
    key: str,
    *,
    default: int | None = None,
) -> int | None:
    value = payload.get(key, default)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"Invalid parameter '{key}': {value!r}")
    return value


class LiveTranscriptionServer:
    def __init__(
        self,
        *,
        transcriber: Any,
        socket_path: Path,
        model_id: str,
        language: str = DEFAULT_LANGUAGE,
        verbatim: bool = False,
        max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
        lock_path: Path | None = None,
        pid_path: Path | None = None,
        max_header_bytes: int = MAX_HEADER_BYTES,
        max_audio_bytes: int = MAX_AUDIO_BYTES,
        warmup_on_start: bool = False,
    ) -> None:
        self._transcriber = transcriber
        self.socket_path = socket_path
        self.model_id = model_id
        self.language = language
        self.verbatim = verbatim
        self.transcript_mode = "verbatim" if verbatim else "clean"
        self.max_new_tokens = max_new_tokens
        self.lock_path = lock_path
        self.pid_path = pid_path
        self.max_header_bytes = max_header_bytes
        self.max_audio_bytes = max_audio_bytes
        self._warmup_on_start = warmup_on_start

        self._model_lock = threading.Lock()
        self._stats_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._ready_event = threading.Event()
        self._started_at = time.monotonic()
        self._requests_served = 0

        self._server_sock: socket.socket | None = None
        self._lock_handle: TextIO | None = None
        self._bound_socket = False
        self._wrote_pid = False
        self._started = False

    def _acquire_lock(self) -> None:
        if self.lock_path is None:
            return
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        handle = self.lock_path.open("a+", encoding="utf-8")
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            handle.close()
            raise LiveServerError(
                f"Another daemon is already running (lock: {self.lock_path})."
            ) from exc
        self._lock_handle = handle

    def start(self) -> None:
        if self._started:
            return
        self._acquire_lock()
        try:
            if self._warmup_on_start:
                warmup = getattr(self._transcriber, "warmup", None)
                if callable(warmup):
                    warmup()

            self.socket_path.parent.mkdir(parents=True, exist_ok=True)
            self.socket_path.unlink(missing_ok=True)

            sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            sock.bind(str(self.socket_path))
            os.chmod(self.socket_path, 0o600)
            sock.listen(16)
            sock.settimeout(0.5)
            self._server_sock = sock
            self._bound_socket = True

            if self.pid_path is not None:
                self.pid_path.parent.mkdir(parents=True, exist_ok=True)
                self.pid_path.write_text(str(os.getpid()), encoding="utf-8")
                self._wrote_pid = True

            self._started_at = time.monotonic()
            self._started = True
            self._ready_event.set()
        except Exception:
            self._cleanup()
            raise

    def wait_ready(self, timeout: float = 5.0) -> bool:
        return self._ready_event.wait(timeout=timeout)

    def shutdown(self) -> None:
        self._stop_event.set()

    def serve_forever(self) -> None:
        if not self._started:
            self.start()
        assert self._server_sock is not None
        sock = self._server_sock
        try:
            while not self._stop_event.is_set():
                try:
                    conn, _ = sock.accept()
                except TimeoutError:
                    continue
                except OSError:
                    if self._stop_event.is_set():
                        break
                    raise
                threading.Thread(
                    target=self.handle_client,
                    args=(conn,),
                    daemon=True,
                ).start()
        finally:
            self._cleanup()

    def _cleanup(self) -> None:
        sock = self._server_sock
        self._server_sock = None
        if sock is not None:
            with contextlib.suppress(OSError):
                sock.close()

        # Drain any in-flight Metal/GPU inference before releasing resources.
        with self._model_lock:
            pass

        if self._bound_socket:
            self._bound_socket = False
            self.socket_path.unlink(missing_ok=True)

        if self._wrote_pid and self.pid_path is not None:
            self._wrote_pid = False
            with contextlib.suppress(OSError):
                if self.pid_path.exists() and self.pid_path.read_text(
                    encoding="utf-8"
                ).strip() == str(os.getpid()):
                    self.pid_path.unlink(missing_ok=True)

        lock_handle = self._lock_handle
        self._lock_handle = None
        if lock_handle is not None:
            with contextlib.suppress(OSError):
                fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)
            lock_handle.close()

        self._started = False

    def _increment_requests_served(self) -> None:
        with self._stats_lock:
            self._requests_served += 1

    def _get_requests_served(self) -> int:
        with self._stats_lock:
            return self._requests_served

    def _build_info_response(self) -> dict[str, object]:
        return {
            "ok": True,
            "protocol_version": PROTOCOL_VERSION,
            "config": {
                "model_id": self.model_id,
                "language": self.language,
                "verbatim": self.verbatim,
                "transcript_mode": self.transcript_mode,
                "max_new_tokens": self.max_new_tokens,
            },
            "pid": os.getpid(),
            "uptime_seconds": round(max(0.0, time.monotonic() - self._started_at), 3),
            "requests_served": self._get_requests_served(),
            "busy": self._model_lock.locked(),
        }

    def _run_transcription(
        self,
        samples: object,
        *,
        sampling_rate: int,
        language: str | None,
        verbatim: bool | None,
        max_new_tokens: int | None,
        word_timestamps: bool = False,
    ) -> tuple[str, TranscriptionMetrics, tuple[TranscriptSegment, ...]]:
        detailed_fn = getattr(self._transcriber, "transcribe_waveform_detailed", None)
        if callable(detailed_fn):
            kwargs_detailed: dict[str, object] = {
                "sampling_rate": sampling_rate,
                "language": language,
                "verbatim": verbatim,
                "max_new_tokens": max_new_tokens,
            }
            if word_timestamps:
                kwargs_detailed["word_timestamps"] = True
            result = detailed_fn(samples, **kwargs_detailed)
            raw_segments = getattr(result, "segments", ())
            segments = tuple(raw_segments) if isinstance(raw_segments, (list, tuple)) else ()
            return str(result.text).strip(), result.metrics, segments

        started = time.perf_counter()
        kwargs: dict[str, object] = {"sampling_rate": sampling_rate}
        if language is not None:
            kwargs["language"] = language
        if verbatim is not None:
            kwargs["verbatim"] = verbatim
        if max_new_tokens is not None:
            kwargs["max_new_tokens"] = max_new_tokens
        text = str(self._transcriber.transcribe_waveform(samples, **kwargs)).strip()
        elapsed_s = time.perf_counter() - started
        sample_count = len(samples) if isinstance(samples, Sized) else 0
        duration_s = float(sample_count) / float(sampling_rate) if sampling_rate > 0 else 0.0
        metrics = TranscriptionMetrics(
            audio_duration_s=duration_s,
            inference_s=elapsed_s,
            chunks=1 if text else 0,
        )
        segments = (TranscriptSegment(start=0.0, end=duration_s, text=text),) if text else ()
        return text, metrics, segments

    def _handle_transcribe(
        self,
        request: Mapping[str, object],
        audio: object,
    ) -> dict[str, object]:
        dtype = request.get("dtype", "float32")
        if dtype != "float32":
            raise LiveServerError(f"Unsupported dtype: {dtype!r}")

        sampling_rate = _parse_positive_int(request, "sampling_rate", default=16000)
        assert sampling_rate is not None
        language = _parse_optional_str(request, "language")
        verbatim = _parse_optional_bool(request, "verbatim")
        max_new_tokens = _parse_positive_int(request, "max_new_tokens")
        word_timestamps = bool(_parse_optional_bool(request, "word_timestamps") or False)

        samples = audio
        if isinstance(samples, (bytes, bytearray)):
            import numpy as np

            samples = np.empty(0, dtype=np.float32)

        with self._model_lock:
            text, metrics, segments = self._run_transcription(
                samples,
                sampling_rate=sampling_rate,
                language=language,
                verbatim=verbatim,
                max_new_tokens=max_new_tokens,
                word_timestamps=word_timestamps,
            )
            self._increment_requests_served()

        return {
            "ok": True,
            "text": text,
            "segments": [seg.to_dict() for seg in segments],
            "metrics": metrics.to_dict(),
        }

    def _handle_transcribe_file(self, request: Mapping[str, object]) -> dict[str, object]:
        raw_path = _parse_optional_str(request, "path")
        if raw_path is None:
            raise ValueError("Missing or invalid parameter 'path'.")
        raw_keep_wav = _parse_optional_str(request, "keep_wav")
        keep_wav = Path(raw_keep_wav) if raw_keep_wav is not None else None
        language = _parse_optional_str(request, "language")
        verbatim = _parse_optional_bool(request, "verbatim")
        max_new_tokens = _parse_positive_int(request, "max_new_tokens")
        word_timestamps = bool(_parse_optional_bool(request, "word_timestamps") or False)

        prepare_started = time.perf_counter()
        loaded = load_audio_waveform(Path(raw_path), keep_wav=keep_wav)
        prepare_s = time.perf_counter() - prepare_started

        with self._model_lock:
            text, metrics, segments = self._run_transcription(
                loaded.samples,
                sampling_rate=loaded.sample_rate,
                language=language,
                verbatim=verbatim,
                max_new_tokens=max_new_tokens,
                word_timestamps=word_timestamps,
            )
            self._increment_requests_served()

        return {
            "ok": True,
            "text": text,
            "segments": [seg.to_dict() for seg in segments],
            "audio_strategy": loaded.strategy,
            "audio_prepare_s": prepare_s,
            "metrics": metrics.to_dict(),
        }

    def _dispatch_request(
        self,
        request: Mapping[str, object],
        audio: object,
    ) -> dict[str, object]:
        command = request.get("command")
        if command in {"ping", "info"}:
            return self._build_info_response()
        if command == "transcribe":
            return self._handle_transcribe(request, audio)
        if command == "transcribe_file":
            return self._handle_transcribe_file(request)
        return {"ok": False, "error": f"Invalid command: {command}"}

    @staticmethod
    def _send_error(conn: socket.socket, message: str) -> bool:
        try:
            write_message(conn, {"ok": False, "error": message})
            return True
        except OSError:
            return False

    def handle_client(self, conn: socket.socket) -> None:
        with conn:
            while True:
                try:
                    request, audio = read_audio_message(
                        conn,
                        max_header_bytes=self.max_header_bytes,
                        max_audio_bytes=self.max_audio_bytes,
                    )
                except _ClientDisconnectedError:
                    return
                except (LiveServerError, OSError) as exc:
                    self._send_error(conn, str(exc))
                    return

                try:
                    response = self._dispatch_request(request, audio)
                except (
                    LiveServerError,
                    AudioPreparationError,
                    TranscriptionError,
                    ValueError,
                    OSError,
                ) as exc:
                    if not self._send_error(conn, str(exc)):
                        return
                    continue

                try:
                    write_message(conn, response)
                except OSError:
                    return


class LiveTranscriptionClient:
    def __init__(self, sock: socket.socket) -> None:
        self.sock = sock

    @classmethod
    def connect(
        cls,
        socket_path: Path | None = None,
        *,
        timeout_seconds: float = 1.0,
    ) -> LiveTranscriptionClient:
        path = socket_path or default_socket_path()
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(timeout_seconds)
        try:
            sock.connect(str(path))
        except OSError as exc:
            sock.close()
            raise LiveServerError("Daemon not running. Start it with: fonia daemon start") from exc
        sock.settimeout(None)
        return cls(sock)

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def ping(self) -> bool:
        write_message(self.sock, {"command": "ping"})
        response, _ = read_message(self.sock)
        return bool(response.get("ok"))

    def info(self) -> dict[str, object]:
        write_message(self.sock, {"command": "info"})
        response, _ = read_message(self.sock)
        if error := response.get("error"):
            raise LiveServerError(str(error))
        if not response.get("ok"):
            raise LiveServerError("Invalid info response from daemon.")
        return response

    def transcribe_waveform_response(
        self,
        samples: object,
        *,
        sampling_rate: int,
        language: str | None = None,
        verbatim: bool | None = None,
        max_new_tokens: int | None = None,
        word_timestamps: bool = False,
    ) -> dict[str, object]:
        import numpy as np

        contiguous = np.ascontiguousarray(samples, dtype=np.float32).reshape(-1)
        audio_view = contiguous.data.cast("B")
        payload: dict[str, object] = {
            "command": "transcribe",
            "sampling_rate": sampling_rate,
            "dtype": "float32",
        }
        if language is not None:
            payload["language"] = language
        if verbatim is not None:
            payload["verbatim"] = verbatim
        if max_new_tokens is not None:
            payload["max_new_tokens"] = max_new_tokens
        if word_timestamps:
            payload["word_timestamps"] = True

        write_message(self.sock, payload, audio=audio_view)
        response, _ = read_message(self.sock)
        if error := response.get("error"):
            raise LiveServerError(str(error))
        if not response.get("ok", True):
            raise LiveServerError("Transcription failed on daemon.")
        return response

    def transcribe_detailed(
        self,
        samples: object,
        *,
        sampling_rate: int,
        language: str | None = None,
        verbatim: bool | None = None,
        max_new_tokens: int | None = None,
        word_timestamps: bool = False,
    ) -> tuple[str, TranscriptionMetrics]:
        response = self.transcribe_waveform_response(
            samples,
            sampling_rate=sampling_rate,
            language=language,
            verbatim=verbatim,
            max_new_tokens=max_new_tokens,
            word_timestamps=word_timestamps,
        )
        raw_metrics = response.get("metrics")
        metrics = (
            TranscriptionMetrics.from_dict(raw_metrics)
            if isinstance(raw_metrics, Mapping)
            else TranscriptionMetrics()
        )
        return str(response.get("text", "")).strip(), metrics

    def transcribe(
        self,
        samples: object,
        *,
        sampling_rate: int,
        language: str | None = None,
        verbatim: bool | None = None,
        max_new_tokens: int | None = None,
    ) -> str:
        text, _ = self.transcribe_detailed(
            samples,
            sampling_rate=sampling_rate,
            language=language,
            verbatim=verbatim,
            max_new_tokens=max_new_tokens,
        )
        return text

    def transcribe_file(
        self,
        audio_path: Path,
        *,
        language: str | None = None,
        verbatim: bool | None = None,
        max_new_tokens: int | None = None,
        keep_wav: Path | None = None,
        word_timestamps: bool = False,
    ) -> dict[str, object]:
        payload: dict[str, object] = {
            "command": "transcribe_file",
            "path": str(Path(audio_path).expanduser().resolve()),
        }
        if language is not None:
            payload["language"] = language
        if verbatim is not None:
            payload["verbatim"] = verbatim
        if max_new_tokens is not None:
            payload["max_new_tokens"] = max_new_tokens
        if keep_wav is not None:
            payload["keep_wav"] = str(Path(keep_wav).expanduser().resolve())
        if word_timestamps:
            payload["word_timestamps"] = True

        write_message(self.sock, payload)
        response, _ = read_message(self.sock)
        if error := response.get("error"):
            raise LiveServerError(str(error))
        if not response.get("ok", True):
            raise LiveServerError("File transcription failed on daemon.")
        return response

    def close(self) -> None:
        self.sock.close()


def _probe_server(
    socket_path: Path,
    *,
    timeout_seconds: float = 0.2,
) -> dict[str, object] | None:
    try:
        client = LiveTranscriptionClient.connect(socket_path, timeout_seconds=timeout_seconds)
    except LiveServerError:
        return None
    try:
        client.sock.settimeout(timeout_seconds)
        return client.info()
    except (LiveServerError, OSError):
        return None
    finally:
        client.close()


def wait_until_ready(
    socket_path: Path,
    *,
    timeout_seconds: float,
    process: subprocess.Popen[bytes] | None = None,
) -> bool:
    deadline = time.monotonic() + timeout_seconds
    while time.monotonic() < deadline:
        if _probe_server(socket_path, timeout_seconds=0.2) is not None:
            return True
        if process is not None and process.poll() is not None:
            return False
        time.sleep(0.1)
    return _probe_server(socket_path, timeout_seconds=0.2) is not None


def _resolve_daemon_options(args: argparse.Namespace) -> tuple[str, str, str, bool, int]:
    cfg = load_config()
    raw_model = getattr(args, "model", None)
    model_id = resolve_model_id(raw_model if raw_model is not None else cfg.model)
    raw_language = getattr(args, "language", None)
    language = raw_language if raw_language is not None else cfg.language
    raw_device = getattr(args, "device", None)
    device = raw_device if raw_device is not None else "auto"
    raw_verbatim = getattr(args, "verbatim", None)
    verbatim = cfg.verbatim if raw_verbatim is None else bool(raw_verbatim)
    raw_max_tokens = getattr(args, "max_new_tokens", None)
    max_new_tokens = cfg.max_new_tokens if raw_max_tokens is None else int(raw_max_tokens)
    return model_id, language, device, verbatim, max_new_tokens


def serve(args: argparse.Namespace) -> int:
    socket_path = default_socket_path()
    pid_path = default_pid_path()
    lock_path = default_lock_path()
    runtime_dir().mkdir(parents=True, exist_ok=True)

    try:
        model_id, language, device, verbatim, max_new_tokens = _resolve_daemon_options(args)
        print(f"Loading model: {model_id}", flush=True)
        transcriber = SpeechTranscriber(
            language=language,
            model_id=model_id,
            device=device,
            verbatim=verbatim,
            max_new_tokens=max_new_tokens,
        )
        server = LiveTranscriptionServer(
            transcriber=transcriber,
            socket_path=socket_path,
            model_id=model_id,
            language=language,
            verbatim=verbatim,
            max_new_tokens=max_new_tokens,
            lock_path=lock_path,
            pid_path=pid_path,
            warmup_on_start=True,
        )

        def _handle_signal(_signum: int, _frame: object) -> None:
            server.shutdown()

        signal.signal(signal.SIGTERM, _handle_signal)
        signal.signal(signal.SIGINT, _handle_signal)

        server.start()
        print(f"Daemon ready: {socket_path}", flush=True)
        server.serve_forever()
    except (ConfigError, LiveServerError, TranscriptionError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


def start(args: argparse.Namespace) -> int:
    socket_path = default_socket_path()
    if _probe_server(socket_path, timeout_seconds=0.2) is not None:
        print("Daemon already running.")
        return 0

    try:
        serve_command = build_serve_command(args)
    except ConfigError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    runtime_dir().mkdir(parents=True, exist_ok=True)
    log_path = default_log_path()
    with log_path.open("a", encoding="utf-8") as log_handle:
        proc = subprocess.Popen(
            serve_command,
            stdout=log_handle,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )

    print("Starting daemon and preloading model...", flush=True)
    if wait_until_ready(socket_path, timeout_seconds=args.timeout, process=proc):
        print("Daemon ready.")
        return 0

    exit_code = proc.poll()
    if exit_code is not None:
        print(
            f"Daemon exited during startup (code {exit_code}). Log: {log_path}",
            file=sys.stderr,
        )
    else:
        print(
            f"Daemon not ready within {args.timeout:.0f}s. Log: {log_path}",
            file=sys.stderr,
        )
    return 1


def _wait_for_process_exit(pid: int, *, timeout_seconds: float) -> bool:
    deadline = time.monotonic() + timeout_seconds
    while True:
        with contextlib.suppress(ChildProcessError):
            waited_pid, _ = os.waitpid(pid, os.WNOHANG)
            if waited_pid == pid:
                return True
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        except PermissionError:
            return False
        if time.monotonic() >= deadline:
            return False
        time.sleep(_STOP_POLL_INTERVAL_S)


def stop(args: argparse.Namespace) -> int:
    del args
    pid_path = default_pid_path()
    if not pid_path.exists():
        print("Daemon not running.")
        return 0

    try:
        pid = int(pid_path.read_text(encoding="utf-8").strip())
        if pid <= 0:
            raise ValueError("PID must be positive")
    except (OSError, ValueError):
        pid_path.unlink(missing_ok=True)
        print("Daemon not running.")
        return 0

    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        pid_path.unlink(missing_ok=True)
        print("Daemon not running.")
        return 0
    except PermissionError as exc:
        print(f"Error: unable to stop daemon (pid={pid}): {exc}", file=sys.stderr)
        return 1

    if _wait_for_process_exit(pid, timeout_seconds=_STOP_TIMEOUT_S):
        pid_path.unlink(missing_ok=True)
        print("Daemon stopped.")
        return 0

    print(
        f"Daemon (pid={pid}) did not stop within {_STOP_TIMEOUT_S:.0f}s.",
        file=sys.stderr,
    )
    return 1


def restart(args: argparse.Namespace) -> int:
    stop_code = stop(args)
    if stop_code != 0:
        return stop_code
    return start(args)


def status(args: argparse.Namespace) -> int:
    del args
    info = _probe_server(default_socket_path(), timeout_seconds=0.2)
    if info is None:
        print("Daemon not running.")
        return 1

    config = info.get("config")
    model = config.get("model_id", "unknown") if isinstance(config, Mapping) else "unknown"
    pid = info.get("pid", "?")
    uptime = info.get("uptime_seconds", 0.0)
    requests = info.get("requests_served", 0)
    uptime_str = f"{uptime:.1f}" if isinstance(uptime, (int, float)) else str(uptime)
    print(f"Daemon ready (model={model}, pid={pid}, uptime={uptime_str}s, requests={requests})")
    return 0


def build_serve_command(args: argparse.Namespace) -> list[str]:
    model_id, language, device, verbatim, max_new_tokens = _resolve_daemon_options(args)
    command = [
        sys.executable,
        "-m",
        "fonia.daemon",
        "serve",
        "--model",
        model_id,
        "--language",
        language,
        "--device",
        device,
        "--max-new-tokens",
        str(max_new_tokens),
    ]
    if verbatim:
        command.append("--verbatim")
    elif getattr(args, "verbatim", None) is False:
        command.append("--no-verbatim")
    return command


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fonia daemon",
        description="Manage the warm local transcription daemon for fonia.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    for name in ("start", "restart", "serve"):
        sub = subparsers.add_parser(name)
        sub.add_argument(
            "-m",
            "--model",
            default=None,
            help=(
                f"Model preset or Hugging Face repo ID (default from config or {DEFAULT_MODEL_ID})."
            ),
        )
        sub.add_argument(
            "-l",
            "--language",
            default=None,
            help=f"Language code or 'auto' (default from config or {DEFAULT_LANGUAGE}).",
        )
        sub.add_argument(
            "--device",
            choices=["auto", "mps", "cpu", "cuda"],
            default="auto",
            help="Compatibility option. MLX always runs on Apple Silicon.",
        )
        sub.add_argument(
            "--verbatim",
            action=argparse.BooleanOptionalAction,
            default=None,
            help="Transcribe verbatim including fillers and repetitions (default from config).",
        )
        sub.add_argument(
            "--max-new-tokens",
            type=int,
            default=None,
            help=(
                "Maximum generated tokens per audio chunk "
                f"(default from config or {DEFAULT_MAX_NEW_TOKENS})."
            ),
        )
        if name in {"start", "restart"}:
            sub.add_argument(
                "--timeout",
                type=float,
                default=120.0,
                help="Seconds to wait for daemon readiness. Default: 120.",
            )

    subparsers.add_parser("stop")
    subparsers.add_parser("status")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "serve":
        return serve(args)
    if args.command == "start":
        return start(args)
    if args.command == "restart":
        return restart(args)
    if args.command == "stop":
        return stop(args)
    if args.command == "status":
        return status(args)
    parser.error(f"Invalid command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
