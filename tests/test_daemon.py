from __future__ import annotations

import contextlib
import io
import os
import socket
import stat
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import soundfile as sf

from fonia.backend import (
    TranscriptionError,
    TranscriptionResult,
)
from fonia.daemon import (
    PROTOCOL_VERSION,
    LiveServerError,
    LiveTranscriptionClient,
    LiveTranscriptionServer,
    build_parser,
    build_serve_command,
    default_lock_path,
    default_log_path,
    default_pid_path,
    default_socket_path,
    read_audio_message,
    read_message,
    restart,
    runtime_dir,
    serve,
    start,
    status,
    stop,
    write_message,
)
from fonia.models import DEFAULT_LANGUAGE, DEFAULT_MODEL_ID
from fonia.profiling import TranscriptionMetrics


class _FakeDetailedTranscriber:
    def __init__(
        self,
        *,
        delay_s: float = 0.0,
        fail_with: Exception | None = None,
    ) -> None:
        self.delay_s = delay_s
        self.fail_with = fail_with
        self.warmup_calls = 0
        self.calls: list[dict[str, object]] = []
        self._guard = threading.Lock()
        self._in_flight = 0
        self.max_concurrency = 0

    def warmup(self) -> float:
        self.warmup_calls += 1
        return 0.001

    def transcribe_waveform_detailed(
        self,
        audio: object,
        *,
        sampling_rate: int = 16000,
        language: str | None = None,
        verbatim: bool | None = None,
        max_new_tokens: int | None = None,
    ) -> TranscriptionResult:
        with self._guard:
            self._in_flight += 1
            self.max_concurrency = max(self.max_concurrency, self._in_flight)
        try:
            if self.delay_s > 0:
                time.sleep(self.delay_s)
            if self.fail_with is not None:
                raise self.fail_with

            arr = np.asarray(audio, dtype=np.float32)
            tag = round(float(arr[0]) * 1000) if arr.size > 0 else 0
            self.calls.append(
                {
                    "len": int(arr.size),
                    "tag": tag,
                    "sampling_rate": sampling_rate,
                    "language": language,
                    "verbatim": verbatim,
                    "max_new_tokens": max_new_tokens,
                }
            )
            mode = "verbatim" if verbatim else "clean"
            lang = language or DEFAULT_LANGUAGE
            tokens = max_new_tokens or 512
            text = f"tag={tag} lang={lang} mode={mode} tok={tokens}"
            metrics = TranscriptionMetrics(
                audio_duration_s=float(arr.size) / float(sampling_rate),
                inference_s=0.012,
                split_s=0.001,
                encode_s=0.005,
                decode_s=0.006,
                chunks=1,
                prompt_tokens=10,
                generation_tokens=5,
                total_tokens=15,
            )
            return TranscriptionResult(text=text, metrics=metrics)
        finally:
            with self._guard:
                self._in_flight -= 1


class _FakeSimpleTranscriber:
    """Fallback mock implementing only transcribe_waveform."""

    def transcribe_waveform(
        self,
        audio: object,
        *,
        sampling_rate: int = 16000,
    ) -> str:
        arr = np.asarray(audio, dtype=np.float32)
        return f"simple:{arr.size}@{sampling_rate}"


def _start_test_server(
    tmp_dir: Path,
    transcriber: object,
    *,
    model_id: str = DEFAULT_MODEL_ID,
    language: str = DEFAULT_LANGUAGE,
    verbatim: bool = False,
    max_new_tokens: int = 512,
    max_header_bytes: int = 65_536,
    max_audio_bytes: int = 1024 * 1024,
    warmup_on_start: bool = False,
    use_lock: bool = True,
    use_pid: bool = True,
) -> tuple[LiveTranscriptionServer, threading.Thread]:
    server = LiveTranscriptionServer(
        transcriber=transcriber,
        socket_path=tmp_dir / "daemon.sock",
        model_id=model_id,
        language=language,
        verbatim=verbatim,
        max_new_tokens=max_new_tokens,
        lock_path=(tmp_dir / "daemon.lock") if use_lock else None,
        pid_path=(tmp_dir / "daemon.pid") if use_pid else None,
        max_header_bytes=max_header_bytes,
        max_audio_bytes=max_audio_bytes,
        warmup_on_start=warmup_on_start,
    )
    server.start()
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread


def _stop_test_server(server: LiveTranscriptionServer, thread: threading.Thread) -> None:
    server.shutdown()
    thread.join(timeout=3.0)


class DaemonProtocolTests(unittest.TestCase):
    def test_message_round_trip_with_audio_payload(self) -> None:
        left, right = socket.socketpair()
        try:
            write_message(left, {"command": "transcribe", "sampling_rate": 16000}, b"abc")
            payload, audio = read_message(right)
        finally:
            left.close()
            right.close()

        self.assertEqual(payload["command"], "transcribe")
        self.assertEqual(payload["sampling_rate"], 16000)
        self.assertEqual(audio, b"abc")

    def test_zero_copy_audio_message_round_trip_with_memoryview(self) -> None:
        left, right = socket.socketpair()
        expected = np.array([0.25, -0.5, 0.75, 1.0], dtype=np.float32)
        try:
            write_message(
                left,
                {"command": "transcribe", "sampling_rate": 16000, "dtype": "float32"},
                expected.data.cast("B"),
            )
            payload, received = read_audio_message(right)
        finally:
            left.close()
            right.close()

        self.assertEqual(payload["command"], "transcribe")
        self.assertIsInstance(received, np.ndarray)
        assert isinstance(received, np.ndarray)
        self.assertEqual(received.dtype, np.float32)
        np.testing.assert_array_equal(received, expected)

    def test_write_message_coalesces_length_prefix_and_json_in_single_sendall(self) -> None:
        sent_buffers: list[bytes] = []
        fake_sock = mock.MagicMock(spec=socket.socket)
        fake_sock.sendall.side_effect = lambda data: sent_buffers.append(bytes(data))

        write_message(fake_sock, {"command": "ping"})
        self.assertEqual(len(sent_buffers), 1)
        size = struct.unpack(">I", sent_buffers[0][:4])[0]
        self.assertEqual(size, len(sent_buffers[0]) - 4)

    def test_read_message_rejects_oversized_header_and_audio_before_allocating(self) -> None:
        left, right = socket.socketpair()
        try:
            left.sendall(struct.pack(">I", 1024))
            with self.assertRaisesRegex(LiveServerError, "Header too large"):
                read_message(right, max_header_bytes=64)
        finally:
            left.close()
            right.close()

        left, right = socket.socketpair()
        try:
            write_message(left, {"command": "transcribe", "audio_bytes": 4096})
            with self.assertRaisesRegex(LiveServerError, "Audio payload too large"):
                read_message(right, max_audio_bytes=128)
        finally:
            left.close()
            right.close()

    def test_read_audio_message_rejects_misaligned_float32_audio(self) -> None:
        left, right = socket.socketpair()
        try:
            write_message(left, {"command": "transcribe", "dtype": "float32"}, b"123")
            with self.assertRaisesRegex(LiveServerError, "multiple of 4"):
                read_audio_message(right)
        finally:
            left.close()
            right.close()

    def test_runtime_paths_respect_fonia_environment_variables(self) -> None:
        with tempfile.TemporaryDirectory(prefix="fonia-") as raw_dir:
            tmp = Path(raw_dir)
            custom_sock = tmp / "custom.sock"
            with mock.patch.dict(
                os.environ,
                {"FONIA_RUNTIME_DIR": str(tmp)},
                clear=False,
            ):
                os.environ.pop("FONIA_SOCKET", None)
                self.assertEqual(runtime_dir(), tmp)
                self.assertEqual(default_socket_path(), tmp / "daemon.sock")
                self.assertEqual(default_pid_path(), tmp / "daemon.pid")
                self.assertEqual(default_lock_path(), tmp / "daemon.lock")
                self.assertEqual(default_log_path(), tmp / "daemon.log")

            with mock.patch.dict(
                os.environ,
                {"FONIA_RUNTIME_DIR": str(tmp), "FONIA_SOCKET": str(custom_sock)},
                clear=False,
            ):
                self.assertEqual(default_socket_path(), custom_sock)

    def test_start_launches_transcribe_2_server_with_clean_text_by_default(self) -> None:
        with tempfile.TemporaryDirectory(prefix="fonia-") as raw_dir:
            env = {"FONIA_CONFIG": str(Path(raw_dir) / "missing.toml")}
            with mock.patch.dict(os.environ, env, clear=False):
                for key in (
                    "FONIA_LANGUAGE",
                    "FONIA_MODEL",
                    "FONIA_VERBATIM",
                    "FONIA_MAX_NEW_TOKENS",
                ):
                    os.environ.pop(key, None)
                command = build_serve_command(build_parser().parse_args(["start"]))

        self.assertEqual(command[:4], [sys.executable, "-m", "fonia.daemon", "serve"])
        self.assertEqual(command[command.index("--model") + 1], DEFAULT_MODEL_ID)
        self.assertEqual(
            command[command.index("--model") + 1],
            "mlx-community/cohere-transcribe-2.0-8bit",
        )
        self.assertEqual(command[command.index("--language") + 1], DEFAULT_LANGUAGE)
        self.assertEqual(command[command.index("--max-new-tokens") + 1], "512")
        self.assertNotIn("--verbatim", command)

    def test_build_serve_command_resolves_model_presets_and_config_defaults(self) -> None:
        with tempfile.TemporaryDirectory(prefix="fonia-") as raw_dir:
            cfg_path = Path(raw_dir) / "config.toml"
            cfg_path.write_text(
                'language = "it"\nmodel = "bf16"\nverbatim = true\nmax_new_tokens = 256\n',
                encoding="utf-8",
            )
            env = {"FONIA_CONFIG": str(cfg_path)}
            with mock.patch.dict(os.environ, env, clear=False):
                for key in (
                    "FONIA_LANGUAGE",
                    "FONIA_MODEL",
                    "FONIA_VERBATIM",
                    "FONIA_MAX_NEW_TOKENS",
                ):
                    os.environ.pop(key, None)

                inherited = build_serve_command(build_parser().parse_args(["start"]))
                self.assertEqual(
                    inherited[inherited.index("--model") + 1],
                    "CohereLabs/cohere-transcribe-2.0",
                )
                self.assertEqual(inherited[inherited.index("--language") + 1], "it")
                self.assertEqual(inherited[inherited.index("--max-new-tokens") + 1], "256")
                self.assertIn("--verbatim", inherited)

                overridden = build_serve_command(
                    build_parser().parse_args(
                        ["restart", "-m", "nano", "-l", "en", "--no-verbatim"]
                    )
                )
                self.assertEqual(
                    overridden[overridden.index("--model") + 1],
                    "mlx-community/cohere-transcribe-2.0-nano-8bit",
                )
                self.assertEqual(overridden[overridden.index("--language") + 1], "en")
                self.assertNotIn("--verbatim", overridden)
                self.assertIn("--no-verbatim", overridden)

    def test_start_forwards_verbatim_to_the_server(self) -> None:
        with tempfile.TemporaryDirectory(prefix="fonia-") as raw_dir:
            env = {"FONIA_CONFIG": str(Path(raw_dir) / "missing.toml")}
            with mock.patch.dict(os.environ, env, clear=False):
                command = build_serve_command(build_parser().parse_args(["start", "--verbatim"]))

        self.assertIn("--verbatim", command)
        self.assertTrue(build_parser().parse_args(["serve", "--verbatim"]).verbatim)
        self.assertEqual(build_parser().prog, "fonia daemon")


class DaemonServerE2ETests(unittest.TestCase):
    def test_ping_info_metadata_permissions_and_requests_served_increment(self) -> None:
        with tempfile.TemporaryDirectory(prefix="it-") as raw_dir:
            tmp = Path(raw_dir)
            transcriber = _FakeDetailedTranscriber()
            server, thread = _start_test_server(
                tmp,
                transcriber,
                model_id="test-model",
                language="it",
                verbatim=True,
                max_new_tokens=256,
                warmup_on_start=True,
            )
            try:
                self.assertEqual(transcriber.warmup_calls, 1)
                sock_mode = stat.S_IMODE((tmp / "daemon.sock").stat().st_mode)
                self.assertEqual(sock_mode, 0o600)
                self.assertEqual(
                    (tmp / "daemon.pid").read_text(encoding="utf-8").strip(), str(os.getpid())
                )

                with LiveTranscriptionClient.connect(tmp / "daemon.sock") as client:
                    self.assertTrue(client.ping())
                    info = client.info()
                    self.assertTrue(info["ok"])
                    self.assertEqual(info["protocol_version"], PROTOCOL_VERSION)
                    self.assertEqual(info["pid"], os.getpid())
                    self.assertEqual(info["requests_served"], 0)
                    self.assertIs(info["busy"], False)
                    uptime = info["uptime_seconds"]
                    assert isinstance(uptime, (int, float))
                    self.assertGreaterEqual(float(uptime), 0.0)
                    config = info["config"]
                    assert isinstance(config, dict)
                    self.assertEqual(config["model_id"], "test-model")
                    self.assertEqual(config["language"], "it")
                    self.assertIs(config["verbatim"], True)
                    self.assertEqual(config["transcript_mode"], "verbatim")
                    self.assertEqual(config["max_new_tokens"], 256)

                    samples = np.array([0.007, 0.0], dtype=np.float32)
                    client.transcribe(samples, sampling_rate=16000)
                    after = client.info()
                    self.assertEqual(after["requests_served"], 1)
            finally:
                _stop_test_server(server, thread)

            self.assertFalse((tmp / "daemon.sock").exists())
            self.assertFalse((tmp / "daemon.pid").exists())

    def test_transcribe_and_transcribe_detailed_with_per_request_overrides(self) -> None:
        with tempfile.TemporaryDirectory(prefix="fonia-") as raw_dir:
            tmp = Path(raw_dir)
            transcriber = _FakeDetailedTranscriber()
            server, thread = _start_test_server(tmp, transcriber)
            try:
                with LiveTranscriptionClient.connect(tmp / "daemon.sock") as client:
                    samples = np.array([0.042, 0.1, -0.1, 0.2], dtype=np.float32)
                    text = client.transcribe(
                        samples,
                        sampling_rate=16000,
                        language="en",
                        verbatim=True,
                        max_new_tokens=128,
                    )
                    self.assertEqual(text, "tag=42 lang=en mode=verbatim tok=128")

                    text2, metrics = client.transcribe_detailed(
                        samples,
                        sampling_rate=8000,
                        language="fr",
                        verbatim=False,
                        max_new_tokens=64,
                    )
                    self.assertEqual(text2, "tag=42 lang=fr mode=clean tok=64")
                    self.assertAlmostEqual(metrics.audio_duration_s, 4 / 8000, places=5)
                    self.assertEqual(metrics.generation_tokens, 5)
                    self.assertEqual(metrics.total_tokens, 15)
            finally:
                _stop_test_server(server, thread)

    def test_transcribe_falls_back_when_mock_lacks_detailed_method(self) -> None:
        with tempfile.TemporaryDirectory(prefix="fonia-") as raw_dir:
            tmp = Path(raw_dir)
            server, thread = _start_test_server(tmp, _FakeSimpleTranscriber())
            try:
                with LiveTranscriptionClient.connect(tmp / "daemon.sock") as client:
                    samples = np.zeros(160, dtype=np.float32)
                    text, metrics = client.transcribe_detailed(samples, sampling_rate=16000)
                    self.assertEqual(text, "simple:160@16000")
                    self.assertAlmostEqual(metrics.audio_duration_s, 0.01, places=5)
            finally:
                _stop_test_server(server, thread)

    def test_transcribe_file_end_to_end_with_real_wav(self) -> None:
        with tempfile.TemporaryDirectory(prefix="fonia-") as raw_dir:
            tmp = Path(raw_dir)
            wav_path = tmp / "sample.wav"
            keep_wav_path = tmp / "kept.wav"
            waveform = np.full(1600, 0.055, dtype=np.float32)
            sf.write(str(wav_path), waveform, 16000, subtype="PCM_16")

            transcriber = _FakeDetailedTranscriber()
            server, thread = _start_test_server(tmp, transcriber)
            try:
                with LiveTranscriptionClient.connect(tmp / "daemon.sock") as client:
                    result = client.transcribe_file(
                        wav_path,
                        language="it",
                        verbatim=True,
                        max_new_tokens=300,
                        keep_wav=keep_wav_path,
                    )
                    self.assertTrue(result["ok"])
                    self.assertEqual(result["audio_strategy"], "wav_fast_path")
                    prepare_s = result["audio_prepare_s"]
                    assert isinstance(prepare_s, (int, float))
                    self.assertGreaterEqual(float(prepare_s), 0.0)
                    self.assertIn("lang=it mode=verbatim tok=300", str(result["text"]))
                    metrics_dict = result["metrics"]
                    assert isinstance(metrics_dict, dict)
                    self.assertAlmostEqual(float(metrics_dict["audio_duration_s"]), 0.1, places=3)
                    self.assertTrue(keep_wav_path.is_file())
                    self.assertEqual(client.info()["requests_served"], 1)
            finally:
                _stop_test_server(server, thread)

    def test_concurrent_clients_serialized_by_model_lock(self) -> None:
        with tempfile.TemporaryDirectory(prefix="fonia-") as raw_dir:
            tmp = Path(raw_dir)
            transcriber = _FakeDetailedTranscriber(delay_s=0.03)
            server, thread = _start_test_server(tmp, transcriber)
            results: dict[int, str] = {}
            errors: list[Exception] = []
            barrier = threading.Barrier(6)

            def _worker(idx: int) -> None:
                try:
                    samples = np.full(80, idx / 1000.0, dtype=np.float32)
                    barrier.wait(timeout=2.0)
                    with LiveTranscriptionClient.connect(tmp / "daemon.sock") as client:
                        results[idx] = client.transcribe(samples, sampling_rate=16000)
                except Exception as exc:
                    errors.append(exc)

            try:
                workers = [threading.Thread(target=_worker, args=(i,)) for i in range(1, 7)]
                for worker in workers:
                    worker.start()
                for worker in workers:
                    worker.join(timeout=5.0)

                self.assertEqual(errors, [])
                self.assertEqual(transcriber.max_concurrency, 1)
                self.assertEqual(len(results), 6)
                for i in range(1, 7):
                    self.assertTrue(results[i].startswith(f"tag={i} "))

                with LiveTranscriptionClient.connect(tmp / "daemon.sock") as client:
                    self.assertEqual(client.info()["requests_served"], 6)
            finally:
                _stop_test_server(server, thread)

    def test_malformed_requests_clean_eof_and_server_stays_healthy(self) -> None:
        with tempfile.TemporaryDirectory(prefix="fonia-") as raw_dir:
            tmp = Path(raw_dir)
            server, thread = _start_test_server(
                tmp,
                _FakeDetailedTranscriber(),
                max_header_bytes=128,
                max_audio_bytes=64,
            )
            sock_path = tmp / "daemon.sock"
            try:
                # 1. Clean EOF right after connecting
                s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                s.connect(str(sock_path))
                s.close()

                # 2. Oversized header
                with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
                    s.connect(str(sock_path))
                    s.sendall(struct.pack(">I", 9999))
                    resp, _ = read_message(s)
                    self.assertFalse(resp["ok"])
                    self.assertIn("Header too large", str(resp["error"]))

                # 3. Invalid JSON
                with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
                    s.connect(str(sock_path))
                    bad = b"{not-json"
                    s.sendall(struct.pack(">I", len(bad)) + bad)
                    resp, _ = read_message(s)
                    self.assertFalse(resp["ok"])
                    self.assertIn("Invalid JSON header", str(resp["error"]))

                # 4. Non-dict JSON
                with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
                    s.connect(str(sock_path))
                    raw = b"[1,2,3]"
                    s.sendall(struct.pack(">I", len(raw)) + raw)
                    resp, _ = read_message(s)
                    self.assertFalse(resp["ok"])
                    self.assertIn("expected an object", str(resp["error"]))

                # 5. Oversized audio_bytes
                with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
                    s.connect(str(sock_path))
                    write_message(s, {"command": "transcribe", "audio_bytes": 1024})
                    resp, _ = read_message(s)
                    self.assertFalse(resp["ok"])
                    self.assertIn("Audio payload too large", str(resp["error"]))

                # 6. Misaligned float32 audio_bytes
                with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
                    s.connect(str(sock_path))
                    write_message(s, {"command": "transcribe", "dtype": "float32"}, b"123")
                    resp, _ = read_message(s)
                    self.assertFalse(resp["ok"])
                    self.assertIn("multiple of 4", str(resp["error"]))

                # 7. Unknown command
                with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
                    s.connect(str(sock_path))
                    write_message(s, {"command": "explode"})
                    resp, _ = read_message(s)
                    self.assertFalse(resp["ok"])
                    self.assertIn("Invalid command: explode", str(resp["error"]))

                # 8. Server stays healthy for subsequent clients
                with LiveTranscriptionClient.connect(sock_path) as client:
                    self.assertTrue(client.ping())
                    text = client.transcribe(
                        np.array([0.009], dtype=np.float32), sampling_rate=16000
                    )
                    self.assertTrue(text.startswith("tag=9 "))
            finally:
                _stop_test_server(server, thread)

    def test_transcription_error_propagates_as_live_server_error(self) -> None:
        with tempfile.TemporaryDirectory(prefix="fonia-") as raw_dir:
            tmp = Path(raw_dir)
            transcriber = _FakeDetailedTranscriber(fail_with=TranscriptionError("GPU OOM"))
            server, thread = _start_test_server(tmp, transcriber)
            try:
                with LiveTranscriptionClient.connect(tmp / "daemon.sock") as client:
                    with self.assertRaisesRegex(LiveServerError, "GPU OOM"):
                        client.transcribe(np.zeros(16, dtype=np.float32), sampling_rate=16000)
                    # Same connection remains usable after execution error
                    self.assertTrue(client.ping())
            finally:
                _stop_test_server(server, thread)

    def test_duplicate_server_rejected_by_flock_without_disturbing_owner(self) -> None:
        with tempfile.TemporaryDirectory(prefix="fonia-") as raw_dir:
            tmp = Path(raw_dir)
            server1, thread1 = _start_test_server(tmp, _FakeDetailedTranscriber())
            try:
                server2 = LiveTranscriptionServer(
                    transcriber=_FakeDetailedTranscriber(),
                    socket_path=tmp / "daemon.sock",
                    model_id=DEFAULT_MODEL_ID,
                    lock_path=tmp / "daemon.lock",
                    pid_path=tmp / "daemon.pid",
                )
                with self.assertRaisesRegex(LiveServerError, "already running"):
                    server2.start()

                # Original server socket and pid remain intact and responsive
                self.assertTrue((tmp / "daemon.sock").exists())
                self.assertTrue((tmp / "daemon.pid").exists())
                with LiveTranscriptionClient.connect(tmp / "daemon.sock") as client:
                    self.assertTrue(client.ping())
            finally:
                _stop_test_server(server1, thread1)


class DaemonLifecycleTests(unittest.TestCase):
    def test_status_fails_fast_when_stopped_and_formats_when_running(self) -> None:
        with tempfile.TemporaryDirectory(prefix="fonia-") as raw_dir:
            tmp = Path(raw_dir)
            env = {"FONIA_RUNTIME_DIR": str(tmp)}
            with mock.patch.dict(os.environ, env, clear=False):
                os.environ.pop("FONIA_SOCKET", None)
                started = time.perf_counter()
                out = io.StringIO()
                with contextlib.redirect_stdout(out):
                    code = status(build_parser().parse_args(["status"]))
                elapsed = time.perf_counter() - started

                self.assertEqual(code, 1)
                self.assertIn("Daemon not running.", out.getvalue())
                self.assertLess(elapsed, 0.2)

                server, thread = _start_test_server(
                    tmp,
                    _FakeDetailedTranscriber(),
                    model_id="demo-model",
                )
                try:
                    out_running = io.StringIO()
                    with contextlib.redirect_stdout(out_running):
                        code_running = status(build_parser().parse_args(["status"]))
                    self.assertEqual(code_running, 0)
                    rendered = out_running.getvalue().strip()
                    self.assertIn("Daemon ready (", rendered)
                    self.assertIn("model=demo-model", rendered)
                    self.assertIn(f"pid={os.getpid()}", rendered)
                    self.assertIn("requests=0", rendered)
                finally:
                    _stop_test_server(server, thread)

    def test_stop_handles_missing_corrupt_stale_and_live_pid(self) -> None:
        with tempfile.TemporaryDirectory(prefix="fonia-") as raw_dir:
            tmp = Path(raw_dir)
            pid_path = tmp / "daemon.pid"
            env = {"FONIA_RUNTIME_DIR": str(tmp)}
            args = build_parser().parse_args(["stop"])

            with mock.patch.dict(os.environ, env, clear=False):
                # Missing PID file
                out = io.StringIO()
                with contextlib.redirect_stdout(out):
                    self.assertEqual(stop(args), 0)
                self.assertIn("Daemon not running.", out.getvalue())

                # Corrupt PID file
                pid_path.write_text("not-a-pid", encoding="utf-8")
                out = io.StringIO()
                with contextlib.redirect_stdout(out):
                    self.assertEqual(stop(args), 0)
                self.assertFalse(pid_path.exists())

                # Stale PID (ProcessLookupError)
                pid_path.write_text("999999", encoding="utf-8")
                with mock.patch("fonia.daemon.os.kill", side_effect=ProcessLookupError):
                    out = io.StringIO()
                    with contextlib.redirect_stdout(out):
                        self.assertEqual(stop(args), 0)
                self.assertFalse(pid_path.exists())

                # Real subprocess stopped cleanly via SIGTERM
                child = subprocess.Popen(
                    [sys.executable, "-c", "import time; time.sleep(30)"],
                )
                try:
                    pid_path.write_text(str(child.pid), encoding="utf-8")
                    out = io.StringIO()
                    with contextlib.redirect_stdout(out):
                        code = stop(args)
                    self.assertEqual(code, 0)
                    self.assertIn("Daemon stopped.", out.getvalue())
                    self.assertFalse(pid_path.exists())
                finally:
                    child.wait(timeout=2.0)

    def test_start_fails_fast_when_child_exits_immediately(self) -> None:
        with tempfile.TemporaryDirectory(prefix="fonia-") as raw_dir:
            tmp = Path(raw_dir)
            env = {
                "FONIA_RUNTIME_DIR": str(tmp),
                "FONIA_CONFIG": str(tmp / "missing.toml"),
            }
            args = build_parser().parse_args(["start", "--timeout", "30"])
            failing_cmd = [sys.executable, "-c", "import sys; sys.exit(42)"]

            with (
                mock.patch.dict(os.environ, env, clear=False),
                mock.patch("fonia.daemon.build_serve_command", return_value=failing_cmd),
            ):
                os.environ.pop("FONIA_SOCKET", None)
                started = time.perf_counter()
                out, err = io.StringIO(), io.StringIO()
                with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                    code = start(args)
                elapsed = time.perf_counter() - started

            self.assertEqual(code, 1)
            self.assertLess(elapsed, 2.0)
            self.assertIn("42", err.getvalue())

    def test_restart_stops_running_daemon_and_starts_with_resolved_options(self) -> None:
        args = build_parser().parse_args(["restart", "-m", "nano", "-l", "en"])
        call_order: list[str] = []

        def _fake_stop(received: object) -> int:
            call_order.append("stop")
            self.assertIs(received, args)
            return 0

        def _fake_start(received: object) -> int:
            call_order.append("start")
            self.assertIs(received, args)
            return 0

        with (
            mock.patch("fonia.daemon.stop", side_effect=_fake_stop),
            mock.patch("fonia.daemon.start", side_effect=_fake_start),
        ):
            self.assertEqual(restart(args), 0)
        self.assertEqual(call_order, ["stop", "start"])

        with (
            mock.patch("fonia.daemon.stop", return_value=1),
            mock.patch("fonia.daemon.start") as mock_start,
        ):
            self.assertEqual(restart(args), 1)
            mock_start.assert_not_called()

    def test_serve_resolves_model_preset_and_default_language(self) -> None:
        with tempfile.TemporaryDirectory(prefix="fonia-") as raw_dir:
            tmp = Path(raw_dir)
            env = {
                "FONIA_RUNTIME_DIR": str(tmp),
                "FONIA_CONFIG": str(tmp / "missing.toml"),
            }
            args = build_parser().parse_args(["serve", "-m", "nano"])
            fake_server = mock.MagicMock()

            with (
                mock.patch.dict(os.environ, env, clear=False),
                mock.patch("fonia.daemon.SpeechTranscriber") as mock_transcriber,
                mock.patch("fonia.daemon.LiveTranscriptionServer", return_value=fake_server),
                mock.patch("fonia.daemon.signal.signal"),
            ):
                for key in ("FONIA_SOCKET", "FONIA_LANGUAGE", "FONIA_MODEL"):
                    os.environ.pop(key, None)
                out = io.StringIO()
                with contextlib.redirect_stdout(out):
                    code = serve(args)

            self.assertEqual(code, 0)
            mock_transcriber.assert_called_once_with(
                language=DEFAULT_LANGUAGE,
                model_id="mlx-community/cohere-transcribe-2.0-nano-8bit",
                device="auto",
                verbatim=False,
                max_new_tokens=512,
            )
            fake_server.start.assert_called_once()
            fake_server.serve_forever.assert_called_once()


if __name__ == "__main__":
    unittest.main()
