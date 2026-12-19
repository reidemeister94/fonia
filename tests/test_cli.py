import ast
import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import MagicMock, patch

from fonia import __version__
from fonia.audio import AudioPreparationError, LoadedAudio
from fonia.backend import TranscriptionError, TranscriptionResult
from fonia.cli import build_parser, main, normalize_argv, parse_input_device
from fonia.config import FoniaConfig
from fonia.daemon import LiveServerError
from fonia.live import LiveTranscriptionError, LiveTranscriptionWorker
from fonia.models import DEFAULT_MODEL_ID, resolve_model_id
from fonia.profiling import TranscriptionMetrics


def _sample_metrics(*, duration_s: float = 2.0, inference_s: float = 0.4) -> TranscriptionMetrics:
    return TranscriptionMetrics(
        audio_duration_s=duration_s,
        inference_s=inference_s,
        split_s=0.01,
        encode_s=0.15,
        decode_s=0.24,
        chunks=1,
        encoder_batch_size=1,
        decoder_batch_size=1,
        prompt_tokens=10,
        generation_tokens=20,
        total_tokens=30,
        mlx_peak_mem_mb=512.0,
        mlx_active_mem_mb=256.0,
    )


def _mock_daemon_client(
    *,
    model_id: str = DEFAULT_MODEL_ID,
    text: str = "hello from daemon",
    audio_strategy: str = "wav_fast_path",
    audio_prepare_s: float = 0.01,
) -> MagicMock:
    client = MagicMock()
    client.info.return_value = {"ok": True, "config": {"model_id": model_id}}
    client.transcribe_file.return_value = {
        "ok": True,
        "text": text,
        "audio_strategy": audio_strategy,
        "audio_prepare_s": audio_prepare_s,
        "metrics": _sample_metrics().to_dict(),
    }
    client.transcribe.return_value = text
    return client


def _make_speech_frames(
    count: int, *, amplitude: float = 0.2, frame_len: int = 4000
) -> list[list[float]]:
    return [[amplitude] * frame_len for _ in range(count)]


class StartupAndDispatchTests(unittest.TestCase):
    def test_cli_module_defers_heavy_imports_statically_and_at_runtime(self) -> None:
        cli_path = Path(__file__).resolve().parents[1] / "fonia" / "cli.py"
        tree = ast.parse(cli_path.read_text(encoding="utf-8"))
        forbidden = {"numpy", "soundfile", "sounddevice", "mlx", "mlx_audio"}
        imported: set[str] = set()
        for node in tree.body:
            if isinstance(node, ast.Import):
                imported.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.add(node.module.split(".")[0])
        self.assertEqual(imported & forbidden, set())

        probe = (
            "import json, sys, fonia.cli; "
            "heavy = ['numpy', 'soundfile', 'sounddevice', 'mlx', 'mlx_audio']; "
            "print(json.dumps([m for m in heavy if m in sys.modules]))"
        )
        completed = subprocess.run(
            [sys.executable, "-c", probe],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertEqual(json.loads(completed.stdout), [])

    def test_normalize_argv_smart_dispatch(self) -> None:
        self.assertEqual(normalize_argv([]), [])
        self.assertEqual(normalize_argv(["--help"]), ["--help"])
        self.assertEqual(normalize_argv(["-h"]), ["-h"])
        self.assertEqual(normalize_argv(["--version"]), ["--version"])
        self.assertEqual(normalize_argv(["-V"]), ["-V"])

        self.assertEqual(normalize_argv(["audio.m4a"]), ["transcribe", "audio.m4a"])
        self.assertEqual(
            normalize_argv(["-l", "en", "audio.m4a", "--verbatim"]),
            ["transcribe", "-l", "en", "audio.m4a", "--verbatim"],
        )
        self.assertEqual(
            normalize_argv(["-m", "live", "audio.m4a"]),
            ["transcribe", "-m", "live", "audio.m4a"],
        )
        self.assertEqual(
            normalize_argv(["--", "live"]),
            ["transcribe", "--", "live"],
        )

        self.assertEqual(normalize_argv(["transcribe", "live"]), ["transcribe", "live"])
        self.assertEqual(normalize_argv(["live", "-l", "en"]), ["live", "-l", "en"])
        self.assertEqual(normalize_argv(["daemon", "status"]), ["daemon", "status"])
        self.assertEqual(normalize_argv(["models"]), ["models"])
        self.assertEqual(normalize_argv(["languages", "-m", "nano"]), ["languages", "-m", "nano"])
        self.assertEqual(normalize_argv(["devices"]), ["devices"])
        self.assertEqual(normalize_argv(["config", "show"]), ["config", "show"])
        self.assertEqual(normalize_argv(["bench", "run"]), ["bench", "run"])

    def test_version_and_empty_invocation(self) -> None:
        for flag in ("--version", "-V"):
            stdout = io.StringIO()
            with (
                self.subTest(flag=flag),
                redirect_stdout(stdout),
                self.assertRaises(SystemExit) as ctx,
            ):
                main([flag])
            self.assertEqual(ctx.exception.code, 0)
            self.assertEqual(stdout.getvalue().strip(), f"fonia {__version__}")

        help_out = io.StringIO()
        with redirect_stdout(help_out):
            exit_code = main([])
        self.assertEqual(exit_code, 0)
        for sub in ("transcribe", "live", "daemon", "models", "languages", "devices", "config"):
            self.assertIn(sub, help_out.getvalue())

    def test_transcribe_subcommand_accepts_filename_matching_subcommand(self) -> None:
        args = build_parser().parse_args(normalize_argv(["transcribe", "live", "-l", "fr"]))
        self.assertEqual(args.command, "transcribe")
        self.assertEqual(args.audio, ["live"])
        self.assertEqual(args.language, "fr")

    def test_parse_input_device(self) -> None:
        self.assertIsNone(parse_input_device(None))
        self.assertEqual(parse_input_device("2"), 2)
        self.assertEqual(parse_input_device("MacBook Pro Microphone"), "MacBook Pro Microphone")


class UtilityCommandsTests(unittest.TestCase):
    def test_daemon_and_bench_delegate_cleanly(self) -> None:
        with patch("fonia.daemon.main", return_value=0) as daemon_main:
            exit_code = main(["daemon", "status"])
        self.assertEqual(exit_code, 0)
        daemon_main.assert_called_once_with(["status"])

        with patch("fonia.daemon.main", return_value=0) as daemon_main:
            exit_code = main(["daemon", "--help"])
        self.assertEqual(exit_code, 0)
        daemon_main.assert_called_once_with(["--help"])

        with patch("fonia.bench.main", return_value=0) as bench_main:
            exit_code = main(["bench", "compare", "a.json", "b.json"])
        self.assertEqual(exit_code, 0)
        bench_main.assert_called_once_with(["compare", "a.json", "b.json"])

    def test_models_highlights_active_daemon_and_handles_offline(self) -> None:
        nano_id = resolve_model_id("nano")
        client = _mock_daemon_client(model_id=nano_id)
        stdout = io.StringIO()
        with (
            patch(
                "fonia.daemon.LiveTranscriptionClient.connect",
                return_value=client,
            ) as connect_mock,
            patch("fonia.models.is_model_cached", return_value=False),
            redirect_stdout(stdout),
        ):
            exit_code = main(["models"])

        self.assertEqual(exit_code, 0)
        connect_mock.assert_called_once_with(timeout_seconds=0.15)
        client.close.assert_called_once()
        nano_line = next(
            line for line in stdout.getvalue().splitlines() if line.startswith("nano ")
        )
        self.assertIn("active", nano_line)

        stdout_offline = io.StringIO()
        with (
            patch(
                "fonia.daemon.LiveTranscriptionClient.connect",
                side_effect=LiveServerError("offline"),
            ),
            patch("fonia.models.is_model_cached", return_value=False),
            redirect_stdout(stdout_offline),
        ):
            exit_code = main(["models"])
        self.assertEqual(exit_code, 0)
        self.assertIn("PRESET", stdout_offline.getvalue())
        self.assertNotIn("active", stdout_offline.getvalue())

    def test_languages_uses_flag_or_config_default(self) -> None:
        stdout_flag = io.StringIO()
        with (
            patch("fonia.cli.load_config", return_value=FoniaConfig(model="whisper")),
            redirect_stdout(stdout_flag),
        ):
            exit_code = main(["languages", "-m", "nano"])
        self.assertEqual(exit_code, 0)
        self.assertIn("cohere-transcribe-2.0-nano-8bit", stdout_flag.getvalue())
        self.assertIn("Italian", stdout_flag.getvalue())

        stdout_cfg = io.StringIO()
        with (
            patch("fonia.cli.load_config", return_value=FoniaConfig(model="whisper")),
            redirect_stdout(stdout_cfg),
        ):
            exit_code = main(["languages"])
        self.assertEqual(exit_code, 0)
        self.assertIn("whisper-large-v3-turbo", stdout_cfg.getvalue())

    def test_devices_success_and_error(self) -> None:
        with patch("fonia.cli.print_input_devices") as list_fn:
            self.assertEqual(main(["devices"]), 0)
        list_fn.assert_called_once()

        stderr = io.StringIO()
        with (
            patch(
                "fonia.cli.print_input_devices",
                side_effect=LiveTranscriptionError("no microphone"),
            ),
            redirect_stderr(stderr),
        ):
            self.assertEqual(main(["devices"]), 1)
        self.assertIn("no microphone", stderr.getvalue())

    def test_config_show_set_unset_reset_and_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg_file = Path(tmp) / "config.toml"
            env = {k: v for k, v in os.environ.items() if not k.startswith("FONIA_")}
            env["FONIA_CONFIG"] = str(cfg_file)
            with patch.dict(os.environ, env, clear=True):
                out_default = io.StringIO()
                with redirect_stdout(out_default):
                    self.assertEqual(main(["config"]), 0)
                self.assertIn(str(cfg_file), out_default.getvalue())
                self.assertIn("auto", out_default.getvalue())

                out_set = io.StringIO()
                with redirect_stdout(out_set):
                    self.assertEqual(main(["config", "set", "language", "en"]), 0)
                self.assertIn("en", out_set.getvalue())
                self.assertTrue(cfg_file.exists())

                out_show = io.StringIO()
                with redirect_stdout(out_show):
                    self.assertEqual(main(["config", "show"]), 0)
                self.assertIn("en", out_show.getvalue())

                out_unset = io.StringIO()
                with redirect_stdout(out_unset):
                    self.assertEqual(main(["config", "unset", "language"]), 0)
                self.assertIn("auto", out_unset.getvalue())

                err_invalid = io.StringIO()
                with redirect_stderr(err_invalid):
                    self.assertEqual(main(["config", "set", "unknown_key", "1"]), 1)
                self.assertIn("Error:", err_invalid.getvalue())

                # Even a corrupted TOML file can be repaired via `fonia config reset`.
                cfg_file.write_text("language = [broken\n", encoding="utf-8")
                out_reset = io.StringIO()
                with redirect_stdout(out_reset):
                    self.assertEqual(main(["config", "reset"]), 0)
                self.assertFalse(cfg_file.exists())
                self.assertIn("Reset config", out_reset.getvalue())


class ConfigInheritanceTests(unittest.TestCase):
    def test_transcribe_inherits_config_and_allows_cli_overrides_and_preset_resolution(
        self,
    ) -> None:
        custom_cfg = FoniaConfig(
            language="de",
            model="nano",
            verbatim=True,
            max_new_tokens=256,
        )
        nano_id = resolve_model_id("nano")
        whisper_id = resolve_model_id("whisper")

        with tempfile.TemporaryDirectory() as tmp:
            audio = Path(tmp) / "clip.wav"
            audio.write_bytes(b"fake")
            client = _mock_daemon_client(model_id=nano_id, text="guten tag")
            stdout = io.StringIO()

            with (
                patch("fonia.cli.load_config", return_value=custom_cfg),
                patch("fonia.daemon.LiveTranscriptionClient.connect", return_value=client),
                redirect_stdout(stdout),
                redirect_stderr(io.StringIO()),
            ):
                exit_code = main([str(audio)])

            self.assertEqual(exit_code, 0)
            self.assertEqual(stdout.getvalue(), "guten tag\n")
            client.transcribe_file.assert_called_once_with(
                audio.resolve(),
                language="de",
                verbatim=True,
                max_new_tokens=256,
                keep_wav=None,
            )

            # Override every inherited option from the CLI, including `--no-verbatim` and `-m whisper`.
            client_override = _mock_daemon_client(model_id=whisper_id, text="bonjour")
            stdout_override = io.StringIO()
            with (
                patch("fonia.cli.load_config", return_value=custom_cfg),
                patch("fonia.daemon.LiveTranscriptionClient.connect", return_value=client_override),
                redirect_stdout(stdout_override),
                redirect_stderr(io.StringIO()),
            ):
                exit_code = main(
                    [
                        "-m",
                        "whisper",
                        "-l",
                        "fr",
                        "--no-verbatim",
                        "--max-new-tokens",
                        "128",
                        str(audio),
                    ]
                )

            self.assertEqual(exit_code, 0)
            self.assertEqual(stdout_override.getvalue(), "bonjour\n")
            client_override.transcribe_file.assert_called_once_with(
                audio.resolve(),
                language="fr",
                verbatim=False,
                max_new_tokens=128,
                keep_wav=None,
            )

    def test_live_inherits_config_and_resolves_preset(self) -> None:
        custom_cfg = FoniaConfig(
            language="es",
            model="nano",
            verbatim=True,
            max_new_tokens=320,
            adaptive_silence=True,
            silence_threshold=0.015,
            live_pause_seconds=1.5,
        )
        nano_id = resolve_model_id("nano")
        client = _mock_daemon_client(model_id=nano_id, text="hola mundo como estas")
        frames = _make_speech_frames(6)

        def fake_mic(**_kwargs):
            yield from frames
            raise KeyboardInterrupt

        captured_segmenter_kwargs: dict[str, object] = {}
        from fonia.live import SpeechSegmenter as RealSegmenter

        def spy_segmenter(*args, **kwargs):
            captured_segmenter_kwargs.update(kwargs)
            return RealSegmenter(*args, **kwargs)

        with (
            patch("fonia.cli.load_config", return_value=custom_cfg),
            patch("fonia.daemon.LiveTranscriptionClient.connect", return_value=client),
            patch("fonia.cli.SpeechSegmenter", side_effect=spy_segmenter),
            patch("fonia.cli.iter_microphone_chunks", side_effect=fake_mic),
            redirect_stdout(io.StringIO()),
            redirect_stderr(io.StringIO()),
        ):
            exit_code = main(["live"])

        self.assertEqual(exit_code, 0)
        self.assertEqual(client.transcribe.call_args.kwargs["language"], "es")
        self.assertTrue(client.transcribe.call_args.kwargs["verbatim"])
        self.assertEqual(client.transcribe.call_args.kwargs["max_new_tokens"], 320)
        self.assertTrue(captured_segmenter_kwargs["adaptive_silence"])
        self.assertEqual(captured_segmenter_kwargs["silence_threshold"], 0.015)
        self.assertEqual(captured_segmenter_kwargs["pause_seconds"], 1.5)


class FileModeTests(unittest.TestCase):
    def test_file_mode_uses_warm_daemon_when_model_matches(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            audio = Path(tmp) / "meeting.wav"
            keep_wav = Path(tmp) / "kept.wav"
            audio.write_bytes(b"fake")
            client = _mock_daemon_client(text="warm transcript")
            stdout = io.StringIO()
            stderr = io.StringIO()

            with (
                patch("fonia.cli.load_config", return_value=FoniaConfig()),
                patch(
                    "fonia.daemon.LiveTranscriptionClient.connect",
                    return_value=client,
                ) as connect_mock,
                patch("fonia.backend.SpeechTranscriber") as transcriber_cls,
                patch("fonia.cli.load_audio_waveform") as load_mock,
                redirect_stdout(stdout),
                redirect_stderr(stderr),
            ):
                exit_code = main(
                    [
                        str(audio),
                        "--verbatim",
                        "-l",
                        "en",
                        "--max-new-tokens",
                        "256",
                        "--keep-wav",
                        str(keep_wav),
                    ]
                )

        self.assertEqual(exit_code, 0)
        self.assertEqual(stdout.getvalue(), "warm transcript\n")
        connect_mock.assert_called_once_with(timeout_seconds=0.2)
        transcriber_cls.assert_not_called()
        load_mock.assert_not_called()
        client.transcribe_file.assert_called_once_with(
            audio.resolve(),
            language="en",
            verbatim=True,
            max_new_tokens=256,
            keep_wav=keep_wav,
        )
        client.close.assert_called_once()

    def test_file_mode_cold_parallel_fallback_when_daemon_offline(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            audio = Path(tmp) / "meeting.wav"
            audio.write_bytes(b"fake")
            loaded = LoadedAudio(
                samples=[0.0, 0.1],
                sample_rate=16000,
                duration_seconds=1.5,
                strategy="wav_fast_path",
            )
            transcriber = MagicMock()
            transcriber.transcribe_waveform_detailed.return_value = TranscriptionResult(
                text="cold ok",
                metrics=_sample_metrics(),
            )
            stdout = io.StringIO()
            with (
                patch("fonia.cli.load_config", return_value=FoniaConfig()),
                patch(
                    "fonia.daemon.LiveTranscriptionClient.connect",
                    side_effect=LiveServerError("offline"),
                ),
                patch("fonia.cli.load_audio_waveform", return_value=loaded),
                patch(
                    "fonia.backend.SpeechTranscriber",
                    return_value=transcriber,
                ) as transcriber_cls,
                redirect_stdout(stdout),
                redirect_stderr(io.StringIO()),
            ):
                exit_code = main([str(audio), "--verbatim"])

        self.assertEqual(exit_code, 0)
        self.assertEqual(stdout.getvalue(), "cold ok\n")
        self.assertTrue(transcriber_cls.call_args.kwargs["verbatim"])
        transcriber.transcribe_waveform_detailed.assert_called_once_with(
            loaded.samples,
            sampling_rate=16000,
        )

    def test_file_mode_falls_back_on_daemon_model_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            audio = Path(tmp) / "note.m4a"
            audio.write_bytes(b"fake")
            profile_path = Path(tmp) / "profile.json"
            client = _mock_daemon_client(model_id="other/model")
            loaded = LoadedAudio(
                samples=[0.1, 0.2],
                sample_rate=16000,
                duration_seconds=2.0,
                strategy="ffmpeg_pipe",
            )
            transcriber = MagicMock()
            transcriber.transcribe_waveform_detailed.return_value = TranscriptionResult(
                text="local transcript",
                metrics=_sample_metrics(),
            )
            stdout = io.StringIO()
            stderr = io.StringIO()

            with (
                patch("fonia.cli.load_config", return_value=FoniaConfig()),
                patch("fonia.daemon.LiveTranscriptionClient.connect", return_value=client),
                patch("fonia.cli.load_audio_waveform", return_value=loaded),
                patch("fonia.backend.SpeechTranscriber", return_value=transcriber),
                redirect_stdout(stdout),
                redirect_stderr(stderr),
            ):
                exit_code = main([str(audio), "--profile-json", str(profile_path)])

            report = json.loads(profile_path.read_text(encoding="utf-8"))

        self.assertEqual(exit_code, 0)
        self.assertEqual(stdout.getvalue(), "local transcript\n")
        self.assertIn("Daemon running with model other/model", stderr.getvalue())
        client.transcribe_file.assert_not_called()
        client.close.assert_called_once()
        self.assertEqual(report["execution_path"], "daemon_fallback")
        self.assertEqual(report["audio_strategy"], "ffmpeg_pipe")

    def test_file_mode_no_daemon_skips_probe(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            audio = Path(tmp) / "clip.wav"
            audio.write_bytes(b"fake")
            loaded = LoadedAudio(
                samples=[0.1],
                sample_rate=16000,
                duration_seconds=1.0,
                strategy="wav_fast_path",
            )
            transcriber = MagicMock()
            transcriber.transcribe_waveform_detailed.return_value = TranscriptionResult(
                text="cold only",
                metrics=_sample_metrics(),
            )

            with (
                patch("fonia.cli.load_config", return_value=FoniaConfig()),
                patch("fonia.daemon.LiveTranscriptionClient.connect") as connect_mock,
                patch("fonia.cli.load_audio_waveform", return_value=loaded),
                patch("fonia.backend.SpeechTranscriber", return_value=transcriber),
                redirect_stdout(io.StringIO()),
                redirect_stderr(io.StringIO()),
            ):
                exit_code = main([str(audio), "--no-daemon"])

        self.assertEqual(exit_code, 0)
        connect_mock.assert_not_called()

    def test_profile_and_debug_never_pollute_stdout_and_write_json(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            audio = Path(tmp) / "clip.wav"
            profile_path = Path(tmp) / "nested" / "prof.json"
            audio.write_bytes(b"fake")
            client = _mock_daemon_client(text="pure stdout only")
            stdout = io.StringIO()
            stderr = io.StringIO()

            with (
                patch("fonia.cli.load_config", return_value=FoniaConfig()),
                patch("fonia.daemon.LiveTranscriptionClient.connect", return_value=client),
                redirect_stdout(stdout),
                redirect_stderr(stderr),
            ):
                exit_code = main(
                    [str(audio), "--profile", "--debug", "--profile-json", str(profile_path)]
                )

            payload = json.loads(profile_path.read_text(encoding="utf-8"))

        self.assertEqual(exit_code, 0)
        self.assertEqual(stdout.getvalue(), "pure stdout only\n")
        self.assertIn("[profile]", stderr.getvalue())
        self.assertIn("DEBUG", stderr.getvalue())
        self.assertEqual(payload["execution_path"], "daemon")
        self.assertEqual(payload["audio_strategy"], "wav_fast_path")
        self.assertEqual(payload["generation_tokens"], 20)

    def test_file_mode_validates_source_before_probing_daemon_or_model(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            missing = Path(tmp) / "missing.wav"
            directory = Path(tmp)
            for target in (missing, directory):
                stderr = io.StringIO()
                with (
                    self.subTest(target=target),
                    patch("fonia.cli.load_config", return_value=FoniaConfig()),
                    patch("fonia.daemon.LiveTranscriptionClient.connect") as connect_mock,
                    patch("fonia.backend.SpeechTranscriber") as transcriber_cls,
                    redirect_stderr(stderr),
                ):
                    exit_code = main([str(target)])

                self.assertEqual(exit_code, 1)
                self.assertIn("Error:", stderr.getvalue())
                connect_mock.assert_not_called()
                transcriber_cls.assert_not_called()

    def test_file_mode_errors_interrupt_and_markdown_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            audio = Path(tmp) / "clip.wav"
            out_md = Path(tmp) / "out.md"
            audio.write_bytes(b"fake")
            loaded = LoadedAudio(
                samples=[0.1],
                sample_rate=16000,
                duration_seconds=1.0,
                strategy="wav_fast_path",
            )

            stderr = io.StringIO()
            with (
                patch("fonia.cli.load_config", return_value=FoniaConfig()),
                patch(
                    "fonia.cli.load_audio_waveform",
                    side_effect=AudioPreparationError("ffmpeg failed"),
                ),
                patch("fonia.backend.SpeechTranscriber"),
                redirect_stderr(stderr),
            ):
                self.assertEqual(main([str(audio), "--no-daemon"]), 1)
            self.assertIn("ffmpeg failed", stderr.getvalue())

            stderr = io.StringIO()
            with (
                patch("fonia.cli.load_config", return_value=FoniaConfig()),
                patch("fonia.cli.load_audio_waveform", return_value=loaded),
                patch(
                    "fonia.backend.SpeechTranscriber",
                    side_effect=TranscriptionError("mlx failed"),
                ),
                redirect_stderr(stderr),
            ):
                self.assertEqual(main([str(audio), "--no-daemon"]), 1)
            self.assertIn("mlx failed", stderr.getvalue())

            stderr = io.StringIO()
            with (
                patch("fonia.cli.load_config", return_value=FoniaConfig()),
                patch("fonia.cli.load_audio_waveform", return_value=loaded),
                patch(
                    "fonia.backend.SpeechTranscriber",
                    side_effect=KeyboardInterrupt,
                ),
                redirect_stderr(stderr),
            ):
                self.assertEqual(main([str(audio), "--no-daemon"]), 130)
            self.assertIn("Interrupted.", stderr.getvalue())

            client = _mock_daemon_client(text="saved in markdown")
            stdout = io.StringIO()
            with (
                patch("fonia.cli.load_config", return_value=FoniaConfig()),
                patch("fonia.daemon.LiveTranscriptionClient.connect", return_value=client),
                redirect_stdout(stdout),
                redirect_stderr(io.StringIO()),
            ):
                exit_code = main([str(audio), "-o", str(out_md)])

            self.assertEqual(exit_code, 0)
            self.assertEqual(stdout.getvalue(), "")
            self.assertIn("saved in markdown", out_md.read_text(encoding="utf-8"))


class LiveModeTests(unittest.TestCase):
    def test_live_mode_does_not_clobber_output_when_startup_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out_md = Path(tmp) / "existing.md"
            out_md.write_text("original content\n", encoding="utf-8")

            stderr = io.StringIO()
            with (
                patch("fonia.cli.load_config", return_value=FoniaConfig()),
                patch(
                    "fonia.daemon.LiveTranscriptionClient.connect",
                    side_effect=LiveServerError("offline"),
                ),
                patch(
                    "fonia.backend.SpeechTranscriber",
                    side_effect=TranscriptionError("load failed"),
                ),
                redirect_stderr(stderr),
            ):
                exit_code = main(["live", "-o", str(out_md)])

            self.assertEqual(exit_code, 1)
            self.assertEqual(out_md.read_text(encoding="utf-8"), "original content\n")

    def test_live_mode_forwards_options_to_daemon_and_drains_on_ctrl_c(self) -> None:
        client = _mock_daemon_client(text="hello everyone how are you")
        frames = _make_speech_frames(6)

        def fake_mic(**_kwargs):
            yield from frames
            raise KeyboardInterrupt

        with tempfile.TemporaryDirectory() as tmp:
            profile_json = Path(tmp) / "live_profile.json"
            stdout = io.StringIO()
            stderr = io.StringIO()
            with (
                patch("fonia.cli.load_config", return_value=FoniaConfig()),
                patch("fonia.daemon.LiveTranscriptionClient.connect", return_value=client),
                patch("fonia.cli.iter_microphone_chunks", side_effect=fake_mic),
                redirect_stdout(stdout),
                redirect_stderr(stderr),
            ):
                exit_code = main(
                    [
                        "live",
                        "--verbatim",
                        "-l",
                        "en",
                        "--max-new-tokens",
                        "300",
                        "--adaptive-silence",
                        "--live-chunk-seconds",
                        "10",
                        "--profile",
                        "--profile-json",
                        str(profile_json),
                    ]
                )

            payload = json.loads(profile_json.read_text(encoding="utf-8"))

        self.assertEqual(exit_code, 0)
        self.assertEqual(stdout.getvalue(), "hello everyone how are you\n")
        self.assertIn("[profile-live]", stderr.getvalue())
        self.assertIn("Stopped.", stderr.getvalue())
        self.assertEqual(client.transcribe.call_args.kwargs["language"], "en")
        self.assertTrue(client.transcribe.call_args.kwargs["verbatim"])
        self.assertEqual(client.transcribe.call_args.kwargs["max_new_tokens"], 300)
        self.assertEqual(payload["mode"], "live")
        self.assertEqual(payload["execution_path"], "daemon")
        self.assertEqual(payload["segment_count"], 1)
        client.close.assert_called_once()

    def test_live_mode_falls_back_on_daemon_mismatch_and_respects_no_daemon_aliases(self) -> None:
        client = _mock_daemon_client(model_id="different/model")
        transcriber = MagicMock()
        transcriber.transcribe_waveform.return_value = "local live speech works"
        frames = _make_speech_frames(6)

        def fake_mic(**_kwargs):
            yield from frames
            raise KeyboardInterrupt

        stdout = io.StringIO()
        stderr = io.StringIO()
        with (
            patch("fonia.cli.load_config", return_value=FoniaConfig()),
            patch("fonia.daemon.LiveTranscriptionClient.connect", return_value=client),
            patch("fonia.backend.SpeechTranscriber", return_value=transcriber),
            patch("fonia.cli.iter_microphone_chunks", side_effect=fake_mic),
            redirect_stdout(stdout),
            redirect_stderr(stderr),
        ):
            exit_code = main(["live"])

        self.assertEqual(exit_code, 0)
        self.assertIn("Daemon running with model different/model", stderr.getvalue())
        self.assertEqual(stdout.getvalue(), "local live speech works\n")
        client.close.assert_called_once()

        for flag in ("--no-daemon", "--no-live-daemon"):
            with (
                self.subTest(flag=flag),
                patch("fonia.cli.load_config", return_value=FoniaConfig()),
                patch("fonia.daemon.LiveTranscriptionClient.connect") as connect_mock,
                patch("fonia.backend.SpeechTranscriber", return_value=transcriber),
                patch("fonia.cli.iter_microphone_chunks", side_effect=fake_mic),
                redirect_stdout(io.StringIO()),
                redirect_stderr(io.StringIO()),
            ):
                self.assertEqual(main(["live", flag]), 0)
                connect_mock.assert_not_called()

    def test_live_worker_exception_propagates_to_exit_1(self) -> None:
        client = _mock_daemon_client()
        client.transcribe.side_effect = LiveServerError("connection dropped")
        frames = _make_speech_frames(6)

        def fake_mic(**_kwargs):
            yield from frames
            raise KeyboardInterrupt

        stderr = io.StringIO()
        with (
            patch("fonia.cli.load_config", return_value=FoniaConfig()),
            patch("fonia.daemon.LiveTranscriptionClient.connect", return_value=client),
            patch("fonia.cli.iter_microphone_chunks", side_effect=fake_mic),
            redirect_stdout(io.StringIO()),
            redirect_stderr(stderr),
        ):
            exit_code = main(["live"])

        self.assertEqual(exit_code, 1)
        self.assertIn("connection dropped", stderr.getvalue())
        client.close.assert_called_once()

    def test_live_second_ctrl_c_during_drain_aborts_with_130(self) -> None:
        release = threading.Event()
        frames = _make_speech_frames(6)

        def fake_mic(**_kwargs):
            yield from frames
            raise KeyboardInterrupt

        def slow_transcribe(_samples, **_kwargs):
            release.wait(timeout=2.0)
            return "slow output"

        client = _mock_daemon_client()
        client.transcribe.side_effect = slow_transcribe

        original_close = LiveTranscriptionWorker.close

        def interrupting_close(
            self: LiveTranscriptionWorker, drain: bool = True, timeout: float | None = None
        ) -> None:
            if drain:
                raise KeyboardInterrupt
            original_close(self, drain=False, timeout=timeout)

        stderr = io.StringIO()
        try:
            with (
                patch("fonia.cli.load_config", return_value=FoniaConfig()),
                patch("fonia.daemon.LiveTranscriptionClient.connect", return_value=client),
                patch("fonia.cli.iter_microphone_chunks", side_effect=fake_mic),
                patch.object(LiveTranscriptionWorker, "close", interrupting_close),
                redirect_stdout(io.StringIO()),
                redirect_stderr(stderr),
            ):
                exit_code = main(["live"])
        finally:
            release.set()

        self.assertEqual(exit_code, 130)
        self.assertIn("Finishing pending transcription...", stderr.getvalue())
        self.assertIn("Interrupted.", stderr.getvalue())

    def test_live_tty_transcript_survives_status_bar_updates(self) -> None:
        class _SharedTTY(io.StringIO):
            def isatty(self) -> bool:
                return True

        def render_tty_screen(raw: str) -> list[str]:
            lines: list[list[str]] = [[]]
            col = 0
            i = 0
            while i < len(raw):
                if raw.startswith("\033[K", i):
                    del lines[-1][col:]
                    i += 3
                elif raw[i] == "\r":
                    col = 0
                    i += 1
                elif raw[i] == "\n":
                    lines.append([])
                    col = 0
                    i += 1
                else:
                    if col < len(lines[-1]):
                        lines[-1][col] = raw[i]
                    else:
                        lines[-1].append(raw[i])
                    col += 1
                    i += 1
            return ["".join(line) for line in lines]

        emitted = threading.Event()

        def transcribe(_samples, **_kwargs) -> str:
            emitted.set()
            return "hello everyone how are you"

        client = _mock_daemon_client()
        client.transcribe.side_effect = transcribe

        speech = _make_speech_frames(8, amplitude=0.2)
        pause = _make_speech_frames(8, amplitude=0.0)
        post_silence = _make_speech_frames(4, amplitude=0.001)

        def fake_mic(**_kwargs):
            yield from speech
            yield from pause
            self.assertTrue(emitted.wait(timeout=2.0))
            # Let worker finish on_result before subsequent status bar redraws.
            import time

            time.sleep(0.05)
            yield from post_silence
            raise KeyboardInterrupt

        tty = _SharedTTY()
        with (
            patch("fonia.cli.load_config", return_value=FoniaConfig()),
            patch("fonia.daemon.LiveTranscriptionClient.connect", return_value=client),
            patch("fonia.cli.iter_microphone_chunks", side_effect=fake_mic),
            redirect_stdout(tty),
            redirect_stderr(tty),
        ):
            exit_code = main(["live"])

        self.assertEqual(exit_code, 0)
        screen = render_tty_screen(tty.getvalue())
        self.assertIn("hello everyone how are you", screen)

    def test_live_filtered_empty_result_does_not_clear_status_bar(self) -> None:
        from fonia.cli import _build_live_result_handler, build_parser
        from fonia.live import AudioSegment, LiveStatusDisplay

        class _TTY(io.StringIO):
            def isatty(self) -> bool:
                return True

        tty = _TTY()
        display = LiveStatusDisplay(stream=tty, enabled=True)
        display.update("listening", rms=0.003, threshold=0.008)
        before = tty.getvalue()

        args = build_parser().parse_args(["live"])
        records: list[dict[str, float]] = []
        handler = _build_live_result_handler(
            args,
            output_path=None,
            status_display=display,
            segment_records=records,
        )
        handler(AudioSegment([0.0] * 16000, 1.0, 0.5, 4, 2), "", 0.1)

        self.assertEqual(tty.getvalue(), before)
        self.assertEqual(len(records), 1)


class FormatsStdinAndBatchTests(unittest.TestCase):
    def test_normalize_argv_handles_stdin_and_format_options(self) -> None:
        self.assertEqual(normalize_argv(["-"]), ["transcribe", "-"])
        self.assertEqual(normalize_argv(["-", "live"]), ["transcribe", "-", "live"])
        self.assertEqual(
            normalize_argv(["-f", "json", "audio.m4a"]),
            ["transcribe", "-f", "json", "audio.m4a"],
        )
        self.assertEqual(
            normalize_argv(["--out-dir", "out", "a.m4a", "b.m4a"]),
            ["transcribe", "--out-dir", "out", "a.m4a", "b.m4a"],
        )

    def test_format_json_srt_vtt_and_word_timestamps_flag(self) -> None:
        from fonia.formats import TranscriptSegment, WordTimestamp

        with tempfile.TemporaryDirectory() as tmp:
            audio = Path(tmp) / "clip.wav"
            audio.write_bytes(b"wav")
            client = _mock_daemon_client(text="Hello world.")
            client.transcribe_file.return_value["segments"] = [
                TranscriptSegment(
                    start=0.0,
                    end=1.2,
                    text="Hello world.",
                    words=(
                        WordTimestamp("Hello", 0.0, 0.5),
                        WordTimestamp("world.", 0.6, 1.2),
                    ),
                ).to_dict()
            ]

            out_json = io.StringIO()
            with (
                patch("fonia.cli.load_config", return_value=FoniaConfig()),
                patch("fonia.daemon.LiveTranscriptionClient.connect", return_value=client),
                redirect_stdout(out_json),
            ):
                self.assertEqual(main([str(audio), "--format", "json"]), 0)
            parsed = json.loads(out_json.getvalue())
            self.assertEqual(parsed["text"], "Hello world.")
            self.assertEqual(len(parsed["segments"]), 1)
            # Standard JSON does not force word_timestamps unless requested.
            self.assertNotIn("word_timestamps", client.transcribe_file.call_args.kwargs)

            out_srt = Path(tmp) / "subs.srt"
            with (
                patch("fonia.cli.load_config", return_value=FoniaConfig()),
                patch("fonia.daemon.LiveTranscriptionClient.connect", return_value=client),
                redirect_stderr(io.StringIO()),
            ):
                self.assertEqual(main([str(audio), "-o", str(out_srt)]), 0)
            self.assertTrue(client.transcribe_file.call_args.kwargs.get("word_timestamps"))
            srt_text = out_srt.read_text(encoding="utf-8")
            self.assertIn("00:00:00,000 --> 00:00:01,200", srt_text)
            self.assertIn("Hello world.", srt_text)

            out_vtt = io.StringIO()
            with (
                patch("fonia.cli.load_config", return_value=FoniaConfig()),
                patch("fonia.daemon.LiveTranscriptionClient.connect", return_value=client),
                redirect_stdout(out_vtt),
            ):
                self.assertEqual(main([str(audio), "-f", "vtt"]), 0)
            self.assertTrue(out_vtt.getvalue().startswith("WEBVTT\n\n"))

    def test_stdin_routes_via_daemon_waveform_ipc(self) -> None:
        loaded = LoadedAudio(
            samples=[0.1] * 1600,
            sample_rate=16000,
            duration_seconds=0.1,
            strategy="stdin_ffmpeg_pipe",
        )
        client = _mock_daemon_client(text="From pipe.")
        client.transcribe_waveform_response.return_value = {
            "ok": True,
            "text": "From pipe.",
            "segments": [{"start": 0.0, "end": 0.1, "text": "From pipe."}],
            "metrics": _sample_metrics(duration_s=0.1).to_dict(),
        }

        stdout = io.StringIO()
        with (
            patch("fonia.cli.load_config", return_value=FoniaConfig()),
            patch("fonia.cli._read_stdin_bytes", return_value=b"fake-bytes"),
            patch("fonia.cli.load_audio_from_bytes", return_value=loaded),
            patch("fonia.daemon.LiveTranscriptionClient.connect", return_value=client),
            redirect_stdout(stdout),
        ):
            exit_code = main(["-", "--format", "json"])

        self.assertEqual(exit_code, 0)
        parsed = json.loads(stdout.getvalue())
        self.assertEqual(parsed["source"], "stdin")
        self.assertEqual(parsed["text"], "From pipe.")
        client.transcribe_waveform_response.assert_called_once()

    def test_batch_multi_file_reuses_transcriber_and_handles_collisions_and_json_array(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            dir_a = Path(tmp) / "a"
            dir_b = Path(tmp) / "b"
            dir_a.mkdir()
            dir_b.mkdir()
            f1 = dir_a / "memo.wav"
            f2 = dir_b / "memo.wav"
            f1.write_bytes(b"1")
            f2.write_bytes(b"2")
            out_dir = Path(tmp) / "out"

            loaded = LoadedAudio(
                samples=[0.0] * 1600,
                sample_rate=16000,
                duration_seconds=0.1,
                strategy="wav_fast_path",
            )
            transcriber = MagicMock()
            transcriber.transcribe_waveform_detailed.side_effect = [
                TranscriptionResult(text="First.", metrics=_sample_metrics()),
                TranscriptionResult(text="Second.", metrics=_sample_metrics()),
            ]

            stderr = io.StringIO()
            with (
                patch("fonia.cli.load_config", return_value=FoniaConfig()),
                patch("fonia.cli.load_audio_waveform", return_value=loaded),
                patch("fonia.backend.SpeechTranscriber", return_value=transcriber) as cls_mock,
                redirect_stderr(stderr),
            ):
                exit_code = main(
                    [str(f1), str(f2), "--out-dir", str(out_dir), "--no-daemon", "-f", "txt"]
                )

            self.assertEqual(exit_code, 0)
            cls_mock.assert_called_once()
            self.assertEqual((out_dir / "memo.txt").read_text(encoding="utf-8").strip(), "First.")
            self.assertEqual(
                (out_dir / "memo_2.txt").read_text(encoding="utf-8").strip(), "Second."
            )

            # Batch JSON on stdout emits a JSON array.
            transcriber.transcribe_waveform_detailed.side_effect = [
                TranscriptionResult(text="One.", metrics=_sample_metrics()),
                TranscriptionResult(text="Two.", metrics=_sample_metrics()),
            ]
            stdout = io.StringIO()
            with (
                patch("fonia.cli.load_config", return_value=FoniaConfig()),
                patch("fonia.cli.load_audio_waveform", return_value=loaded),
                patch("fonia.backend.SpeechTranscriber", return_value=transcriber),
                redirect_stdout(stdout),
                redirect_stderr(io.StringIO()),
            ):
                exit_code = main([str(f1), str(f2), "--no-daemon", "-f", "json"])
            self.assertEqual(exit_code, 0)
            items = json.loads(stdout.getvalue())
            self.assertEqual([item["text"] for item in items], ["One.", "Two."])

    def test_batch_flag_conflicts_fail_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            f1 = Path(tmp) / "a.wav"
            f2 = Path(tmp) / "b.wav"
            f1.write_bytes(b"1")
            f2.write_bytes(b"2")

            for argv in (
                [str(f1), "-o", "x.md", "--out-dir", "out"],
                [str(f1), str(f2), "-o", "x.md"],
                [str(f1), str(f2), "--keep-wav", "k.wav"],
                ["-", "-"],
            ):
                stderr = io.StringIO()
                with (
                    patch("fonia.cli.load_config", return_value=FoniaConfig()),
                    redirect_stderr(stderr),
                ):
                    self.assertEqual(main(argv), 1)
                self.assertIn("Error:", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
