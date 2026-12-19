import io
import json
import logging
import re
import sys
import tempfile
import types
import unittest
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import FrozenInstanceError
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from fonia.profiling import (
    ProfileReport,
    TranscriptionMetrics,
    configure_debug_logging,
    format_profile_report,
    get_mlx_memory_mb,
    get_process_max_rss_mb,
    reset_mlx_peak_memory,
    write_profile_json,
)


class TranscriptionMetricsTests(unittest.TestCase):
    def test_defaults_and_zero_division_safety(self) -> None:
        metrics = TranscriptionMetrics()

        self.assertEqual(metrics.audio_duration_s, 0.0)
        self.assertEqual(metrics.encoder_batch_size, 1)
        self.assertEqual(metrics.decoder_batch_size, 1)
        self.assertIsNone(metrics.mlx_peak_mem_mb)
        self.assertIsNone(metrics.mlx_active_mem_mb)
        self.assertEqual(metrics.rtfx, 0.0)
        self.assertEqual(metrics.gen_tok_per_s, 0.0)

        negative_inference = TranscriptionMetrics(
            audio_duration_s=10.0, inference_s=-1.0, generation_tokens=50
        )
        self.assertEqual(negative_inference.rtfx, 0.0)
        self.assertEqual(negative_inference.gen_tok_per_s, 0.0)

    def test_frozen_and_derived_rates(self) -> None:
        metrics = TranscriptionMetrics(
            audio_duration_s=30.0,
            inference_s=2.5,
            generation_tokens=150,
        )

        self.assertAlmostEqual(metrics.rtfx, 12.0)
        self.assertAlmostEqual(metrics.gen_tok_per_s, 60.0)
        with self.assertRaises(FrozenInstanceError):
            metrics.__setattr__("chunks", 2)

    def test_to_dict_and_from_dict_round_trip(self) -> None:
        original = TranscriptionMetrics(
            audio_duration_s=42.5,
            inference_s=3.2,
            split_s=0.12,
            encode_s=1.05,
            decode_s=2.03,
            chunks=2,
            encoder_batch_size=2,
            decoder_batch_size=4,
            prompt_tokens=64,
            generation_tokens=210,
            total_tokens=274,
            mlx_peak_mem_mb=1536.5,
            mlx_active_mem_mb=912.25,
        )

        payload = original.to_dict()
        restored = TranscriptionMetrics.from_dict(payload)

        self.assertEqual(restored, original)

    def test_from_dict_tolerates_missing_and_malformed_keys(self) -> None:
        partial = TranscriptionMetrics.from_dict(
            {
                "audio_duration_s": 12.5,
                "chunks": "3",
                "mlx_peak_mem_mb": "256.5",
                "mlx_active_mem_mb": None,
                "encoder_batch_size": True,
                "prompt_tokens": "not-an-int",
                "unknown_field": "ignored",
            }
        )

        self.assertEqual(partial.audio_duration_s, 12.5)
        self.assertEqual(partial.inference_s, 0.0)
        self.assertEqual(partial.chunks, 3)
        self.assertEqual(partial.encoder_batch_size, 1)
        self.assertEqual(partial.decoder_batch_size, 1)
        self.assertEqual(partial.prompt_tokens, 0)
        self.assertEqual(partial.mlx_peak_mem_mb, 256.5)
        self.assertIsNone(partial.mlx_active_mem_mb)

        empty = TranscriptionMetrics.from_dict({})
        self.assertEqual(empty, TranscriptionMetrics())


class ProfileReportTests(unittest.TestCase):
    def _sample_metrics(self) -> TranscriptionMetrics:
        return TranscriptionMetrics(
            audio_duration_s=60.0,
            inference_s=4.0,
            split_s=0.1,
            encode_s=1.4,
            decode_s=2.5,
            chunks=2,
            encoder_batch_size=2,
            decoder_batch_size=2,
            prompt_tokens=40,
            generation_tokens=200,
            total_tokens=240,
            mlx_peak_mem_mb=1024.0,
            mlx_active_mem_mb=512.0,
        )

    def test_from_metrics_computes_rates_and_uses_explicit_rss(self) -> None:
        report = ProfileReport.from_metrics(
            mode="file",
            execution_path="daemon",
            audio_strategy="wav_fast_path",
            model_id="CohereLabs/cohere-transcribe-2.0",
            language="it",
            transcript_mode="clean",
            audio_prepare_s=0.05,
            connect_or_load_s=0.02,
            ipc_overhead_s=0.03,
            total_s=5.0,
            metrics=self._sample_metrics(),
            process_max_rss_mb=320.5,
        )

        self.assertAlmostEqual(report.rtfx_inference, 15.0)
        self.assertAlmostEqual(report.rtfx_total, 12.0)
        self.assertAlmostEqual(report.gen_tok_per_s, 50.0)
        self.assertEqual(report.process_max_rss_mb, 320.5)
        self.assertEqual(report.chunks, 2)
        self.assertEqual(report.mlx_peak_mem_mb, 1024.0)

        as_dict = report.to_dict()
        self.assertEqual(as_dict["mode"], "file")
        self.assertEqual(as_dict["execution_path"], "daemon")
        self.assertEqual(as_dict["rtfx_total"], 12.0)
        self.assertEqual(len(as_dict), 27)

    @patch("fonia.profiling.get_process_max_rss_mb", return_value=222.0)
    def test_from_metrics_defaults_rss_and_handles_zero_total_time(self, mock_rss) -> None:
        report = ProfileReport.from_metrics(
            mode="live",
            execution_path="cold",
            audio_strategy="microphone",
            model_id="CohereLabs/cohere-transcribe-2.0",
            language="auto",
            transcript_mode="verbatim",
            audio_prepare_s=0.0,
            connect_or_load_s=0.0,
            ipc_overhead_s=0.0,
            total_s=0.0,
            metrics=TranscriptionMetrics(audio_duration_s=5.0, inference_s=0.0),
        )

        mock_rss.assert_called_once()
        self.assertEqual(report.process_max_rss_mb, 222.0)
        self.assertEqual(report.rtfx_inference, 0.0)
        self.assertEqual(report.rtfx_total, 0.0)
        self.assertEqual(report.gen_tok_per_s, 0.0)

    def test_format_profile_report_is_compact_and_handles_missing_mlx_mem(self) -> None:
        report = ProfileReport.from_metrics(
            mode="file",
            execution_path="cold",
            audio_strategy="ffmpeg_pipe",
            model_id="CohereLabs/cohere-transcribe-2.0",
            language="it",
            transcript_mode="clean",
            audio_prepare_s=0.25,
            connect_or_load_s=1.5,
            ipc_overhead_s=0.0,
            total_s=6.0,
            metrics=TranscriptionMetrics(
                audio_duration_s=30.0,
                inference_s=3.0,
                split_s=0.1,
                encode_s=1.0,
                decode_s=1.9,
                chunks=1,
                prompt_tokens=20,
                generation_tokens=90,
                total_tokens=110,
                mlx_peak_mem_mb=None,
                mlx_active_mem_mb=None,
            ),
            process_max_rss_mb=400.0,
        )

        formatted = format_profile_report(report)
        lines = formatted.splitlines()

        self.assertIn(len(lines), {4, 5})
        self.assertTrue(all(line.startswith("[profile] ") for line in lines))
        self.assertIn("mode=file", formatted)
        self.assertIn("path=cold", formatted)
        self.assertIn("audio=ffmpeg_pipe", formatted)
        self.assertIn("rtfx_infer=10.00x", formatted)
        self.assertIn("rtfx_total=5.00x", formatted)
        self.assertIn("mlx_peak=n/a", formatted)
        self.assertIn("mlx_active=n/a", formatted)
        self.assertIn("rss_max=400.0 MiB", formatted)

    def test_write_profile_json_creates_parents_and_writes_pretty_json(self) -> None:
        report = ProfileReport.from_metrics(
            mode="file",
            execution_path="daemon_fallback",
            audio_strategy="flac_fast_path",
            model_id="CohereLabs/cohere-transcribe-2.0",
            language="it",
            transcript_mode="clean",
            audio_prepare_s=0.1,
            connect_or_load_s=0.5,
            ipc_overhead_s=0.01,
            total_s=4.61,
            metrics=self._sample_metrics(),
            process_max_rss_mb=512.0,
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            target = Path(tmpdir) / "nested" / "dir" / "profile.json"
            written = write_profile_json(report, target)

            self.assertEqual(written, target)
            self.assertTrue(target.exists())
            raw_text = target.read_text(encoding="utf-8")
            self.assertTrue(raw_text.endswith("\n"))
            self.assertIn("\n  ", raw_text)
            parsed = json.loads(raw_text)
            self.assertEqual(parsed, report.to_dict())


class ResourceAndMlxHelperTests(unittest.TestCase):
    def test_get_process_max_rss_mb_normalizes_macos_and_linux(self) -> None:
        with (
            patch("fonia.profiling.sys.platform", "darwin"),
            patch(
                "fonia.profiling.resource.getrusage",
                return_value=SimpleNamespace(ru_maxrss=256 * 1024 * 1024),
            ),
        ):
            self.assertAlmostEqual(get_process_max_rss_mb(), 256.0)

        with (
            patch("fonia.profiling.sys.platform", "linux"),
            patch(
                "fonia.profiling.resource.getrusage",
                return_value=SimpleNamespace(ru_maxrss=256 * 1024),
            ),
        ):
            self.assertAlmostEqual(get_process_max_rss_mb(), 256.0)

    def test_mlx_memory_helpers_fallback_when_mlx_unavailable(self) -> None:
        with patch.dict(sys.modules, {"mlx": None, "mlx.core": None}):
            reset_mlx_peak_memory()
            self.assertEqual(get_mlx_memory_mb(), (None, None))

    def test_mlx_memory_helpers_convert_bytes_to_mib(self) -> None:
        fake_mlx = types.ModuleType("mlx")
        fake_core = types.ModuleType("mlx.core")
        reset_mock = MagicMock()
        fake_core.__dict__.update(
            {
                "reset_peak_memory": reset_mock,
                "get_peak_memory": lambda: 512 * 1024 * 1024,
                "get_active_memory": lambda: 128 * 1024 * 1024,
            }
        )
        fake_mlx.__dict__["core"] = fake_core

        with patch.dict(sys.modules, {"mlx": fake_mlx, "mlx.core": fake_core}):
            reset_mlx_peak_memory()
            peak_mb, active_mb = get_mlx_memory_mb()

        reset_mock.assert_called_once()
        self.assertEqual(peak_mb, 512.0)
        self.assertEqual(active_mb, 128.0)


class DebugLoggingTests(unittest.TestCase):
    def tearDown(self) -> None:
        configure_debug_logging(False)

    def test_configure_debug_logging_writes_only_to_stderr_without_duplicates(self) -> None:
        stdout_buf = io.StringIO()
        stderr_buf = io.StringIO()

        with redirect_stdout(stdout_buf), redirect_stderr(stderr_buf):
            configure_debug_logging(True)
            configure_debug_logging(True)
            logging.getLogger("fonia.backend").debug("loaded %s", "model")

        self.assertEqual(stdout_buf.getvalue(), "")
        lines = stderr_buf.getvalue().splitlines()
        self.assertEqual(len(lines), 1)
        self.assertRegex(
            lines[0],
            re.compile(r"^\[\+\d+\.\d{3}s\] DEBUG backend: loaded model$"),
        )

    def test_configure_debug_logging_false_suppresses_output(self) -> None:
        stdout_buf = io.StringIO()
        stderr_buf = io.StringIO()

        with redirect_stdout(stdout_buf), redirect_stderr(stderr_buf):
            configure_debug_logging(True)
            configure_debug_logging(False)
            logging.getLogger("fonia.cli").debug("should not appear")

        self.assertEqual(stdout_buf.getvalue(), "")
        self.assertEqual(stderr_buf.getvalue(), "")


if __name__ == "__main__":
    unittest.main()
