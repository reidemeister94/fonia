from __future__ import annotations

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Any
from unittest.mock import patch

import numpy as np

from fonia import bench
from fonia.models import DEFAULT_LANGUAGE, DEFAULT_MODEL_ID, resolve_model_id


def _sample_env(git_sha: str) -> dict[str, Any]:
    return {
        "git_sha": git_sha,
        "git_dirty": False,
        "timestamp_utc": "2026-12-19T10:00:00+00:00",
        "machine": "Apple M3 Pro",
        "macos_version": "15.2",
        "python_version": "3.12.13",
        "mlx_version": "0.33.0",
        "mlx_audio_version": "0.6.12",
        "model_id": DEFAULT_MODEL_ID,
        "language": DEFAULT_LANGUAGE,
        "transcript_mode": "clean",
    }


def _sample_slice(duration_s: float, median_s: float, words: int) -> dict[str, Any]:
    return {
        "duration_s": duration_s,
        "median_s": median_s,
        "min_s": median_s - 0.01,
        "max_s": median_s + 0.02,
        "rtfx": duration_s / median_s,
        "word_count": words,
    }


def _sample_report(
    *,
    git_sha: str = "1111111111abcdef",
    cold_wall: float = 10.0,
    warm_wall: float = 4.0,
    warm_infer: float = 3.5,
    live_3s: float = 0.20,
    live_6s: float = 0.30,
    peak_gb: float = 4.5,
    transcript: str = "Nel mezzo del cammin di nostra vita, l'altro giorno.",
    noise_passed: bool = True,
) -> dict[str, Any]:
    words = len(bench.normalize_text(transcript))
    return {
        "environment": _sample_env(git_sha),
        "wrapper_overhead": {
            "direct_python": {"median_s": 0.025, "min_s": 0.020, "max_s": 0.030, "runs_s": [0.025]},
            "uv_run": {"median_s": 0.085, "min_s": 0.080, "max_s": 0.095, "runs_s": [0.085]},
            "uv_overhead_ms": 60.0,
        },
        "cold_cli": {
            "audio_duration_s": 240.0,
            "wall_median_s": cold_wall,
            "wall_min_s": cold_wall - 0.2,
            "wall_max_s": cold_wall + 0.3,
            "infer_median_s": warm_infer,
            "rtfx_total": 240.0 / cold_wall,
            "max_rss_gb": peak_gb,
            "mlx_peak_mem_gb": peak_gb - 0.2,
            "transcript": transcript,
            "word_count": words,
            "reference_wer": 0.01,
            "reference_cer": 0.005,
        },
        "warm_daemon_file": {
            "rpc_mode": "transcribe_file",
            "audio_duration_s": 240.0,
            "wall_median_s": warm_wall,
            "wall_min_s": warm_wall - 0.1,
            "wall_max_s": warm_wall + 0.2,
            "infer_median_s": warm_infer,
            "infer_min_s": warm_infer - 0.1,
            "infer_max_s": warm_infer + 0.1,
            "rtfx_total": 240.0 / warm_wall,
            "rtfx_inference": 240.0 / warm_infer,
            "gen_tok_per_s": 140.0,
            "mlx_peak_mem_gb": peak_gb - 0.1,
            "transcript": transcript,
            "word_count": words,
        },
        "warm_live_slices": {
            "3.0": _sample_slice(3.0, live_3s, 7),
            "6.0": _sample_slice(6.0, live_6s, 14),
        },
        "noise_hallucination_gate": {
            "file_60s": {
                "duration_s": 60.0,
                "wall_s": 0.8,
                "word_count": 0 if noise_passed else 2,
                "passed": noise_passed,
            },
            "live_5s": {"duration_s": 5.0, "wall_s": 0.15, "word_count": 0, "passed": True},
            "passed": noise_passed,
        },
    }


class TestTextMetrics(unittest.TestCase):
    def test_normalize_text_preserves_unicode_letters_digits_and_apostrophes(self) -> None:
        raw = "  Perché l\u2019altro giorno, un'idea (in citta\u0300) è un po' \u2014 \ufb01ne! '' "
        tokens = bench.normalize_text(raw)
        self.assertEqual(
            tokens,
            ["perché", "l'altro", "giorno", "un'idea", "in", "città", "è", "un", "po'", "fine"],
        )

        multilingual = "It's 2026: Über_Straße, ¿cómo estás? Montréal!"
        self.assertEqual(
            bench.normalize_text(multilingual),
            ["it's", "2026", "über", "straße", "cómo", "estás", "montréal"],
        )

    def test_levenshtein_distance_basic_and_symmetric(self) -> None:
        self.assertEqual(bench.levenshtein_distance([], []), 0)
        self.assertEqual(bench.levenshtein_distance(["a", "b"], []), 2)
        self.assertEqual(bench.levenshtein_distance([], ["a", "b", "c"]), 3)
        self.assertEqual(bench.levenshtein_distance("kitten", "sitting"), 3)
        self.assertEqual(bench.levenshtein_distance("sitting", "kitten"), 3)
        self.assertEqual(
            bench.levenshtein_distance(["uno", "due", "tre"], ["uno", "quattro", "tre", "cinque"]),
            2,
        )

    def test_compute_wer_and_cer_edge_cases(self) -> None:
        self.assertEqual(bench.compute_wer("", ""), 0.0)
        self.assertEqual(bench.compute_wer("   !!! ", ""), 0.0)
        self.assertEqual(bench.compute_wer("", "ciao"), 1.0)
        self.assertEqual(bench.compute_wer("ciao mondo", ""), 1.0)
        self.assertEqual(bench.compute_wer("Ciao, mondo!", "ciao mondo"), 0.0)
        self.assertAlmostEqual(
            bench.compute_wer("uno due tre quattro", "uno due cinque quattro"), 0.25
        )

        self.assertEqual(bench.compute_cer("", ""), 0.0)
        self.assertEqual(bench.compute_cer("", "abc"), 1.0)
        self.assertEqual(bench.compute_cer("Perche'?", "perche'"), 0.0)
        self.assertAlmostEqual(bench.compute_cer("casa", "cosa"), 0.25)

    def test_word_diff_hunks_formats_changes_and_caps_output(self) -> None:
        self.assertEqual(bench.word_diff_hunks("ciao mondo", "Ciao, mondo!"), [])

        hunks = bench.word_diff_hunks(
            "nel mezzo del cammin di nostra vita",
            "nel mezzo dal cammin di nostra bella vita",
            context=2,
        )
        self.assertEqual(len(hunks), 2)
        self.assertIn("[-del +dal]", hunks[0])
        self.assertIn("nel mezzo", hunks[0])
        self.assertIn("[+bella]", hunks[1])

        ref_many = " ".join(f"w{i}" for i in range(40))
        hyp_many = " ".join(f"x{i}" if i % 2 == 0 else f"w{i}" for i in range(40))
        capped = bench.word_diff_hunks(ref_many, hyp_many, context=1, max_hunks=5)
        self.assertEqual(len(capped), 5)


class TestSyntheticAudio(unittest.TestCase):
    def test_generate_pink_noise_determinism_dtype_length_and_rms(self) -> None:
        a = bench.generate_pink_noise(2.0, sample_rate=16000, rms=0.02, seed=42)
        b = bench.generate_pink_noise(2.0, sample_rate=16000, rms=0.02, seed=42)
        c = bench.generate_pink_noise(2.0, sample_rate=16000, rms=0.02, seed=99)

        self.assertEqual(a.dtype, np.float32)
        self.assertEqual(len(a), 32000)
        np.testing.assert_array_equal(a, b)
        self.assertFalse(np.array_equal(a, c))

        measured_rms = float(np.sqrt(np.mean(a.astype(np.float64) ** 2)))
        self.assertAlmostEqual(measured_rms, 0.02, places=3)

        empty = bench.generate_pink_noise(0.0)
        self.assertEqual(empty.dtype, np.float32)
        self.assertEqual(len(empty), 0)

    def test_extract_speech_slices_skips_leading_silence_and_truncates(self) -> None:
        sr = 16000
        leading_silence = np.zeros(2 * sr, dtype=np.float32)
        t = np.arange(8 * sr, dtype=np.float32) / sr
        tone = (0.2 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
        waveform = np.concatenate([leading_silence, tone])

        slices = bench.extract_speech_slices(
            waveform, sample_rate=sr, durations=(3.0, 6.0, 12.0, 25.0)
        )
        self.assertEqual(list(slices.keys()), [3.0, 6.0])
        self.assertEqual(len(slices[3.0]), 3 * sr)
        self.assertEqual(len(slices[6.0]), 6 * sr)
        self.assertGreaterEqual(float(np.sqrt(np.mean(slices[3.0][:1600] ** 2))), 0.01)

        self.assertEqual(bench.extract_speech_slices(np.zeros(5 * sr, dtype=np.float32)), {})
        self.assertEqual(bench.extract_speech_slices(np.empty(0, dtype=np.float32)), {})


class TestCompareAndCli(unittest.TestCase):
    def test_compare_reports_pass(self) -> None:
        baseline = _sample_report(
            cold_wall=10.0, warm_wall=4.0, warm_infer=3.5, live_3s=0.20, peak_gb=4.6
        )
        candidate = _sample_report(
            git_sha="2222222222abcdef",
            cold_wall=8.0,
            warm_wall=2.0,
            warm_infer=1.75,
            live_3s=0.10,
            peak_gb=4.4,
        )
        comp = bench.compare_reports(baseline, candidate, max_drift_wer=0.02, max_memory_gb=6.0)
        self.assertTrue(comp["passed"])
        self.assertEqual(comp["verdict"], "PASS")
        self.assertEqual(comp["failures"], [])
        self.assertAlmostEqual(comp["speedups"]["cold_cli"]["speedup"], 1.25)
        self.assertAlmostEqual(comp["speedups"]["warm_daemon_file"]["speedup"], 2.0)
        self.assertAlmostEqual(comp["speedups"]["warm_live_slices"]["3.0"]["speedup"], 2.0)
        self.assertAlmostEqual(comp["memory"]["delta_gb"], -0.2)
        self.assertEqual(comp["transcript_drift"]["wer"], 0.0)

    def test_compare_reports_fails_on_noise_gate(self) -> None:
        baseline = _sample_report()
        candidate = _sample_report(noise_passed=False)
        comp = bench.compare_reports(baseline, candidate)
        self.assertFalse(comp["passed"])
        self.assertEqual(comp["verdict"], "FAIL")
        self.assertFalse(comp["gates"]["noise_hallucination"])
        self.assertTrue(any("Noise hallucination" in msg for msg in comp["failures"]))

    def test_compare_reports_fails_on_memory_ceiling(self) -> None:
        baseline = _sample_report(peak_gb=4.5)
        candidate = _sample_report(peak_gb=6.8)
        comp = bench.compare_reports(baseline, candidate, max_memory_gb=6.0)
        self.assertFalse(comp["passed"])
        self.assertEqual(comp["verdict"], "FAIL")
        self.assertFalse(comp["gates"]["memory_ceiling"])
        self.assertTrue(any("peak memory" in msg.lower() for msg in comp["failures"]))

    def test_compare_reports_fails_on_drift_wer(self) -> None:
        baseline = _sample_report(transcript="uno due tre quattro cinque sei sette otto nove dieci")
        candidate = _sample_report(
            transcript="uno due tre quattro cinque sei sette otto nove venti"
        )
        comp = bench.compare_reports(baseline, candidate, max_drift_wer=0.05)
        self.assertFalse(comp["passed"])
        self.assertEqual(comp["verdict"], "FAIL")
        self.assertFalse(comp["gates"]["transcript_drift"])
        self.assertAlmostEqual(comp["transcript_drift"]["wer"], 0.1)
        self.assertTrue(comp["transcript_drift"]["hunks"])

    def test_markdown_formatters_render_expected_sections(self) -> None:
        report = _sample_report()
        bench_md = bench.format_benchmark_markdown(report)
        self.assertIn("# Benchmark Report", bench_md)
        self.assertIn("## Wrapper Overhead", bench_md)
        self.assertIn("## File Transcription", bench_md)
        self.assertIn("## Warm Live Slices", bench_md)
        self.assertIn("## Noise Hallucination Gate", bench_md)
        self.assertIn("Reference accuracy (`cold_cli`)", bench_md)

        comp = bench.compare_reports(
            _sample_report(transcript="ciao mondo uno due"),
            _sample_report(transcript="ciao universo uno due", peak_gb=7.0),
            max_drift_wer=0.05,
            max_memory_gb=6.0,
        )
        comp_md = bench.format_comparison_markdown(comp)
        self.assertIn("# Benchmark Comparison", comp_md)
        self.assertIn("## Latency & Speedup", comp_md)
        self.assertIn("## Transcript Drift", comp_md)
        self.assertIn("[-mondo +universo]", comp_md)
        self.assertIn("VERDICT: FAIL", comp_md)

    def test_markdown_formatter_notes_missing_audio_flag(self) -> None:
        report = {
            "environment": _sample_env("3333333333abcdef"),
            "config": {"audio": None, "runs": 1, "warmup": 0, "reference_provided": False},
            "wrapper_overhead": {
                "direct_python": {
                    "median_s": 0.025,
                    "min_s": 0.020,
                    "max_s": 0.030,
                    "runs_s": [0.025],
                },
            },
            "noise_hallucination_gate": {
                "file_60s": {"duration_s": 60.0, "wall_s": 0.8, "word_count": 0, "passed": True},
                "live_5s": {"duration_s": 5.0, "wall_s": 0.15, "word_count": 0, "passed": True},
                "passed": True,
            },
        }
        bench_md = bench.format_benchmark_markdown(report)
        self.assertIn(
            "Pass --audio <file> to include file transcription and warm live-slice benchmarks.",
            bench_md,
        )
        self.assertIn("## Noise Hallucination Gate", bench_md)

    def test_cli_compare_exit_codes_and_markdown_output(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            base_path = tmp_dir / "base.json"
            good_path = tmp_dir / "good.json"
            bad_path = tmp_dir / "bad.json"
            md_path = tmp_dir / "diff.md"

            base_path.write_text(json.dumps(_sample_report()), encoding="utf-8")
            good_path.write_text(json.dumps(_sample_report(warm_wall=2.5)), encoding="utf-8")
            bad_path.write_text(json.dumps(_sample_report(noise_passed=False)), encoding="utf-8")

            stdout_pass = io.StringIO()
            with redirect_stdout(stdout_pass):
                rc_pass = bench.main(
                    ["compare", str(base_path), str(good_path), "--markdown", str(md_path)]
                )
            self.assertEqual(rc_pass, 0)
            self.assertIn("VERDICT: PASS", stdout_pass.getvalue())
            self.assertTrue(md_path.is_file())
            self.assertIn("VERDICT: PASS", md_path.read_text(encoding="utf-8"))

            stdout_fail = io.StringIO()
            with redirect_stdout(stdout_fail):
                rc_fail = bench.main(["compare", str(base_path), str(bad_path)])
            self.assertEqual(rc_fail, 1)
            self.assertIn("VERDICT: FAIL", stdout_fail.getvalue())

            stderr_missing = io.StringIO()
            with redirect_stderr(stderr_missing):
                rc_missing = bench.main(["compare", str(tmp_dir / "nope.json"), str(good_path)])
            self.assertEqual(rc_missing, 1)

    def test_cli_defaults_to_run_subcommand_and_parses_macos_rss(self) -> None:
        self.assertEqual(bench._normalize_argv([]), ["run"])
        self.assertEqual(bench._normalize_argv(["--runs", "2"]), ["run", "--runs", "2"])
        self.assertEqual(bench._normalize_argv(["compare", "a", "b"]), ["compare", "a", "b"])
        self.assertEqual(
            bench._parse_macos_max_rss_bytes("  4831838208  maximum resident set size\n"),
            4831838208,
        )

        self.assertEqual(bench.build_parser().prog, "fonia bench")
        self.assertFalse(hasattr(bench, "DEFAULT_AUDIO_CANDIDATE"))

        with tempfile.TemporaryDirectory() as tmp:
            out_json = Path(tmp) / "out.json"
            out_md = Path(tmp) / "out.md"
            fake_report = _sample_report()
            stdout = io.StringIO()
            with (
                patch.object(bench, "run_benchmark", return_value=fake_report) as mock_run,
                redirect_stdout(stdout),
            ):
                rc = bench.main(
                    [
                        "-m",
                        "nano",
                        "-l",
                        "fr",
                        "--runs",
                        "1",
                        "--out",
                        str(out_json),
                        "--markdown",
                        str(out_md),
                    ]
                )
            self.assertEqual(rc, 0)
            mock_run.assert_called_once()
            self.assertIsNone(mock_run.call_args.kwargs["audio_path"])
            self.assertEqual(mock_run.call_args.kwargs["model_id"], resolve_model_id("nano"))
            self.assertEqual(mock_run.call_args.kwargs["language"], "fr")
            self.assertTrue(out_json.is_file())
            self.assertTrue(out_md.is_file())
            self.assertIn("# Benchmark Report", stdout.getvalue())

    def test_cold_cli_and_daemon_subprocesses_use_fonia_entrypoints(self) -> None:
        cmd = bench._build_cold_cli_command(
            Path("/usr/bin/python3"),
            Path("/tmp/sample.wav"),
            model_id=DEFAULT_MODEL_ID,
            language=DEFAULT_LANGUAGE,
            verbatim=True,
            profile_path=Path("/tmp/profile.json"),
            supported_flags={"--no-daemon", "--profile-json"},
        )
        self.assertIn("fonia", cmd)
        idx = cmd.index("fonia")
        self.assertEqual(cmd[idx - 1 : idx + 2], ["-m", "fonia", "transcribe"])
        self.assertIn("--no-daemon", cmd)
        self.assertIn("--profile-json", cmd)
        self.assertIn("--verbatim", cmd)

        with tempfile.TemporaryDirectory() as tmp:
            runtime_dir = Path(tmp)
            captured: dict[str, Any] = {}

            class _FakeProc:
                returncode: int | None = None

                def poll(self) -> int | None:
                    return None

            def _fake_popen(
                args: list[str], *, stdout: Any, stderr: Any, env: dict[str, str]
            ) -> _FakeProc:
                captured["args"] = args
                captured["env"] = env
                return _FakeProc()

            with (
                patch.object(bench.subprocess, "Popen", side_effect=_fake_popen),
                patch.object(bench, "wait_until_ready", return_value=True),
            ):
                _, socket_path = bench._start_isolated_daemon(
                    Path("/usr/bin/python3"),
                    runtime_dir,
                    model_id=DEFAULT_MODEL_ID,
                    language=DEFAULT_LANGUAGE,
                    verbatim=False,
                )

            self.assertEqual(socket_path, runtime_dir / "daemon.sock")
            self.assertEqual(
                captured["args"][:4],
                ["/usr/bin/python3", "-m", "fonia.daemon", "serve"],
            )
            self.assertEqual(captured["env"]["FONIA_RUNTIME_DIR"], str(runtime_dir))
            self.assertEqual(captured["env"]["FONIA_SOCKET"], str(runtime_dir / "daemon.sock"))


if __name__ == "__main__":
    unittest.main()
