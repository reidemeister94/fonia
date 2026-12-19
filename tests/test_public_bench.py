import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
import soundfile as sf

from fonia import bench
from fonia.audio import LoadedAudio
from fonia.public_bench import (
    PUBLIC_CHAPTER_ID,
    PUBLIC_CLIP_ID,
    PUBLIC_SPEAKER_ID,
    ensure_public_benchmark_clip,
    format_public_benchmark_markdown,
    parse_engine_list,
    run_public_benchmark,
)


class PublicBenchTests(unittest.TestCase):
    def test_parse_engine_list_deduplicates_and_rejects_unknown(self) -> None:
        specs = parse_engine_list("fonia, stock, fonia, whisper")
        self.assertEqual([spec.key for spec in specs], ["fonia", "stock", "whisper"])
        with self.assertRaises(ValueError):
            parse_engine_list("fonia,nonexistent")

    def test_ensure_public_benchmark_clip_downloads_caches_and_reuses(self) -> None:
        rows_payload = {
            "rows": [
                {
                    "row": {
                        "id": "6930-75918-0001",
                        "speaker_id": PUBLIC_SPEAKER_ID,
                        "chapter_id": PUBLIC_CHAPTER_ID,
                        "text": "SECOND UTTERANCE",
                        "audio": [{"src": "https://example.test/2.wav"}],
                    }
                },
                {
                    "row": {
                        "id": "6930-75918-0000",
                        "speaker_id": PUBLIC_SPEAKER_ID,
                        "chapter_id": PUBLIC_CHAPTER_ID,
                        "text": "FIRST UTTERANCE",
                        "audio": [{"src": "https://example.test/1.wav"}],
                    }
                },
                {
                    "row": {
                        "id": "9999-00000-0000",
                        "speaker_id": 9999,
                        "chapter_id": 0,
                        "text": "IGNORED",
                        "audio": [{"src": "https://example.test/ignored.wav"}],
                    }
                },
            ]
        }
        fake_loaded = LoadedAudio(
            samples=np.zeros(8000, dtype=np.float32),
            sample_rate=16000,
            duration_seconds=0.5,
            strategy="stdin_ffmpeg_pipe",
        )

        def fake_get(url: str, *, timeout: float = 30.0) -> bytes:
            if "datasets-server" in url:
                return json.dumps(rows_payload).encode("utf-8")
            return b"fake-audio-bytes"

        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp)
            with (
                patch("fonia.public_bench._http_get_bytes", side_effect=fake_get) as get_mock,
                patch("fonia.public_bench.load_audio_from_bytes", return_value=fake_loaded),
            ):
                wav_path, ref_path = ensure_public_benchmark_clip(cache_dir)
                self.assertEqual(wav_path.name, f"{PUBLIC_CLIP_ID}.wav")
                self.assertTrue(wav_path.is_file())
                self.assertEqual(
                    ref_path.read_text(encoding="utf-8").strip(),
                    "FIRST UTTERANCE SECOND UTTERANCE",
                )
                self.assertEqual(get_mock.call_count, 3)

                # Second call reuses cache with zero HTTP calls.
                wav_path_2, ref_path_2 = ensure_public_benchmark_clip(cache_dir)
                self.assertEqual(wav_path_2, wav_path)
                self.assertEqual(ref_path_2, ref_path)
                self.assertEqual(get_mock.call_count, 3)

    def test_run_public_benchmark_and_cli_dispatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wav = Path(tmp) / "clip.wav"
            ref = Path(tmp) / "clip.txt"
            out_json = Path(tmp) / "report.json"
            sf.write(str(wav), np.zeros(16000, dtype=np.float32), 16000, subtype="PCM_16")
            ref.write_text("hello world\n", encoding="utf-8")

            worker_results = [
                {
                    "engine": "fonia",
                    "label": "Fonia batched MLX (Cohere 2 8-bit)",
                    "model_id": "mlx-community/cohere-transcribe-2.0-8bit",
                    "load_s": 0.5,
                    "runs_s": [0.2],
                    "median_s": 0.2,
                    "min_s": 0.2,
                    "max_s": 0.2,
                    "rtfx": 5.0,
                    "peak_gib": 2.9,
                    "active_gib": 2.3,
                    "noise_words": 0,
                    "transcript": "Hello world.",
                },
                {
                    "engine": "stock",
                    "label": "Stock mlx-audio (Cohere 2 8-bit)",
                    "model_id": "mlx-community/cohere-transcribe-2.0-8bit",
                    "load_s": 0.6,
                    "runs_s": [0.4],
                    "median_s": 0.4,
                    "min_s": 0.4,
                    "max_s": 0.4,
                    "rtfx": 2.5,
                    "peak_gib": 3.1,
                    "active_gib": 2.4,
                    "noise_words": 0,
                    "transcript": "Hello world.",
                },
            ]

            stdout = io.StringIO()
            with (
                patch("fonia.public_bench._run_engine_subprocess", side_effect=worker_results),
                redirect_stdout(stdout),
                redirect_stderr(io.StringIO()),
            ):
                exit_code = bench.main(
                    [
                        "public",
                        "--engines",
                        "fonia,stock",
                        "--audio",
                        str(wav),
                        "--reference",
                        str(ref),
                        "--runs",
                        "1",
                        "--warmup",
                        "0",
                        "--out",
                        str(out_json),
                    ]
                )

            self.assertEqual(exit_code, 0)
            md = stdout.getvalue()
            self.assertIn("# Fonia Reproducible Public Benchmark", md)
            self.assertIn("Fonia batched MLX (Cohere 2 8-bit)", md)
            self.assertIn("0.00%", md)
            saved = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(len(saved["results"]), 2)
            self.assertEqual(saved["results"][0]["wer"], 0.0)

    def test_format_public_benchmark_markdown_handles_missing_optional_fields(self) -> None:
        report = run_public_benchmark
        self.assertTrue(callable(report))
        md = format_public_benchmark_markdown(
            {
                "environment": {"machine": "Apple M4 Pro", "macos_version": "15.0"},
                "audio": {"source": "clip.wav", "duration_s": 10.0, "reference_words": None},
                "config": {"runs": 1, "warmup": 0},
                "results": [
                    {
                        "label": "Engine A",
                        "median_s": 1.0,
                        "rtfx": 10.0,
                        "peak_gib": None,
                        "active_gib": None,
                        "wer": None,
                        "cer": None,
                        "noise_words": None,
                    }
                ],
            }
        )
        self.assertIn("| Engine A | 1.00 s | 10.0x RT | n/a | n/a | n/a | n/a | n/a |", md)


if __name__ == "__main__":
    unittest.main()
