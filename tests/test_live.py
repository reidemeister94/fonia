import io
import itertools
import sys
import tempfile
import threading
import time
import types
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

import numpy as np

from fonia.live import (
    LATIN_SCRIPT_LANGUAGES,
    AudioSegment,
    LiveStatusDisplay,
    LiveTranscriptionError,
    LiveTranscriptionWorker,
    SpeechSegmenter,
    append_live_markdown_chunk,
    audio_rms,
    iter_microphone_chunks,
    non_latin_letter_ratio,
    should_emit_live_text,
    should_transcribe_chunk,
    write_live_markdown_header,
)


class _FakeTTYStream(io.StringIO):
    def __init__(self, *, tty: bool) -> None:
        super().__init__()
        self._tty = tty

    def isatty(self) -> bool:
        return self._tty


class LiveTests(unittest.TestCase):
    def test_audio_rms_returns_zero_for_empty_audio(self) -> None:
        self.assertEqual(audio_rms([]), 0.0)

    def test_should_transcribe_chunk_skips_silence(self) -> None:
        self.assertFalse(should_transcribe_chunk([0.0, 0.0, 0.0], threshold=0.01))
        self.assertTrue(should_transcribe_chunk([0.0, 0.5, 0.0], threshold=0.01))

    def test_segmenter_keeps_short_pause_inside_same_segment(self) -> None:
        segmenter = SpeechSegmenter(
            sample_rate=4,
            silence_threshold=0.1,
            pause_seconds=1.0,
            min_speech_seconds=0.5,
            max_segment_seconds=10.0,
            pre_roll_seconds=0.0,
        )

        outputs = []
        outputs.extend(segmenter.add_frame([0.5, 0.5]))
        outputs.extend(segmenter.add_frame([0.0, 0.0]))
        outputs.extend(segmenter.add_frame([0.5, 0.5]))
        outputs.extend(segmenter.add_frame([0.0, 0.0]))
        outputs.extend(segmenter.add_frame([0.0, 0.0]))

        self.assertEqual(len(outputs), 1)
        self.assertEqual(list(outputs[0].samples), [0.5, 0.5, 0.0, 0.0, 0.5, 0.5])
        self.assertEqual(outputs[0].speech_seconds, 1.0)

    def test_segmenter_discards_short_noise(self) -> None:
        segmenter = SpeechSegmenter(
            sample_rate=4,
            silence_threshold=0.1,
            pause_seconds=0.5,
            min_speech_seconds=1.0,
            max_segment_seconds=10.0,
            pre_roll_seconds=0.0,
        )

        outputs = []
        outputs.extend(segmenter.add_frame([0.5, 0.5]))
        outputs.extend(segmenter.add_frame([0.0, 0.0]))

        self.assertEqual(outputs, [])

    def test_non_latin_letter_ratio_detects_arabic_output(self) -> None:
        self.assertGreater(non_latin_letter_ratio("مرحبا"), 0.9)
        self.assertEqual(non_latin_letter_ratio("perche funziona"), 0.0)

    def test_live_text_filter_rejects_noise_hallucinations(self) -> None:
        segment = AudioSegment(
            samples=[],
            duration_seconds=1.0,
            speech_seconds=1.0,
            voiced_frames=4,
            total_frames=4,
        )

        self.assertFalse(should_emit_live_text("شكرا", language="it", segment=segment))
        self.assertFalse(should_emit_live_text("Thank you.", language="it", segment=segment))
        self.assertFalse(should_emit_live_text("Pausa.", language="it", segment=segment))

    def test_live_text_filter_keeps_italian_sentence(self) -> None:
        segment = AudioSegment(
            samples=[],
            duration_seconds=3.0,
            speech_seconds=2.5,
            voiced_frames=8,
            total_frames=10,
        )

        self.assertTrue(
            should_emit_live_text(
                "Pero mi sembra che adesso funzioni meglio.",
                language="it",
                segment=segment,
            )
        )

    def test_live_markdown_appends_chunks(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir) / "live.md"

            write_live_markdown_header(
                output_path,
                model_id="model/id",
                language="it",
                chunk_seconds=5.0,
            )
            append_live_markdown_chunk(output_path, "Primo pezzo.")
            append_live_markdown_chunk(output_path, "Secondo pezzo.")

            content = output_path.read_text(encoding="utf-8")

        self.assertIn("# Live Transcript", content)
        self.assertIn("- Model: `model/id`", content)
        self.assertIn("- Language: `it`", content)
        self.assertIn("- Max segment seconds: `5.0`", content)
        self.assertIn("- Started: `", content)
        self.assertIn("## Text", content)
        self.assertIn("Primo pezzo.\n\nSecondo pezzo.", content)

    def test_audio_segment_voiced_ratio(self) -> None:
        empty = AudioSegment(
            samples=[],
            duration_seconds=0.0,
            speech_seconds=0.0,
            voiced_frames=0,
            total_frames=0,
        )
        partial = AudioSegment(
            samples=[0.5, 0.0],
            duration_seconds=1.0,
            speech_seconds=0.5,
            voiced_frames=1,
            total_frames=4,
        )
        self.assertEqual(empty.voiced_ratio, 0.0)
        self.assertAlmostEqual(partial.voiced_ratio, 0.25)

    def test_segmenter_prepends_and_caps_pre_roll(self) -> None:
        segmenter = SpeechSegmenter(
            sample_rate=4,
            silence_threshold=0.1,
            pause_seconds=0.5,
            min_speech_seconds=0.5,
            max_segment_seconds=10.0,
            pre_roll_seconds=0.5,
        )

        segmenter.add_frame([0.01, 0.01])
        segmenter.add_frame([0.02, 0.02])
        segmenter.add_frame([0.5, 0.5])
        outputs = segmenter.add_frame([0.0, 0.0])

        self.assertEqual(len(outputs), 1)
        self.assertEqual(list(outputs[0].samples), [0.02, 0.02, 0.5, 0.5])
        self.assertAlmostEqual(outputs[0].speech_seconds, 0.5)
        self.assertAlmostEqual(outputs[0].duration_seconds, 1.0)

    def test_segmenter_retains_post_roll_frames(self) -> None:
        segmenter = SpeechSegmenter(
            sample_rate=4,
            silence_threshold=0.1,
            pause_seconds=1.0,
            min_speech_seconds=0.5,
            max_segment_seconds=10.0,
            pre_roll_seconds=0.0,
            post_roll_seconds=0.5,
        )

        segmenter.add_frame([0.5, 0.5])
        self.assertEqual(segmenter.add_frame([0.01, 0.01]), [])
        outputs = segmenter.add_frame([0.02, 0.02])

        self.assertEqual(len(outputs), 1)
        self.assertEqual(list(outputs[0].samples), [0.5, 0.5, 0.01, 0.01])
        self.assertAlmostEqual(outputs[0].speech_seconds, 0.5)
        self.assertAlmostEqual(outputs[0].duration_seconds, 1.0)

    def test_segmenter_hysteresis_keeps_soft_trailing_frame_voiced(self) -> None:
        segmenter = SpeechSegmenter(
            sample_rate=4,
            silence_threshold=0.1,
            pause_seconds=0.5,
            min_speech_seconds=0.5,
            max_segment_seconds=10.0,
            pre_roll_seconds=0.0,
            continue_threshold_ratio=0.65,
        )

        # Idle frame below 0.1 does not start a segment.
        self.assertEqual(segmenter.add_frame([0.08, 0.08]), [])
        self.assertFalse(segmenter.is_active)

        # Loud frame starts segment; subsequent 0.08 frame (>= 0.065) stays voiced.
        self.assertEqual(segmenter.add_frame([0.5, 0.5]), [])
        self.assertTrue(segmenter.is_active)
        self.assertEqual(segmenter.add_frame([0.08, 0.08]), [])
        self.assertAlmostEqual(segmenter.speech_seconds, 1.0)
        self.assertAlmostEqual(segmenter.last_rms, 0.08)

        outputs = segmenter.add_frame([0.0, 0.0])
        self.assertEqual(len(outputs), 1)
        self.assertEqual(list(outputs[0].samples), [0.5, 0.5, 0.08, 0.08])
        self.assertEqual(outputs[0].voiced_frames, 2)

    def test_segmenter_soft_splits_near_max_segment_seconds(self) -> None:
        segmenter = SpeechSegmenter(
            sample_rate=4,
            silence_threshold=0.1,
            pause_seconds=2.0,
            min_speech_seconds=0.5,
            max_segment_seconds=5.0,
            pre_roll_seconds=0.0,
            soft_split_ratio=0.8,
            soft_split_pause_seconds=0.5,
        )

        # 7 voiced frames = 3.5 s (< 4.0 s soft-split mark), then 1 silent frame = 4.0 s total.
        for _ in range(7):
            self.assertEqual(segmenter.add_frame([0.5, 0.5]), [])
        outputs = segmenter.add_frame([0.0, 0.0])

        self.assertEqual(len(outputs), 1)
        self.assertAlmostEqual(outputs[0].speech_seconds, 3.5)
        self.assertFalse(segmenter.is_active)

    def test_segmenter_hard_cut_keeps_last_frame_as_pre_roll(self) -> None:
        segmenter = SpeechSegmenter(
            sample_rate=4,
            silence_threshold=0.1,
            pause_seconds=2.0,
            min_speech_seconds=0.5,
            max_segment_seconds=1.5,
            pre_roll_seconds=0.5,
        )

        self.assertEqual(segmenter.add_frame([0.2, 0.2]), [])
        self.assertEqual(segmenter.add_frame([0.3, 0.3]), [])
        first = segmenter.add_frame([0.4, 0.4])

        self.assertEqual(len(first), 1)
        self.assertEqual(list(first[0].samples), [0.2, 0.2, 0.3, 0.3, 0.4, 0.4])

        # Next segment starts with the hard-cut boundary frame prepended from pre-roll.
        self.assertEqual(segmenter.add_frame([0.5, 0.5]), [])
        second = segmenter.flush()
        self.assertEqual(len(second), 1)
        self.assertEqual(list(second[0].samples), [0.4, 0.4, 0.5, 0.5])

    def test_segmenter_adaptive_silence_raises_threshold_in_noisy_room(self) -> None:
        segmenter = SpeechSegmenter(
            sample_rate=4,
            silence_threshold=0.01,
            pause_seconds=1.0,
            min_speech_seconds=0.5,
            max_segment_seconds=10.0,
            pre_roll_seconds=0.0,
            adaptive_silence=True,
        )

        self.assertAlmostEqual(segmenter.effective_threshold, 0.01)

        # Idle ambient hum starts just below base threshold, raising effective threshold to 0.02.
        segmenter.add_frame([0.008, 0.008])
        self.assertGreater(segmenter.effective_threshold, 0.015)

        # Room noise climbs to 0.015; adaptive floor tracks it instead of false-triggering speech.
        for _ in range(12):
            self.assertEqual(segmenter.add_frame([0.015, 0.015]), [])
            self.assertFalse(segmenter.is_active)

        self.assertGreater(segmenter.effective_threshold, 0.03)

        # Real speech well above the adapted floor activates normally.
        segmenter.add_frame([0.1, 0.1])
        self.assertTrue(segmenter.is_active)

    def test_segmenter_validates_parameters_in_post_init(self) -> None:
        base: dict[str, Any] = {
            "sample_rate": 16000,
            "silence_threshold": 0.01,
            "pause_seconds": 1.0,
            "min_speech_seconds": 0.5,
            "max_segment_seconds": 10.0,
        }
        invalid_cases: list[dict[str, Any]] = [
            {"sample_rate": 0},
            {"pause_seconds": 0.0},
            {"min_speech_seconds": -0.5},
            {"max_segment_seconds": 0.0},
            {"pre_roll_seconds": -0.1},
            {"post_roll_seconds": -0.1},
            {"continue_threshold_ratio": 0.0},
            {"continue_threshold_ratio": 1.1},
            {"soft_split_ratio": 0.0},
            {"soft_split_ratio": 1.5},
            {"soft_split_pause_seconds": -0.1},
        ]
        for overrides in invalid_cases:
            with self.subTest(overrides=overrides), self.assertRaises(LiveTranscriptionError):
                SpeechSegmenter(**(base | overrides))

    def test_should_emit_live_text_boundaries(self) -> None:
        short_seg = AudioSegment([], 1.0, 1.0, 4, 4)
        medium_seg = AudioSegment([], 1.6, 1.6, 6, 6)
        long_seg = AudioSegment([], 2.2, 2.2, 8, 8)

        self.assertFalse(should_emit_live_text("   ", language="it", segment=long_seg))
        self.assertTrue(
            should_emit_live_text(
                "Thank you.", language="it", segment=short_seg, filter_enabled=False
            )
        )
        # 1-word boundary: rejected under 2.0s, accepted at >= 2.0s.
        self.assertFalse(should_emit_live_text("Ciao.", language="it", segment=medium_seg))
        self.assertTrue(should_emit_live_text("Ciao.", language="it", segment=long_seg))
        # 2-word boundary: rejected under 1.5s, accepted at >= 1.5s.
        self.assertFalse(should_emit_live_text("Va bene.", language="it", segment=short_seg))
        self.assertTrue(should_emit_live_text("Va bene.", language="it", segment=medium_seg))
        # Non-Latin scripts are preserved when language is auto or a non-Latin language.
        self.assertTrue(
            should_emit_live_text("مرحبا بكم في هذا العرض", language="ar", segment=long_seg)
        )

    def test_live_text_filter_preserves_multilingual_non_latin_scripts(self) -> None:
        segment = AudioSegment([], 2.5, 2.5, 10, 10)
        multilingual_cases = [
            ("مرحبا بكم في هذا العرض", "ar"),
            ("こんにちは世界です", "ja"),
            ("你好世界今天天气不错", "zh"),
        ]

        for text, language in multilingual_cases:
            with self.subTest(language=language, text=text):
                self.assertTrue(should_emit_live_text(text, language=language, segment=segment))
                self.assertTrue(should_emit_live_text(text, language="auto", segment=segment))

        for latin_language in ("it", "en"):
            with self.subTest(latin_language=latin_language):
                self.assertIn(latin_language, LATIN_SCRIPT_LANGUAGES)
                self.assertFalse(
                    should_emit_live_text(
                        "مرحبا بكم في هذا العرض",
                        language=latin_language,
                        segment=segment,
                    )
                )

    def test_iter_microphone_chunks_handles_fragmented_oversized_and_overflow(self) -> None:
        callbacks_payloads = [
            (np.array([[1.0], [2.0]], dtype=np.float32), SimpleNamespace(input_overflow=False)),
            (np.array([[3.0]], dtype=np.float32), SimpleNamespace(input_overflow=True)),
            (
                np.array([[4.0], [5.0], [6.0], [7.0], [8.0], [9.0]], dtype=np.float32),
                SimpleNamespace(input_overflow=True),
            ),
            (np.array([[10.0], [11.0]], dtype=np.float32), SimpleNamespace(input_overflow=False)),
        ]

        class FakeInputStream:
            def __init__(self, *, callback, **kwargs) -> None:
                self._callback = callback
                self.kwargs = kwargs

            def __enter__(self):
                for block, status in callbacks_payloads:
                    self._callback(block, len(block), None, status)
                return self

            def __exit__(self, exc_type, exc, tb) -> None:
                return None

        class FakeSoundDevice(types.ModuleType):
            InputStream = FakeInputStream

        fake_sd = FakeSoundDevice("sounddevice")

        stderr_buf = io.StringIO()
        with (
            mock.patch.dict(sys.modules, {"sounddevice": fake_sd}),
            redirect_stderr(stderr_buf),
        ):
            # max_queue_size=3 drops the 4th callback before consumer drains.
            chunks = list(
                itertools.islice(
                    iter_microphone_chunks(sample_rate=4, chunk_seconds=1.0, max_queue_size=3),
                    2,
                )
            )

        self.assertEqual(len(chunks), 2)
        self.assertEqual(chunks[0].tolist(), [1.0, 2.0, 3.0, 4.0])
        self.assertEqual(chunks[1].tolist(), [5.0, 6.0, 7.0, 8.0])
        # Throttled warning emitted once for both overflow and dropped callback.
        warnings = [line for line in stderr_buf.getvalue().splitlines() if "Audio warning" in line]
        self.assertEqual(len(warnings), 1)
        self.assertIn("microphone overflow (2)", warnings[0])
        self.assertIn("dropped frames (1)", warnings[0])

    def test_iter_microphone_chunks_rejects_non_positive_frame_seconds(self) -> None:
        with self.assertRaises(LiveTranscriptionError) as ctx:
            next(iter_microphone_chunks(sample_rate=16000, chunk_seconds=0.0))
        self.assertIn("--live-frame-seconds", str(ctx.exception))

    def test_worker_preserves_fifo_order_and_drains_cleanly(self) -> None:
        results: list[tuple[float, str, float]] = []

        def fake_transcribe(segment: AudioSegment) -> str:
            return f"seg-{int(segment.duration_seconds)}"

        def on_result(segment: AudioSegment, text: str, latency_s: float) -> None:
            results.append((segment.duration_seconds, text, latency_s))

        worker = LiveTranscriptionWorker(transcribe=fake_transcribe, on_result=on_result)
        for idx in range(1, 5):
            submitted = worker.submit(AudioSegment([0.5], float(idx), 1.0, 1, 1))
            self.assertTrue(submitted)

        worker.close(drain=True, timeout=5.0)
        worker.raise_if_failed()

        self.assertEqual([text for _, text, _ in results], ["seg-1", "seg-2", "seg-3", "seg-4"])
        self.assertEqual(worker.pending_count, 0)
        self.assertIsNotNone(worker.last_latency_s)
        self.assertEqual(worker.dropped_segments, 0)

    def test_worker_fast_abort_clears_queue_and_suppresses_callbacks(self) -> None:
        started = threading.Event()
        release = threading.Event()
        results: list[str] = []

        def slow_transcribe(segment: AudioSegment) -> str:
            started.set()
            release.wait(timeout=2.0)
            return f"seg-{int(segment.duration_seconds)}"

        worker = LiveTranscriptionWorker(
            transcribe=slow_transcribe,
            on_result=lambda _seg, text, _lat: results.append(text),
            max_queue_size=4,
        )
        worker.submit(AudioSegment([0.5], 1.0, 1.0, 1, 1))
        self.assertTrue(started.wait(timeout=2.0))
        worker.submit(AudioSegment([0.5], 2.0, 1.0, 1, 1))
        worker.submit(AudioSegment([0.5], 3.0, 1.0, 1, 1))

        worker.close(drain=False, timeout=0.05)
        release.set()

        self.assertEqual(results, [])
        self.assertFalse(worker.submit(AudioSegment([0.5], 4.0, 1.0, 1, 1)))

    def test_worker_drops_oldest_when_queue_full(self) -> None:
        started = threading.Event()
        release = threading.Event()
        seen: list[int] = []

        def controlled_transcribe(segment: AudioSegment) -> str:
            val = int(segment.duration_seconds)
            if val == 1:
                started.set()
                release.wait(timeout=2.0)
            return f"seg-{val}"

        stderr_buf = io.StringIO()
        with redirect_stderr(stderr_buf):
            worker = LiveTranscriptionWorker(
                transcribe=controlled_transcribe,
                on_result=lambda seg, _text, _lat: seen.append(int(seg.duration_seconds)),
                max_queue_size=1,
                drop_oldest=True,
            )
            worker.submit(AudioSegment([0.5], 1.0, 1.0, 1, 1))
            self.assertTrue(started.wait(timeout=2.0))
            # Queue capacity is 1: submitting seg 2 then seg 3 drops seg 2.
            worker.submit(AudioSegment([0.5], 2.0, 1.0, 1, 1))
            worker.submit(AudioSegment([0.5], 3.0, 1.0, 1, 1))
            release.set()
            worker.close(drain=True, timeout=5.0)

        self.assertEqual(worker.dropped_segments, 1)
        self.assertEqual(seen, [1, 3])
        self.assertIn("transcription queue full", stderr_buf.getvalue())

    def test_worker_propagates_exception_via_raise_if_failed(self) -> None:
        def failing_transcribe(_segment: AudioSegment) -> str:
            raise LiveTranscriptionError("server down")

        worker = LiveTranscriptionWorker(
            transcribe=failing_transcribe,
            on_result=lambda _seg, _text, _lat: None,
        )
        worker.submit(AudioSegment([0.5], 1.0, 1.0, 1, 1))
        worker.close(drain=True, timeout=5.0)

        with self.assertRaises(LiveTranscriptionError) as ctx:
            worker.raise_if_failed()
        self.assertIn("server down", str(ctx.exception))

    def test_status_display_noop_on_non_tty_and_clears_on_tty(self) -> None:
        non_tty = _FakeTTYStream(tty=False)
        display_off = LiveStatusDisplay(stream=non_tty)
        self.assertFalse(display_off.enabled)
        display_off.update("listening", rms=0.005, threshold=0.008)
        display_off.clear()
        self.assertEqual(non_tty.getvalue(), "")

        tty = _FakeTTYStream(tty=True)
        display = LiveStatusDisplay(stream=tty)
        self.assertTrue(display.enabled)
        display.update(
            "speaking",
            rms=0.031,
            threshold=0.008,
            segment_s=3.5,
            queue_depth=2,
            last_latency_s=0.18,
        )
        display.clear()
        # Second clear is a no-op because line is already cleared.
        after_first_clear = tty.getvalue()
        display.clear()
        self.assertEqual(tty.getvalue(), after_first_clear)
        self.assertIn(
            "\r[speaking 3.5s | RMS 0.031 / 0.008 | queue: 2 | last: 0.18s]\033[K",
            tty.getvalue(),
        )
        self.assertTrue(tty.getvalue().endswith("\r\033[K"))

    def test_status_display_skips_duplicate_frames_and_suspends_atomically(self) -> None:
        tty = _FakeTTYStream(tty=True)
        display = LiveStatusDisplay(stream=tty)

        display.update("listening", rms=0.003, threshold=0.008)
        after_first = tty.getvalue()
        display.update("listening", rms=0.003, threshold=0.008)
        self.assertEqual(tty.getvalue(), after_first)

        display.clear()
        after_clear = tty.getvalue()
        display.update("listening", rms=0.003, threshold=0.008)
        self.assertNotEqual(tty.getvalue(), after_clear)

        entered = threading.Event()
        updater_done = threading.Event()

        def concurrent_update() -> None:
            entered.wait(timeout=2.0)
            display.update("listening", rms=0.004, threshold=0.008)
            updater_done.set()

        thread = threading.Thread(target=concurrent_update)
        thread.start()

        with display.suspend():
            entered.set()
            time.sleep(0.05)
            # Concurrent update must wait until suspend exits.
            self.assertFalse(updater_done.is_set())
            tty.write("transcript line\n")

        thread.join(timeout=2.0)
        self.assertTrue(updater_done.is_set())
        rendered = tty.getvalue()
        transcript_pos = rendered.index("transcript line\n")
        post_update_pos = rendered.index("[listening | RMS 0.004 / 0.008]")
        self.assertLess(transcript_pos, post_update_pos)


if __name__ == "__main__":
    unittest.main()
