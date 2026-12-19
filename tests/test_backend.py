from __future__ import annotations

import unittest
from pathlib import Path
from unittest.mock import patch

import mlx.core as mx
import numpy as np

from fonia.audio import LoadedAudio
from fonia.backend import (
    BF16_MODEL_ID,
    DEFAULT_MODEL_ID,
    SpeechTranscriber,
    TranscriptionError,
    TranscriptionResult,
    load_mlx_model,
    transcribe_audio,
    transcribe_audio_detailed,
)
from fonia.profiling import TranscriptionMetrics


class FakeMlxResult:
    def __init__(
        self,
        text: str,
        *,
        prompt_tokens: int = 0,
        generation_tokens: int = 0,
        total_tokens: int = 0,
        total_time: float = 0.0,
        segments: list[dict[str, object]] | None = None,
    ) -> None:
        self.text = text
        self.prompt_tokens = prompt_tokens
        self.generation_tokens = generation_tokens
        self.total_tokens = total_tokens
        self.total_time = total_time
        self.segments = segments


class FakeMlxModel:
    def __init__(
        self,
        text: str = " Transcribed text. ",
        *,
        result_factory=None,
    ) -> None:
        self.text = text
        self.result_factory = result_factory
        self.calls: list[tuple[object, dict[str, object]]] = []

    def generate(self, audio: object, **kwargs: object) -> FakeMlxResult:
        self.calls.append((audio, kwargs))
        if self.result_factory is not None:
            return self.result_factory(audio, kwargs)
        return FakeMlxResult(self.text)


class ParakeetTDT:
    """Fake mirroring mlx_audio.stt.models.parakeet.parakeet.ParakeetTDT."""

    def __init__(self, text: str = " Parakeet transcript. ") -> None:
        self.text = text
        self.calls: list[tuple[object, dict[str, object]]] = []

    def generate(
        self,
        audio: str | Path | mx.array,
        *,
        dtype: object = mx.bfloat16,
        chunk_duration: float | None = None,
        **kwargs: object,
    ) -> FakeMlxResult:
        del dtype, chunk_duration
        self.calls.append((audio, kwargs))
        return FakeMlxResult(self.text)


class MlxArrayOnlyModel:
    """Non-Parakeet model whose generate signature requires mx.array."""

    def __init__(self) -> None:
        self.calls: list[tuple[object, dict[str, object]]] = []

    def generate(self, audio: str | mx.array, *, stream: bool = False) -> FakeMlxResult:
        del stream
        self.calls.append((audio, {}))
        return FakeMlxResult("OK")


class FakeWhisperModel:
    """Fake mirroring mlx_audio.stt.models.whisper.whisper.Model."""

    def __init__(self, text: str = " Whisper transcript. ") -> None:
        self.text = text
        self.calls: list[tuple[object, dict[str, object]]] = []

    def generate(
        self,
        audio: str | np.ndarray | mx.array,
        *,
        verbose: bool | None = None,
        language: str | None = None,
        task: str = "transcribe",
        **decode_options: object,
    ) -> FakeMlxResult:
        del verbose, task
        self.calls.append((audio, {"language": language, **decode_options}))
        return FakeMlxResult(self.text)


class Qwen3ASRModel:
    """Fake mirroring mlx_audio.stt.models.qwen3_asr.qwen3_asr.Qwen3ASRModel."""

    def __init__(self, text: str = " Qwen transcript. ") -> None:
        self.text = text
        self.calls: list[tuple[object, dict[str, object]]] = []

    def generate(
        self,
        audio: str | mx.array | np.ndarray,
        *,
        max_tokens: int = 8192,
        language: str | None = None,
        **kwargs: object,
    ) -> FakeMlxResult:
        self.calls.append((audio, {"language": language, "max_tokens": max_tokens, **kwargs}))
        return FakeMlxResult(self.text)


class FakeCohereSignatureModel:
    """Fake mirroring Cohere's explicit generate parameters."""

    def __init__(self, text: str = " Cohere fallback. ") -> None:
        self.text = text
        self.calls: list[tuple[object, dict[str, object]]] = []

    def generate(
        self,
        audio: object,
        *,
        language: str = "auto",
        transcript_mode: str = "clean",
        max_tokens: int = 1024,
        sample_rate: int | None = None,
        **kwargs: object,
    ) -> FakeMlxResult:
        self.calls.append(
            (
                audio,
                {
                    "language": language,
                    "transcript_mode": transcript_mode,
                    "max_tokens": max_tokens,
                    "sample_rate": sample_rate,
                    **kwargs,
                },
            )
        )
        return FakeMlxResult(self.text)


class BackendTests(unittest.TestCase):
    def test_default_and_bf16_model_ids(self) -> None:
        self.assertEqual(DEFAULT_MODEL_ID, "mlx-community/cohere-transcribe-2.0-8bit")
        self.assertEqual(BF16_MODEL_ID, "CohereLabs/cohere-transcribe-2.0")

    @patch("fonia.backend.load_mlx_model")
    def test_file_transcription_uses_8bit_transcribe_2_with_auto_language_by_default(
        self, load_model
    ) -> None:
        model = FakeMlxModel()
        load_model.return_value = model
        transcriber = SpeechTranscriber()

        text = transcriber.transcribe_file(Path("/tmp/audio.wav"))

        self.assertEqual(text, "Transcribed text.")
        load_model.assert_called_once_with("mlx-community/cohere-transcribe-2.0-8bit")
        self.assertEqual(
            model.calls,
            [
                (
                    "/tmp/audio.wav",
                    {"language": "auto", "transcript_mode": "clean", "max_tokens": 512},
                )
            ],
        )

    @patch("fonia.backend.load_mlx_model")
    def test_preset_model_id_is_resolved_before_loading(self, load_model) -> None:
        load_model.return_value = FakeMlxModel()

        transcriber = SpeechTranscriber(model_id="nano")

        self.assertEqual(transcriber.model_id, "mlx-community/cohere-transcribe-2.0-nano-8bit")
        load_model.assert_called_once_with("mlx-community/cohere-transcribe-2.0-nano-8bit")

    @patch("fonia.backend.load_mlx_model")
    def test_verbatim_mode_and_token_limit_reach_the_model(self, load_model) -> None:
        model = FakeMlxModel()
        load_model.return_value = model

        SpeechTranscriber(verbatim=True, max_new_tokens=321).transcribe_file(Path("/tmp/a.wav"))

        self.assertEqual(model.calls[0][1]["transcript_mode"], "verbatim")
        self.assertEqual(model.calls[0][1]["max_tokens"], 321)

    @patch("fonia.backend.load_mlx_model")
    def test_per_call_overrides_do_not_mutate_transcriber_defaults(self, load_model) -> None:
        model = FakeMlxModel(" Hello. ")
        load_model.return_value = model
        transcriber = SpeechTranscriber(language="auto", verbatim=False, max_new_tokens=512)

        transcriber.transcribe_file(
            Path("/tmp/override.wav"),
            language="en",
            verbatim=True,
            max_new_tokens=99,
        )
        transcriber.transcribe_waveform(
            np.zeros(1600, dtype=np.float32),
            sampling_rate=16000,
            language="fr",
            verbatim=False,
            max_new_tokens=64,
        )
        transcriber.transcribe_file(Path("/tmp/default.wav"))

        self.assertEqual(
            model.calls[0][1],
            {"language": "en", "transcript_mode": "verbatim", "max_tokens": 99},
        )
        self.assertEqual(
            model.calls[1][1],
            {
                "language": "fr",
                "transcript_mode": "clean",
                "max_tokens": 64,
                "sample_rate": 16000,
            },
        )
        self.assertEqual(
            model.calls[2][1],
            {"language": "auto", "transcript_mode": "clean", "max_tokens": 512},
        )

    @patch("fonia.backend.load_mlx_model")
    def test_live_transcription_passes_waveform_and_sample_rate(self, load_model) -> None:
        model = FakeMlxModel(" Hello from microphone. ")
        load_model.return_value = model
        waveform = object()
        transcriber = SpeechTranscriber(language="it", max_new_tokens=128)

        text = transcriber.transcribe_waveform(waveform, sampling_rate=48000)

        self.assertEqual(text, "Hello from microphone.")
        self.assertEqual(
            model.calls,
            [
                (
                    waveform,
                    {
                        "sample_rate": 48000,
                        "language": "it",
                        "transcript_mode": "clean",
                        "max_tokens": 128,
                    },
                )
            ],
        )

    @patch("fonia.backend.load_mlx_model")
    def test_detailed_transcription_extracts_fallback_telemetry(self, load_model) -> None:
        model = FakeMlxModel(
            result_factory=lambda _audio, _kwargs: FakeMlxResult(
                " First sentence. Second sentence. ",
                prompt_tokens=12,
                generation_tokens=40,
                total_tokens=52,
                total_time=0.45,
                segments=[{"text": "First sentence."}, {"text": "Second sentence."}],
            )
        )
        load_model.return_value = model
        transcriber = SpeechTranscriber(language="auto")
        waveform = np.zeros(32000, dtype=np.float32)

        result = transcriber.transcribe_waveform_detailed(waveform, sampling_rate=16000)

        self.assertIsInstance(result, TranscriptionResult)
        self.assertEqual(result.text, "First sentence. Second sentence.")
        self.assertAlmostEqual(result.metrics.audio_duration_s, 2.0, places=4)
        self.assertAlmostEqual(result.metrics.inference_s, 0.45, places=4)
        self.assertEqual(result.metrics.chunks, 2)
        self.assertEqual(result.metrics.prompt_tokens, 12)
        self.assertEqual(result.metrics.generation_tokens, 40)
        self.assertEqual(result.metrics.total_tokens, 52)

    @patch("fonia.backend.load_mlx_model")
    def test_warmup_runs_half_second_silence_waveform(self, load_model) -> None:
        model = FakeMlxModel("")
        load_model.return_value = model
        transcriber = SpeechTranscriber()

        elapsed = transcriber.warmup()

        self.assertGreaterEqual(elapsed, 0.0)
        self.assertEqual(len(model.calls), 1)
        waveform, kwargs = model.calls[0]
        self.assertIsInstance(waveform, np.ndarray)
        assert isinstance(waveform, np.ndarray)
        self.assertEqual(waveform.shape, (8000,))
        self.assertEqual(waveform.dtype, np.float32)
        self.assertEqual(float(np.max(np.abs(waveform))), 0.0)
        self.assertEqual(kwargs["sample_rate"], 16000)

    @patch("fonia.backend.load_mlx_model")
    def test_generic_fallback_adapts_for_parakeet_and_mx_array_models(self, load_model) -> None:
        parakeet = ParakeetTDT()
        load_model.return_value = parakeet
        transcriber = SpeechTranscriber(model_id="parakeet", language="it", verbatim=True)

        # File path passes through without unsupported kwargs.
        self.assertEqual(transcriber.transcribe_file(Path("/tmp/a.wav")), "Parakeet transcript.")
        self.assertEqual(parakeet.calls[0], ("/tmp/a.wav", {}))

        # 48 kHz numpy waveform is resampled to 16 kHz and converted to mx.array.
        wave_48k = np.zeros(4800, dtype=np.float32)
        transcriber.transcribe_waveform(wave_48k, sampling_rate=48000)
        passed_audio, passed_kwargs = parakeet.calls[1]
        self.assertEqual(passed_kwargs, {})
        self.assertIsInstance(passed_audio, mx.array)
        assert isinstance(passed_audio, mx.array)
        self.assertEqual(passed_audio.dtype, mx.float32)
        self.assertEqual(tuple(passed_audio.shape), (1600,))

        # Non-Parakeet model with mx.array-only audio annotation also receives mx.array.
        mx_only = MlxArrayOnlyModel()
        load_model.return_value = mx_only
        SpeechTranscriber(model_id="org/custom").transcribe_waveform(
            np.zeros(1600, dtype=np.float32), sampling_rate=16000
        )
        self.assertIsInstance(mx_only.calls[0][0], mx.array)

    @patch("fonia.backend.load_mlx_model")
    def test_generic_fallback_adapts_for_whisper_model(self, load_model) -> None:
        whisper = FakeWhisperModel()
        load_model.return_value = whisper
        transcriber = SpeechTranscriber(model_id="whisper", language="auto", max_new_tokens=256)

        transcriber.transcribe_file(Path("/tmp/w.wav"))
        transcriber.transcribe_waveform(
            np.zeros(4800, dtype=np.float32), sampling_rate=48000, language="de"
        )

        self.assertEqual(whisper.calls[0], ("/tmp/w.wav", {"language": None}))
        passed_audio, passed_kwargs = whisper.calls[1]
        self.assertEqual(passed_kwargs, {"language": "de"})
        self.assertIsInstance(passed_audio, np.ndarray)
        assert isinstance(passed_audio, np.ndarray)
        self.assertEqual(passed_audio.shape, (1600,))

    @patch("fonia.backend.load_mlx_model")
    def test_generic_fallback_adapts_for_qwen3_asr_model(self, load_model) -> None:
        qwen = Qwen3ASRModel()
        load_model.return_value = qwen
        transcriber = SpeechTranscriber(model_id="qwen", language="auto", max_new_tokens=300)

        transcriber.transcribe_file(Path("/tmp/q1.wav"))
        transcriber.transcribe_file(Path("/tmp/q2.wav"), language="it")
        transcriber.transcribe_file(Path("/tmp/q3.wav"), language="ja")

        self.assertEqual(qwen.calls[0][1], {"language": None, "max_tokens": 300})
        self.assertEqual(qwen.calls[1][1], {"language": "Italian", "max_tokens": 300})
        self.assertEqual(qwen.calls[2][1], {"language": "Japanese", "max_tokens": 300})

    @patch("fonia.backend.load_mlx_model")
    def test_generic_fallback_keeps_auto_and_sample_rate_for_cohere_signature(
        self, load_model
    ) -> None:
        cohere_like = FakeCohereSignatureModel()
        load_model.return_value = cohere_like
        transcriber = SpeechTranscriber(language="auto", verbatim=True, max_new_tokens=200)
        wave = np.zeros(4800, dtype=np.float32)

        transcriber.transcribe_waveform(wave, sampling_rate=48000)

        passed_audio, passed_kwargs = cohere_like.calls[0]
        self.assertIs(passed_audio, wave)
        self.assertEqual(
            passed_kwargs,
            {
                "language": "auto",
                "transcript_mode": "verbatim",
                "max_tokens": 200,
                "sample_rate": 48000,
            },
        )

    @patch("fonia.backend.transcribe_cohere_v2_detailed")
    @patch("fonia.backend.load_audio_waveform")
    @patch("fonia.backend.is_cohere_v2_model", return_value=True)
    @patch("fonia.backend.load_mlx_model")
    def test_cohere_v2_file_routes_through_load_audio_waveform_and_mlx_engine(
        self, load_model, _is_v2, load_waveform, run_engine
    ) -> None:
        model = FakeMlxModel()
        load_model.return_value = model
        samples = np.ones(16000, dtype=np.float32)
        load_waveform.return_value = LoadedAudio(
            samples=samples,
            sample_rate=16000,
            duration_seconds=1.0,
            strategy="wav_fast_path",
        )
        metrics = TranscriptionMetrics(audio_duration_s=1.0, inference_s=0.1, chunks=1)
        run_engine.return_value = (" Fast transcript. ", metrics, ())

        transcriber = SpeechTranscriber(
            language="auto",
            encoder_batch_size=2,
            decoder_batch_size=6,
        )
        result = transcriber.transcribe_file_detailed(Path("/tmp/fast.wav"), verbatim=True)

        self.assertEqual(result.text, "Fast transcript.")
        self.assertIs(result.metrics, metrics)
        load_waveform.assert_called_once_with(Path("/tmp/fast.wav"))
        run_engine.assert_called_once()
        _, kwargs = run_engine.call_args
        self.assertEqual(kwargs["language"], "auto")
        self.assertEqual(kwargs["transcript_mode"], "verbatim")
        self.assertEqual(kwargs["max_tokens"], 512)
        self.assertEqual(kwargs["sample_rate"], 16000)
        self.assertEqual(kwargs["encoder_batch_size"], 2)
        self.assertEqual(kwargs["decoder_batch_size"], 6)

    @patch("fonia.backend.optimize_cohere_v2_model")
    @patch("fonia.backend.is_cohere_v2_model", return_value=True)
    @patch(
        "fonia.backend.resolve_local_model_path",
        return_value="/cache/snap",
    )
    @patch("mlx_audio.stt.load")
    def test_load_mlx_model_resolves_snapshot_and_optimizes_cohere_v2(
        self, stt_load, resolve_path, _is_v2, optimize_model
    ) -> None:
        fake = FakeMlxModel()
        stt_load.return_value = fake

        loaded = load_mlx_model(DEFAULT_MODEL_ID)

        self.assertIs(loaded, fake)
        resolve_path.assert_called_once_with(DEFAULT_MODEL_ID)
        stt_load.assert_called_once_with("/cache/snap")
        optimize_model.assert_called_once_with(fake)

    @patch("fonia.backend.load_mlx_model")
    def test_transcribe_audio_accepts_waveform_or_path_and_rejects_neither(
        self, load_model
    ) -> None:
        model = FakeMlxModel(" Ok. ")
        load_model.return_value = model

        self.assertEqual(transcribe_audio(Path("/tmp/a.wav")), "Ok.")
        detailed = transcribe_audio_detailed(
            waveform=np.zeros(1600, dtype=np.float32),
            sampling_rate=16000,
        )
        self.assertEqual(detailed.text, "Ok.")

        with self.assertRaisesRegex(TranscriptionError, "audio_path or waveform"):
            transcribe_audio()

    @patch("fonia.backend.load_mlx_model")
    def test_model_load_error_explains_hugging_face_access(self, load_model) -> None:
        load_model.side_effect = PermissionError("401 Unauthorized")

        with self.assertRaisesRegex(TranscriptionError, "Cannot access .*hf auth login"):
            SpeechTranscriber()

    @patch("fonia.backend.load_mlx_model")
    def test_generic_model_load_error_includes_model_id(self, load_model) -> None:
        load_model.side_effect = RuntimeError("corrupted weights")

        with self.assertRaisesRegex(
            TranscriptionError, "Failed to load model org/custom: corrupted weights"
        ):
            SpeechTranscriber(model_id="org/custom")

    @patch("fonia.backend.load_mlx_model")
    def test_legacy_cpu_device_warns_and_uses_mlx(self, load_model) -> None:
        load_model.return_value = FakeMlxModel()

        with self.assertWarnsRegex(RuntimeWarning, "--device cpu is ignored"):
            SpeechTranscriber(device="cpu")

    @patch("fonia.backend.load_mlx_model")
    def test_missing_text_in_model_output_is_rejected(self, load_model) -> None:
        class InvalidModel:
            def generate(self, audio: object, **kwargs: object) -> object:
                return object()

        load_model.return_value = InvalidModel()
        transcriber = SpeechTranscriber()

        with self.assertRaisesRegex(TranscriptionError, "MLX model did not return text"):
            transcriber.transcribe_waveform(object(), sampling_rate=16000)

    @patch("fonia.backend.optimize_cohere_v2_model")
    @patch("fonia.backend.is_cohere_v2_model", return_value=True)
    @patch("fonia.backend.resolve_local_model_path", return_value="/cache/snap")
    @patch("mlx_audio.stt.load")
    def test_load_mlx_model_keeps_alignment_heads_when_requested(
        self, stt_load, _resolve_path, _is_v2, optimize_model
    ) -> None:
        fake = FakeMlxModel()
        stt_load.return_value = fake

        loaded = load_mlx_model(DEFAULT_MODEL_ID, keep_alignment_heads=True)

        self.assertIs(loaded, fake)
        optimize_model.assert_not_called()

    @patch("fonia.backend.load_mlx_model")
    def test_fallback_extracts_whisper_segments_and_parakeet_sentences(self, load_model) -> None:
        from types import SimpleNamespace

        whisper_out = SimpleNamespace(
            text="Hello world.",
            segments=[
                {
                    "start": 0.0,
                    "end": 1.5,
                    "text": "Hello world.",
                    "words": [{"word": "Hello", "start": 0.0, "end": 0.6}],
                }
            ],
        )

        class WhisperLike:
            def generate(self, audio: object, *, word_timestamps: bool = False) -> object:
                self.word_timestamps = word_timestamps
                return whisper_out

        whisper = WhisperLike()
        load_model.return_value = whisper
        t = SpeechTranscriber(model_id="whisper")
        res = t.transcribe_waveform_detailed(
            np.zeros(16000, dtype=np.float32), sampling_rate=16000, word_timestamps=True
        )
        self.assertTrue(whisper.word_timestamps)
        self.assertEqual(len(res.segments), 1)
        self.assertEqual(res.segments[0].words[0].word, "Hello")

        parakeet_out = SimpleNamespace(
            text="Hi",
            sentences=[
                SimpleNamespace(
                    text="Hi",
                    start=0.1,
                    end=0.4,
                    tokens=[SimpleNamespace(text="Hi", start=0.1, end=0.4)],
                )
            ],
        )

        class ParakeetLike:
            def generate(self, audio: object) -> object:
                return parakeet_out

        load_model.return_value = ParakeetLike()
        t_p = SpeechTranscriber(model_id="parakeet")
        res_p = t_p.transcribe_waveform_detailed(
            np.zeros(16000, dtype=np.float32), sampling_rate=16000
        )
        self.assertEqual(len(res_p.segments), 1)
        self.assertEqual(res_p.segments[0].text, "Hi")
        self.assertEqual(res_p.segments[0].words[0].word, "Hi")


if __name__ == "__main__":
    unittest.main()
