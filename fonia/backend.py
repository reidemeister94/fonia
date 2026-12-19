from __future__ import annotations

import inspect
import logging
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, cast

from fonia.audio import load_audio_waveform
from fonia.formats import TranscriptSegment, WordTimestamp
from fonia.mlx_engine import (
    is_cohere_v2_model,
    optimize_cohere_v2_model,
    resolve_local_model_path,
    transcribe_cohere_v2_detailed,
)
from fonia.models import (
    BF16_MODEL_ID as BF16_MODEL_ID,
)
from fonia.models import (
    DEFAULT_LANGUAGE,
    DEFAULT_MODEL_ID,
    ISO_LANGUAGE_NAMES,
    resolve_model_id,
)
from fonia.profiling import (
    TranscriptionMetrics,
    get_mlx_memory_mb,
    reset_mlx_peak_memory,
)

logger = logging.getLogger(__name__)

# Transcribe 2 cuts long audio into 35 s pieces. A piece of fast speech uses up to
# ~180 tokens in clean mode; verbatim mode and denser languages need extra headroom.
DEFAULT_MAX_NEW_TOKENS = 512
_TARGET_SAMPLE_RATE = 16000


class TranscriptionError(RuntimeError):
    """Raised when the model cannot produce a transcription."""


@dataclass(frozen=True)
class TranscriptionResult:
    text: str
    metrics: TranscriptionMetrics
    segments: tuple[TranscriptSegment, ...] = ()


class MlxTranscriptionOutput(Protocol):
    text: str


class MlxSpeechModel(Protocol):
    def generate(self, audio: object, **kwargs: object) -> MlxTranscriptionOutput: ...


def load_mlx_model(model_id: str, *, keep_alignment_heads: bool = False) -> MlxSpeechModel:
    try:
        from mlx_audio.stt import load
    except ImportError as exc:
        raise TranscriptionError(
            "Missing MLX dependencies. Run ./setup.sh from the project directory."
        ) from exc

    started = time.perf_counter()
    resolved_model = resolve_local_model_path(model_id)
    model = load(resolved_model)
    if is_cohere_v2_model(model):
        model._fonia_model_id = model_id
        model._fonia_model_path = resolved_model
        if not keep_alignment_heads:
            optimize_cohere_v2_model(model)
    logger.debug("Loaded MLX model %s in %.3fs", model_id, time.perf_counter() - started)
    return cast(MlxSpeechModel, model)


def _extract_int_attr(obj: object, name: str, default: int = 0) -> int:
    value = getattr(obj, name, None)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return default
    return int(value)


def _extract_float_attr(obj: object, name: str, default: float = 0.0) -> float:
    value = getattr(obj, name, None)
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return default
    return float(value)


def _estimate_waveform_duration(audio: object, sampling_rate: int | None) -> float:
    if sampling_rate is None or sampling_rate <= 0:
        return 0.0
    shape = getattr(audio, "shape", None)
    if isinstance(shape, tuple) and shape:
        samples = max(shape) if len(shape) == 2 else shape[0]
        if isinstance(samples, int):
            return float(samples) / float(sampling_rate)
    if isinstance(audio, (list, tuple)):
        return float(len(audio)) / float(sampling_rate)
    return 0.0


def _build_fallback_metrics(
    output: object,
    *,
    audio: object,
    sampling_rate: int | None,
    elapsed_s: float,
    text: str,
) -> TranscriptionMetrics:
    prompt_tokens = _extract_int_attr(output, "prompt_tokens", 0)
    generation_tokens = _extract_int_attr(output, "generation_tokens", 0)
    total_tokens = _extract_int_attr(output, "total_tokens", prompt_tokens + generation_tokens)
    total_time = _extract_float_attr(output, "total_time", elapsed_s)
    inference_s = total_time if total_time > 0.0 else elapsed_s

    segments = getattr(output, "segments", None)
    chunks = len(segments) if isinstance(segments, list) else (1 if text else 0)

    peak_mb, active_mb = get_mlx_memory_mb()
    return TranscriptionMetrics(
        audio_duration_s=_estimate_waveform_duration(audio, sampling_rate),
        inference_s=inference_s,
        chunks=chunks,
        encoder_batch_size=1,
        decoder_batch_size=1,
        prompt_tokens=prompt_tokens,
        generation_tokens=generation_tokens,
        total_tokens=total_tokens,
        mlx_peak_mem_mb=peak_mb,
        mlx_active_mem_mb=active_mb,
    )


def _inspect_generate_signature(
    model: object,
) -> tuple[bool, set[str], inspect.Parameter | None]:
    """Return (is_kwargs_only, option_param_names, audio_param) for model.generate."""
    generate = getattr(model, "generate", None)
    if generate is None:
        return True, set(), None
    try:
        sig = inspect.signature(generate)
    except (ValueError, TypeError):
        return True, set(), None

    all_params = list(sig.parameters.values())
    has_var_keyword = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in all_params)
    option_params = {
        p.name
        for idx, p in enumerate(all_params)
        if p.kind == inspect.Parameter.KEYWORD_ONLY
        or (p.kind == inspect.Parameter.POSITIONAL_OR_KEYWORD and idx > 0)
    }
    audio_param = all_params[0] if all_params else None
    is_kwargs_only = has_var_keyword and not option_params
    return is_kwargs_only, option_params, audio_param


def _requires_mlx_array(model: object, audio_param: inspect.Parameter | None) -> bool:
    cls = type(model)
    if cls.__name__.lower().startswith("parakeet") or "parakeet" in cls.__module__.lower():
        return True
    if audio_param is None or audio_param.annotation is inspect.Parameter.empty:
        return False
    annotation_text = str(audio_param.annotation)
    mentions_mlx = "mlx.core.array" in annotation_text or "mx.array" in annotation_text
    mentions_numpy = "ndarray" in annotation_text
    return mentions_mlx and not mentions_numpy


def _build_fallback_options(
    model: object,
    *,
    is_kwargs_only: bool,
    option_params: set[str],
    eff_language: str,
    eff_mode: str,
    eff_max_tokens: int,
    sampling_rate: int | None,
    word_timestamps: bool = False,
) -> dict[str, object]:
    if is_kwargs_only:
        options: dict[str, object] = {
            "language": eff_language,
            "transcript_mode": eff_mode,
            "max_tokens": eff_max_tokens,
        }
        if sampling_rate is not None:
            options["sample_rate"] = sampling_rate
        if word_timestamps:
            options["word_timestamps"] = True
        return options

    options = {}
    if "transcript_mode" in option_params:
        options["transcript_mode"] = eff_mode
    if "max_tokens" in option_params:
        options["max_tokens"] = eff_max_tokens
    if "sample_rate" in option_params and sampling_rate is not None:
        options["sample_rate"] = sampling_rate
    if word_timestamps and "word_timestamps" in option_params:
        options["word_timestamps"] = True
    if "language" in option_params:
        if eff_language == "auto" and "transcript_mode" not in option_params:
            options["language"] = None
        elif type(model).__name__ == "Qwen3ASRModel":
            options["language"] = ISO_LANGUAGE_NAMES.get(eff_language.lower(), eff_language)
        else:
            options["language"] = eff_language
    return options


def _extract_fallback_segments(
    output: object,
    *,
    text: str,
    duration_s: float,
) -> tuple[TranscriptSegment, ...]:
    raw_segments = getattr(output, "segments", None)
    if isinstance(raw_segments, list) and raw_segments:
        parsed: list[TranscriptSegment] = []
        for item in raw_segments:
            if isinstance(item, dict):
                seg = TranscriptSegment.from_dict(item)
                if seg.text.strip():
                    parsed.append(seg)
        if parsed:
            return tuple(parsed)

    raw_sentences = getattr(output, "sentences", None)
    if isinstance(raw_sentences, list) and raw_sentences:
        parsed_sentences: list[TranscriptSegment] = []
        for sentence in raw_sentences:
            s_text = str(getattr(sentence, "text", "")).strip()
            if not s_text:
                continue
            s_start = _extract_float_attr(sentence, "start", 0.0)
            s_end = _extract_float_attr(sentence, "end", s_start)
            raw_tokens = getattr(sentence, "tokens", None)
            words: list[WordTimestamp] = []
            if isinstance(raw_tokens, list):
                for tok in raw_tokens:
                    tok_text = str(getattr(tok, "text", "")).strip()
                    if tok_text:
                        t_start = _extract_float_attr(tok, "start", s_start)
                        t_end = _extract_float_attr(tok, "end", t_start)
                        words.append(WordTimestamp(word=tok_text, start=t_start, end=t_end))
            parsed_sentences.append(
                TranscriptSegment(start=s_start, end=s_end, text=s_text, words=tuple(words))
            )
        if parsed_sentences:
            return tuple(parsed_sentences)

    if text.strip():
        return (TranscriptSegment(start=0.0, end=max(0.0, duration_s), text=text.strip()),)
    return ()


def _prepare_fallback_audio(
    model: object,
    audio: object,
    *,
    sampling_rate: int | None,
    accepts_sample_rate: bool,
    audio_param: inspect.Parameter | None,
) -> object:
    if accepts_sample_rate or isinstance(audio, (str, Path)):
        return audio

    import numpy as np

    prepared = audio
    if (
        sampling_rate is not None
        and sampling_rate != _TARGET_SAMPLE_RATE
        and hasattr(prepared, "shape")
    ):
        arr = np.asarray(prepared, dtype=np.float32)
        if arr.size > 0:
            from mlx_audio.stt.utils import resample_audio

            prepared = np.asarray(
                resample_audio(arr, sampling_rate, _TARGET_SAMPLE_RATE),
                dtype=np.float32,
            )

    if isinstance(prepared, np.ndarray) and _requires_mlx_array(model, audio_param):
        import mlx.core as mx

        prepared = mx.array(prepared, dtype=mx.float32)

    return prepared


class SpeechTranscriber:
    def __init__(
        self,
        *,
        language: str = DEFAULT_LANGUAGE,
        model_id: str = DEFAULT_MODEL_ID,
        device: str = "auto",
        verbatim: bool = False,
        max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
        encoder_batch_size: int | None = None,
        decoder_batch_size: int | None = None,
        keep_alignment_heads: bool = False,
    ) -> None:
        if device not in {"auto", "mps"}:
            warnings.warn(
                f"--device {device} is ignored: MLX always runs on Apple Silicon.",
                RuntimeWarning,
                stacklevel=2,
            )

        resolved_model_id = resolve_model_id(model_id)
        self.language = language
        self.model_id = resolved_model_id
        self.verbatim = verbatim
        self.transcript_mode = "verbatim" if verbatim else "clean"
        self.max_new_tokens = max_new_tokens
        self.resolved_device = "mps"
        self.encoder_batch_size = encoder_batch_size
        self.decoder_batch_size = decoder_batch_size

        try:
            self.model = (
                load_mlx_model(resolved_model_id, keep_alignment_heads=True)
                if keep_alignment_heads
                else load_mlx_model(resolved_model_id)
            )
        except Exception as exc:
            if isinstance(exc, TranscriptionError):
                raise
            raise TranscriptionError(build_model_load_error(resolved_model_id, exc)) from exc

    def _resolve_options(
        self,
        *,
        language: str | None,
        verbatim: bool | None,
        max_new_tokens: int | None,
    ) -> tuple[str, str, int]:
        eff_language = self.language if language is None else language
        eff_mode = (
            self.transcript_mode if verbatim is None else ("verbatim" if verbatim else "clean")
        )
        eff_max_tokens = self.max_new_tokens if max_new_tokens is None else max_new_tokens
        return eff_language, eff_mode, eff_max_tokens

    def transcribe_file_detailed(
        self,
        audio_path: Path,
        *,
        language: str | None = None,
        verbatim: bool | None = None,
        max_new_tokens: int | None = None,
        word_timestamps: bool = False,
    ) -> TranscriptionResult:
        if is_cohere_v2_model(self.model):
            try:
                loaded = load_audio_waveform(audio_path)
            except Exception as exc:
                raise TranscriptionError(f"Transcription failed: {exc}") from exc
            return self.transcribe_waveform_detailed(
                loaded.samples,
                sampling_rate=loaded.sample_rate,
                language=language,
                verbatim=verbatim,
                max_new_tokens=max_new_tokens,
                word_timestamps=word_timestamps,
            )

        return self._transcribe_generic_fallback(
            str(audio_path),
            sampling_rate=None,
            language=language,
            verbatim=verbatim,
            max_new_tokens=max_new_tokens,
            word_timestamps=word_timestamps,
        )

    def transcribe_file(
        self,
        audio_path: Path,
        *,
        language: str | None = None,
        verbatim: bool | None = None,
        max_new_tokens: int | None = None,
    ) -> str:
        return self.transcribe_file_detailed(
            audio_path,
            language=language,
            verbatim=verbatim,
            max_new_tokens=max_new_tokens,
        ).text

    def transcribe_waveform_detailed(
        self,
        audio: object,
        *,
        sampling_rate: int = 16000,
        language: str | None = None,
        verbatim: bool | None = None,
        max_new_tokens: int | None = None,
        word_timestamps: bool = False,
    ) -> TranscriptionResult:
        eff_language, eff_mode, eff_max_tokens = self._resolve_options(
            language=language,
            verbatim=verbatim,
            max_new_tokens=max_new_tokens,
        )

        if is_cohere_v2_model(self.model):
            try:
                text, metrics, segments = transcribe_cohere_v2_detailed(
                    self.model,
                    audio,
                    language=eff_language,
                    transcript_mode=eff_mode,
                    max_tokens=eff_max_tokens,
                    sample_rate=sampling_rate,
                    encoder_batch_size=self.encoder_batch_size,
                    decoder_batch_size=self.decoder_batch_size,
                    word_timestamps=word_timestamps,
                )
                return TranscriptionResult(text=text.strip(), metrics=metrics, segments=segments)
            except Exception as exc:
                if isinstance(exc, TranscriptionError):
                    raise
                raise TranscriptionError(f"Transcription failed: {exc}") from exc

        return self._transcribe_generic_fallback(
            audio,
            sampling_rate=sampling_rate,
            language=language,
            verbatim=verbatim,
            max_new_tokens=max_new_tokens,
            word_timestamps=word_timestamps,
        )

    def transcribe_waveform(
        self,
        audio: object,
        *,
        sampling_rate: int = 16000,
        language: str | None = None,
        verbatim: bool | None = None,
        max_new_tokens: int | None = None,
    ) -> str:
        return self.transcribe_waveform_detailed(
            audio,
            sampling_rate=sampling_rate,
            language=language,
            verbatim=verbatim,
            max_new_tokens=max_new_tokens,
        ).text

    def warmup(self) -> float:
        import numpy as np

        started = time.perf_counter()
        self.transcribe_waveform(np.zeros(8000, dtype=np.float32), sampling_rate=16000)
        elapsed = time.perf_counter() - started
        logger.debug("Model warmup completed in %.3fs", elapsed)
        return elapsed

    def _transcribe_generic_fallback(
        self,
        audio: object,
        *,
        sampling_rate: int | None,
        language: str | None,
        verbatim: bool | None,
        max_new_tokens: int | None,
        word_timestamps: bool = False,
    ) -> TranscriptionResult:
        eff_language, eff_mode, eff_max_tokens = self._resolve_options(
            language=language,
            verbatim=verbatim,
            max_new_tokens=max_new_tokens,
        )
        is_kwargs_only, option_params, audio_param = _inspect_generate_signature(self.model)
        generation_options = _build_fallback_options(
            self.model,
            is_kwargs_only=is_kwargs_only,
            option_params=option_params,
            eff_language=eff_language,
            eff_mode=eff_mode,
            eff_max_tokens=eff_max_tokens,
            sampling_rate=sampling_rate,
            word_timestamps=word_timestamps,
        )
        accepts_sample_rate = is_kwargs_only or ("sample_rate" in option_params)

        reset_mlx_peak_memory()
        started = time.perf_counter()
        try:
            prepared_audio = _prepare_fallback_audio(
                self.model,
                audio,
                sampling_rate=sampling_rate,
                accepts_sample_rate=accepts_sample_rate,
                audio_param=audio_param,
            )
            output = self.model.generate(prepared_audio, **generation_options)
            text = extract_transcription_text(output)
        except Exception as exc:
            if isinstance(exc, TranscriptionError):
                raise
            raise TranscriptionError(f"Transcription failed: {exc}") from exc

        elapsed_s = time.perf_counter() - started
        metrics = _build_fallback_metrics(
            output,
            audio=audio,
            sampling_rate=sampling_rate,
            elapsed_s=elapsed_s,
            text=text,
        )
        segments = _extract_fallback_segments(
            output,
            text=text,
            duration_s=metrics.audio_duration_s,
        )
        return TranscriptionResult(text=text, metrics=metrics, segments=segments)


def extract_transcription_text(output: object) -> str:
    text = getattr(output, "text", None)
    if not isinstance(text, str):
        raise TranscriptionError("MLX model did not return text.")
    return text.strip()


def transcribe_audio_detailed(
    audio_path: Path | None = None,
    *,
    waveform: object | None = None,
    sampling_rate: int = 16000,
    language: str = DEFAULT_LANGUAGE,
    model_id: str = DEFAULT_MODEL_ID,
    device: str = "auto",
    verbatim: bool = False,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    encoder_batch_size: int | None = None,
    decoder_batch_size: int | None = None,
    word_timestamps: bool = False,
) -> TranscriptionResult:
    if audio_path is None and waveform is None:
        raise TranscriptionError("Provide either audio_path or waveform.")
    try:
        transcriber = SpeechTranscriber(
            language=language,
            model_id=model_id,
            device=device,
            verbatim=verbatim,
            max_new_tokens=max_new_tokens,
            encoder_batch_size=encoder_batch_size,
            decoder_batch_size=decoder_batch_size,
            keep_alignment_heads=word_timestamps,
        )
        if waveform is not None:
            return transcriber.transcribe_waveform_detailed(
                waveform,
                sampling_rate=sampling_rate,
                word_timestamps=word_timestamps,
            )
        assert audio_path is not None
        return transcriber.transcribe_file_detailed(audio_path, word_timestamps=word_timestamps)
    except Exception as exc:
        if isinstance(exc, TranscriptionError):
            raise
        raise TranscriptionError(f"Transcription failed: {exc}") from exc


def transcribe_audio(
    audio_path: Path | None = None,
    *,
    waveform: object | None = None,
    sampling_rate: int = 16000,
    language: str = DEFAULT_LANGUAGE,
    model_id: str = DEFAULT_MODEL_ID,
    device: str = "auto",
    verbatim: bool = False,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    encoder_batch_size: int | None = None,
    decoder_batch_size: int | None = None,
) -> str:
    return transcribe_audio_detailed(
        audio_path,
        waveform=waveform,
        sampling_rate=sampling_rate,
        language=language,
        model_id=model_id,
        device=device,
        verbatim=verbatim,
        max_new_tokens=max_new_tokens,
        encoder_batch_size=encoder_batch_size,
        decoder_batch_size=decoder_batch_size,
    ).text


def build_model_load_error(model_id: str, exc: Exception) -> str:
    raw = str(exc)
    lower = raw.lower()
    if "gated" in lower or "401" in lower or "403" in lower or "unauthorized" in lower:
        return (
            f"Cannot access {model_id}. Accept the model terms on Hugging Face, "
            "then run: uv run --project . hf auth login"
        )
    return f"Failed to load model {model_id}: {raw}"
