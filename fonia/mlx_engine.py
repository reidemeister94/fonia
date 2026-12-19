from __future__ import annotations

import json
import logging
import time
from bisect import bisect_right
from pathlib import Path
from typing import Any, cast

import numpy as np

from fonia.formats import TranscriptSegment, WordTimestamp
from fonia.models import COHERE_V2_LANGUAGES, DEFAULT_LANGUAGE
from fonia.profiling import (
    TranscriptionMetrics,
    get_mlx_memory_mb,
    reset_mlx_peak_memory,
)

logger = logging.getLogger(__name__)

_GIB = 1024**3
_MAX_ALIGNMENT_BYTES = 4 * _GIB
_DEFAULT_SAMPLE_RATE = 16000
_NO_SPACE_LANGUAGES = frozenset({"ja", "zh"})
_ALIGNMENT_KEY_PREFIXES = ("word_timestamp_head.", "word_boundary_head.", "aux_ctc.")


def _get_encoder_decoder(model: Any) -> tuple[Any, Any] | None:
    inner = getattr(model, "model", None)
    if inner is None:
        return None
    if isinstance(inner, dict):
        encoder = inner.get("encoder")
        decoder = inner.get("decoder")
    else:
        encoder = getattr(inner, "encoder", None)
        decoder = getattr(inner, "decoder", None)
    if encoder is None or decoder is None:
        return None
    return encoder, decoder


def is_cohere_v2_model(model: object) -> bool:
    """Return True if *model* matches mlx-audio's cohere_asr_v2 structure."""
    pair = _get_encoder_decoder(model)
    if pair is None:
        return False
    encoder, decoder = pair
    config = getattr(model, "config", None)
    if config is None or getattr(config, "eos_token_id", None) is None:
        return False
    model_type = getattr(config, "model_type", "cohere_asr_v2")
    if model_type != "cohere_asr_v2":
        return False

    return (
        hasattr(encoder, "layers")
        and hasattr(encoder, "subsampler")
        and hasattr(encoder, "out_norm")
        and hasattr(decoder, "layers")
        and hasattr(decoder, "proj")
        and hasattr(decoder, "embed_tokens")
        and getattr(model, "_frontend", None) is not None
        and getattr(model, "_tokenizer", None) is not None
        and callable(getattr(model, "prompt_tokens", None))
        and callable(getattr(model, "make_cache", None))
    )


def optimize_cohere_v2_model(model: object) -> None:
    """Free unused F32 alignment heads (~85 MB) and clear Metal cache."""
    try:
        freed = False
        for attr in ("word_timestamp_head", "word_boundary_head"):
            if hasattr(model, attr) and getattr(model, attr) is not None:
                setattr(model, attr, None)
                freed = True
        if freed:
            import mlx.core as mx

            mx.clear_cache()
            logger.debug("Freed unused cohere_asr_v2 alignment heads")
    except Exception:
        logger.debug("Skipping cohere_asr_v2 model optimization", exc_info=True)


def resolve_local_model_path(model_id: str) -> str:
    """Resolve a cached Hugging Face snapshot locally in <1 ms with zero network or progress I/O."""
    if Path(model_id).exists():
        return model_id
    try:
        from huggingface_hub import try_to_load_from_cache

        cached_config = try_to_load_from_cache(model_id, "config.json")
        if isinstance(cached_config, str):
            snapshot_dir = Path(cached_config).parent
            if any(snapshot_dir.glob("*.safetensors")):
                resolved = str(snapshot_dir)
                logger.debug("Resolved %s from local HF cache: %s", model_id, resolved)
                return resolved
    except Exception:
        logger.debug("Local HF cache lookup failed for %s", model_id, exc_info=True)
    return model_id


def _has_alignment_heads_loaded(model: Any) -> bool:
    return (
        getattr(model, "word_timestamp_head", None) is not None
        and getattr(model, "word_boundary_head", None) is not None
    )


def _supports_alignment_heads(model: Any) -> bool:
    config = getattr(model, "config", None)
    if config is None:
        return False
    return (
        getattr(config, "word_timestamp_layer", None) is not None
        and getattr(config, "word_boundary_layer", None) is not None
        and getattr(config, "word_timestamp_vocab_size", None) is not None
        and getattr(model, "_alignment_tokenizer", None) is not None
        and callable(getattr(model, "_alignment_logits", None))
    )


def _find_alignment_weight_files(model_dir: Path) -> list[Path]:
    index_path = model_dir / "model.safetensors.index.json"
    if index_path.is_file():
        index_data = json.loads(index_path.read_text(encoding="utf-8"))
        weight_map = index_data.get("weight_map", {})
        names = sorted(
            {
                filename
                for key, filename in weight_map.items()
                if key.startswith(_ALIGNMENT_KEY_PREFIXES)
            }
        )
        return [model_dir / name for name in names if (model_dir / name).is_file()]
    return sorted(model_dir.glob("*.safetensors"))


def _resolve_model_dir(model: Any, model_path: str | Path | None) -> Path | None:
    candidates: list[str] = []
    if model_path is not None:
        candidates.append(str(model_path))
    for attr in ("_fonia_model_path", "_fonia_model_id"):
        raw = getattr(model, attr, None)
        if isinstance(raw, (str, Path)) and str(raw):
            candidates.append(str(raw))
    for candidate in candidates:
        resolved = Path(resolve_local_model_path(candidate))
        if resolved.is_dir():
            return resolved
    return None


def ensure_cohere_v2_alignment_heads(
    model: Any,
    model_path: str | Path | None = None,
) -> bool:
    """Load F32 alignment heads on demand from local safetensors when timestamps are requested."""
    if not _supports_alignment_heads(model):
        return False
    if _has_alignment_heads_loaded(model):
        return True

    model_dir = _resolve_model_dir(model, model_path)
    if model_dir is None:
        logger.warning("Cannot locate local checkpoint directory to load alignment heads.")
        return False

    weight_files = _find_alignment_weight_files(model_dir)
    if not weight_files:
        return False

    import mlx.core as mx
    import mlx.nn as nn
    from mlx_audio.stt.models.cohere_asr_v2.cohere_asr_v2 import WordBoundaryHead

    started = time.perf_counter()
    raw_weights: dict[str, Any] = {}
    for file_path in weight_files:
        loaded = mx.load(str(file_path))
        if isinstance(loaded, dict):
            for key, value in loaded.items():
                if key.startswith(_ALIGNMENT_KEY_PREFIXES):
                    raw_weights[key] = value
    if not raw_weights:
        return False

    cfg = model.config
    model.word_timestamp_head = [None] * cfg.word_timestamp_layer + [
        nn.Conv1d(cfg.encoder_config["hidden_size"], cfg.word_timestamp_vocab_size, 1)
    ]
    model.word_boundary_head = WordBoundaryHead(cfg)
    sanitized = model.sanitize(raw_weights)
    model.load_weights(list(sanitized.items()), strict=False)
    mx.eval(model.word_timestamp_head, model.word_boundary_head)
    logger.debug(
        "Loaded cohere_asr_v2 alignment heads on demand (%d tensors) in %.3fs",
        len(sanitized),
        time.perf_counter() - started,
    )
    return True


def split_waveform_quiet_boundaries(
    waveform: np.ndarray,
    *,
    sample_rate: int = _DEFAULT_SAMPLE_RATE,
    chunk_seconds: float = 35.0,
    search_seconds: float = 5.0,
    window_samples: int = 1600,
) -> list[np.ndarray]:
    """Split a mono waveform into <= chunk_seconds pieces at quietest 100 ms boundaries."""
    arr = np.asarray(waveform, dtype=np.float32)
    total = int(arr.shape[0])
    if total == 0:
        return []

    chunk_size = max(1, round(chunk_seconds * sample_rate))
    if total <= chunk_size:
        return [arr]

    search_size = max(0, round(search_seconds * sample_rate))
    win = max(1, int(window_samples))

    chunks: list[np.ndarray] = []
    position = 0
    while position < total:
        end = min(position + chunk_size, total)
        if end < total and search_size > 0:
            search_start = max(position + 1, end - search_size)
            num_windows = (end - search_start) // win
            if num_windows >= 1:
                usable = num_windows * win
                windows = arr[search_start : search_start + usable].reshape(num_windows, win)
                energies = np.mean(windows * windows, axis=1)
                candidate_end = search_start + int(np.argmin(energies)) * win
                if candidate_end > position:
                    end = candidate_end
        chunks.append(arr[position:end])
        position = end

    return chunks


def auto_batch_sizes(num_chunks: int) -> tuple[int, int]:
    """Select (encoder_batch_size, decoder_batch_size) based on Metal memory budget."""
    working_set = 0
    try:
        import mlx.core as mx

        info = mx.device_info()
        raw_limit = info.get("max_recommended_working_set_size", 0)
        if isinstance(raw_limit, (int, float)):
            working_set = int(raw_limit)
    except Exception:
        working_set = 0

    if working_set >= 24 * _GIB:
        # B_enc=2 already saturates Apple Silicon GPU compute while reducing padding waste
        # and keeping activations cache-resident (~200 MB lower peak RAM than B_enc=4).
        enc_batch, dec_batch = 2, 12
    elif working_set >= 12 * _GIB:
        enc_batch, dec_batch = 2, 8
    else:
        enc_batch, dec_batch = 1, 4

    cap = max(1, num_chunks)
    return min(enc_batch, cap), min(dec_batch, cap)


def _encoder_input_dtype(encoder: Any) -> Any:
    import mlx.core as mx

    subsampler = encoder.subsampler
    layers = getattr(subsampler, "layers", None)
    if layers:
        first_weight = getattr(layers[0], "weight", None)
        if first_weight is not None:
            return first_weight.dtype
    conv0 = getattr(subsampler, "conv0", None)
    if conv0 is not None and getattr(conv0, "weight", None) is not None:
        return conv0.weight.dtype
    return mx.float32


def _project_last_logits(model: Any, decoder: Any, hidden: Any) -> Any:
    last_hidden = hidden[:, -1:, :]
    if getattr(model.config, "tie_word_embeddings", True):
        return decoder.embed_tokens.as_linear(last_hidden)
    return model.proj_out(last_hidden)


def _make_sized_cache(model: Any, min_step: int) -> list[dict[str, Any]]:
    cache = model.make_cache()
    step = max(512, min_step)
    for layer_cache in cache:
        self_kv = layer_cache.get("self")
        if self_kv is not None:
            self_kv.step = step
    return cache


def _compact_cache(cache: list[dict[str, Any]], keep_indices: Any) -> None:
    for layer_cache in cache:
        self_kv = layer_cache.get("self")
        if self_kv is not None and getattr(self_kv, "keys", None) is not None:
            self_kv.keys = self_kv.keys[keep_indices]
            self_kv.values = self_kv.values[keep_indices]
        cross = layer_cache.get("cross")
        if cross is not None:
            ck, cv = cross
            layer_cache["cross"] = (ck[keep_indices], cv[keep_indices])


def _encode_batch_with_alignment(
    model: Any,
    waveforms: list[Any],
    *,
    eval_interval: int | None = None,
    capture_layers: tuple[int, ...] = (),
) -> tuple[Any, Any, list[tuple[np.ndarray, np.ndarray, int]]]:
    import mlx.core as mx

    pair = _get_encoder_decoder(model)
    assert pair is not None
    encoder, decoder = pair

    features, raw_lengths = model._frontend(waveforms)
    features = features.astype(_encoder_input_dtype(encoder))
    x, lengths = encoder.subsampler(features, raw_lengths)
    valid = mx.arange(x.shape[1])[None, :] < lengths[:, None]

    capture_set = set(capture_layers)
    states: dict[int, Any] = {}
    for idx, layer in enumerate(encoder.layers):
        x = layer(x, valid)
        if idx in capture_set:
            states[idx] = x
        if eval_interval and (idx + 1) % eval_interval == 0:
            mx.eval(x)

    x = encoder.out_norm(x)
    memory = decoder.proj(x)
    if states:
        mx.eval(memory, valid, *states.values())
    else:
        mx.eval(memory, valid)

    alignment_items: list[tuple[np.ndarray, np.ndarray, int]] = []
    if capture_set:
        for row in range(int(memory.shape[0])):
            raw_len = int(raw_lengths[row].item())
            row_states = {layer_idx: val[row : row + 1] for layer_idx, val in states.items()}
            ctc, boundary = model._alignment_logits(row_states, features[row : row + 1], raw_len)
            alignment_items.append((ctc, boundary, raw_len))

    return memory, valid, alignment_items


def _encode_batch(
    model: Any,
    waveforms: list[Any],
    *,
    eval_interval: int | None = None,
) -> tuple[Any, Any]:
    memory, valid, _ = _encode_batch_with_alignment(
        model,
        waveforms,
        eval_interval=eval_interval,
    )
    return memory, valid


def _decode_single(
    model: Any,
    memory: Any,
    valid: Any,
    prompt_ids: list[int],
    max_tokens: int,
) -> tuple[list[int], int]:
    """Greedy B=1 decoder with pre-sized KVCache and 1-step async_eval pipelining."""
    import mlx.core as mx

    if max_tokens <= 0:
        return [], 0

    pair = _get_encoder_decoder(model)
    assert pair is not None
    _, decoder = pair

    eos_id = int(model.config.eos_token_id)
    cache = _make_sized_cache(model, max_tokens + len(prompt_ids))
    prompt_mx = mx.array([prompt_ids], dtype=mx.int32)

    hidden = decoder(prompt_mx, memory, valid, cache)
    logits = _project_last_logits(model, decoder, hidden)
    cur = mx.argmax(logits[:, -1, :], axis=-1)
    mx.async_eval(cur)

    tokens: list[int] = []
    for step in range(max_tokens):
        next_cur = None
        if step + 1 < max_tokens:
            next_hidden = decoder(cur[:, None], memory, valid, cache)
            next_logits = _project_last_logits(model, decoder, next_hidden)
            next_cur = mx.argmax(next_logits[:, -1, :], axis=-1)
            mx.async_eval(next_cur)

        token = int(cast(int, cur.item()))
        if token == eos_id:
            break
        tokens.append(token)
        if next_cur is not None:
            cur = next_cur

    return tokens, len(tokens)


def _pad_and_stack_encoder_outputs(
    memories: list[Any],
    valids: list[Any],
) -> tuple[Any, Any]:
    import mlx.core as mx

    max_t = max(int(mem.shape[1]) for mem in memories)
    padded_memories: list[Any] = []
    padded_valids: list[Any] = []
    for mem, val in zip(memories, valids, strict=True):
        pad_t = max_t - int(mem.shape[1])
        if pad_t > 0:
            mem = mx.pad(mem, [(0, 0), (0, pad_t), (0, 0)], constant_values=0)
            val = mx.pad(val, [(0, 0), (0, pad_t)], constant_values=False)
        padded_memories.append(mem)
        padded_valids.append(val)
    return mx.concatenate(padded_memories, axis=0), mx.concatenate(padded_valids, axis=0)


def _flush_batch_steps(
    pending: list[Any],
    active_orig_indices: list[int],
    results: list[list[int]],
    eos_id: int,
) -> tuple[list[int], list[int]]:
    import mlx.core as mx

    mx.eval(*pending)
    step_rows = [row.tolist() for row in pending]
    pending.clear()

    keep_positions: list[int] = []
    new_active: list[int] = []
    for pos, orig_idx in enumerate(active_orig_indices):
        hit_eos = False
        for row in step_rows:
            tok = int(row[pos])
            if tok == eos_id:
                hit_eos = True
                break
            results[orig_idx].append(tok)
        if not hit_eos:
            keep_positions.append(pos)
            new_active.append(orig_idx)
    return keep_positions, new_active


def _decode_batch(
    model: Any,
    memories: list[Any],
    valids: list[Any],
    prompt_ids: list[int],
    max_tokens: int,
    *,
    sync_interval: int = 8,
) -> tuple[list[list[int]], int]:
    """Batched greedy decoder with periodic sync and dynamic batch compaction."""
    import mlx.core as mx

    batch_size = len(memories)
    if batch_size == 0:
        return [], 0
    if batch_size == 1:
        toks, count = _decode_single(model, memories[0], valids[0], prompt_ids, max_tokens)
        return [toks], count
    if max_tokens <= 0:
        return [[] for _ in range(batch_size)], 0

    pair = _get_encoder_decoder(model)
    assert pair is not None
    _, decoder = pair

    memory, valid = _pad_and_stack_encoder_outputs(memories, valids)
    eos_id = int(model.config.eos_token_id)
    interval = max(1, sync_interval)
    cache = _make_sized_cache(model, max_tokens + len(prompt_ids))
    prompt_mx = mx.broadcast_to(
        mx.array([prompt_ids], dtype=mx.int32),
        (batch_size, len(prompt_ids)),
    )

    hidden = decoder(prompt_mx, memory, valid, cache)
    logits = _project_last_logits(model, decoder, hidden)
    cur = mx.argmax(logits[:, -1, :], axis=-1)
    mx.async_eval(cur)

    results: list[list[int]] = [[] for _ in range(batch_size)]
    active_orig_indices = list(range(batch_size))
    pending: list[Any] = [cur]
    steps_produced = 1

    while active_orig_indices:
        if len(pending) >= interval or steps_produced >= max_tokens:
            keep_positions, new_active = _flush_batch_steps(
                pending, active_orig_indices, results, eos_id
            )
            if not new_active or steps_produced >= max_tokens:
                break
            if len(keep_positions) < len(active_orig_indices):
                keep_mx = mx.array(keep_positions, dtype=mx.int32)
                memory = memory[keep_mx]
                valid = valid[keep_mx]
                cur = cur[keep_mx]
                _compact_cache(cache, keep_mx)
                active_orig_indices = new_active

        hidden = decoder(cur[:, None], memory, valid, cache)
        logits = _project_last_logits(model, decoder, hidden)
        cur = mx.argmax(logits[:, -1, :], axis=-1)
        mx.async_eval(cur)
        pending.append(cur)
        steps_produced += 1

    total_generated = sum(len(seq) for seq in results)
    return results, total_generated


def _prepare_waveform_numpy(
    audio: str | Path | np.ndarray | Any,
    *,
    sample_rate: int | None,
    target_sample_rate: int,
) -> np.ndarray:
    if isinstance(audio, (str, Path)):
        from mlx_audio.stt.utils import load_audio

        loaded = load_audio(str(audio), sr=target_sample_rate)
        arr = np.asarray(loaded, dtype=np.float32)
    else:
        arr = np.asarray(audio, dtype=np.float32)

    if arr.ndim == 2:
        if arr.shape[0] <= 8 and arr.shape[1] > arr.shape[0]:
            arr = np.mean(arr, axis=0, dtype=np.float32)
        else:
            arr = np.mean(arr, axis=1, dtype=np.float32)
    if arr.ndim != 1:
        raise ValueError(f"Expected mono waveform, got shape {arr.shape}.")

    if sample_rate is not None and sample_rate != target_sample_rate and arr.size > 0:
        from mlx_audio.stt.utils import resample_audio

        arr = np.asarray(resample_audio(arr, sample_rate, target_sample_rate), dtype=np.float32)

    return np.ascontiguousarray(arr, dtype=np.float32)


def _is_cjk_char(char: str) -> bool:
    code = ord(char)
    return 0x4E00 <= code <= 0x9FFF or 0x3040 <= code <= 0x309F or 0x30A0 <= code <= 0x30FF


def _is_cjk_text(text: str) -> bool:
    """Return True when at least 50% of letter characters are CJK ideographs, Hiragana, or Katakana."""
    letter_count = 0
    cjk_count = 0
    for char in text:
        if char.isalpha():
            letter_count += 1
            if _is_cjk_char(char):
                cjk_count += 1
    return letter_count > 0 and cjk_count * 2 >= letter_count


def _join_chunk_texts(texts: list[str], language: str = DEFAULT_LANGUAGE) -> str:
    non_empty = [text for text in texts if text]
    if not non_empty:
        return ""
    joined = "".join(non_empty)
    if language in _NO_SPACE_LANGUAGES or (language == "auto" and _is_cjk_text(joined)):
        return joined
    return " ".join(non_empty)


def _encode_chunks(
    model: Any,
    sorted_chunks: list[np.ndarray],
    *,
    encoder_batch_size: int,
    capture_layers: tuple[int, ...] = (),
) -> tuple[list[Any], list[Any], list[tuple[np.ndarray, np.ndarray, int]]]:
    import mlx.core as mx

    # Evaluate every 16 layers (3 syncs vs 48) to bound graph depth and peak RAM.
    eval_interval = 16
    sorted_memories: list[Any] = []
    sorted_valids: list[Any] = []
    sorted_alignments: list[tuple[np.ndarray, np.ndarray, int]] = []
    for start in range(0, len(sorted_chunks), encoder_batch_size):
        batch_waves = [
            mx.array(chunk, dtype=mx.float32)
            for chunk in sorted_chunks[start : start + encoder_batch_size]
        ]
        mem_batch, val_batch, align_batch = _encode_batch_with_alignment(
            model,
            batch_waves,
            eval_interval=eval_interval,
            capture_layers=capture_layers,
        )
        for row in range(int(mem_batch.shape[0])):
            sorted_memories.append(mem_batch[row : row + 1])
            sorted_valids.append(val_batch[row : row + 1])
        sorted_alignments.extend(align_batch)
    return sorted_memories, sorted_valids, sorted_alignments


def _decode_chunks(
    model: Any,
    sorted_memories: list[Any],
    sorted_valids: list[Any],
    *,
    prompt_ids: list[int],
    budget: int,
    decoder_batch_size: int,
) -> tuple[list[list[int]], int]:
    import mlx.core as mx

    if len(sorted_memories) == 1:
        toks, gen_count = _decode_single(
            model, sorted_memories[0], sorted_valids[0], prompt_ids, budget
        )
        return [toks], gen_count

    sorted_token_lists: list[list[int]] = []
    generation_tokens = 0
    for start in range(0, len(sorted_memories), decoder_batch_size):
        end = start + decoder_batch_size
        toks_batch, gen_count = _decode_batch(
            model,
            sorted_memories[start:end],
            sorted_valids[start:end],
            prompt_ids,
            budget,
        )
        sorted_token_lists.extend(toks_batch)
        generation_tokens += gen_count
    mx.clear_cache()
    return sorted_token_lists, generation_tokens


def _restore_chunk_texts(
    model: Any,
    sorted_token_lists: list[list[int]],
    order: list[int],
) -> list[str]:
    ordered_tokens: list[list[int]] = [[] for _ in range(len(order))]
    for sorted_pos, orig_idx in enumerate(order):
        ordered_tokens[orig_idx] = sorted_token_lists[sorted_pos]
    return [
        str(model._tokenizer.decode(toks, skip_special_tokens=True)).strip()
        for toks in ordered_tokens
    ]


def _restore_and_decode_text(
    model: Any,
    sorted_token_lists: list[list[int]],
    order: list[int],
    *,
    language: str,
) -> str:
    chunk_texts = _restore_chunk_texts(model, sorted_token_lists, order)
    return _join_chunk_texts(chunk_texts, language)


def _assign_words_to_segments(
    chunk_bounds: list[tuple[float, float]],
    chunk_texts: list[str],
    timed_words: list[tuple[str, float, float]],
) -> tuple[TranscriptSegment, ...]:
    word_buckets: list[list[WordTimestamp]] = [[] for _ in chunk_bounds]
    starts = [start for start, _ in chunk_bounds]
    for word, start, end in timed_words:
        idx = max(0, bisect_right(starts, start) - 1)
        if idx + 1 < len(chunk_bounds):
            cur_end = chunk_bounds[idx][1]
            if start - cur_end > starts[idx + 1] - start:
                idx += 1
        word_buckets[idx].append(WordTimestamp(word=word, start=float(start), end=float(end)))

    return tuple(
        TranscriptSegment(
            start=start,
            end=end,
            text=text,
            words=tuple(words),
        )
        for (start, end), text, words in zip(chunk_bounds, chunk_texts, word_buckets, strict=True)
    )


def _align_cohere_chunks(
    model: Any,
    chunks: list[np.ndarray],
    chunk_bounds: list[tuple[float, float]],
    chunk_texts: list[str],
    sorted_alignments: list[tuple[np.ndarray, np.ndarray, int]],
    order: list[int],
    *,
    language: str,
    sample_rate: int,
) -> tuple[TranscriptSegment, ...]:
    from mlx_audio.stt.models.cohere_asr_v2.alignment import (
        QUIET_EDGE_MIN_DURATION,
        ReferenceAligner,
        _detect_quiet_spans,
        _frame_rms,
    )

    cfg = model.config
    subsampling_factor = cfg.encoder_config["subsampling_factor"]
    hop_length = model._frontend.config.hop_length
    aligner = ReferenceAligner(
        model._tokenizer,
        window=cfg.word_boundary_window_frames,
        penalty=cfg.word_boundary_penalty,
        min_duration=cfg.word_boundary_min_duration_frames,
        subsampling_factor=subsampling_factor,
        alignment_tokenizer=model._alignment_tokenizer,
        hop_duration=hop_length / model._frontend.config.sample_rate,
    )

    ordered_alignments: list[tuple[np.ndarray, np.ndarray, int] | None] = [None] * len(order)
    for sorted_pos, orig_idx in enumerate(order):
        ordered_alignments[orig_idx] = sorted_alignments[sorted_pos]

    total_frames = sum(int(chunk.shape[0]) // hop_length for chunk in chunks)
    head_frames = total_frames // subsampling_factor + len(chunks)
    logit_bytes = (head_frames * cfg.word_timestamp_vocab_size + 2 * total_frames) * 4
    per_chunk = logit_bytes > _MAX_ALIGNMENT_BYTES

    timestamp_chunks: list[dict[str, Any]] = []
    timed_words: list[tuple[str, float, float]] = []
    for idx, (chunk, (start_s, _), text) in enumerate(
        zip(chunks, chunk_bounds, chunk_texts, strict=True)
    ):
        align_item = ordered_alignments[idx]
        assert align_item is not None
        ctc, boundary, length = align_item
        timestamp_chunks.append(
            {
                "ctc": ctc,
                "boundary": boundary,
                "length": length,
                "offset": start_s,
                "text": text,
                "silence_spans": _detect_quiet_spans(chunk, sample_rate),
                "edge_silence_spans": _detect_quiet_spans(
                    chunk,
                    sample_rate,
                    min_duration=QUIET_EDGE_MIN_DURATION,
                ),
                "frame_rms": _frame_rms(chunk, sample_rate),
            }
        )
        if per_chunk or idx == len(chunks) - 1:
            timed, missed, error = aligner.align_across(None, language, timestamp_chunks)
            timestamp_chunks.clear()
            timed_words.extend(timed)
            if missed:
                logger.warning("Cohere ASR alignment: %d unaligned words (%s)", len(missed), error)

    return _assign_words_to_segments(chunk_bounds, chunk_texts, timed_words)


def _compute_token_budget(model: Any, prompt_len: int, max_tokens: int) -> int:
    decoder_config = getattr(model.config, "decoder_config", None) or {}
    max_pos = int(decoder_config.get("max_position_embeddings", 4096))
    return min(max_tokens, max(1, max_pos - prompt_len))


def _build_metrics(
    *,
    audio_duration_s: float,
    started: float,
    split_s: float,
    encode_s: float = 0.0,
    decode_s: float = 0.0,
    chunks: int = 0,
    encoder_batch_size: int = 1,
    decoder_batch_size: int = 1,
    prompt_tokens: int = 0,
    generation_tokens: int = 0,
) -> TranscriptionMetrics:
    inference_s = time.perf_counter() - started
    peak_mb, active_mb = get_mlx_memory_mb()
    metrics = TranscriptionMetrics(
        audio_duration_s=audio_duration_s,
        inference_s=inference_s,
        split_s=split_s,
        encode_s=encode_s,
        decode_s=decode_s,
        chunks=chunks,
        encoder_batch_size=encoder_batch_size,
        decoder_batch_size=decoder_batch_size,
        prompt_tokens=prompt_tokens,
        generation_tokens=generation_tokens,
        total_tokens=prompt_tokens + generation_tokens,
        mlx_peak_mem_mb=peak_mb,
        mlx_active_mem_mb=active_mb,
    )
    logger.debug(
        "cohere_asr_v2 done: dur=%.2fs infer=%.3fs (split=%.3fs enc=%.3fs dec=%.3fs) "
        "chunks=%d batch=(%d,%d) tokens=%d",
        audio_duration_s,
        inference_s,
        split_s,
        encode_s,
        decode_s,
        chunks,
        encoder_batch_size,
        decoder_batch_size,
        generation_tokens,
    )
    return metrics


def _validate_cohere_language(language: str) -> str:
    normalized = language.strip().lower()
    if normalized not in COHERE_V2_LANGUAGES:
        supported = ", ".join(sorted(COHERE_V2_LANGUAGES))
        raise ValueError(
            f"Unsupported Cohere Transcribe 2 language {language!r}. Supported codes: {supported}."
        )
    return normalized


def _resolve_batch_plan(
    chunks: list[np.ndarray],
    encoder_batch_size: int | None,
    decoder_batch_size: int | None,
) -> tuple[list[int], int, int]:
    num_chunks = len(chunks)
    auto_enc, auto_dec = auto_batch_sizes(num_chunks)
    enc_bs = max(1, min(encoder_batch_size or auto_enc, num_chunks))
    dec_bs = max(1, min(decoder_batch_size or auto_dec, num_chunks))
    order = (
        sorted(range(num_chunks), key=lambda idx: int(chunks[idx].shape[0]), reverse=True)
        if num_chunks > 1
        else [0]
    )
    return order, enc_bs, dec_bs


def transcribe_cohere_v2_detailed(
    model: Any,
    audio: str | Path | np.ndarray | Any,
    *,
    language: str = DEFAULT_LANGUAGE,
    transcript_mode: str = "clean",
    max_tokens: int = 512,
    sample_rate: int | None = None,
    encoder_batch_size: int | None = None,
    decoder_batch_size: int | None = None,
    word_timestamps: bool = False,
) -> tuple[str, TranscriptionMetrics, tuple[TranscriptSegment, ...]]:
    """Run fast batched MLX inference for cohere_asr_v2 and return (text, metrics, segments)."""
    if max_tokens <= 0:
        raise ValueError("max_tokens must be positive")
    normalized_language = _validate_cohere_language(language)

    capture_layers: tuple[int, ...] = ()
    if word_timestamps:
        if ensure_cohere_v2_alignment_heads(model):
            capture_layers = (
                int(model.config.word_timestamp_layer),
                int(model.config.word_boundary_layer),
            )
        else:
            logger.warning(
                "Alignment heads unavailable for this checkpoint; using chunk-level segments."
            )

    reset_mlx_peak_memory()
    started = time.perf_counter()

    target_sr = int(getattr(model, "sample_rate", _DEFAULT_SAMPLE_RATE))
    waveform = _prepare_waveform_numpy(audio, sample_rate=sample_rate, target_sample_rate=target_sr)
    audio_duration_s = float(waveform.shape[0]) / float(target_sr)

    split_start = time.perf_counter()
    chunks = split_waveform_quiet_boundaries(waveform, sample_rate=target_sr)
    split_s = time.perf_counter() - split_start
    if not chunks:
        return (
            "",
            _build_metrics(audio_duration_s=audio_duration_s, started=started, split_s=split_s),
            (),
        )

    chunk_bounds: list[tuple[float, float]] = []
    sample_offset = 0
    for chunk in chunks:
        sample_end = sample_offset + int(chunk.shape[0])
        chunk_bounds.append(
            (float(sample_offset) / float(target_sr), float(sample_end) / float(target_sr))
        )
        sample_offset = sample_end

    prompt_ids = list(model.prompt_tokens(normalized_language, transcript_mode))
    budget = _compute_token_budget(model, len(prompt_ids), max_tokens)
    order, enc_bs, dec_bs = _resolve_batch_plan(chunks, encoder_batch_size, decoder_batch_size)

    encode_start = time.perf_counter()
    sorted_memories, sorted_valids, sorted_alignments = _encode_chunks(
        model,
        [chunks[idx] for idx in order],
        encoder_batch_size=enc_bs,
        capture_layers=capture_layers,
    )
    encode_s = time.perf_counter() - encode_start

    decode_start = time.perf_counter()
    sorted_token_lists, generation_tokens = _decode_chunks(
        model,
        sorted_memories,
        sorted_valids,
        prompt_ids=prompt_ids,
        budget=budget,
        decoder_batch_size=dec_bs,
    )
    decode_s = time.perf_counter() - decode_start

    chunk_texts = _restore_chunk_texts(model, sorted_token_lists, order)
    text = _join_chunk_texts(chunk_texts, normalized_language)

    if capture_layers:
        segments = _align_cohere_chunks(
            model,
            chunks,
            chunk_bounds,
            chunk_texts,
            sorted_alignments,
            order,
            language=normalized_language,
            sample_rate=target_sr,
        )
    else:
        segments = tuple(
            TranscriptSegment(start=start_s, end=end_s, text=chunk_text)
            for (start_s, end_s), chunk_text in zip(chunk_bounds, chunk_texts, strict=True)
            if chunk_text
        )

    metrics = _build_metrics(
        audio_duration_s=audio_duration_s,
        started=started,
        split_s=split_s,
        encode_s=encode_s,
        decode_s=decode_s,
        chunks=len(chunks),
        encoder_batch_size=enc_bs,
        decoder_batch_size=dec_bs,
        prompt_tokens=len(prompt_ids) * len(chunks),
        generation_tokens=generation_tokens,
    )
    return text, metrics, segments


def transcribe_cohere_v2(
    model: Any,
    audio: str | Path | np.ndarray | Any,
    *,
    language: str = DEFAULT_LANGUAGE,
    transcript_mode: str = "clean",
    max_tokens: int = 512,
    sample_rate: int | None = None,
    encoder_batch_size: int | None = None,
    decoder_batch_size: int | None = None,
) -> tuple[str, TranscriptionMetrics]:
    """Run fast batched MLX inference for cohere_asr_v2 and return (text, metrics)."""
    text, metrics, _ = transcribe_cohere_v2_detailed(
        model,
        audio,
        language=language,
        transcript_mode=transcript_mode,
        max_tokens=max_tokens,
        sample_rate=sample_rate,
        encoder_batch_size=encoder_batch_size,
        decoder_batch_size=decoder_batch_size,
        word_timestamps=False,
    )
    return text, metrics
