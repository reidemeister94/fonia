from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_audio.lm.models.cache import KVCache
from mlx_audio.stt.models.cohere_asr_v2.cohere_asr_v2 import Model as CohereV2Model
from mlx_audio.stt.models.cohere_asr_v2.cohere_asr_v2 import ModelConfig as CohereV2Config

from fonia.mlx_engine import (
    _decode_batch,
    _decode_single,
    _encode_batch,
    _is_cjk_text,
    _join_chunk_texts,
    auto_batch_sizes,
    is_cohere_v2_model,
    optimize_cohere_v2_model,
    resolve_local_model_path,
    split_waveform_quiet_boundaries,
    transcribe_cohere_v2,
)


class _DummyTokenizer:
    def __init__(self, vocab: dict[int, str] | None = None) -> None:
        self._vocab = vocab or {}

    def decode(self, tokens: list[int], skip_special_tokens: bool = True) -> str:
        del skip_special_tokens
        if not tokens:
            return ""
        return " ".join(self._vocab.get(tok, f"t{tok}") for tok in tokens)


class _ScriptedFrontend:
    def __call__(self, waveforms: list[mx.array]) -> tuple[mx.array, mx.array]:
        features = []
        lengths = []
        for wave in waveforms:
            # 1 frame per 1600 samples, minimum 2 frames
            n_frames = max(2, int(wave.shape[0]) // 1600)
            # First sample encodes the chunk id (0..7) so scripted decoder knows target sequence
            chunk_sig = float(wave[0].item()) if wave.shape[0] > 0 else 0.0
            feat = mx.full((n_frames, 16), chunk_sig, dtype=mx.float32)
            features.append(feat)
            lengths.append(n_frames)

        max_t = max(lengths)
        padded = []
        for feat in features:
            pad_t = max_t - int(feat.shape[0])
            if pad_t > 0:
                feat = mx.pad(feat, ((0, pad_t), (0, 0)), constant_values=0.0)
            padded.append(feat)
        return mx.stack(padded, axis=0), mx.array(lengths, dtype=mx.int32)


class _TinySubsampler(nn.Module):
    def __init__(self, d: int = 16) -> None:
        super().__init__()
        self.layers = [nn.Linear(d, d, bias=False)]
        self.layers[0].weight = mx.eye(d, dtype=mx.float32)

    def __call__(self, x: mx.array, lengths: mx.array) -> tuple[mx.array, mx.array]:
        return self.layers[0](x), lengths


class _TinyEncoderLayer(nn.Module):
    def __init__(self) -> None:
        super().__init__()

    def __call__(self, x: mx.array, valid: mx.array) -> mx.array:
        return x * valid[:, :, None].astype(x.dtype)


class _TinyEncoder(nn.Module):
    def __init__(self, d: int = 16) -> None:
        super().__init__()
        self.subsampler = _TinySubsampler(d)
        self.layers = [_TinyEncoderLayer(), _TinyEncoderLayer()]
        self.out_norm = lambda x: x


class _ScriptedEmbedding(nn.Module):
    def __init__(self, vocab_size: int = 32, d: int = 16) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.d = d

    def __call__(self, ids: mx.array) -> mx.array:
        return mx.zeros((*ids.shape, self.d), dtype=mx.float32)

    def as_linear(self, hidden: mx.array) -> mx.array:
        # hidden[..., 0] holds the desired target token id for each (B, T)
        target_ids = mx.round(hidden[..., 0]).astype(mx.int32)
        vocab = mx.arange(self.vocab_size, dtype=mx.int32)[None, None, :]
        return mx.where(vocab == target_ids[:, :, None], 10.0, -10.0)


class _ScriptedDecoder(nn.Module):
    """Real KVCache + cross-cache decoder emitting deterministic per-chunk token sequences."""

    def __init__(
        self,
        sequences: dict[int, list[int]],
        *,
        eos_token_id: int = 3,
        vocab_size: int = 32,
        d: int = 16,
    ) -> None:
        super().__init__()
        self.sequences = sequences
        self.eos_token_id = eos_token_id
        self.d = d
        self.embed_tokens = _ScriptedEmbedding(vocab_size=vocab_size, d=d)
        self.layers = [object()]
        self.proj = lambda x: x

    def __call__(
        self,
        ids: mx.array,
        memory: mx.array,
        valid: mx.array,
        cache: list[dict[str, object]],
    ) -> mx.array:
        batch_size, seq_len = int(ids.shape[0]), int(ids.shape[1])
        layer_cache = cache[0]
        kv: KVCache = layer_cache["self"]  # type: ignore[assignment]

        # Populate cross-attention cache on prefill (mirrors cohere_asr_v2 Attention)
        if layer_cache["cross"] is None:
            ck = memory[:, None, :, :]
            cv = memory[:, None, :, :]
            layer_cache["cross"] = (ck, cv)
        else:
            ck, _cv = layer_cache["cross"]  # type: ignore[misc]
            assert int(ck.shape[0]) == batch_size

        # Update real KVCache on every call so compaction slicing is genuinely exercised
        step_k = mx.ones((batch_size, 2, seq_len, 8), dtype=mx.float32) * float(kv.offset + 1)
        step_v = mx.ones((batch_size, 2, seq_len, 8), dtype=mx.float32)
        fetched_k, _fetched_v = kv.update_and_fetch(step_k, step_v)
        assert int(fetched_k.shape[0]) == batch_size

        # Compute step index (0 at prefill, 1 at first decode step, ...)
        prompt_len = 3
        gen_step = kv.offset - prompt_len

        # Read chunk_id from valid encoder memory (first valid frame, channel 0)
        masked_mem = memory * valid[:, :, None].astype(memory.dtype)
        # Validate padded frames do not affect chunk_id reading
        chunk_ids = [round(float(masked_mem[b, 0, 0].item())) for b in range(batch_size)]

        next_tokens: list[float] = []
        for cid in chunk_ids:
            seq = self.sequences.get(cid, [])
            if gen_step < len(seq):
                next_tokens.append(float(seq[gen_step]))
            else:
                next_tokens.append(float(self.eos_token_id))

        out = mx.zeros((batch_size, seq_len, self.d), dtype=mx.float32)
        last_col = mx.array(next_tokens, dtype=mx.float32)[:, None]
        # Store target token id in channel 0 of the last position
        out_np = np.array(out)
        out_np[:, -1, 0] = np.array(last_col).reshape(-1)
        return mx.array(out_np, dtype=mx.float32)


class _ScriptedCohereV2Model:
    def __init__(
        self,
        sequences: dict[int, list[int]],
        *,
        eos_token_id: int = 3,
        vocab: dict[int, str] | None = None,
    ) -> None:
        self.config = SimpleNamespace(
            model_type="cohere_asr_v2",
            eos_token_id=eos_token_id,
            tie_word_embeddings=True,
            decoder_config={"max_position_embeddings": 256},
        )
        self.model = {
            "encoder": _TinyEncoder(d=16),
            "decoder": _ScriptedDecoder(sequences, eos_token_id=eos_token_id, d=16),
        }
        self._frontend = _ScriptedFrontend()
        self._tokenizer = _DummyTokenizer(vocab)
        self.sample_rate = 16000
        self.word_timestamp_head = [mx.zeros((4, 4))]
        self.word_boundary_head = object()
        self.prompt_calls: list[tuple[str, str]] = []

    def prompt_tokens(self, language: str = "auto", transcript_mode: str = "clean") -> list[int]:
        self.prompt_calls.append((language, transcript_mode))
        return [1, 2, 4]

    def make_cache(self) -> list[dict[str, object]]:
        return [{"self": KVCache(), "cross": None} for _ in self.model["decoder"].layers]


def _make_real_tiny_cohere_v2() -> CohereV2Model:
    """Build a real mlx-audio CohereV2Model with tiny dimensions (d=16, 2L enc, 1L dec)."""
    mx.random.seed(42)
    cfg = CohereV2Config(
        encoder_config={
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "head_dim": 8,
            "conv_kernel_size": 3,
            "subsampling_conv_kernel_size": 3,
            "subsampling_conv_stride": 2,
            "subsampling_conv_channels": 8,
            "subsampling_factor": 4,
            "num_mel_bins": 128,
            "rms_norm_eps": 1e-5,
            "attention_bias": False,
            "mlp_bias": False,
            "convolution_bias": False,
            "rope_parameters": {"rope_theta": 10000.0},
        },
        decoder_config={
            "vocab_size": 32,
            "hidden_size": 16,
            "encoder_hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "rms_norm_eps": 1e-5,
            "attention_bias": False,
            "mlp_bias": False,
            "max_position_embeddings": 128,
            "rope_parameters": {"rope_theta": 10000.0},
        },
        vocab_size=32,
        tie_word_embeddings=True,
        eos_token_id=3,
        decoder_start_token_id=1,
    )
    model = CohereV2Model(cfg)
    model.eval()
    model._tokenizer = _DummyTokenizer()
    model.prompt_tokens = lambda language="auto", transcript_mode="clean": [1, 2, 4, 5]  # type: ignore[method-assign]
    mx.eval(model.parameters())
    return model


class SplitWaveformTests(unittest.TestCase):
    def test_empty_waveform_returns_empty_list(self) -> None:
        chunks = split_waveform_quiet_boundaries(np.empty(0, dtype=np.float32))
        self.assertEqual(chunks, [])

    def test_short_waveform_under_35s_returns_single_chunk(self) -> None:
        wave = np.ones(160_000, dtype=np.float32)  # 10s
        chunks = split_waveform_quiet_boundaries(wave)
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].shape[0], 160_000)

    def test_exact_35s_waveform_returns_single_chunk(self) -> None:
        wave = np.ones(560_000, dtype=np.float32)
        chunks = split_waveform_quiet_boundaries(wave)
        self.assertEqual(len(chunks), 1)
        self.assertEqual(chunks[0].shape[0], 560_000)

    def test_sliver_over_35s_splits_losslessly(self) -> None:
        wave = np.arange(560_800, dtype=np.float32)  # 35.05s
        chunks = split_waveform_quiet_boundaries(wave)
        self.assertEqual(len(chunks), 2)
        self.assertLessEqual(chunks[0].shape[0], 560_000)
        self.assertGreater(chunks[1].shape[0], 0)
        np.testing.assert_array_equal(np.concatenate(chunks), wave)

    def test_quiet_boundary_precision_splits_inside_zero_gap(self) -> None:
        sample_rate = 16000
        wave = np.full(40 * sample_rate, 0.5, dtype=np.float32)
        gap_start = int(32.4 * sample_rate)  # 518_400
        gap_end = int(32.6 * sample_rate)  # 521_600
        wave[gap_start:gap_end] = 0.0

        chunks = split_waveform_quiet_boundaries(wave, sample_rate=sample_rate)

        self.assertEqual(len(chunks), 2)
        self.assertGreaterEqual(chunks[0].shape[0], gap_start)
        self.assertLessEqual(chunks[0].shape[0], gap_end)
        np.testing.assert_array_equal(np.concatenate(chunks), wave)

    def test_110s_multi_chunk_respects_max_length_and_preserves_samples(self) -> None:
        rng = np.random.default_rng(7)
        wave = rng.standard_normal(110 * 16000).astype(np.float32)

        chunks = split_waveform_quiet_boundaries(wave)

        self.assertGreaterEqual(len(chunks), 4)
        for chunk in chunks:
            self.assertGreater(chunk.shape[0], 0)
            self.assertLessEqual(chunk.shape[0], 560_000)
        np.testing.assert_array_equal(np.concatenate(chunks), wave)

    def test_degenerate_parameters_still_make_forward_progress(self) -> None:
        wave = np.ones(4000, dtype=np.float32)
        chunks = split_waveform_quiet_boundaries(
            wave,
            sample_rate=100,
            chunk_seconds=10.0,
            search_seconds=20.0,
            window_samples=50,
        )
        self.assertGreaterEqual(len(chunks), 4)
        np.testing.assert_array_equal(np.concatenate(chunks), wave)


class HelperTests(unittest.TestCase):
    def test_is_cohere_v2_model_and_optimize_frees_alignment_heads(self) -> None:
        model = _ScriptedCohereV2Model({})
        self.assertTrue(is_cohere_v2_model(model))
        self.assertFalse(is_cohere_v2_model(object()))

        optimize_cohere_v2_model(model)
        self.assertIsNone(model.word_timestamp_head)
        self.assertIsNone(model.word_boundary_head)

    def test_auto_batch_sizes_tiers_and_capping(self) -> None:
        gib = 1024**3
        with patch(
            "mlx.core.device_info", return_value={"max_recommended_working_set_size": 36 * gib}
        ):
            self.assertEqual(auto_batch_sizes(20), (2, 12))
            self.assertEqual(auto_batch_sizes(3), (2, 3))
            self.assertEqual(auto_batch_sizes(1), (1, 1))

        with patch(
            "mlx.core.device_info", return_value={"max_recommended_working_set_size": 16 * gib}
        ):
            self.assertEqual(auto_batch_sizes(20), (2, 8))

        with patch(
            "mlx.core.device_info", return_value={"max_recommended_working_set_size": 8 * gib}
        ):
            self.assertEqual(auto_batch_sizes(20), (1, 4))

    def test_resolve_local_model_path_prefers_existing_path_and_local_cache(self) -> None:
        self.assertEqual(resolve_local_model_path("/tmp"), "/tmp")

        with tempfile.TemporaryDirectory() as tmp:
            snap = Path(tmp)
            cfg = snap / "config.json"
            cfg.write_text("{}", encoding="utf-8")
            # Without safetensors weights, falls back to repo ID
            with patch("huggingface_hub.try_to_load_from_cache", return_value=str(cfg)):
                self.assertEqual(resolve_local_model_path("org/partial"), "org/partial")
            # With safetensors weights present, resolves snapshot directory immediately
            (snap / "model.safetensors").write_bytes(b"")
            with patch("huggingface_hub.try_to_load_from_cache", return_value=str(cfg)) as lookup:
                self.assertEqual(resolve_local_model_path("org/repo"), str(snap))
                lookup.assert_called_once_with("org/repo", "config.json")

        with patch("huggingface_hub.try_to_load_from_cache", return_value=None):
            self.assertEqual(resolve_local_model_path("org/missing"), "org/missing")

    def test_is_cjk_text_and_join_chunk_texts_handle_cjk_and_latin_scripts(self) -> None:
        self.assertTrue(_is_cjk_text("こんにちは世界"))
        self.assertTrue(_is_cjk_text("カタカナと漢字"))
        self.assertTrue(_is_cjk_text("今天天气很好。"))
        self.assertTrue(_is_cjk_text("AB漢字"))
        self.assertFalse(_is_cjk_text("ABC漢字"))
        self.assertFalse(_is_cjk_text("Hello world"))
        self.assertFalse(_is_cjk_text("12345..."))

        self.assertEqual(_join_chunk_texts(["こんにちは", "世界"], "auto"), "こんにちは世界")
        self.assertEqual(_join_chunk_texts(["今天", "天气很好"], "auto"), "今天天气很好")
        self.assertEqual(_join_chunk_texts(["Hello", "world"], "auto"), "Hello world")
        self.assertEqual(_join_chunk_texts(["Ciao", "mondo"], "auto"), "Ciao mondo")
        self.assertEqual(_join_chunk_texts(["abc", "def"], "ja"), "abcdef")
        self.assertEqual(_join_chunk_texts(["abc", "def"], "zh"), "abcdef")
        self.assertEqual(_join_chunk_texts(["first", "", "second"], "en"), "first second")
        self.assertEqual(_join_chunk_texts(["", ""], "auto"), "")

    def test_transcribe_cohere_v2_rejects_unsupported_language_and_defaults_to_auto(self) -> None:
        model = _ScriptedCohereV2Model({0: [10]}, vocab={10: "hello"})
        wave = np.zeros(16000, dtype=np.float32)

        with self.assertRaisesRegex(ValueError, r"Unsupported Cohere Transcribe 2 language 'ru'"):
            transcribe_cohere_v2(model, wave, language="ru")

        text, _ = transcribe_cohere_v2(model, wave)
        self.assertEqual(text, "hello")
        self.assertEqual(model.prompt_calls, [("auto", "clean")])


class BatchedDecodeEquivalenceTests(unittest.TestCase):
    def test_scripted_decode_batch_matches_sequential_across_batch_sizes_and_compaction(
        self,
    ) -> None:
        sequences = {
            0: [10, 11, 12],  # hits EOS inside first sync interval
            1: [],  # immediate EOS (empty chunk)
            2: [20, 21, 22, 23, 24, 25, 26, 27, 28, 29],  # crosses sync boundary
            3: [5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21],  # longest
        }
        model = _ScriptedCohereV2Model(sequences, eos_token_id=3)
        prompt = model.prompt_tokens()

        # Different audio lengths to verify right-padding & valid masking
        waveforms = [
            mx.full((6400,), 0.0, dtype=mx.float32),
            mx.full((3200,), 1.0, dtype=mx.float32),
            mx.full((9600,), 2.0, dtype=mx.float32),
            mx.full((4800,), 3.0, dtype=mx.float32),
        ]
        memories = []
        valids = []
        for wave in waveforms:
            mem, val = _encode_batch(model, [wave])
            memories.append(mem)
            valids.append(val)

        # Sequential ground truth via _decode_single
        sequential = [
            _decode_single(model, mem, val, prompt, max_tokens=32)[0]
            for mem, val in zip(memories, valids, strict=True)
        ]
        self.assertEqual(sequential, [sequences[0], sequences[1], sequences[2], sequences[3]])

        # Verify B=1, 2, 3, 4 with sync_interval=4 (triggers compaction multiple times)
        for batch_size in (1, 2, 3, 4):
            batched, gen_count = _decode_batch(
                model,
                memories[:batch_size],
                valids[:batch_size],
                prompt,
                max_tokens=32,
                sync_interval=4,
            )
            self.assertEqual(batched, sequential[:batch_size])
            self.assertEqual(gen_count, sum(len(seq) for seq in sequential[:batch_size]))

    def test_decode_budget_truncation_matches_between_single_and_batch(self) -> None:
        sequences = {
            0: list(range(10, 30)),
            1: [11, 12],
            2: list(range(15, 35)),
        }
        model = _ScriptedCohereV2Model(sequences, eos_token_id=3)
        prompt = model.prompt_tokens()
        memories, valids = [], []
        for cid, n_samples in ((0, 8000), (1, 4800), (2, 6400)):
            mem, val = _encode_batch(model, [mx.full((n_samples,), float(cid), dtype=mx.float32)])
            memories.append(mem)
            valids.append(val)

        for budget in (1, 5, 8, 9):
            single = [
                _decode_single(model, mem, val, prompt, max_tokens=budget)[0]
                for mem, val in zip(memories, valids, strict=True)
            ]
            batched, _ = _decode_batch(
                model, memories, valids, prompt, max_tokens=budget, sync_interval=4
            )
            self.assertEqual(batched, single)
            for seq in batched:
                self.assertLessEqual(len(seq), budget)

    def test_transcribe_cohere_v2_restores_original_order_and_skips_empty_chunks(self) -> None:
        vocab = {10: "primo", 11: "pezzo", 20: "terzo", 21: "finale"}
        sequences = {
            1: [10, 11],
            2: [],  # silent middle chunk
            3: [20, 21],
        }
        model = _ScriptedCohereV2Model(sequences, eos_token_id=3, vocab=vocab)

        # Build 3 chunks with different lengths (middle is longest, last is shortest)
        chunk0 = np.full(31 * 16000, 1.0, dtype=np.float32)
        chunk1 = np.full(34 * 16000, 2.0, dtype=np.float32)
        chunk2 = np.full(10 * 16000, 3.0, dtype=np.float32)

        with patch(
            "fonia.mlx_engine.split_waveform_quiet_boundaries",
            return_value=[chunk0, chunk1, chunk2],
        ):
            text, metrics = transcribe_cohere_v2(
                model,
                np.concatenate([chunk0, chunk1, chunk2]),
                language="auto",
                transcript_mode="clean",
                max_tokens=16,
                encoder_batch_size=2,
                decoder_batch_size=3,
            )

        self.assertEqual(text, "primo pezzo terzo finale")
        self.assertEqual(metrics.chunks, 3)
        self.assertEqual(metrics.encoder_batch_size, 2)
        self.assertEqual(metrics.decoder_batch_size, 3)
        self.assertEqual(metrics.prompt_tokens, 9)
        self.assertEqual(metrics.generation_tokens, 4)
        self.assertEqual(metrics.total_tokens, 13)

    def test_real_tiny_cohere_v2_model_batched_matches_sequential_exactly(self) -> None:
        model = _make_real_tiny_cohere_v2()
        self.assertTrue(is_cohere_v2_model(model))
        prompt = model.prompt_tokens("auto", "clean")

        rng = np.random.default_rng(123)
        waves = [
            mx.array(rng.standard_normal(16000).astype(np.float32)),
            mx.array(rng.standard_normal(9600).astype(np.float32)),
            mx.array(rng.standard_normal(12800).astype(np.float32)),
        ]

        # Sequential reference using model's own encode/decode methods
        seq_tokens: list[list[int]] = []
        memories: list[mx.array] = []
        valids: list[mx.array] = []
        for wave in waves:
            mem, val = _encode_batch(model, [wave])
            memories.append(mem)
            valids.append(val)
            toks, _ = _decode_single(model, mem, val, prompt, max_tokens=12)
            seq_tokens.append(toks)

        # Batched encode + batched decode on real CohereV2Model
        batch_mem, batch_val = _encode_batch(model, waves)
        batch_mems = [batch_mem[i : i + 1] for i in range(len(waves))]
        batch_vals = [batch_val[i : i + 1] for i in range(len(waves))]
        batched_tokens, _ = _decode_batch(
            model, batch_mems, batch_vals, prompt, max_tokens=12, sync_interval=4
        )
        self.assertEqual(batched_tokens, seq_tokens)


if __name__ == "__main__":
    unittest.main()
