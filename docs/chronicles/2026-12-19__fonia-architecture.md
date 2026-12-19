---
type: decision
description: "Fonia architecture and performance overhaul: multilingual auto default, 6 model presets, unified CLI, TOML config, batched MLX engine, 8-bit default, in-memory audio, warm daemon with zero-copy IPC, async live pipeline, and benchmark suite."
status: active
archived: false
work_status: completed
---

# Fonia architecture and performance overhaul

## Context

Evolve the project into Fonia, a fast local multilingual speech-to-text CLI and warm daemon for Apple Silicon, combining maximum offline throughput, responsive live dictation, multi-model flexibility, persistent configuration, and repeatable profiling and benchmark gates.

## Findings (Apple M4 Pro, 48 GB)

**Open multilingual ASR models (December 2026).** Cohere Transcribe 2.0 leads open models across 14 languages (including automatic language detection), with 1.21% WER on Italian FLEURS, 7.05% on SwitchLingua IT+EN, and 0% hallucinations on HushBench. On the test voice memo (242.81 s, `.qta`, 8 chunks, 545 words), the quantized checkpoint `mlx-community/cohere-transcribe-2.0-8bit` produces output identical byte-for-byte to BF16 in `clean` mode (**0.0000% WER, 0.0000% CER**) and **0.0000% normalized WER** in `verbatim` mode. On 60 s of pink noise, white noise, and silence it emits **0 words**. It cuts GPU memory by **39%** (2.67 GiB vs 4.38 GiB) and cold-loads 3.27x faster (707 ms vs 2,311 ms).

**Runtimes, languages, and 4-bit quantization.** Swift (`mlx-audio-swift`) and Rust (`mlx-rs`) execute the same Metal and C++ kernels inside MLX, delivering 0% steady-state speedup over Python. CoreML/ANE on Cohere 2B is roughly 2x slower than MLX (14-22x RT, FP16 only, and 29 s on first load). Uniform 4-bit quantization does not speed up the encoder on M4 Pro and drops encoder cosine similarity to 0.585 because SwiGLU activations peak around 29,000.

**Bottlenecks in `cohere_asr_v2` (MLX-Audio 0.6.10-0.6.12).** The stock path decodes one chunk at a time (`B=1`), forces 48 synchronous `mx.eval(x)` calls per chunk in the encoder (384 syncs across 8 chunks), and calls `.item()` on every decoder token (about 900 syncs). Quiet-boundary search is not vectorized (350 syncs, 46 ms), 85 MB of unused F32 alignment heads remain resident in memory, and Hugging Face Hub runs online checks even for snapshots already cached locally (160-190 ms per startup).

## Decisions

**Stay on Python + MLX, upgraded to `mlx>=0.33.0` and `mlx-audio==0.6.12`.** Switching languages does not speed up Metal kernels. MLX 0.33.0 introduces a dedicated Metal kernel for padded depthwise `Conv1d`, used across all 48 Conformer layers.

**Multilingual `auto` default and 6 built-in model presets (`fonia/models.py`, `fonia/backend.py`).** Default language is `auto` across Cohere Transcribe 2's 14 supported languages, with CJK auto-joining in `mlx_engine.py` (omitting inter-chunk spaces for `ja`/`zh` and when auto-detected text is at least 50% CJK ideographs, Hiragana, or Katakana). Six presets are registered in `MODEL_PRESETS`: `default` (Cohere 2.0 8-bit), `bf16` (Cohere 2.0 BF16), `nano` (Cohere 2.0 Nano 8-bit), `parakeet` (Parakeet TDT 0.6B v3, 25 European languages), `qwen` (Qwen3 ASR 1.7B 8-bit, 30 languages), and `whisper` (Whisper Large v3 Turbo, 99 languages), plus custom Hugging Face repository IDs or local paths. `SpeechTranscriber` routes Cohere v2 models to the batched engine and adapts all other MLX-Audio models through signature-aware inspection of `model.generate` (filtering supported kwargs, mapping `auto` to `None` where required, translating ISO codes to English names for Qwen3 ASR, resampling when `sample_rate` is unsupported, and converting waveforms to `mx.array` for Parakeet).

**Unified single-entrypoint CLI and TOML configuration (`fonia/cli.py`, `fonia/config.py`).** One `fonia` command replaces separate per-role scripts: `fonia <file>` (rewritten to `transcribe`), `fonia live`, `fonia daemon start|stop|restart|status|serve`, `fonia models`, `fonia languages`, `fonia devices`, `fonia config show|set|unset|reset`, and `fonia bench`. Persistent defaults live in `~/.config/fonia/config.toml` (overridable via `FONIA_CONFIG`), layered under `FONIA_*` environment variables and per-command CLI flags.

**Batched MLX engine (`fonia/mlx_engine.py`).** Silence splitting is vectorized in NumPy (<0.3 ms). Chunks are sorted by length before batching. Encoding uses `B_enc=2` with evaluation every 16 layers: on `mlx 0.33.0` this proved faster and used 194 MB less memory than `B_enc=4`, while replacing `Conv1d(k=1)` with `matmul` was 6% slower and was discarded. Decoding is decoupled at `B_dec=12` (scaling down to `(2, 8)` and `(1, 4)` on lower-memory Macs) with pre-sized `KVCache` (`step>=512`), `lm_head` computed only on the final prefill token, and dynamic batch compaction every 8 steps; the `B=1` live path uses 1-step `async_eval`. F32 alignment heads are freed immediately after load (-85 MB). Local weights are resolved via `try_to_load_from_cache` (<0.2 ms, no network calls and no progress bars).

**8-bit default (`mlx-community/cohere-transcribe-2.0-8bit`).** With verified 0.0000% WER and CER parity, 8-bit is the `default` preset to save memory and startup time. `CohereLabs/cohere-transcribe-2.0` (`bf16`) remains available through `-m bf16` or persistent config.

**In-memory audio (`fonia/audio.py`).** 16 kHz mono WAV and FLAC files take a `soundfile` fast path (8 ms vs 102 ms, 12.8x-25x faster). All other formats stream in memory through an `ffmpeg` `pcm_f32le` pipe using `-map 0:a:0 -vn -sn -dn -af aresample=rematrix_maxval=1.0`, removing temporary files on disk while staying within 16-bit half-LSB parity (`1.53e-5`).

**Daemon file routing and zero-copy IPC (`fonia/daemon.py`, `fonia/cli.py`, `setup.sh`).** `fonia <file>` reuses the already warm daemon over `~/.cache/fonia/daemon.sock` through the `transcribe_file` command (about 120 B JSON payload, 0.05 ms IPC) with per-request `language`, `verbatim`, and `max_new_tokens`. File decoding runs outside `_model_lock`. The daemon runs a Metal warmup at startup, uses `fcntl.flock` on `daemon.lock`, handles graceful shutdown on `SIGTERM`, supports `fonia daemon restart -m <preset>`, answers `status` in under 1 ms, and reads PCM payloads through `memoryview` and `recv_into` without intermediate copies. When the daemon is not running or holds a different model, the cold fallback overlaps `ffmpeg` decoding and model loading in parallel (0 ms marginal decode time). The global `fonia` wrapper points directly to `.venv/bin/python`, and the LaunchAgent (`io.fonia.daemon.plist`) includes the Homebrew `PATH`. POSIX `shared_memory` and `mx.compile` were discarded because their gains were negligible (<1 ms and <2%).

**Async live pipeline and multilingual text filtering (`fonia/live.py`, `fonia/cli.py`).** A pre-allocated accumulation buffer replaces O(N^2) `np.concatenate`. Transcription runs on a dedicated worker thread fed by a bounded queue (`maxsize=8`) with a clean drain on the first Ctrl-C and an immediate abort on the second. Segmentation adds hysteresis, a 0.25 s post-roll, soft splitting past 80% of `max_segment_seconds`, `--adaptive-silence`, and a TTY status bar on `stderr`. The live non-Latin hallucination check (`>5%` non-Latin letters) is scoped strictly to `LATIN_SCRIPT_LANGUAGES` (`en`, `it`, `fr`, `de`, `es`, `pt`, `nl`, `pl`, `vi`) so `auto` and non-Latin languages pass through intact.

**Profiling, benchmarks, and quality gates (`fonia/profiling.py`, `fonia/bench.py`).** Added `--profile`, `--profile-json` (for both file and live runs), `--debug`, the `fonia bench` command (wrapper overhead, cold, warm, live slices, pink-noise gates, and WER/CER/word-diff checks), a `Makefile`, `ty` type checking, expanded Ruff rules, and comprehensive unit test coverage across the package.

## Measurements and evidence (Apple M4 Pro, 48 GB)

Before-and-after comparison on the test voice memo (242.81 s, `.qta`, 8 chunks, 892 tokens, 545 words):

| Metric | Before (BF16 sequential) | After (8-bit batched) | Change |
|---|---|---|---|
| Warm file inference (idle GPU) | 4.41 s | 2.75 s (`B=(2,8)`, 88.2x RT) | 1.60x faster |
| Decoder (892 tokens) | 1.96 s (465 tok/s) | 0.44 s (2,046 tok/s) | 4.5x faster |
| Quiet-boundary split | 46.2 ms | 0.21 ms | 220x faster |
| Active / peak GPU memory | 4.05 GiB / 4.27 GiB | 2.33 GiB / 3.10 GiB | -42.5% active / -27.4% peak |
| Cold load from OS cache | 2.31 s | 0.47-0.71 s (cache <1 ms, parallel decode: 0 ms marginal) | up to 4.9x faster |
| Accuracy vs BF16 reference | reference | 0.0000% WER, 0.0000% CER; 0 words on pink noise (60 s file, 5 s live) | byte-for-byte identical |
| Live warm (3 / 6 / 12 / 25 s slices) | n/a | 0.11 / 0.16 / 0.29 / 0.54 s (<100 ms on 3 s with idle GPU) | measured with `fonia bench` |

Known limitation: under concurrent GPU load on the host, inference latency scales proportionally with Metal contention. With a second MLX backend active on the same machine, the test voice memo (242.81 s, `.qta`) took about 4.8 s warm.
