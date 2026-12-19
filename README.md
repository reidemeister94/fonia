# fonia

![macOS Apple Silicon](https://img.shields.io/badge/macOS-Apple%20Silicon-000000?style=flat-square)
![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square)
![MLX 0.33+](https://img.shields.io/badge/MLX-0.33%2B-1168BD?style=flat-square)
[![License: MIT](https://img.shields.io/badge/License-MIT-22C55E?style=flat-square)](LICENSE)
![Model: Apache 2.0](https://img.shields.io/badge/Model-Apache%202.0-D97706?style=flat-square)

Local multilingual speech-to-text CLI and warm daemon for Apple Silicon using MLX. Up to 88x real-time, 0% hallucinations on silence, ~2.3 GiB active RAM, no network calls after model download.

```bash
uv tool install git+https://github.com/reidemeister94/fonia  # or ./setup.sh for login daemon
fonia "Voice Memo.m4a" -o transcript.md                     # auto-detect language, 88x RT
fonia live                                                  # live microphone dictation
fonia models                                                # list presets (Cohere 2, Nano, Parakeet, Qwen3, Whisper)
```

## Features

- **Batched MLX engine (`fonia/mlx_engine.py`)**: runs `mlx-community/cohere-transcribe-2.0-8bit` on `mlx 0.33+` and `mlx-audio 0.6.12` with vectorized 35 s quiet-boundary splitting, `B_enc=2` Conformer encoding, `B_dec=12` dynamic-compaction decoding, and 1-step `async_eval` pipelining for live chunks.
- **Multilingual and multi-model**: 14 languages plus `auto` by default, with `-m` switching to Cohere Nano (450M, ~0.7 GiB RAM), Parakeet TDT (25 European languages), Qwen3-ASR (30 languages), Whisper Large v3 Turbo (99 languages), or any Hugging Face MLX repo ID.
- **No VAD required**: Cohere Transcribe 2 emits zero tokens on silence and pink noise, producing clean text by default and literal speech with `--verbatim`.
- **Warm resident daemon**: `fonia daemon` keeps model weights loaded in Unified Memory (~2.3 GiB active) across file and live commands, accepts per-request `-l`, `--verbatim`, and `--max-new-tokens` overrides, and switches models via `fonia daemon restart -m <preset>`.
- **Zero-temp-file audio ingestion**: mono 16 kHz `.wav` and `.flac` files read directly through `soundfile` (`8 ms`); other formats (`.m4a`, `.qta`, `.mp3`, `.mp4`, etc.) stream through an in-memory `ffmpeg` `pcm_f32le` pipe.
- **Non-blocking live dictation**: pre-allocated capture buffer, pause-based segmentation with hysteresis, pre/post-roll, soft-splitting, and opt-in `--adaptive-silence`, backed by a worker thread and zero-copy PCM IPC.
- **Profiling and benchmarking**: `--profile`, `--profile-json`, `--debug`, and `fonia bench` with pure-Python WER/CER metrics and synthetic pink-noise hallucination gates.

## Setup

Requirements: Apple Silicon Mac, [uv](https://docs.astral.sh/uv/), and Homebrew (`ffmpeg` and `portaudio`).

### Option 1: Install with uv

```bash
brew install ffmpeg portaudio
uv tool install git+https://github.com/reidemeister94/fonia
fonia daemon start   # optional: preload the warm daemon in the background
```

### Option 2: Clone and install with macOS login daemon

```bash
git clone https://github.com/reidemeister94/fonia.git
cd fonia
./setup.sh
```

`setup.sh` installs `ffmpeg` and `portaudio` via Homebrew if missing, syncs `.venv` with `uv.lock`, installs `~/.local/bin/fonia`, and configures the macOS LaunchAgent at `~/Library/LaunchAgents/io.fonia.daemon.plist` with Homebrew in `PATH` and `HF_HUB_DISABLE_PROGRESS_BARS=1`.

If `~/.local/bin` is not in your `PATH`, add this to `~/.zshrc`:

```bash
export PATH="$HOME/.local/bin:$PATH"
```

The default model (`mlx-community/cohere-transcribe-2.0-8bit`, ~2.6 GB, Apache 2.0) downloads from Hugging Face on first run with no login required. Subsequent runs resolve the local cache in `<1 ms` with no network calls.

## Usage

### File Transcription

```bash
fonia "Voice Memo.m4a"                      # auto-detect language, print to stdout
fonia "Voice Memo.m4a" -o transcript.md     # write Markdown output
fonia meeting.m4a -l it --verbatim          # Italian literal speech with fillers and repetitions
fonia interview.wav -m nano                 # Cohere Nano preset (~0.7 GiB RAM)
fonia audio.m4a --keep-wav audio.16k.wav    # write normalized 16 kHz mono WAV
fonia audio.m4a --no-daemon                 # bypass the warm daemon and load in-process
fonia transcribe audio.m4a                  # explicit subcommand (equivalent to fonia audio.m4a)
```

When the daemon is running the requested model, `fonia` sends a ~120 B JSON `transcribe_file` request over Unix socket IPC (~0.05 ms) and applies per-request `-l`, `--verbatim`, and `--max-new-tokens`. When the daemon is stopped or running a different `-m` model, `fonia` runs in-process and overlaps audio decoding with weight loading.

### Live Microphone Dictation

```bash
fonia live                                  # listen to microphone and write phrases to stdout
fonia live -l en -o notes.md                # append English paragraphs to Markdown
fonia devices                               # list available microphones
fonia live --input-device 1                 # select microphone by index or name
fonia live --adaptive-silence               # adapt RMS threshold to ambient noise
```

Capture runs continuously without stalling during inference: `0.25 s` frames fill a pre-allocated buffer, pause detection closes segments, and a worker thread sends segments over zero-copy PCM IPC while updating a status line on `stderr`. First `Ctrl-C` flushes and drains pending audio; second `Ctrl-C` aborts immediately (exit `130`).

| Flag | Default | Description |
|---|---|---|
| `--live-frame-seconds` | `0.25` | Microphone capture frame duration in seconds |
| `--live-pause-seconds` | `2.0` | Continuous silence required to close a segment |
| `--live-min-speech-seconds` | `1.2` | Minimum voiced duration to trigger transcription |
| `--live-max-segment-seconds` | `25.0` | Maximum segment duration (alias `--live-chunk-seconds`) |
| `--silence-threshold` | `0.008` | RMS threshold below which a frame counts as silence |
| `--adaptive-silence` | off | Track ambient noise floor and adjust RMS threshold |
| `--no-live-text-filter` | off | Disable filtering of short noise fragments |
| `--no-daemon` | off | Load the model in-process instead of using the daemon |

### Models, Languages & Config

List built-in presets, local cache status, and the active daemon model with `fonia models`:

| Preset (aliases) | Model ID | Languages | Active RAM | Speed | Clean / Verbatim |
|---|---|---|---|---|---|
| `default` (`8bit`, `cohere`) | `mlx-community/cohere-transcribe-2.0-8bit` | 14 + auto | ~2.3 GiB | ~88x RT | Yes |
| `bf16` (`cohere-bf16`) | `CohereLabs/cohere-transcribe-2.0` | 14 + auto | ~4.1 GiB | ~55x RT | Yes |
| `nano` (`fast`, `cohere-nano`) | `mlx-community/cohere-transcribe-2.0-nano-8bit` | 14 + auto | ~0.7 GiB | ~113x RT | Yes |
| `parakeet` (`parakeet-v3`) | `mlx-community/parakeet-tdt-0.6b-v3` | 25 European | ~1.5 GiB | ~100x+ RT | No |
| `qwen` (`qwen3`) | `mlx-community/Qwen3-ASR-1.7B-8bit` | 30 + auto | ~2.5 GiB | ~30x RT | No |
| `whisper` (`whisper-turbo`) | `mlx-community/whisper-large-v3-turbo` | 99 + auto | ~1.6 GiB | ~40x RT | No |

`-m` also accepts any Hugging Face MLX repo ID or local checkpoint path. Inspect language support with `fonia languages`:

```bash
fonia languages                # supported languages for the configured default model
fonia languages -m parakeet    # language coverage for another preset
```

Persist defaults in `~/.config/fonia/config.toml` or override them with `FONIA_*` environment variables (`FONIA_LANGUAGE`, `FONIA_MODEL`, `FONIA_VERBATIM`, `FONIA_MAX_NEW_TOKENS`, `FONIA_ADAPTIVE_SILENCE`, `FONIA_SILENCE_THRESHOLD`, `FONIA_LIVE_PAUSE_SECONDS`, `FONIA_CONFIG`):

```bash
fonia config show                # print effective settings and resolved model ID
fonia config set language it     # set default language
fonia config set model nano      # set default model preset
fonia config reset               # remove config file and restore defaults
```

### Warm Daemon

```bash
fonia daemon status              # <1 ms probe: active model, PID, uptime, served requests
fonia daemon start               # preload weights, run Metal warmup, bind Unix socket
fonia daemon restart -m nano     # restart daemon with another model preset
fonia daemon stop                # stop daemon after draining any in-flight request
```

### Profiling & Benchmarks

```bash
fonia "Voice Memo.m4a" --profile                  # per-stage timings, RTFx, tok/s, RAM on stderr
fonia "Voice Memo.m4a" --profile-json report.json # structured JSON profile report
fonia "Voice Memo.m4a" --debug                    # timestamped diagnostic logs
fonia bench run --audio sample.m4a --out base.json
fonia bench compare base.json cand.json           # latency/RAM deltas, WER/CER drift, PASS/FAIL gates
```

Local development targets in `Makefile`:

```bash
make check      # ruff check, ruff format --check, ty check, and unittest suite
make cov        # pytest with per-module line coverage report
make bench      # run fonia bench (override with AUDIO=/path/to/file)
make diagrams   # render architecture PNG plates and validate layouts
```

## Measured Performance

Measured on **Apple M4 Pro (48 GB)** on a **4-minute voice memo (242.81 s, `.qta`, 8 chunks, 545 words)**:

| Configuration | Median Time | Speed | Memory | Notes |
|---|---|---|---|---|
| PyTorch (legacy) | 12.34 s (11.90-13.99 s) | 19.7x RT | ~8.70 GB RSS | Previous backend |
| MLX-Audio 0.5.0 (Transcribe 1) | 4.23 s | 57.4x RT | ~4.32 GB | Hallucinated on noise without VAD |
| Stock `mlx-audio` Cohere 2 BF16 (sequential) | 5.32 s cold (4.41 s infer) | 45.6x RT | 4.27 GiB peak (4.05 GiB active) | Sequential 1 chunk at a time, 384 encoder syncs |
| **Fonia Batched MLX + 8-bit (`mlx 0.33.0`)** | **2.75 s warm inference** (decoder 0.44 s = 2,046 tok/s, split 0.21 ms) | **88.2x RT** | **3.10 GiB peak (2.33 GiB active)** | **WER 0.0000% / CER 0.0000%** vs BF16; 0 words on 60 s pink noise |

- **Warm live slice latencies (`fonia bench`)**: `0.11 s` (3 s), `0.16 s` (6 s), `0.29 s` (12 s), `0.54 s` (25 s); under `100 ms` on 3 s slices with an idle GPU.
- **Audio ingestion**: `soundfile` fast-path loads mono 16 kHz WAV in `8 ms` (vs `102 ms` via disk-backed `ffmpeg`).
- **Limits**: punctuation and capitalization are always enabled in the Cohere MLX-Audio port; speaker diarization and word timestamps are not emitted.

## Architecture

![From audio to text](docs/architecture/img/index.png)

![Inside the batched MLX engine](docs/architecture/img/mlx_engine.png)

See [Architecture Atlas](docs/architecture/README.md) for all system, runtime, and data-flow diagrams, and [Architecture Guide](docs/architecture.md) for detailed explanations.

## Documentation

- [Architecture Atlas](docs/architecture/README.md)
- [Architecture Guide](docs/architecture.md)
- [Architecture & Design Chronicle](docs/chronicles/2026-12-19__fonia-architecture.md)
- [Knowledge Map](docs/ATLAS.md)

## Contributing & License

- Contributions, local workflow, and PR checklist: [CONTRIBUTING.md](CONTRIBUTING.md)
- Source code: [MIT License](LICENSE)
- Default model weights (`Cohere Transcribe 2`): Apache 2.0 License
