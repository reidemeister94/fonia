# fonia

[![CI](https://github.com/reidemeister94/fonia/actions/workflows/ci.yml/badge.svg)](https://github.com/reidemeister94/fonia/actions/workflows/ci.yml)
![macOS Apple Silicon](https://img.shields.io/badge/macOS-Apple%20Silicon-000000?style=flat-square)
![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square)
![MLX 0.33+](https://img.shields.io/badge/MLX-0.33%2B-1168BD?style=flat-square)
[![License: MIT](https://img.shields.io/badge/License-MIT-22C55E?style=flat-square)](https://github.com/reidemeister94/fonia/blob/main/LICENSE)
![Model: Apache 2.0](https://img.shields.io/badge/Model-Apache%202.0-D97706?style=flat-square)

Local multilingual speech-to-text CLI and warm daemon for Apple Silicon using MLX. Transcribe audio and video files, dictate live from your microphone, pipe `stdin` into `jq`, batch-process folders, generate word-timed `.srt`/`.vtt` subtitles on demand, and switch between 6 MLX models (`Cohere 2`, `Nano`, `Parakeet`, `Qwen3`, `Whisper`) with one flag. Runs at **86-88x real-time** with **0% hallucinations on silence**, **~2.3 GiB active RAM**, and zero network calls after model download.

```bash
uv tool install fonia                                       # or: brew install reidemeister94/tap/fonia
fonia "Voice Memo.m4a" -o transcript.md                     # auto-detect language, 86-88x RT
fonia lecture.mp4 -o lecture.srt                            # word-timed SRT/VTT subtitles on demand
cat interview.mp3 | fonia - --format json | jq .text        # composable Unix stdin/JSON pipeline
fonia *.m4a --out-dir transcripts/ --format md              # multi-file batch, single model load
fonia live                                                  # live microphone dictation (<100 ms warm)
```

![fonia terminal demo](https://raw.githubusercontent.com/reidemeister94/fonia/main/docs/assets/demo.gif)

## Features

- **Fast batched MLX engine**: transcribes 3–4 minute recordings in 2–3 seconds (~86–88x real-time) on Apple Silicon using 8-bit Cohere Transcribe 2 (~2.3 GiB active RAM).
- **Output formats for real pipelines**: export plain text, Markdown, structured JSON (`--format json`), or word-timed `.srt` / `.vtt` subtitles (alignment heads load on demand so normal runs stay lightweight).
- **Unix-composable**: read any audio/video format from `stdin` (`fonia -`) or batch-process multiple files (`fonia *.m4a --out-dir out/`) in a single model load, with no temporary WAV files.
- **Multilingual & multi-model**: 14 languages plus `auto` out of the box, with `-m` switching to Cohere Nano, Parakeet TDT, Qwen3-ASR, Whisper Large v3 Turbo, or any Hugging Face MLX repo.
- **No VAD needed**: emits zero tokens on silence and background noise; clean punctuation by default or literal speech with `--verbatim`.
- **Warm background daemon**: `fonia daemon` keeps weights resident in Unified Memory across file, `stdin`, and live dictation commands.
- **Non-blocking live dictation**: continuous microphone capture with pause detection, adaptive silence threshold, and sub-100 ms warm response.
- **Reproducible benchmarks & profiling**: `fonia bench public` compares Fonia head-to-head against stock `mlx-audio`, Whisper, and Parakeet on public LibriSpeech audio; `--profile` inspects per-stage timings.

For implementation details (batched Conformer/decoder engine, zero-copy PCM IPC, and memory measurements), see the [Architecture Guide](https://github.com/reidemeister94/fonia/blob/main/docs/architecture.md).

## Setup

Requirements: Apple Silicon Mac (arm64), macOS, `ffmpeg`, and `portaudio`.

### Option 1: Install with uv or pipx (PyPI)

```bash
brew install ffmpeg portaudio
uv tool install fonia   # or: pipx install fonia
fonia daemon start      # optional: preload the warm daemon in the background
```

### Option 2: Install with Homebrew

```bash
brew install reidemeister94/tap/fonia
```

The Homebrew formula automatically installs `ffmpeg`, `portaudio`, and `python@3.12`.

### Option 3: Clone and install with macOS login daemon

```bash
git clone https://github.com/reidemeister94/fonia.git
cd fonia
./setup.sh
```

`setup.sh` installs `ffmpeg` and `portaudio` via Homebrew if missing, syncs `.venv` with `uv.lock`, installs `~/.local/bin/fonia`, and configures the macOS LaunchAgent at `~/Library/LaunchAgents/io.fonia.daemon.plist` with Homebrew in `PATH` and `HF_HUB_DISABLE_PROGRESS_BARS=1`.

The default model (`mlx-community/cohere-transcribe-2.0-8bit`, ~2.6 GB, Apache 2.0) downloads from Hugging Face on first run with no login required. Subsequent runs resolve the local cache in `<1 ms` with no network calls.

## Usage

### File Transcription, Formats, Stdin & Batch

```bash
fonia "Voice Memo.m4a"                             # auto-detect language, plain text to stdout
fonia "Voice Memo.m4a" -o transcript.md            # Markdown (format inferred from extension)
fonia talk.mp4 -o talk.srt                         # SRT subtitles (loads alignment heads on demand)
fonia talk.mp4 --format vtt                        # WebVTT subtitles to stdout
fonia meeting.m4a --format json                    # structured JSON with chunk segments
fonia meeting.m4a --format json --word-timestamps  # structured JSON with word-level timestamps
fonia meeting.m4a -l it --verbatim                 # Italian literal speech with fillers
fonia interview.wav -m nano                        # Cohere Nano preset (~0.7 GiB RAM)
cat memo.mp3 | fonia -                             # transcribe audio from stdin
yt-dlp -f bestaudio -o - URL | fonia - -f srt      # pipe web audio straight to subtitles
fonia *.m4a --out-dir out/ --format txt            # batch transcribe with one model load
fonia *.m4a --format json | jq '.[].text'          # batch JSON array on stdout
fonia audio.m4a --keep-wav audio.16k.wav           # write normalized 16 kHz mono WAV
fonia audio.m4a --no-daemon                        # bypass the warm daemon and load in-process
```

When `--format` (`-f`) is omitted, `fonia` infers the format from `-o` (`.txt`, `.md`, `.json`, `.srt`, `.vtt`, defaulting to `md` for unknown extensions), or emits `txt` for `stdout` and `--out-dir`.

When the daemon is running the requested model, `fonia` sends a ~120 B JSON `transcribe_file` request over Unix socket IPC (~0.05 ms) and applies per-request `-l`, `--verbatim`, `--max-new-tokens`, and `--word-timestamps`. For `fonia -`, decoded float32 PCM streams to the daemon over zero-copy IPC. When the daemon is stopped or running a different `-m` model, `fonia` runs in-process and overlaps audio decoding with weight loading.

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
| `default` (`8bit`, `cohere`) | `mlx-community/cohere-transcribe-2.0-8bit` | 14 + auto | ~2.3 GiB | ~86-88x RT | Yes |
| `bf16` (`cohere-bf16`) | `CohereLabs/cohere-transcribe-2.0` | 14 + auto | ~4.1 GiB | ~55x RT | Yes |
| `nano` (`fast`, `cohere-nano`) | `mlx-community/cohere-transcribe-2.0-nano-8bit` | 14 + auto | ~0.7 GiB | ~113x RT | Yes |
| `parakeet` (`parakeet-v3`) | `mlx-community/parakeet-tdt-0.6b-v3` | 25 European | ~2.4 GiB | ~142x RT | No |
| `qwen` (`qwen3`) | `mlx-community/Qwen3-ASR-1.7B-8bit` | 30 + auto | ~2.5 GiB | ~30x RT | No |
| `whisper` (`whisper-turbo`) | `mlx-community/whisper-large-v3-turbo-asr-fp16` | 99 + auto | ~1.5 GiB | ~40x RT | No |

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
fonia bench public                                       # reproducible LibriSpeech head-to-head table
fonia bench public --engines fonia,stock                 # quick 15 s engine-only comparison
fonia "Voice Memo.m4a" --profile                         # per-stage timings, RTFx, tok/s, RAM on stderr
fonia "Voice Memo.m4a" --profile-json report.json        # structured JSON profile report
fonia "Voice Memo.m4a" --debug                           # timestamped diagnostic logs
fonia bench run --audio sample.m4a --out base.json
fonia bench compare base.json cand.json                  # latency/RAM deltas, WER/CER drift, PASS/FAIL gates
```

Local development targets in `Makefile`:

```bash
make check      # ruff check, ruff format --check, ty check, and unittest suite
make cov        # pytest with per-module line coverage report
make bench      # run fonia bench (override with AUDIO=/path/to/file)
make diagrams   # render architecture PNG plates and validate layouts
```

## Measured Performance

### Reproducible Public Benchmark (`fonia bench public`)

Reproduce on your Mac in one command (`fonia bench public`). Measured on **Apple M4 Pro (48 GB)**, Python 3.12.13, `mlx 0.33.0`, `mlx-audio 0.6.12`, on **`openslr/librispeech_asr` (`clean/test`, speaker `6930`, chapter `75918`, 185.89 s, 479 reference words)**, 1 warmup + 2 measured runs per engine in isolated subprocesses:

| Engine | Median | Speed | Peak RAM | Active RAM | WER | CER | 15 s Pink Noise |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Fonia batched MLX (Cohere 2 8-bit)** | **2.16 s** | **86.0x RT** | 3.10 GiB | **2.32 GiB** | **1.46%** | **0.30%** | **0 words** |
| Stock `mlx-audio` (Cohere 2 8-bit) | 2.89 s | 64.2x RT | 2.60 GiB | 2.40 GiB | 1.46% | 0.30% | 0 words |
| Whisper Large v3 Turbo (`mlx-audio`) | 4.66 s | 39.9x RT | 2.41 GiB | 1.51 GiB | 1.67% | 0.88% | 2 words |
| Parakeet TDT 0.6B v3 (`mlx-audio`) | 1.31 s | 142.1x RT | 5.17 GiB | 2.37 GiB | 2.71% | 0.80% | 0 words |

- **Batched MLX vs stock `mlx-audio` on identical 8-bit weights**: 1.34x faster (86.0x RT vs 64.2x RT) with 0.00% WER/CER drift and 85 MB lower active RAM.
- **Word-timed SRT/VTT overhead**: on-demand alignment head load takes ~165 ms once and runs batched at ~75x RT (3.24 s for 242.81 s audio, 545 timed words).
- **Warm live slice latencies (`fonia bench`)**: `0.11 s` (3 s), `0.16 s` (6 s), `0.29 s` (12 s), `0.54 s` (25 s); under `100 ms` on 3 s slices with an idle GPU.
- **Audio ingestion**: `soundfile` fast-path loads mono 16 kHz WAV in `8 ms` (vs `102 ms` via disk-backed `ffmpeg`).
- **Limits**: punctuation and capitalization are always enabled in the Cohere MLX-Audio port; speaker diarization is not implemented.

## Architecture

See [Architecture Atlas](https://github.com/reidemeister94/fonia/blob/main/docs/architecture/README.md) for the system, runtime, MLX engine, and data-contract diagrams, and [Architecture Guide](https://github.com/reidemeister94/fonia/blob/main/docs/architecture.md) for detailed explanations.

## Documentation

- [Architecture Atlas](https://github.com/reidemeister94/fonia/blob/main/docs/architecture/README.md)
- [Architecture Guide](https://github.com/reidemeister94/fonia/blob/main/docs/architecture.md)
- [Architecture & Design Chronicle](https://github.com/reidemeister94/fonia/blob/main/docs/chronicles/2026-12-19__fonia-architecture.md)
- [Knowledge Map](https://github.com/reidemeister94/fonia/blob/main/docs/ATLAS.md)

## Contributing & License

- Contributions, local workflow, and PR checklist: [CONTRIBUTING.md](https://github.com/reidemeister94/fonia/blob/main/CONTRIBUTING.md)
- Source code: [MIT License](https://github.com/reidemeister94/fonia/blob/main/LICENSE)
- Default model weights (`Cohere Transcribe 2`): Apache 2.0 License
