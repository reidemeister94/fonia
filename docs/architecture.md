---
type: explanation
description: "Architecture of Fonia: system overview, runtime containers, package components, model presets and configuration, async file and live flows, zero-copy daemon IPC protocol, batched MLX engine, and data model."
---

# Fonia Architecture

Fonia is a local multilingual speech-to-text tool built for Apple Silicon. The project balances two opposite practical constraints: high-throughput offline transcription for long audio files, and low-latency live dictation from the microphone. To avoid reloading model weights on every invocation, the system pairs a thin unified CLI with a resident background daemon that keeps the active model warm in Unified Memory and serializes access to the Metal GPU.

The default model preset (`default`) is 8-bit quantized Cohere Transcribe 2 (`mlx-community/cohere-transcribe-2.0-8bit`, roughly 2.6 GB on disk, Apache 2.0, no Hugging Face login required), running on Python 3.11+, `uv`, MLX (`>=0.33.0`), and MLX-Audio (`0.6.12`). At runtime it uses roughly 2.3 GiB of active memory and roughly 3.1 GiB at peak, defaulting to multilingual automatic language detection (`language = "auto"`). Five additional built-in presets (`bf16`, `nano`, `parakeet`, `qwen`, `whisper`) and arbitrary Hugging Face repository IDs or local checkpoints are selectable through `-m` / `--model` or persistent configuration in `~/.config/fonia/config.toml`.

For the 7 high-resolution visual plates (PNG and offline interactive HTML viewer), open the [Architecture Atlas](architecture/README.md).

## 1. System Context

All execution runs locally on the Mac. Network access is needed only on the first run of a model to download its checkpoint from Hugging Face Hub. From the second run onward, `resolve_local_model_path` locates the cached snapshot in under 1 ms without opening network connections or rendering progress bars. `launchd` can start the daemon at login through the `io.fonia.daemon` `LaunchAgent` (`~/Library/LaunchAgents/io.fonia.daemon.plist`), keeping the model warm before the user opens a terminal.

```mermaid
flowchart TB
    User(["User\n[Person]\nRuns fonia CLI commands and dictates audio into the microphone"])
    Launchd["macOS launchd\n[External OS Scheduler]\nStarts io.fonia.daemon at login"]

    subgraph Host["Local macOS Host (Apple Silicon)"]
        Sys["Fonia\n[Software System]\nUnified multilingual CLI and local resident daemon\nPython 3.11+ + uv + MLX 0.33+ + MLX-Audio 0.6.12"]
        FFmpeg["FFmpeg\n[External CLI Tool]\nDecodes audio into a 16 kHz mono pcm_f32le pipe"]
        CoreAudio["CoreAudio / PortAudio\n[External Audio Runtime]\nCaptures 16 kHz mono float32 microphone stream"]
        GPU["Apple Silicon GPU and Unified Memory\n[External Hardware Runtime]\nExecutes MLX graphs (~2.3 GiB active / ~3.1 GiB peak, 8-bit default)"]
        Disk["Local Filesystem\n[External Storage]\nAudio files, .md and JSON outputs, config.toml, HF cache, daemon.sock"]
    end

    HF["Hugging Face Hub\n[External Service]\nModel presets (default 8-bit ~2.6 GB, bf16 ~4.3 GB, nano, parakeet, qwen, whisper)"]

    User -->|"fonia file / live / daemon / models / languages / devices / config / bench"| Sys
    Launchd -->|"RunAtLoad: fonia.daemon serve"| Sys
    Sys -->|"Decode and resample"| FFmpeg
    CoreAudio -->|"PCM float32 frames (0.25 s)"| Sys
    Sys -->|"Batched Cohere v2 engine or MLX-Audio fallback"| GPU
    Sys -->|"Reads audio and config.toml, writes .md, JSON, and daemon.sock"| Disk
    Sys -.->|"First HTTPS download only (then cache <1 ms)"| HF

    classDef person fill:#08427b,stroke:#052e56,color:#ffffff
    classDef system fill:#1168bd,stroke:#0b4884,color:#ffffff
    classDef external fill:#64748b,stroke:#475569,color:#ffffff
    class User person
    class Sys system
    class Launchd,FFmpeg,CoreAudio,GPU,Disk,HF external
```

## 2. Runtime Containers

A single global Bash wrapper installed in `~/.local/bin/fonia` (configurable via `FONIA_BIN_DIR`) invokes `<repo>/.venv/bin/python -m fonia` directly with `exec`, falling back to `uv run --frozen --no-sync --project <repo> python -m fonia` only if `.venv` is missing. Skipping `uv` startup overhead keeps the CLI process down to roughly 36 ms of startup time.

`fonia` exposes one unified command tree:

- `fonia <file>` (rewritten by `normalize_argv` to `fonia transcribe <file>`): offline file transcription.
- `fonia live`: interactive microphone dictation.
- `fonia daemon start|stop|restart|status|serve`: warm background daemon lifecycle management.
- `fonia models`, `fonia languages`, `fonia devices`, `fonia config show|set|unset|reset`: lightweight inspection and persistent TOML configuration commands.
- `fonia bench`: isolated performance, latency, hallucination, and accuracy benchmark suite.

Four distinct runtime roles coexist:

- **File CLI Process**: an ephemeral process that loads `FoniaConfig` (`~/.config/fonia/config.toml` + `FONIA_*` env vars), resolves `-m` / `--model` via `resolve_model_id`, and tries to connect to the warm daemon (`connect` with a 0.2 s timeout). If the daemon does not respond or holds a different model, it falls back to the parallel cold path, decoding audio and loading MLX weights concurrently.
- **Live Client Process**: an interactive process that captures microphone input, detects speech pauses with `SpeechSegmenter`, and forwards completed segments to the daemon through an asynchronous worker thread (`LiveTranscriptionWorker`), keeping audio capture non-blocking.
- **Warm MLX Daemon**: a resident background process guarded by an exclusive `flock` (`daemon.lock`), which runs a 0.5 s silence warmup at startup, serves `daemon.sock` (`0o600`), and serializes GPU inference with `_model_lock`.
- **Benchmark Runner**: `fonia bench` runs the benchmark suite (wrapper overhead, cold CLI, warm daemon file mode, 3/6/12/25 s live slices, WER/CER, and pink-noise hallucination gates) against a private daemon in an isolated temporary directory (`FONIA_RUNTIME_DIR` and `FONIA_SOCKET`) so it never interferes with the user's running daemon.

```mermaid
flowchart TB
    User(["User"])

    subgraph Entrypoint["Global Wrapper (~/.local/bin/fonia, exec .venv/bin/python -m fonia)"]
        WMain["fonia\n[Unified Bash Wrapper]\nDispatches file shortcut, live, daemon, models, languages, devices, config, bench"]
    end

    subgraph Runtime["Runtime Processes"]
        FileProc["File CLI Process\n[Container: Python ~36 ms startup]\nDaemon-first (0.2 s) + parallel cold fallback"]
        LiveProc["Live Client Process\n[Container: Interactive Python]\nPre-allocated buffer + async LiveTranscriptionWorker"]
        DaemonProc["Warm MLX Daemon\n[Container: Background Python]\nResident model (~2.3 GiB default), flock, warmup, _model_lock"]
        BenchProc["Benchmark Runner\n[Container: Test Harness]\nPrivate daemon isolated via FONIA_RUNTIME_DIR"]
        UtilProc["Utility Commands\n[Container: Short-lived Python]\nmodels, languages, devices, config"]
    end

    subgraph Storage["Local State, Config, and Cache"]
        ConfigStore["User Config (~/.config/fonia/config.toml)\nOverridden by FONIA_CONFIG and FONIA_* env vars"]
        RuntimeCache["Runtime Cache (~/.cache/fonia/)\ndaemon.sock (0o600), daemon.pid, daemon.lock, daemon.log, daemon.launchd.log"]
        HFCache["HF Hub Cache (~/.cache/huggingface/hub/)\nSafetensors snapshot + config.json (<1 ms lookup)"]
        Outputs["User Outputs\nstdout, .md transcripts, --keep-wav, --profile-json, JSON bench reports"]
    end

    User --> WMain
    WMain -->|"fonia file / transcribe"| FileProc
    WMain -->|"fonia live"| LiveProc
    WMain -->|"fonia daemon start/stop/restart/status/serve"| DaemonProc
    WMain -->|"fonia bench"| BenchProc
    WMain -->|"fonia models / languages / devices / config"| UtilProc

    FileProc -->|"AF_UNIX transcribe_file (~120 B)"| DaemonProc
    FileProc -.->|"Cold fallback / --no-daemon"| HFCache
    FileProc --> ConfigStore
    FileProc --> Outputs

    LiveProc -->|"AF_UNIX transcribe (zero-copy PCM)"| DaemonProc
    LiveProc -.->|"Fallback --no-daemon / --no-live-daemon"| HFCache
    LiveProc --> ConfigStore
    LiveProc --> Outputs

    UtilProc --> ConfigStore
    UtilProc -.->|"Probe active model (0.15 s)"| DaemonProc
    UtilProc -.->|"Cache status check"| HFCache

    DaemonProc --> ConfigStore
    DaemonProc --> RuntimeCache
    DaemonProc --> HFCache

    BenchProc -->|"Private daemon.sock"| HFCache
    BenchProc --> Outputs

    classDef person fill:#08427b,stroke:#052e56,color:#ffffff
    classDef wrapper fill:#2563eb,stroke:#1d4ed8,color:#ffffff
    classDef container fill:#1168bd,stroke:#0b4884,color:#ffffff
    classDef store fill:#475569,stroke:#334155,color:#ffffff
    class User person
    class WMain wrapper
    class FileProc,LiveProc,DaemonProc,BenchProc,UtilProc container
    class ConfigStore,RuntimeCache,HFCache,Outputs store
```

## 3. Package Components

The `fonia` package is organized into 12 modules (`__main__.py`, `cli.py`, `models.py`, `config.py`, `audio.py`, `backend.py`, `mlx_engine.py`, `live.py`, `daemon.py`, `markdown.py`, `profiling.py`, and `bench.py`), plus `__init__.py` exposing `__version__`.

### Model Catalog (`fonia/models.py`)

`models.py` is the single owner of built-in model metadata, language tables (`COHERE_V2_LANGUAGES` and `ISO_LANGUAGE_NAMES`), preset resolution, and cache checks. `resolve_model_id` maps any preset name or alias (case-insensitively) to its Hugging Face repository ID and passes custom repository IDs or local filesystem paths through unchanged. `is_model_cached` checks whether a local path exists or whether `huggingface_hub.try_to_load_from_cache` finds `config.json` alongside at least one `*.safetensors` file in the snapshot directory.

| Preset | Aliases | Model ID | Engine | Languages | Active RAM | Speed | Clean/Verbatim |
|---|---|---|---|---|---|---|---|
| `default` | `8bit`, `cohere` | `mlx-community/cohere-transcribe-2.0-8bit` | Batched MLX | 14 + `auto` | ~2.3 GiB | ~88x RT | Yes |
| `bf16` | `cohere-bf16` | `CohereLabs/cohere-transcribe-2.0` | Batched MLX | 14 + `auto` | ~4.1 GiB | ~55x RT | Yes |
| `nano` | `fast`, `cohere-nano` | `mlx-community/cohere-transcribe-2.0-nano-8bit` | Batched MLX | 14 + `auto` | ~0.7 GiB | ~113x RT | Yes |
| `parakeet` | `parakeet-v3` | `mlx-community/parakeet-tdt-0.6b-v3` | MLX-Audio | 25 European | ~1.5 GiB | ~100x+ RT | No |
| `qwen` | `qwen3` | `mlx-community/Qwen3-ASR-1.7B-8bit` | MLX-Audio | 30 + `auto` | ~2.5 GiB | ~30x RT | No |
| `whisper` | `whisper-turbo` | `mlx-community/whisper-large-v3-turbo-asr-fp16` | MLX-Audio | 99 + `auto` | ~1.6 GiB | ~40x RT | No |

### Configuration Layer (`fonia/config.py`)

`config.py` owns `FoniaConfig`, a frozen dataclass covering 7 persistent settings (`language`, `model`, `verbatim`, `max_new_tokens`, `adaptive_silence`, `silence_threshold`, and `live_pause_seconds`). Configuration resolves in strict precedence order:

1. Built-in defaults (`language = "auto"`, `model = "default"`, `verbatim = False`, `max_new_tokens = 512`, `adaptive_silence = False`, `silence_threshold = 0.008`, `live_pause_seconds = 2.0`).
2. Persistent TOML file at `~/.config/fonia/config.toml` (or the path in `FONIA_CONFIG`), parsed via stdlib `tomllib`.
3. `FONIA_*` environment variables (`FONIA_LANGUAGE`, `FONIA_MODEL`, `FONIA_VERBATIM`, `FONIA_MAX_NEW_TOKENS`, `FONIA_ADAPTIVE_SILENCE`, `FONIA_SILENCE_THRESHOLD`, `FONIA_LIVE_PAUSE_SECONDS`).
4. Explicit CLI flags for the current invocation.

`fonia config show|set|unset|reset` delegates directly to `load_config`, `set_config_value`, `unset_config_value`, and `reset_config`, validating types and numeric bounds before writing TOML.

### Model Adapter and Signature-Aware Multi-Model Fallback (`fonia/backend.py`)

`backend.py` owns `SpeechTranscriber` and separates model orchestration from Cohere-specific graph optimizations in `mlx_engine.py`. When `is_cohere_v2_model(self.model)` holds (presets `default`, `bf16`, `nano`), inference runs through `transcribe_cohere_v2`. For all other MLX-Audio architectures (`parakeet`, `qwen`, `whisper`, or custom checkpoints), `_transcribe_generic_fallback` adapts the call dynamically using `inspect.signature(model.generate)`:

- `_inspect_generate_signature` discovers whether `model.generate` takes explicit option parameters or a generic `**kwargs` sink and inspects the first audio parameter annotation.
- `_build_fallback_options` passes only options accepted by that model (`transcript_mode`, `max_tokens`, `sample_rate`, `language`), maps `language="auto"` to `None` when the model lacks `transcript_mode` (such as Whisper or Qwen), and converts ISO codes to full English language names through `ISO_LANGUAGE_NAMES` when running `Qwen3ASRModel`.
- `_prepare_fallback_audio` resamples in-memory waveforms to 16 kHz when the model does not accept `sample_rate`, and converts NumPy `float32` arrays to `mx.array(float32)` when `_requires_mlx_array` detects Parakeet or an MLX-array-only parameter annotation.

`profiling.py` remains the cross-cutting module collecting MLX and RSS metrics and formatting reports for both cold and daemon runs.

```mermaid
flowchart TB
    subgraph Pkg["Package: fonia (12 modules)"]
        MainMod["__main__.py\n[Entrypoint]\nDelegates to cli.main()"]
        CLI["cli.py\n[CLI Orchestrator]\nnormalize_argv, transcribe, live,\ndaemon, models, languages, devices, config, bench"]
        Models["models.py\n[Model Registry]\nMODEL_PRESETS (6), COHERE_V2_LANGUAGES,\nISO_LANGUAGE_NAMES, resolve_model_id, is_model_cached"]
        Config["config.py\n[Configuration]\nFoniaConfig, ~/.config/fonia/config.toml,\nFONIA_* env overlay, set/unset/reset"]
        Audio["audio.py\n[Audio Loader]\nload_audio_waveform, WAV/FLAC fast-path,\nffmpeg pipe f32le, prepare_audio"]
        Backend["backend.py\n[Model Adapter]\nSpeechTranscriber, TranscriptionResult,\nload_mlx_model, signature-aware fallback, warmup"]
        MlxEngine["mlx_engine.py\n[Batched MLX Engine]\nresolve_local_model_path, optimize_cohere_v2_model,\nsplit_waveform_quiet_boundaries, transcribe_cohere_v2"]
        Live["live.py\n[Live Capture & Filter]\niter_microphone_chunks, SpeechSegmenter,\nLiveTranscriptionWorker, LiveStatusDisplay, should_emit_live_text"]
        Daemon["daemon.py\n[IPC Server & Client]\nLiveTranscriptionServer, LiveTranscriptionClient,\nread_audio_message, write_message, start/stop/restart/status"]
        Markdown["markdown.py\n[Markdown Output]\nbuild_markdown, write_markdown"]
        Profiling["profiling.py\n[Metrics & Debug]\nTranscriptionMetrics, ProfileReport,\nformat_profile_report, write_profile_json"]
        Bench["bench.py\n[Benchmark Harness]\nrun_wrapper_overhead, run_cold_cli,\nrun_warm_daemon_file, run_warm_live_slices, WER/CER"]
    end

    FFmpegExt["ffmpeg\n[Subprocess]"]
    SFExt["soundfile\n[libsndfile]"]
    SDExt["sounddevice\n[PortAudio]"]
    MlxExt["mlx_audio / mlx\n[Apple Silicon GPU]"]
    HFExt["huggingface_hub\n[Local Cache / Hub]"]
    SockExt["AF_UNIX / flock\n[OS IPC & Lock]"]

    MainMod --> CLI
    CLI --> Audio
    CLI --> Backend
    CLI --> Config
    CLI --> Models
    CLI --> Live
    CLI --> Daemon
    CLI --> Markdown
    CLI --> Profiling
    CLI --> Bench

    Config --> Models

    Daemon --> Audio
    Daemon --> Backend
    Daemon --> Config
    Daemon --> Models
    Daemon --> Profiling

    Backend --> Audio
    Backend --> MlxEngine
    Backend --> Models
    Backend --> Profiling

    MlxEngine --> Models
    MlxEngine --> Profiling

    Bench --> Audio
    Bench --> Daemon
    Bench --> Models

    Audio --> FFmpegExt
    Audio --> SFExt
    Live --> SDExt
    Backend --> MlxExt
    MlxEngine --> MlxExt
    MlxEngine --> HFExt
    Models --> HFExt
    Profiling --> MlxExt
    Daemon <--> SockExt
    Bench --> SFExt

    classDef comp fill:#1168bd,stroke:#0b4884,color:#ffffff
    classDef shared fill:#0f766e,stroke:#115e59,color:#ffffff
    classDef ext fill:#64748b,stroke:#475569,color:#ffffff
    class MainMod,CLI,Audio,Backend,MlxEngine,Live,Daemon,Markdown,Bench comp
    class Models,Config,Profiling shared
    class FFmpegExt,SFExt,SDExt,MlxExt,HFExt,SockExt ext
```

## 4. Core Flow: File Transcription

In file mode, `normalize_argv` turns bare invocations such as `fonia file.m4a` into `fonia transcribe file.m4a`. The CLI loads `FoniaConfig` (`config.toml` + `FONIA_*`), applies explicit flags, resolves the model preset via `resolve_model_id`, and validates the source file without creating any temporary WAV. It then sends the resolved path in a `transcribe_file` request of roughly 120 bytes (~0.05 ms of IPC), avoiding copying tens of megabytes of PCM data across the socket.

Inside the daemon, audio decoding (`load_audio_waveform`) runs **outside** `_model_lock`. When two requests arrive concurrently, the second request can decode its file through `soundfile` or `ffmpeg` while the first request runs on the GPU. WAV and FLAC files already at 16 kHz mono take the `soundfile` fast-path without spawning `ffmpeg`; all other formats (`.m4a`, `.qta`, multichannel audio, or other sample rates) stream straight into memory through an `ffmpeg` pipe (`-map 0:a:0 -vn -sn -dn -af aresample=rematrix_maxval=1.0 -ac 1 -ar 16000 -f f32le -acodec pcm_f32le pipe:1`).

If `--no-daemon` is set, the daemon fails to respond within 0.2 s, or the daemon holds a different resolved model ID than `--model`, the CLI switches to the parallel cold path. A `ThreadPoolExecutor(max_workers=1)` decodes the audio while the main thread resolves the HF cache in `<1 ms`, loads MLX weights, and (for Cohere Transcribe 2 models) drops the unused F32 alignment heads (`word_timestamp_head` and `word_boundary_head`, freeing roughly 85 MB).

```mermaid
sequenceDiagram
    actor User as User
    participant CLI as cli.py (run_file_mode)
    participant Cfg as config.py / models.py
    participant Daemon as daemon.py (LiveTranscriptionServer)
    participant Audio as audio.py (load_audio_waveform)
    participant Backend as backend.py (SpeechTranscriber)
    participant MLX as mlx_engine.py / MLX-Audio
    participant Out as markdown.py / profiling.py

    User->>CLI: fonia file.m4a [-m preset] [-l auto] [--verbatim] [-o out.md] [--profile]
    CLI->>Cfg: load_config() + resolve_model_id(model)
    Cfg-->>CLI: FoniaConfig + resolved model_id
    CLI->>CLI: _validate_audio_source(audio)

    alt Path A: Warm Daemon (default, without --no-daemon)
        CLI->>Daemon: connect(timeout=0.2 s) + info()
        Daemon-->>CLI: config.model_id == args.model
        CLI->>Daemon: transcribe_file(path, language, verbatim, max_new_tokens, keep_wav) (~120 B, ~0.05 ms IPC)
        Note over Daemon,Audio: Audio decoding runs OUTSIDE _model_lock
        Daemon->>Audio: load_audio_waveform(path, keep_wav)
        Audio-->>Daemon: LoadedAudio (soundfile fast-path for 16 kHz mono WAV/FLAC, or ffmpeg pcm_f32le pipe)
        Note over Daemon,MLX: GPU critical section under _model_lock
        Daemon->>Backend: transcribe_waveform_detailed(samples, sr, language, verbatim, max_new_tokens)
        Backend->>MLX: transcribe_cohere_v2(...) or signature-aware model.generate(...)
        MLX-->>Backend: (text, TranscriptionMetrics)
        Backend-->>Daemon: TranscriptionResult
        Daemon-->>CLI: JSON {ok, text, audio_strategy, audio_prepare_s, metrics}
    else Path B: Parallel Cold Fallback (--no-daemon, daemon absent, or model mismatch)
        par ThreadPoolExecutor(max_workers=1)
            CLI->>Audio: load_audio_waveform(source, keep_wav)
            Audio-->>CLI: LoadedAudio + audio_prepare_s
        and Main thread
            CLI->>Backend: SpeechTranscriber(model_id, language, verbatim, max_new_tokens)
            Backend->>MLX: resolve_local_model_path (<1 ms) + load() + optimize_cohere_v2_model()
            MLX-->>Backend: MLX model ready (~85 MB alignment heads freed for Cohere v2)
        end
        CLI->>Backend: transcribe_waveform_detailed(loaded.samples, loaded.sample_rate)
        Backend->>MLX: transcribe_cohere_v2(...) or signature-aware model.generate(...)
        MLX-->>Backend: (text, TranscriptionMetrics)
        Backend-->>CLI: TranscriptionResult
    end

    opt --profile or --profile-json
        CLI->>Out: format_profile_report() on stderr / write_profile_json()
    end
    alt --output omitted
        CLI-->>User: print(text) on stdout
    else --output provided
        CLI->>Out: write_markdown(output, source, model_id, language, text)
        Out-->>CLI: destination path
        CLI-->>User: Report saved destination path on stderr
    end
```

## 5. Core Flow: Live Async Pipeline and `SpeechSegmenter` State Machine

### 5a. End-to-End Live Async Pipeline

During live dictation (`fonia live`), microphone capture must never stall while MLX transcribes the previous utterance. The pipeline decouples capture from inference using two bounded queues:

1. The PortAudio callback (`sounddevice.InputStream`, mono `float32` at 16 kHz) copies each block with `put_nowait` into `audio_queue` (`maxsize=256`). Overflows are counted by `_AudioDropTracker`, which rate-limits warnings on `stderr` to at most one every 5 s.
2. `iter_microphone_chunks` fills a pre-allocated `float32` buffer (`_consume_into_buffer`) and emits fixed `0.25 s` frames into `SpeechSegmenter`.
3. Each completed `AudioSegment` enters `segment_queue` (`maxsize=8`, `drop_oldest=True` policy) and is consumed by the `LiveTranscriptionWorker` thread. The worker sends per-request parameters (`language`, `verbatim`, `max_new_tokens`) to the daemon over zero-copy IPC, or falls back to an in-process `SpeechTranscriber` when `--no-daemon` (or its alias `--no-live-daemon`) is set or when the daemon is unreachable or holds a different model.
4. Before printing, `on_result` clears the `LiveStatusDisplay` TTY bar on `stderr` (`Speaking` / `Listening`), filters output through `should_emit_live_text`, records per-segment latency for `--profile` / `--profile-json`, and writes to `stdout` or appends to the live Markdown file.
5. **Latin-script-scoped live text filter (`fonia/live.py`)**: `should_emit_live_text` enforces the `non_latin_letter_ratio > 0.05` hallucination guard **only** when `language` belongs to `LATIN_SCRIPT_LANGUAGES` (`en`, `it`, `fr`, `de`, `es`, `pt`, `nl`, `pl`, `vi`). In `"auto"` mode or for non-Latin languages (`ar`, `el`, `ja`, `ko`, `zh`, and others), non-Latin text is never discarded by the script check. Blocklisted filler phrases (`NOISE_HALLUCINATION_PHRASES`) and short-utterance duration guards (`<=1` word under 2.0 s speech, `<=2` words under 1.5 s speech) remain active unless `--no-live-text-filter` is passed.
6. On the first `Ctrl-C`, `_drain_live_worker` calls `segmenter.flush()` and waits for the queue to drain (`worker.close(drain=True)`), then writes `--profile-json` if requested. A second `Ctrl-C` during drain aborts immediately (`worker.close(drain=False)`, exit code `130`).

```mermaid
flowchart LR
    Mic["Microphone\n16 kHz mono float32"] --> CB["PortAudio Callback\nput_nowait (non-blocking)"]
    CB --> AQ["audio_queue\nQueue(256) + _AudioDropTracker"]
    AQ --> Buf["Pre-allocated float32 Buffer\n_consume_into_buffer (0.25 s frames)"]
    Buf --> Seg["SpeechSegmenter\nRMS, hysteresis, pre/post-roll"]
    Seg -->|"AudioSegment"| SQ["segment_queue\nQueue(8), drop_oldest=True"]
    SQ --> Worker["LiveTranscriptionWorker\nFIFO daemon thread"]

    Worker --> Mode{"Daemon active and\nmodel compatible?"}
    Mode -->|"Yes (default)"| IPC["LiveTranscriptionClient\nZero-copy IPC\n(language, verbatim, max_new_tokens)"]
    IPC --> Server["Warm MLX Daemon\n_model_lock + active MLX model"]
    Mode -->|"No (--no-daemon /\nfallback)"| Local["In-process SpeechTranscriber\nLocal MLX"]

    Server --> Filter["should_emit_live_text\nnon-Latin <= 5% only for Latin languages,\nblocklist, short utterance guard"]
    Local --> Filter

    Filter -->|"Rejected"| Drop["Drop"]
    Filter -->|"Accepted"| ClearTTY["LiveStatusDisplay.clear()\n(clears stderr status bar)"]
    ClearTTY --> Out{"--output?"}
    Out -->|"No"| Stdout["stdout (text + trailing space)"]
    Out -->|"Yes"| LiveMD["append_live_markdown_chunk\n+ '.' on stderr"]

    CtrlC1["1st Ctrl-C"] -.->|"flush() + close(drain=True)"| Worker
    CtrlC2["2nd Ctrl-C during drain"] -.->|"close(drain=False), exit 130"| Worker

    classDef io fill:#64748b,stroke:#475569,color:#ffffff
    classDef proc fill:#1168bd,stroke:#0b4884,color:#ffffff
    classDef queue fill:#0f766e,stroke:#115e59,color:#ffffff
    classDef ctrl fill:#2563eb,stroke:#1d4ed8,color:#ffffff
    class Mic,Stdout,LiveMD,Drop io
    class CB,Buf,Seg,Worker,IPC,Server,Local,Filter,ClearTTY proc
    class AQ,SQ,Mode,Out queue
    class CtrlC1,CtrlC2 ctrl
```

### 5b. `SpeechSegmenter` State Machine

`SpeechSegmenter` turns a continuous stream of `0.25 s` frames into natural utterances without clipping word onsets or endings. Four mechanisms prevent harsh cuts:

- **Pre-roll (`0.25 s`)**: while in `Idle`, silent frames remain in a circular `deque` and are prepended to the segment as soon as speech begins.
- **Optional adaptive noise floor (`--adaptive-silence` or `adaptive_silence = true` in config)**: in `Idle`, an exponential moving average (`alpha = 0.15`) tracks background noise and sets `effective_threshold = max(silence_threshold, noise_floor * 2.5)`.
- **Schmitt-trigger hysteresis (`0.65x`)**: once in `Active`, a frame stays voiced as long as `RMS >= effective_threshold * 0.65`, avoiding dropouts on quiet consonants.
- **Soft split (`80%` of `max_segment_seconds`) and post-roll (`0.25 s`)**: past `20.0 s` (80% of the `25.0 s` default cap), a short `0.5 s` pause cleanly ends the utterance instead of waiting for a `hard_cut`. When closing a segment, `_trim_trailing_silence` retains up to `0.25 s` of `post_roll` after the last voiced frame. After a `hard_cut`, the last frame carries over into the next segment's `pre_roll`.

```mermaid
stateDiagram-v2
    [*] --> Idle

    Idle : Listening (inactive)
    Idle : Keeps pre_roll (0.25 s)
    Idle : If adaptive_silence, EMA noise_floor (alpha=0.15)
    Idle : effective_threshold = max(threshold, noise_floor * 2.5)

    Active : Recording segment
    Active : Schmitt-trigger hysteresis (voiced if RMS >= 0.65 * effective_threshold)
    Active : Tracks speech_seconds, silence_seconds, segment_seconds

    Finalizing : Closing segment
    Finalizing : _trim_trailing_silence keeps post_roll (0.25 s)
    Finalizing : Checks speech_seconds >= min_speech_seconds (1.2 s)

    EmitSegment : Concatenates float32 and returns AudioSegment
    Discard : Drops empty or overly short segment

    Idle --> Idle : Silent frame (RMS < effective_threshold)
    Idle --> Active : Voiced frame (RMS >= effective_threshold or no_silence_skip)

    Active --> Active : Voiced frame (silence_seconds = 0)
    Active --> Active : Silent frame below cut limits

    Active --> Finalizing : pause (silence >= 2.0 s)
    Active --> Finalizing : soft_split (segment >= 80% max and silence >= 0.5 s)
    Active --> Finalizing : hard_cut (segment >= 25.0 s)
    Active --> Finalizing : flush() on 1st Ctrl-C

    Finalizing --> EmitSegment : speech_seconds >= 1.2 s and frames non-empty
    Finalizing --> Discard : speech_seconds < 1.2 s or empty

    EmitSegment --> Idle : _reset() (on hard_cut keeps last frame in pre_roll)
    Discard --> Idle : _reset() (on hard_cut keeps last frame in pre_roll)
```

## 6. Daemon Lifecycle, `flock` Concurrency, and Zero-Copy Wire Protocol

### 6a. Zero-Copy Binary Frame (`PROTOCOL_VERSION = 2`)

Clients and the daemon communicate over a local `AF_UNIX` socket (`~/.cache/fonia/daemon.sock`, overridable via `FONIA_SOCKET` or `FONIA_RUNTIME_DIR`, permissions `0o600`) using self-delimited binary frames with hard size bounds (`MAX_HEADER_BYTES = 64 KiB`, `MAX_AUDIO_BYTES = 512 MiB`). `write_message` coalesces the 4-byte `uint32` big-endian length prefix and the UTF-8 JSON header into a single `sendall` call to avoid extra syscalls, then transmits any audio payload straight from a `memoryview` (`contiguous.data.cast("B")`) without allocating an intermediate `bytes` copy. On the server side, `read_audio_message` allocates the target NumPy array directly (`np.empty(audio_size // 4, dtype=np.float32)`) and fills it from the socket with `sock.recv_into(samples.data.cast("B"))`.

```mermaid
flowchart LR
    Prefix["Header Length\n4-byte uint32 big-endian\nCoalesced with JSON header"] --> Header["UTF-8 JSON Header (<= 64 KiB)\ncommand: ping | info | transcribe | transcribe_file\nfields: audio_bytes, sampling_rate, dtype,\nlanguage, verbatim, max_new_tokens, path, keep_wav"]
    Header --> Payload["Raw PCM Payload (optional, <= 512 MiB)\nfloat32 little-endian mono (audio_bytes % 4 == 0)\nClient: sendall(memoryview) zero-copy\nServer: recv_into(np.empty(..., float32))"]

    classDef frame fill:#1168bd,stroke:#0b4884,color:#ffffff
    classDef zero fill:#0f766e,stroke:#115e59,color:#ffffff
    class Prefix,Header frame
    class Payload zero
```

### 6b. Lifecycle, `flock`, and Multi-Client Concurrency

The daemon resolves startup defaults from `load_config()` (`~/.config/fonia/config.toml` + `FONIA_*` env vars) and any explicit flags passed to `fonia daemon start`, `fonia daemon restart`, or `fonia daemon serve` (such as `-m nano` to hot-swap the resident model).

A second concurrent daemon launch is rejected immediately by `fcntl.flock(LOCK_EX | LOCK_NB)` on `daemon.lock`, preventing two processes from loading duplicate model copies into Unified Memory. Before binding the socket, `start()` runs a warmup pass on 0.5 s of silence (`np.zeros(8000, float32)`) to compile Metal kernels and stabilize first-request latency.

While running, each client connection is served on its own thread (`handle_client`). `info` and `ping` respond immediately even while the GPU is busy (reporting `busy: true`), `transcribe_file` decodes audio outside `_model_lock`, and only MLX inference enters the `_model_lock` critical section. On `SIGTERM` or `SIGINT`, the server sets `_stop_event`, exits the `accept` loop (0.5 s timeout), closes the listening socket, acquires `_model_lock` to drain any in-flight Metal inference, removes `daemon.sock` and `daemon.pid` (only if the PID matches its own), and releases `daemon.lock`.

```mermaid
sequenceDiagram
    actor User as User
    participant Ctrl as fonia daemon
    participant Daemon as LiveTranscriptionServer
    participant Lock as _model_lock (GPU)
    participant FileClient as Client A (fonia file)
    participant LiveClient as Client B (fonia live)

    User->>Ctrl: fonia daemon start [-m preset] [--timeout 120]
    Ctrl->>Daemon: _probe_server(0.2 s) -> info()
    alt Not running
        Ctrl->>Daemon: Popen(fonia.daemon serve, start_new_session=True, log -> daemon.log)
        Daemon->>Daemon: load_config() + SpeechTranscriber() + flock(LOCK_EX | LOCK_NB on daemon.lock)
        Daemon->>Daemon: warmup() (0.5 s silence) + bind AF_UNIX (0o600) + write daemon.pid
        loop wait_until_ready (poll every 0.1 s + check proc.poll() for crash)
            Ctrl->>Daemon: info()
            Daemon-->>Ctrl: {ok: true, protocol_version: 2, config, pid, uptime_seconds}
        end
        Ctrl-->>User: Report daemon ready
    end

    par Multi-client concurrency
        FileClient->>Daemon: transcribe_file(path, language, verbatim, max_new_tokens)
        Note over Daemon: load_audio_waveform() OUTSIDE _model_lock
        Daemon->>Lock: acquire()
        Daemon->>Daemon: _run_transcription() on MLX
        Daemon->>Lock: release()
        Daemon-->>FileClient: {ok: true, text, audio_strategy, audio_prepare_s, metrics}
    and
        LiveClient->>Daemon: transcribe(sampling_rate, dtype=float32, ...) + zero-copy PCM
        Note over Daemon: read_audio_message -> recv_into(np.empty float32)
        Daemon->>Lock: acquire() (waits for GPU)
        Daemon->>Daemon: _run_transcription() on MLX
        Daemon->>Lock: release()
        Daemon-->>LiveClient: {ok: true, text, metrics}
    end

    User->>Ctrl: fonia daemon status
    Ctrl->>Daemon: _probe_server(0.2 s) -> info() (<1 ms)
    Daemon-->>Ctrl: {model_id, pid, uptime_seconds, requests_served, busy}
    Ctrl-->>User: Print status summary

    User->>Ctrl: fonia daemon stop (or restart)
    Ctrl->>Daemon: Read daemon.pid -> os.kill(pid, SIGTERM)
    Daemon->>Daemon: _stop_event.set() -> close server_sock
    Daemon->>Lock: acquire/release to drain in-flight inference
    Daemon->>Daemon: unlink daemon.sock & daemon.pid + unlock daemon.lock
    Ctrl->>Ctrl: _wait_for_process_exit(timeout=5.0 s)
    Ctrl-->>User: Report daemon stopped
```

## 7. Batched MLX `cohere_asr_v2` Inference Engine

Stock MLX-Audio 0.6.12 decodes a single 35 s chunk at a time (`B = 1`). `mlx_engine.py` powers all Cohere Transcribe 2 presets (`default`, `bf16`, `nano`), taking advantage of native `B > 1` batch support already present in `cohere_asr_v2`'s `CohereAudioFrontend`, `Encoder`, `Decoder`, and `KVCache`, and decoupling encoder and decoder batch sizes to match each Apple Silicon machine's memory budget. (Non-Cohere presets such as `parakeet`, `qwen`, and `whisper` bypass `mlx_engine.py` and run through `backend.py`'s signature-aware fallback.)

Six design points run inside `transcribe_cohere_v2`:

1. **Multilingual `auto` default and validation**: `language` defaults to `"auto"` and is validated against `COHERE_V2_LANGUAGES` (`auto` plus 14 supported languages: `ar`, `de`, `el`, `en`, `es`, `fr`, `it`, `ja`, `ko`, `nl`, `pl`, `pt`, `vi`, `zh`).
2. **Vectorized quiet-boundary splitting (`<0.3 ms`)**: `split_waveform_quiet_boundaries` partitions the 16 kHz waveform into `<= 35 s` chunks by finding the minimum-energy `100 ms` (`1600`-sample) window inside the last `5 s` using vectorized NumPy operations.
3. **Two dedicated execution paths (`N == 1` vs `N > 1`)**: short clips and live segments (`N == 1`) run `_decode_single` with 1-step `mx.async_eval` pipelining and a pre-sized `KVCache` (`step >= 512`) to avoid reallocations during decoding. On both paths, `_project_last_logits` runs `lm_head` only on the last token rather than the full prompt.
4. **Length sorting and decoupled microbatching (`N > 1`)**: chunks are sorted by descending duration to minimize padding. `auto_batch_sizes` queries Metal's `max_recommended_working_set_size` and selects `(B_enc=2, B_dec=12)` for `>= 24 GiB`, `(2, 8)` for `>= 12 GiB`, or `(1, 4)` below 12 GiB.
5. **Periodic encoder evaluation and dynamic batch compaction**: `_encode_batch` calls `mx.eval(x)` every 16 Conformer layers (3 syncs instead of 48) to keep graph depth and peak RAM bounded. `_decode_batch` queues 8 async steps (`sync_interval = 8`), checks which slots reached `eos_token_id`, and compacts `memory`, `valid`, `cur`, `self_kv.keys/values`, and `cross` caches in place to keep only active chunks.
6. **CJK-aware chunk joining (`_join_chunk_texts`)**: after restoring chronological order `0..N-1` and detokenizing, non-empty chunks are concatenated without spaces when `language` is `ja` or `zh`, or when `language == "auto"` and `_is_cjk_text` detects that at least 50% of alphabetic characters are CJK ideographs, Hiragana, or Katakana. All other languages join with `" "`.

```mermaid
flowchart TB
    Wave["16 kHz Mono float32 Waveform\n(_prepare_waveform_numpy, language default='auto')"] --> Split["split_waveform_quiet_boundaries\nVectorized NumPy (<0.3 ms)\nChunks <= 35 s, 5 s lookback, 100 ms windows"]
    Split --> Branch{"Chunk count N?"}

    subgraph SinglePath["Path N == 1 (Live / Clips <= 35 s)"]
        S1["Encoder B=1 (_encode_batch)\n128-mel Frontend -> 8x Subsampler\nConformer (mx.eval every 16 layers) -> out_norm -> decoder.proj"]
        S2["_decode_single\nPre-sized KVCache (step >= 512)\nPrefill: _project_last_logits (last token only)\nGreedy loop with 1-step mx.async_eval pipelining"]
        S1 --> S2
    end

    subgraph BatchPath["Path N > 1 (Long Files)"]
        B0["Sort chunks by descending duration\nauto_batch_sizes (Metal working set):\n>=24 GiB: (2,12) | >=12 GiB: (2,8) | <12 GiB: (1,4)"]
        B1["Encoder Microbatch (_encode_chunks, B_enc)\nFrontend + Subsampler + Conformer (eval every 16L)\ndecoder.proj -> per-chunk (memory, valid) slices"]
        B2["Decoder Batch (_decode_batch, up to B_dec)\nRight-padded memory + valid mask\nPre-sized KVCache (step >= 512), sync_interval=8"]
        B3["Dynamic Batch Compaction (_compact_cache)\nEvery 8 steps drops slots that reached EOS:\nslices memory, valid, cur, self and cross KVCache"]
        B4["Restore chronological order 0..N-1\nDetokenize and skip empty chunks"]
        B0 --> B1 --> B2 --> B3
        B3 -->|"Active slots > 0 and step < budget"| B2
        B3 -->|"All EOS or budget reached"| B4
    end

    Branch -->|"N == 1"| S1
    Branch -->|"N > 1"| B0

    S2 --> Join["_join_chunk_texts ('' for ja/zh or auto CJK >= 50%, else ' ')\n+ mx.clear_cache()"]
    B4 --> Join
    Join --> Metrics["Output: (text, TranscriptionMetrics)\n(split_s, encode_s, decode_s, chunks, batch, tokens, mem)"]

    classDef io fill:#64748b,stroke:#475569,color:#ffffff
    classDef proc fill:#1168bd,stroke:#0b4884,color:#ffffff
    classDef opt fill:#0f766e,stroke:#115e59,color:#ffffff
    classDef dec fill:#2563eb,stroke:#1d4ed8,color:#ffffff
    class Wave,Metrics io
    class Split,S1,S2,B0,B1,B2,B4,Join proc
    class B3 opt
    class Branch dec
```

## 8. Data Model and Domain Contracts

The diagram below shows the immutable data structures, stateful components, and transport contracts shared across the package. Every type has a single owner: `models.py` owns `ModelPreset`, `config.py` owns `FoniaConfig`, `audio.py` owns `LoadedAudio` and `PreparedAudio`, `live.py` owns `AudioSegment`, `SpeechSegmenter`, and `LiveTranscriptionWorker`, `profiling.py` owns `TranscriptionMetrics` and `ProfileReport`, `backend.py` owns `TranscriptionResult` and `SpeechTranscriber`, and `daemon.py` owns `LiveTranscriptionServer`, `LiveTranscriptionClient`, and the binary `IpcFrame` wire contract.

```mermaid
classDiagram
    class ModelPreset {
        <<frozen dataclass>>
        +str name
        +tuple~str~ aliases
        +str model_id
        +str engine
        +str languages_label
        +tuple~str~ supported_languages
        +str active_ram
        +str speed
        +bool supports_clean_verbatim
        +str description
    }

    class FoniaConfig {
        <<frozen dataclass>>
        +str language
        +str model
        +bool verbatim
        +int max_new_tokens
        +bool adaptive_silence
        +float silence_threshold
        +float live_pause_seconds
    }

    class LoadedAudio {
        <<frozen dataclass>>
        +object samples
        +int sample_rate
        +float duration_seconds
        +str strategy
    }

    class PreparedAudio {
        <<dataclass>>
        +Path path
        +TemporaryDirectory temp_dir
        +cleanup() None
    }

    class AudioSegment {
        <<frozen dataclass>>
        +Any samples
        +float duration_seconds
        +float speech_seconds
        +int voiced_frames
        +int total_frames
        +float voiced_ratio
    }

    class SpeechSegmenter {
        <<dataclass>>
        +int sample_rate
        +float silence_threshold
        +float pause_seconds
        +float min_speech_seconds
        +float max_segment_seconds
        +float pre_roll_seconds
        +float post_roll_seconds
        +float continue_threshold_ratio
        +float soft_split_ratio
        +float soft_split_pause_seconds
        +bool adaptive_silence
        +bool no_silence_skip
        +add_frame(samples) list~AudioSegment~
        +flush() list~AudioSegment~
    }

    class LiveTranscriptionWorker {
        +int pending_count
        +float last_latency_s
        +int dropped_segments
        +submit(segment) bool
        +close(drain, timeout) None
        +raise_if_failed() None
    }

    class TranscriptionMetrics {
        <<frozen dataclass>>
        +float audio_duration_s
        +float inference_s
        +float split_s
        +float encode_s
        +float decode_s
        +int chunks
        +int encoder_batch_size
        +int decoder_batch_size
        +int prompt_tokens
        +int generation_tokens
        +int total_tokens
        +float mlx_peak_mem_mb
        +float mlx_active_mem_mb
        +float rtfx
        +float gen_tok_per_s
        +to_dict() dict
        +from_dict(data) TranscriptionMetrics
    }

    class TranscriptionResult {
        <<frozen dataclass>>
        +str text
        +TranscriptionMetrics metrics
    }

    class ProfileReport {
        <<frozen dataclass>>
        +str mode
        +str execution_path
        +str audio_strategy
        +str model_id
        +str language
        +str transcript_mode
        +float audio_duration_s
        +float audio_prepare_s
        +float connect_or_load_s
        +float ipc_overhead_s
        +float inference_s
        +float split_s
        +float encode_s
        +float decode_s
        +float total_s
        +float rtfx_inference
        +float rtfx_total
        +float gen_tok_per_s
        +float process_max_rss_mb
        +from_metrics(metrics) ProfileReport
        +to_dict() dict
    }

    class SpeechTranscriber {
        +str language
        +str model_id
        +bool verbatim
        +str transcript_mode
        +int max_new_tokens
        +str resolved_device
        +int encoder_batch_size
        +int decoder_batch_size
        +MlxSpeechModel model
        +transcribe_file(audio_path) str
        +transcribe_file_detailed(audio_path) TranscriptionResult
        +transcribe_waveform(audio, sampling_rate) str
        +transcribe_waveform_detailed(audio, sampling_rate) TranscriptionResult
        +warmup() float
    }

    class LiveTranscriptionServer {
        +Path socket_path
        +str model_id
        +str language
        +bool verbatim
        +str transcript_mode
        +int max_new_tokens
        +Path lock_path
        +Path pid_path
        +int max_header_bytes
        +int max_audio_bytes
        +start() None
        +serve_forever() None
        +shutdown() None
        +wait_ready(timeout) bool
        +handle_client(conn) None
    }

    class LiveTranscriptionClient {
        +socket sock
        +connect(socket_path, timeout_seconds) LiveTranscriptionClient
        +ping() bool
        +info() dict
        +transcribe(samples, sampling_rate) str
        +transcribe_detailed(samples, sampling_rate) tuple
        +transcribe_file(audio_path, keep_wav) dict
        +close() None
    }

    class IpcFrame {
        <<Wire Contract>>
        +uint32 header_length_be
        +str command
        +int sampling_rate
        +str dtype
        +str language
        +bool verbatim
        +int max_new_tokens
        +str path
        +str keep_wav
        +int audio_bytes
        +bytes pcm_float32_payload
    }

    FoniaConfig ..> ModelPreset : references preset or repo ID
    SpeechTranscriber ..> ModelPreset : resolves model_id
    LiveTranscriptionServer ..> FoniaConfig : loads startup defaults
    SpeechSegmenter "1" --> "0..*" AudioSegment : emits
    LiveTranscriptionWorker "1" --> "0..*" AudioSegment : consumes FIFO
    LiveTranscriptionWorker ..> LiveTranscriptionClient : sends segments via daemon
    LiveTranscriptionWorker ..> SpeechTranscriber : in-process fallback
    LoadedAudio ..> SpeechTranscriber : 16 kHz mono waveform
    PreparedAudio ..> SpeechTranscriber : normalized WAV
    SpeechTranscriber --> TranscriptionResult : returns
    TranscriptionResult *-- TranscriptionMetrics : contains
    ProfileReport ..> TranscriptionMetrics : built from
    LiveTranscriptionServer --> SpeechTranscriber : serializes with _model_lock
    LiveTranscriptionServer ..> LoadedAudio : decodes outside lock
    LiveTranscriptionClient ..> IpcFrame : writes and reads
    LiveTranscriptionServer ..> IpcFrame : reads and replies
```
