---
type: entrypoint
description: Architecture diagrams for Fonia, with commands to regenerate all 7 PNG plates and the offline atlas.
---

# Fonia Architecture Atlas

Start with the [system overview](img/index.png). For prose details and benchmarks, read the [architecture guide](../architecture.md).

To browse all 7 plates offline, run `make -C docs/architecture diagrams` from the repository root and open `.local/architecture.html`.
Use the left/right arrow keys to step through views, zoom in, export any plate as SVG, or print the atlas to PDF.
On narrow screens, a text step list appears below each plate.

## Architecture diagrams

| Chapter | Diagram | Focus |
|---|---|---|
| System | [From audio to text](img/index.png) | Local inputs, FFmpeg, Apple Silicon MLX, Hugging Face presets, LaunchAgent `io.fonia.daemon`, and outputs. |
| System | [Core components and boundaries](img/components.png) | Nine focused areas separating the unified `fonia` CLI, `config.toml` and model presets, audio decoding, live capture, warm daemon, MLX engine, and profiling. |
| Engine | [Inside the batched MLX engine](img/mlx_engine.png) | Quiet-boundary splitting, `B_enc=2` Conformer encoding, `B_dec=12` compacted decoding, `B=1` `async_eval` live decoding, detokenizer, and metrics. |
| Runtime | [File transcription flow](img/file_flow.png) | Warm daemon `transcribe_file` (~120 B JSON over `daemon.sock`, decode outside `model_lock`) vs parallel cold fallback. |
| Runtime | [Live microphone pipeline](img/live_flow.png) | Non-blocking CoreAudio capture in `fonia live`, hysteresis segmentation, async worker, zero-copy PCM IPC, text filtering, and Ctrl-C drain. |
| Runtime | [Warm daemon lifecycle and zero-copy IPC](img/daemon_ipc.png) | Exclusive `flock`, startup warmup, `0o600` `~/.cache/fonia/daemon.sock`, `fonia daemon start|restart|status|stop`, `transcribe_file`, `transcribe` (`memoryview`/`recv_into`), and graceful `SIGTERM` drain. |
| Data | [Domain objects and wire contracts](img/data_model.png) | Single-owner records across `FoniaConfig`, `ModelPreset`, audio, live segments, binary IPC v2 frames, metrics, profile reports, and Markdown transcripts. |

In sequence plates, read numbered rows top to bottom. Solid blue arrows are calls or steps; dashed teal arrows are responses. A teal bar on the left marks `IF`, `ELSE`, or `LOOP` blocks.
In structural and data plates, the bottom legend distinguishes audio/PCM (solid orange), IPC/GPU calls (dashed blue), control/lifecycle (dotted gray), data/metrics (dashed teal), and schema contracts (solid purple).

## Updating the diagrams

One [LikeC4](https://likec4.dev/) model defines all elements, relationships, and views:

- `specification.c4`: node roles, colors, and semantic edge styles.
- `model.c4`: system context, containers, components, and MLX engine internals.
- `views.c4`: structural views (`index`, `components`, `mlx_engine`).
- `flows.c4`: runtime sequence views (`file_flow`, `live_flow`, `daemon_ipc`).
- `data.c4`: domain entities and wire contracts (`data_model`).
- `layouts.json`: chapter, focus node, and grid coordinates for every view.
- `artwork.py` and `viewer.html`: deterministic SVG/PNG renderer (2100 px plates via `resvg-py`) and offline HTML viewer.

Procedure:

1. Edit the `.c4` files and `layouts.json` (`/` separates rows, `.` is an empty cell; leave focus and grid empty for sequence views).
2. Format if needed: `npx -y likec4@1.60.0 format docs/architecture`.
3. Render all plates and the offline atlas: `make -C docs/architecture diagrams`.
4. Visually inspect every modified PNG in `docs/architecture/img/` to confirm clean alignment, wrapping, and edge labels.
5. Validate syntax, formatting, and 1-to-1 view/layout/PNG alignment: `make -C docs/architecture check`.
