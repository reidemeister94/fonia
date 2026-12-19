# fonia

- Write documentation in plain, direct technical prose matching the language of the edited document.
- Use `uv` for every Python command. Keep `pyproject.toml` and `uv.lock` aligned.
- This project runs locally on Apple Silicon with Cohere Transcribe 2 8-bit (`mlx-community/cohere-transcribe-2.0-8bit`, default language `auto`) through `mlx` (`>=0.33.0`), `mlx-audio` (`==0.6.12`), and the custom batched MLX engine in `fonia/mlx_engine.py`, plus pluggable presets (`default`, `bf16`, `nano`, `parakeet`, `qwen`, `whisper`) in `fonia/models.py`.
- The Cohere engine uses vectorized 35 s quiet-boundary splitting, batched encoding (`B_enc=2`), batched decoding (`B_dec=12` with dynamic batch compaction), and 1-step `async_eval` pipelining for single-chunk live inference. Cohere Transcribe 2 emits no text on silence or noise, so the project has no VAD step; punctuation is always on.
- Keep the public `fonia` CLI (`fonia <file>`, `transcribe`, `live`, `daemon`, `models`, `languages`, `devices`, `config`, `bench`) and pause-based live behavior compatible unless a breaking change is explicitly approved.
- Audio ingestion must produce mono 16 kHz float32 waveforms: use the `soundfile` fast-path for 16 kHz mono WAV/FLAC and the `ffmpeg` stdout `pcm_f32le` pipe for all other formats (write no temp WAV unless `--keep-wav` is passed).
- Run `uv run --frozen python -m unittest discover -s tests -v` for the test suite.
- Run `uv run --frozen ruff check fonia tests`, `uv run --frozen ruff format --check fonia tests`, and `uv run --frozen ty check fonia`, and report every failure.
- `make check` runs all quality gates and tests; `make bench` runs the benchmark suite; `make diagrams` renders and validates architecture plates.
- Read [docs/ATLAS.md](docs/ATLAS.md) to find project knowledge.
