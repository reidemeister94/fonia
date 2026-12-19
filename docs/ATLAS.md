# Fonia knowledge map

- [README](../README.md): Open first to install `fonia`, run file/live/daemon/model/config/bench commands, and review measured performance.
- [AGENTS](../AGENTS.md): Open before changing the project. It contains the short project rules and verification commands.
- [Architecture Atlas](architecture/README.md): Open for the rendered architecture diagrams (system overview, components, batched MLX engine, file and live flows, daemon IPC, and data contracts) and regeneration commands.
- [Architecture Guide](architecture.md): Open for detailed prose explanations of file and live pipelines, daemon IPC protocol, batched MLX engine design, multi-model routing, and domain data contracts.
- [Contributing](../CONTRIBUTING.md): Open for contributor setup, coding standards, testing expectations, benchmarking, and pull request guidelines.
- [Python project configuration](../pyproject.toml): Open for dependencies, entrypoints, Python support, Ruff, ty, and pytest settings. `uv.lock` owns the exact resolved versions.
- [Makefile](../Makefile): Open for repeatable `install`, `lock`, `lint`, `test`, `cov`, `check`, `bench`, and `diagrams` targets.
- [Decision chronicles](chronicles/): Open for technical decisions, benchmark evidence, and known limits, named `YYYY-MM-DD__<slug>.md` with no number.
- [Tests](../tests/): Open to see the executable behavior contract for audio loading, model presets, config persistence, the batched MLX engine, live segmentation and async worker, the local daemon, profiling, benchmarking, the CLI, and Markdown output.
