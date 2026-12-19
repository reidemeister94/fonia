# Contributing to fonia

Contributions are welcome, including bug reports, CLI and daemon improvements, model presets, test coverage, and MLX engine optimizations.

## Requirements & Local Setup

`fonia` targets macOS on Apple Silicon and requires [uv](https://docs.astral.sh/uv/) plus `ffmpeg` and `portaudio` from Homebrew.

```bash
git clone https://github.com/reidemeister94/fonia.git
cd fonia
```

To install the full environment (virtual environment, `~/.local/bin/fonia`, and macOS LaunchAgent):

```bash
./setup.sh
```

To set up only the local development environment inside the repository:

```bash
brew install ffmpeg portaudio
uv sync --locked
```

Always run Python through `uv` and keep `pyproject.toml` and `uv.lock` in sync (run `make lock` after changing dependencies).

## Quality Gates & Tests

Run all quality checks before opening a pull request:

```bash
make check
```

`make check` runs four steps in order:

- `uv run --frozen ruff check fonia tests` (lint)
- `uv run --frozen ruff format --check fonia tests` (formatting)
- `uv run --frozen ty check fonia` (static type check)
- `uv run --frozen python -m unittest discover -s tests -v` (test suite)

To inspect per-module line coverage or regenerate and validate architecture diagrams:

```bash
make cov
make diagrams
```

## Benchmarking & Regression Checks

When changing the MLX engine, audio ingestion, daemon IPC, or live pipeline, measure latency, memory, and transcript drift against a local audio file:

```bash
# Capture a baseline before your change
fonia bench run --audio /path/to/audio.m4a --out /tmp/base.json

# Capture a candidate run after your change
fonia bench run --audio /path/to/audio.m4a --out /tmp/cand.json

# Compare latency, peak RAM, WER/CER drift, and hallucination gates
fonia bench compare /tmp/base.json /tmp/cand.json
```

You can also run `make bench` (with optional `AUDIO=/path/to/audio.m4a`). Without `--audio`, `fonia bench run` still verifies wrapper overhead and runs the 60 s and 5 s synthetic pink-noise hallucination gates.

## Pull Request Checklist

- [ ] `make check` passes with zero errors or warnings.
- [ ] Tests cover new behavior or reproduce the fixed bug.
- [ ] Public `fonia` subcommands and flags remain backward-compatible unless a breaking change was agreed upon in an issue.
- [ ] Documentation (and `make diagrams` if architecture changed) is updated to match the changes.
- [ ] No audio files, private transcripts, local paths, or personal data appear in the diff.
