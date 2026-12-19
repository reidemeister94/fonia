from __future__ import annotations

import argparse
import concurrent.futures
import json
import logging
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from fonia import __version__
from fonia.audio import (
    AudioPreparationError,
    LoadedAudio,
    load_audio_from_bytes,
    load_audio_waveform,
)
from fonia.config import (
    VALID_CONFIG_KEYS,
    ConfigError,
    FoniaConfig,
    config_path,
    format_config,
    load_config,
    reset_config,
    set_config_value,
    unset_config_value,
)
from fonia.formats import (
    OUTPUT_FORMATS,
    TIMESTAMP_FORMATS,
    TranscriptSegment,
    build_json_payload,
    format_transcript,
    resolve_output_format,
    write_formatted_output,
)
from fonia.live import (
    AudioSegment,
    LiveStatusDisplay,
    LiveTranscriptionError,
    LiveTranscriptionWorker,
    SpeechSegmenter,
    append_live_markdown_chunk,
    iter_microphone_chunks,
    print_input_devices,
    should_emit_live_text,
    write_live_markdown_header,
)
from fonia.models import (
    DEFAULT_LANGUAGE,
    DEFAULT_MODEL_ID,
    format_languages_table,
    format_models_table,
    resolve_model_id,
)
from fonia.profiling import (
    ProfileReport,
    TranscriptionMetrics,
    configure_debug_logging,
    format_profile_report,
    write_profile_json,
)

if TYPE_CHECKING:
    from fonia.backend import SpeechTranscriber
    from fonia.daemon import LiveTranscriptionClient

logger = logging.getLogger(__name__)

SUBCOMMANDS: frozenset[str] = frozenset(
    {"transcribe", "live", "daemon", "models", "languages", "devices", "config", "bench"}
)
_HELP_OR_VERSION_FLAGS: frozenset[str] = frozenset({"-h", "--help", "-V", "--version"})
_VALUE_OPTIONS: frozenset[str] = frozenset(
    {
        "-o",
        "--output",
        "--out-dir",
        "-f",
        "--format",
        "-m",
        "--model",
        "-l",
        "--language",
        "--max-new-tokens",
        "--keep-wav",
        "--device",
        "--profile-json",
    }
)
_TOP_LEVEL_EPILOG = """\
Examples:
  fonia audio.m4a                         Transcribe an audio file (default shortcut)
  fonia audio.m4a -o out.srt              Generate SRT subtitles with word timestamps
  fonia audio.m4a --format json           Emit structured JSON for jq and scripts
  cat audio.mp3 | fonia -                 Transcribe audio piped via stdin
  fonia *.m4a --out-dir out/ -f md        Batch-transcribe multiple files into a directory
  fonia audio.m4a -m nano                 Use a preset (default, bf16, nano, parakeet, qwen, whisper)
  fonia live                              Start live microphone dictation
  fonia daemon start                      Start the warm background daemon
  fonia models                            List model presets and cache/daemon status
  fonia languages -m default              Show supported languages for a model
  fonia config set language en            Persist a default option in ~/.config/fonia/config.toml
"""


def normalize_argv(argv: Sequence[str]) -> list[str]:
    """Rewrite default file invocations into explicit `transcribe` subcommands."""
    tokens = list(argv)
    if not tokens or tokens[0] in _HELP_OR_VERSION_FLAGS:
        return tokens

    idx = 0
    while idx < len(tokens):
        token = tokens[idx]
        if token == "--" or token == "-":
            return ["transcribe", *tokens]
        if token in _VALUE_OPTIONS:
            idx += 2
            continue
        if token.startswith("-"):
            idx += 1
            continue
        if token in SUBCOMMANDS:
            return tokens
        return ["transcribe", *tokens]

    return ["transcribe", *tokens]


def _add_shared_transcription_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="Markdown path to save the transcript. Prints to stdout when omitted.",
    )
    parser.add_argument(
        "-m",
        "--model",
        default=None,
        help=(
            "Model preset (default, bf16, nano, parakeet, qwen, whisper) or Hugging Face repo ID. "
            f"Inherits config default ({DEFAULT_MODEL_ID})."
        ),
    )
    parser.add_argument(
        "-l",
        "--language",
        default=None,
        help=(
            "Language code (e.g. auto, en, it, fr, de, es, ja). "
            f"Inherits config default ({DEFAULT_LANGUAGE})."
        ),
    )
    parser.add_argument(
        "--verbatim",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Transcribe verbatim with fillers and repetitions. Inherits config default.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=None,
        help="Maximum generated tokens per audio chunk. Inherits config default.",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "mps", "cpu", "cuda"],
        default="auto",
        help="Compatibility option. MLX always runs on Apple Silicon.",
    )


def _add_diagnostic_arguments(
    parser: argparse.ArgumentParser,
    *,
    include_live_daemon_alias: bool = False,
) -> None:
    daemon_flags = (
        ("--no-daemon", "--no-live-daemon") if include_live_daemon_alias else ("--no-daemon",)
    )
    parser.add_argument(
        *daemon_flags,
        dest="no_daemon",
        action="store_true",
        help="Bypass the warm daemon and load the model in-process.",
    )
    parser.add_argument(
        "--profile",
        action="store_true",
        help="Print timing, RTFx, token rate, and memory stats to stderr.",
    )
    parser.add_argument(
        "--profile-json",
        type=Path,
        default=None,
        help="Write the profiling report as JSON to this path.",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Enable verbose diagnostic logs on stderr.",
    )


def _configure_transcribe_parser(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "audio",
        nargs="+",
        type=str,
        help="Audio file(s) to transcribe (e.g. .m4a, .wav, .mp3, .flac), or '-' for stdin.",
    )
    _add_shared_transcription_arguments(parser)
    parser.add_argument(
        "-f",
        "--format",
        choices=list(OUTPUT_FORMATS),
        default=None,
        help="Output format (txt, md, json, srt, vtt). Inferred from -o extension or defaults to txt.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory for batch transcription (writes one file per input).",
    )
    parser.add_argument(
        "--word-timestamps",
        action="store_true",
        help="Compute word-level timestamps (automatic for srt/vtt; optional for json).",
    )
    parser.add_argument(
        "--keep-wav",
        type=Path,
        default=None,
        help="Save the normalized 16 kHz mono WAV to this path.",
    )
    _add_diagnostic_arguments(parser)


def _configure_live_parser(parser: argparse.ArgumentParser) -> None:
    _add_shared_transcription_arguments(parser)
    parser.add_argument(
        "--input-device",
        default=None,
        help="Microphone device index or name (see `fonia devices`).",
    )
    parser.add_argument(
        "--adaptive-silence",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Adapt silence threshold to ambient noise. Inherits config default.",
    )
    parser.add_argument(
        "--silence-threshold",
        type=float,
        default=None,
        help="RMS threshold below which frames count as silence. Inherits config default.",
    )
    parser.add_argument(
        "--no-silence-skip",
        action="store_true",
        help="Transcribe silent chunks instead of skipping them.",
    )
    parser.add_argument(
        "--no-live-text-filter",
        action="store_true",
        help="Disable hallucination filtering for short noise fragments.",
    )
    parser.add_argument(
        "--live-frame-seconds",
        type=float,
        default=0.25,
        help="Microphone frame duration in seconds for pause detection. Default: 0.25.",
    )
    parser.add_argument(
        "--live-pause-seconds",
        type=float,
        default=None,
        help="Silence duration required to finalize a phrase. Inherits config default.",
    )
    parser.add_argument(
        "--live-min-speech-seconds",
        type=float,
        default=1.2,
        help="Minimum speech duration before transcribing a segment. Default: 1.2.",
    )
    parser.add_argument(
        "--live-max-segment-seconds",
        "--live-chunk-seconds",
        dest="live_max_segment_seconds",
        type=float,
        default=25.0,
        help="Maximum live segment duration before forcing transcription. Default: 25.",
    )
    parser.add_argument(
        "--sample-rate",
        type=int,
        default=16000,
        help="Microphone sample rate in Hz. Default: 16000.",
    )
    _add_diagnostic_arguments(parser, include_live_daemon_alias=True)


def _configure_config_parser(parser: argparse.ArgumentParser) -> None:
    valid_keys = ", ".join(VALID_CONFIG_KEYS)
    subparsers = parser.add_subparsers(dest="config_action", metavar="<action>")
    subparsers.add_parser("show", help="Show effective configuration values (default).")

    set_parser = subparsers.add_parser("set", help="Set a persistent configuration value.")
    set_parser.add_argument("key", metavar="KEY", help=f"Config key ({valid_keys}).")
    set_parser.add_argument("value", metavar="VALUE", help="New value for the key.")

    unset_parser = subparsers.add_parser("unset", help="Remove a key from the config file.")
    unset_parser.add_argument("key", metavar="KEY", help=f"Config key ({valid_keys}).")

    subparsers.add_parser("reset", help="Delete the config file and restore defaults.")


def _add_utility_subparsers(
    subparsers: argparse._SubParsersAction[argparse.ArgumentParser],
) -> None:
    daemon_parser = subparsers.add_parser(
        "daemon",
        help="Manage the warm background daemon (status|start|stop|restart|serve).",
        add_help=False,
    )
    daemon_parser.add_argument("daemon_args", nargs=argparse.REMAINDER)

    subparsers.add_parser(
        "models",
        help="List model presets, cache status, and active daemon model.",
        description="List available model presets and highlight the active daemon model.",
    )

    languages_parser = subparsers.add_parser(
        "languages",
        help="Show supported languages for a model.",
        description="Show supported languages for a model preset or custom repo ID.",
    )
    languages_parser.add_argument(
        "-m",
        "--model",
        default=None,
        help="Model preset or repo ID. Uses configured default when omitted.",
    )

    subparsers.add_parser(
        "devices",
        help="List available microphone input devices.",
        description="List available microphone input devices.",
    )

    config_parser = subparsers.add_parser(
        "config",
        help="Inspect or update ~/.config/fonia/config.toml.",
        description="Manage persistent defaults in ~/.config/fonia/config.toml.",
    )
    _configure_config_parser(config_parser)

    bench_parser = subparsers.add_parser(
        "bench",
        help="Run or compare transcription benchmarks.",
        add_help=False,
    )
    bench_parser.add_argument("bench_args", nargs=argparse.REMAINDER)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fonia",
        description="Fast local multilingual speech-to-text on Apple Silicon with MLX.",
        epilog=_TOP_LEVEL_EPILOG,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "-V",
        "--version",
        action="version",
        version=f"fonia {__version__}",
    )

    subparsers = parser.add_subparsers(dest="command", metavar="<command>")

    transcribe_parser = subparsers.add_parser(
        "transcribe",
        help="Transcribe an audio file (default when passing a file path).",
        description="Transcribe an audio file to stdout or Markdown.",
    )
    _configure_transcribe_parser(transcribe_parser)

    live_parser = subparsers.add_parser(
        "live",
        help="Live microphone dictation.",
        description="Listen to the microphone and transcribe spoken phrases until Ctrl-C.",
    )
    _configure_live_parser(live_parser)

    _add_utility_subparsers(subparsers)
    return parser


def _apply_config_defaults(args: argparse.Namespace, cfg: FoniaConfig) -> None:
    raw_model = cfg.model if args.model is None else args.model
    args.model = resolve_model_id(raw_model)
    if args.language is None:
        args.language = cfg.language
    if args.verbatim is None:
        args.verbatim = cfg.verbatim
    if args.max_new_tokens is None:
        args.max_new_tokens = cfg.max_new_tokens
    if hasattr(args, "adaptive_silence") and args.adaptive_silence is None:
        args.adaptive_silence = cfg.adaptive_silence
    if hasattr(args, "silence_threshold") and args.silence_threshold is None:
        args.silence_threshold = cfg.silence_threshold
    if hasattr(args, "live_pause_seconds") and args.live_pause_seconds is None:
        args.live_pause_seconds = cfg.live_pause_seconds


def _run_daemon_command(rest: list[str]) -> int:
    from fonia import daemon

    return daemon.main(rest)


def _run_bench_command(rest: list[str]) -> int:
    from fonia import bench

    return bench.main(rest)


def _extract_daemon_model(info: Mapping[str, object]) -> str | None:
    config = info.get("config")
    if isinstance(config, Mapping):
        model_id = config.get("model_id")
        if isinstance(model_id, str):
            return model_id
    return None


def _probe_daemon_active_model(timeout_seconds: float = 0.15) -> str | None:
    from fonia.daemon import LiveServerError, LiveTranscriptionClient

    try:
        client = LiveTranscriptionClient.connect(timeout_seconds=timeout_seconds)
    except LiveServerError:
        return None
    try:
        sock = getattr(client, "sock", None)
        if sock is not None and hasattr(sock, "settimeout"):
            sock.settimeout(timeout_seconds)
        info = client.info()
        return _extract_daemon_model(info)
    except (LiveServerError, OSError):
        return None
    finally:
        client.close()


def _run_models_command() -> int:
    active_model_id = _probe_daemon_active_model(timeout_seconds=0.15)
    print(format_models_table(active_model_id=active_model_id))
    return 0


def _run_languages_command(args: argparse.Namespace, cfg: FoniaConfig) -> int:
    model_value = cfg.model if args.model is None else args.model
    print(format_languages_table(model_value))
    return 0


def _run_devices_command() -> int:
    try:
        print_input_devices()
        return 0
    except LiveTranscriptionError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


def _run_config_command(args: argparse.Namespace) -> int:
    action = args.config_action or "show"
    target = config_path()
    try:
        if action == "reset":
            reset_config()
            print(f"Reset config: {target}")
            return 0
        if action == "show":
            cfg = load_config()
            print(format_config(cfg, target))
            return 0
        if action == "set":
            updated = set_config_value(args.key, args.value)
            print(format_config(updated, target))
            return 0
        if action == "unset":
            updated = unset_config_value(args.key)
            print(format_config(updated, target))
            return 0
    except ConfigError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(f"Error: unknown config action: {action}", file=sys.stderr)
    return 1


def main(argv: Sequence[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    normalized = normalize_argv(raw_argv)

    if normalized and normalized[0] == "daemon":
        return _run_daemon_command(normalized[1:])
    if normalized and normalized[0] == "bench":
        return _run_bench_command(normalized[1:])

    parser = build_parser()
    args = parser.parse_args(normalized)
    if args.command is None:
        parser.print_help()
        return 0
    if args.command == "config":
        return _run_config_command(args)
    if args.command == "devices":
        return _run_devices_command()
    if args.command == "models":
        return _run_models_command()

    try:
        cfg = load_config()
    except ConfigError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    if args.command == "languages":
        return _run_languages_command(args, cfg)

    configure_debug_logging(bool(getattr(args, "debug", False)))
    _apply_config_defaults(args, cfg)
    if args.command == "live":
        return run_live(args)
    return run_file_mode(args)


def _validate_audio_source(audio_path: Path) -> Path:
    source = audio_path.expanduser().resolve()
    if not source.exists():
        raise AudioPreparationError(f"Audio file not found: {source}")
    if not source.is_file():
        raise AudioPreparationError(f"Path is not an audio file: {source}")
    return source


def _read_stdin_bytes() -> bytes:
    return sys.stdin.buffer.read()


def _parse_response_segments(resp: Mapping[str, object]) -> tuple[TranscriptSegment, ...]:
    raw_segments = resp.get("segments")
    if not isinstance(raw_segments, list):
        return ()
    parsed: list[TranscriptSegment] = []
    for item in raw_segments:
        if isinstance(item, Mapping):
            parsed.append(TranscriptSegment.from_dict(item))
    return tuple(parsed)


def _build_daemon_profile_report(
    resp: Mapping[str, object],
    args: argparse.Namespace,
    *,
    connect_s: float,
    rpc_s: float,
    total_s: float,
    audio_prepare_s_override: float | None = None,
    audio_strategy_override: str | None = None,
) -> ProfileReport:
    raw_metrics = resp.get("metrics")
    metrics = (
        TranscriptionMetrics.from_dict(raw_metrics)
        if isinstance(raw_metrics, Mapping)
        else TranscriptionMetrics()
    )
    if audio_prepare_s_override is not None:
        prepare_s = audio_prepare_s_override
    else:
        raw_prepare = resp.get("audio_prepare_s", 0.0)
        prepare_s = (
            float(raw_prepare)
            if isinstance(raw_prepare, (int, float)) and not isinstance(raw_prepare, bool)
            else 0.0
        )
    audio_strategy = audio_strategy_override or str(resp.get("audio_strategy", "unknown"))
    ipc_overhead_s = max(
        0.0,
        rpc_s - (0.0 if audio_prepare_s_override is not None else prepare_s) - metrics.inference_s,
    )
    return ProfileReport.from_metrics(
        mode="file",
        execution_path="daemon",
        audio_strategy=audio_strategy,
        model_id=args.model,
        language=args.language,
        transcript_mode="verbatim" if args.verbatim else "clean",
        audio_prepare_s=prepare_s,
        connect_or_load_s=connect_s,
        ipc_overhead_s=ipc_overhead_s,
        total_s=total_s,
        metrics=metrics,
    )


def _connect_file_daemon(
    args: argparse.Namespace,
) -> tuple[LiveTranscriptionClient | None, float, str]:
    if args.no_daemon:
        return (None, 0.0, "cold")

    from fonia.daemon import LiveServerError, LiveTranscriptionClient

    t_conn_start = time.perf_counter()
    try:
        client = LiveTranscriptionClient.connect(timeout_seconds=0.2)
    except LiveServerError as exc:
        logger.debug("Daemon unreachable in file mode: %s", exc)
        return (None, 0.0, "cold")

    try:
        info = client.info()
    except LiveServerError as exc:
        client.close()
        logger.debug("Daemon info failed in file mode: %s", exc)
        return (None, 0.0, "cold")

    connect_s = time.perf_counter() - t_conn_start
    daemon_model = _extract_daemon_model(info)
    if daemon_model != args.model:
        client.close()
        print(
            f"Daemon running with model {daemon_model}; loading {args.model} locally.",
            file=sys.stderr,
        )
        return (None, 0.0, "daemon_fallback")

    return (client, connect_s, "daemon")


def _load_audio_timed(source: Path, *, keep_wav: Path | None) -> tuple[LoadedAudio, float]:
    started = time.perf_counter()
    loaded = load_audio_waveform(source, keep_wav=keep_wav)
    return loaded, time.perf_counter() - started


def _load_stdin_timed(*, keep_wav: Path | None) -> tuple[LoadedAudio, float]:
    started = time.perf_counter()
    loaded = load_audio_from_bytes(_read_stdin_bytes(), keep_wav=keep_wav)
    return loaded, time.perf_counter() - started


def _transcribe_via_daemon_client(
    client: LiveTranscriptionClient,
    source: Path | str,
    args: argparse.Namespace,
    *,
    connect_s: float,
    total_start: float,
    word_timestamps: bool,
) -> tuple[str, tuple[TranscriptSegment, ...], ProfileReport]:
    if isinstance(source, str):
        loaded, audio_prepare_s = _load_stdin_timed(keep_wav=args.keep_wav)
        t_rpc_start = time.perf_counter()
        if word_timestamps:
            resp = client.transcribe_waveform_response(
                loaded.samples,
                sampling_rate=loaded.sample_rate,
                language=args.language,
                verbatim=args.verbatim,
                max_new_tokens=args.max_new_tokens,
                word_timestamps=True,
            )
        else:
            resp = client.transcribe_waveform_response(
                loaded.samples,
                sampling_rate=loaded.sample_rate,
                language=args.language,
                verbatim=args.verbatim,
                max_new_tokens=args.max_new_tokens,
            )
        rpc_s = time.perf_counter() - t_rpc_start
        report = _build_daemon_profile_report(
            resp,
            args,
            connect_s=connect_s,
            rpc_s=rpc_s,
            total_s=time.perf_counter() - total_start,
            audio_prepare_s_override=audio_prepare_s,
            audio_strategy_override=loaded.strategy,
        )
    else:
        logger.debug("Using warm daemon (%s) for %s", args.model, source.name)
        t_rpc_start = time.perf_counter()
        if word_timestamps:
            resp = client.transcribe_file(
                source,
                language=args.language,
                verbatim=args.verbatim,
                max_new_tokens=args.max_new_tokens,
                keep_wav=args.keep_wav,
                word_timestamps=True,
            )
        else:
            resp = client.transcribe_file(
                source,
                language=args.language,
                verbatim=args.verbatim,
                max_new_tokens=args.max_new_tokens,
                keep_wav=args.keep_wav,
            )
        rpc_s = time.perf_counter() - t_rpc_start
        report = _build_daemon_profile_report(
            resp,
            args,
            connect_s=connect_s,
            rpc_s=rpc_s,
            total_s=time.perf_counter() - total_start,
        )

    text = str(resp.get("text", "")).strip()
    segments = _parse_response_segments(resp)
    return text, segments, report


def _create_local_transcriber(
    args: argparse.Namespace, *, word_timestamps: bool
) -> SpeechTranscriber:
    from fonia.backend import SpeechTranscriber

    if word_timestamps:
        return SpeechTranscriber(
            language=args.language,
            model_id=args.model,
            device=args.device,
            verbatim=args.verbatim,
            max_new_tokens=args.max_new_tokens,
            keep_alignment_heads=True,
        )
    return SpeechTranscriber(
        language=args.language,
        model_id=args.model,
        device=args.device,
        verbatim=args.verbatim,
        max_new_tokens=args.max_new_tokens,
    )


def _transcribe_cold_item(
    source: Path | str,
    args: argparse.Namespace,
    *,
    transcriber: SpeechTranscriber | None,
    execution_path: str,
    total_start: float,
    word_timestamps: bool,
) -> tuple[str, tuple[TranscriptSegment, ...], ProfileReport, SpeechTranscriber]:
    if transcriber is None:
        print(f"Loading model: {args.model}", file=sys.stderr)
        if isinstance(source, str):
            loaded, audio_prepare_s = _load_stdin_timed(keep_wav=args.keep_wav)
            t_load_start = time.perf_counter()
            transcriber = _create_local_transcriber(args, word_timestamps=word_timestamps)
            load_s = time.perf_counter() - t_load_start
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
                audio_future = executor.submit(_load_audio_timed, source, keep_wav=args.keep_wav)
                t_load_start = time.perf_counter()
                try:
                    transcriber = _create_local_transcriber(args, word_timestamps=word_timestamps)
                except BaseException:
                    audio_future.cancel()
                    raise
                load_s = time.perf_counter() - t_load_start
                loaded, audio_prepare_s = audio_future.result()
    else:
        load_s = 0.0
        if isinstance(source, str):
            loaded, audio_prepare_s = _load_stdin_timed(keep_wav=args.keep_wav)
        else:
            loaded, audio_prepare_s = _load_audio_timed(source, keep_wav=args.keep_wav)

    if word_timestamps:
        result = transcriber.transcribe_waveform_detailed(
            loaded.samples,
            sampling_rate=loaded.sample_rate,
            word_timestamps=True,
        )
    else:
        result = transcriber.transcribe_waveform_detailed(
            loaded.samples,
            sampling_rate=loaded.sample_rate,
        )

    report = ProfileReport.from_metrics(
        mode="file",
        execution_path=execution_path,
        audio_strategy=loaded.strategy,
        model_id=args.model,
        language=args.language,
        transcript_mode="verbatim" if args.verbatim else "clean",
        audio_prepare_s=audio_prepare_s,
        connect_or_load_s=load_s,
        ipc_overhead_s=0.0,
        total_s=time.perf_counter() - total_start,
        metrics=result.metrics,
    )
    raw_segments = getattr(result, "segments", ())
    segments = tuple(raw_segments) if isinstance(raw_segments, (list, tuple)) else ()
    return result.text, segments, report, transcriber


def _emit_profile(report: ProfileReport, args: argparse.Namespace) -> None:
    if args.profile:
        print(format_profile_report(report), file=sys.stderr)
    if args.profile_json is not None:
        written = write_profile_json(report, args.profile_json)
        logger.debug("Saved profiling report to: %s", written)


def _validate_file_mode_args(args: argparse.Namespace) -> tuple[list[Path | str], str, bool]:
    raw_inputs: list[str] = list(args.audio) if isinstance(args.audio, list) else [str(args.audio)]
    if args.output is not None and args.out_dir is not None:
        raise AudioPreparationError("Cannot combine -o/--output with --out-dir.")
    if len(raw_inputs) > 1 and args.output is not None:
        raise AudioPreparationError(
            "Use --out-dir instead of -o/--output for multiple input files."
        )
    if len(raw_inputs) > 1 and args.keep_wav is not None:
        raise AudioPreparationError("--keep-wav can only be used with a single input.")
    if raw_inputs.count("-") > 1:
        raise AudioPreparationError("stdin ('-') can only be specified once.")

    sources: list[Path | str] = []
    for item in raw_inputs:
        if item == "-":
            sources.append("stdin")
        else:
            sources.append(_validate_audio_source(Path(item)))

    out_format = resolve_output_format(args.format, args.output, args.out_dir)
    word_timestamps = bool(args.word_timestamps) or (out_format in TIMESTAMP_FORMATS)
    return sources, out_format, word_timestamps


def _allocate_batch_output_path(
    out_dir: Path,
    source: Path | str,
    fmt: str,
    used_names: set[str],
) -> Path:
    stem = "stdin" if isinstance(source, str) else source.stem
    candidate = f"{stem}.{fmt}"
    if candidate not in used_names:
        used_names.add(candidate)
        return out_dir / candidate
    suffix = 2
    while f"{stem}_{suffix}.{fmt}" in used_names:
        suffix += 1
    unique_name = f"{stem}_{suffix}.{fmt}"
    used_names.add(unique_name)
    return out_dir / unique_name


def _write_stdout_text(content: str) -> None:
    if not content:
        print()
    elif content.endswith("\n"):
        sys.stdout.write(content)
    else:
        print(content)


def run_file_mode(args: argparse.Namespace) -> int:
    try:
        sources, out_format, word_timestamps = _validate_file_mode_args(args)
    except (AudioPreparationError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    from fonia.backend import TranscriptionError
    from fonia.daemon import LiveServerError

    is_batch = len(sources) > 1
    transcript_mode = "verbatim" if args.verbatim else "clean"
    daemon_client, connect_s, execution_path = _connect_file_daemon(args)
    local_transcriber: SpeechTranscriber | None = None
    used_names: set[str] = set()
    batch_json_items: list[dict[str, object]] = []
    failures = 0

    try:
        for idx, source in enumerate(sources, start=1):
            t_item_start = time.perf_counter()
            try:
                if daemon_client is not None:
                    text, segments, report = _transcribe_via_daemon_client(
                        daemon_client,
                        source,
                        args,
                        connect_s=connect_s if idx == 1 else 0.0,
                        total_start=t_item_start,
                        word_timestamps=word_timestamps,
                    )
                else:
                    text, segments, report, local_transcriber = _transcribe_cold_item(
                        source,
                        args,
                        transcriber=local_transcriber,
                        execution_path=execution_path,
                        total_start=t_item_start,
                        word_timestamps=word_timestamps,
                    )
            except (AudioPreparationError, TranscriptionError, LiveServerError) as exc:
                if not is_batch:
                    print(f"Error: {exc}", file=sys.stderr)
                    return 1
                label = source if isinstance(source, str) else source.name
                print(f"Error ({label}): {exc}", file=sys.stderr)
                failures += 1
                continue

            _emit_profile(report, args)

            if args.out_dir is not None:
                dest_path = _allocate_batch_output_path(
                    args.out_dir, source, out_format, used_names
                )
                formatted = format_transcript(
                    out_format,
                    source=source,
                    model_id=args.model,
                    language=args.language,
                    transcript_mode=transcript_mode,
                    duration_seconds=report.audio_duration_s,
                    text=text,
                    segments=segments,
                )
                written = write_formatted_output(dest_path, formatted)
                if is_batch:
                    label = source if isinstance(source, str) else source.name
                    print(
                        f"[{idx}/{len(sources)}] {label} -> {written} ({report.total_s:.2f}s)",
                        file=sys.stderr,
                    )
                else:
                    print(f"Transcript saved to: {written}", file=sys.stderr)
            elif args.output is not None:
                formatted = format_transcript(
                    out_format,
                    source=source,
                    model_id=args.model,
                    language=args.language,
                    transcript_mode=transcript_mode,
                    duration_seconds=report.audio_duration_s,
                    text=text,
                    segments=segments,
                )
                written = write_formatted_output(args.output, formatted)
                print(f"Transcript saved to: {written}", file=sys.stderr)
            elif is_batch and out_format == "json":
                source_str = str(source) if isinstance(source, Path) else source
                batch_json_items.append(
                    build_json_payload(
                        source=source_str,
                        model_id=args.model,
                        language=args.language,
                        transcript_mode=transcript_mode,
                        duration_seconds=report.audio_duration_s,
                        text=text,
                        segments=segments,
                    )
                )
            else:
                formatted = format_transcript(
                    out_format,
                    source=source,
                    model_id=args.model,
                    language=args.language,
                    transcript_mode=transcript_mode,
                    duration_seconds=report.audio_duration_s,
                    text=text,
                    segments=segments,
                )
                if is_batch:
                    label = source if isinstance(source, str) else source.name
                    if idx > 1:
                        print()
                    print(f"==> {label} <==")
                _write_stdout_text(formatted)
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        return 130
    finally:
        if daemon_client is not None:
            daemon_client.close()

    if is_batch and args.out_dir is None and out_format == "json":
        sys.stdout.write(json.dumps(batch_json_items, indent=2, ensure_ascii=False) + "\n")

    return 1 if failures > 0 else 0


def _prepare_live_output(args: argparse.Namespace) -> Path | None:
    if args.output is None:
        return None
    output_path = write_live_markdown_header(
        args.output,
        model_id=args.model,
        language=args.language,
        chunk_seconds=args.live_max_segment_seconds,
    )
    print(f"Saving live transcript to: {output_path}", file=sys.stderr)
    return output_path


def _connect_live_daemon(args: argparse.Namespace) -> LiveTranscriptionClient | None:
    from fonia.daemon import LiveServerError, LiveTranscriptionClient

    try:
        client = LiveTranscriptionClient.connect(timeout_seconds=0.5)
    except LiveServerError as exc:
        logger.debug("Live daemon unreachable: %s", exc)
        print(
            f"Daemon not reachable; loading {args.model} locally.",
            file=sys.stderr,
        )
        return None

    try:
        info = client.info()
    except LiveServerError as exc:
        client.close()
        logger.debug("Daemon info failed in live mode: %s", exc)
        print(
            f"Daemon unavailable; loading {args.model} locally.",
            file=sys.stderr,
        )
        return None

    daemon_model = _extract_daemon_model(info)
    if daemon_model != args.model:
        client.close()
        print(
            f"Daemon running with model {daemon_model}; loading {args.model} locally.",
            file=sys.stderr,
        )
        return None

    return client


def run_live(args: argparse.Namespace) -> int:
    if args.no_daemon:
        return run_live_in_process(args)

    from fonia.daemon import LiveServerError

    try:
        client = _connect_live_daemon(args)
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        return 130

    if client is None:
        return run_live_in_process(args)

    try:
        output_path = _prepare_live_output(args)
        print("Listening to microphone. Press Ctrl-C to stop.", file=sys.stderr)
        return run_live_capture_loop(
            args,
            output_path=output_path,
            transcribe=lambda segment: client.transcribe(
                segment.samples,
                sampling_rate=args.sample_rate,
                language=args.language,
                verbatim=args.verbatim,
                max_new_tokens=args.max_new_tokens,
            ),
            execution_path="daemon",
        )
    except (LiveTranscriptionError, LiveServerError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    finally:
        client.close()


def run_live_in_process(args: argparse.Namespace) -> int:
    from fonia.backend import SpeechTranscriber, TranscriptionError

    try:
        print(f"Loading model: {args.model}", file=sys.stderr)
        transcriber = SpeechTranscriber(
            language=args.language,
            model_id=args.model,
            device=args.device,
            verbatim=args.verbatim,
            max_new_tokens=args.max_new_tokens,
        )
    except (LiveTranscriptionError, TranscriptionError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        return 130

    output_path = _prepare_live_output(args)
    try:
        print("Listening to microphone. Press Ctrl-C to stop.", file=sys.stderr)
        return run_live_capture_loop(
            args,
            output_path=output_path,
            transcribe=lambda segment: transcriber.transcribe_waveform(
                segment.samples,
                sampling_rate=args.sample_rate,
            ),
            execution_path="in_process",
        )
    except (LiveTranscriptionError, TranscriptionError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


def parse_input_device(value: str | None) -> int | str | None:
    if value is None:
        return None
    if value.isdigit():
        return int(value)
    return value


def _build_live_result_handler(
    args: argparse.Namespace,
    *,
    output_path: Path | None,
    status_display: LiveStatusDisplay,
    segment_records: list[dict[str, float]],
) -> Callable[[AudioSegment, str, float], None]:
    def on_result(segment: AudioSegment, text: str, latency_s: float) -> None:
        cleaned = text.strip()
        emitted = should_emit_live_text(
            cleaned,
            language=args.language,
            segment=segment,
            filter_enabled=not args.no_live_text_filter,
        )
        rtfx = segment.duration_seconds / latency_s if latency_s > 0.0 else 0.0
        segment_records.append(
            {
                "duration_s": segment.duration_seconds,
                "speech_s": segment.speech_seconds,
                "inference_s": latency_s,
                "rtfx": rtfx,
            }
        )
        writes_terminal = (emitted and output_path is None) or args.profile
        if writes_terminal:
            with status_display.suspend():
                if emitted:
                    emit_live_text(
                        cleaned,
                        output_path=output_path,
                        language=args.language,
                        segment=segment,
                        filter_enabled=False,
                        write_progress_dot=not status_display.enabled,
                    )
                if args.profile:
                    print(
                        f"[profile-live] audio={segment.duration_seconds:.2f}s "
                        f"speech={segment.speech_seconds:.2f}s infer={latency_s:.3f}s "
                        f"rtfx={rtfx:.2f}x",
                        file=sys.stderr,
                    )
        elif emitted:
            emit_live_text(
                cleaned,
                output_path=output_path,
                language=args.language,
                segment=segment,
                filter_enabled=False,
                write_progress_dot=not status_display.enabled,
            )

    return on_result


def _write_live_profile_json(
    args: argparse.Namespace,
    *,
    execution_path: str,
    segment_records: list[dict[str, float]],
) -> None:
    if args.profile_json is None:
        return
    total_audio_s = sum(record["duration_s"] for record in segment_records)
    total_infer_s = sum(record["inference_s"] for record in segment_records)
    payload = {
        "mode": "live",
        "execution_path": execution_path,
        "model_id": args.model,
        "language": args.language,
        "transcript_mode": "verbatim" if args.verbatim else "clean",
        "segments": segment_records,
        "segment_count": len(segment_records),
        "audio_duration_s": total_audio_s,
        "inference_s": total_infer_s,
        "rtfx_inference": total_audio_s / total_infer_s if total_infer_s > 0.0 else 0.0,
    }
    args.profile_json.parent.mkdir(parents=True, exist_ok=True)
    args.profile_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _drain_live_worker(
    segmenter: SpeechSegmenter,
    worker: LiveTranscriptionWorker,
    status_display: LiveStatusDisplay,
    output_path: Path | None,
) -> int:
    status_display.clear()
    try:
        for segment in segmenter.flush():
            worker.submit(segment)
        if worker.pending_count > 0:
            print("Finishing pending transcription...", file=sys.stderr)
        worker.close(drain=True)
    except KeyboardInterrupt:
        worker.close(drain=False)
        status_display.clear()
        print("Interrupted.", file=sys.stderr)
        return 130

    worker.raise_if_failed()
    status_display.clear()
    finish_live_output(output_path)
    print("Stopped.", file=sys.stderr)
    return 0


def run_live_capture_loop(
    args: argparse.Namespace,
    *,
    output_path: Path | None,
    transcribe: Callable[[AudioSegment], str],
    execution_path: str = "in_process",
) -> int:
    segmenter = SpeechSegmenter(
        sample_rate=args.sample_rate,
        silence_threshold=args.silence_threshold,
        pause_seconds=args.live_pause_seconds,
        min_speech_seconds=args.live_min_speech_seconds,
        max_segment_seconds=args.live_max_segment_seconds,
        no_silence_skip=args.no_silence_skip,
        post_roll_seconds=0.25,
        adaptive_silence=args.adaptive_silence,
    )
    status_display = LiveStatusDisplay(stream=sys.stderr, enabled=not args.debug)
    segment_records: list[dict[str, float]] = []
    worker = LiveTranscriptionWorker(
        transcribe=transcribe,
        on_result=_build_live_result_handler(
            args,
            output_path=output_path,
            status_display=status_display,
            segment_records=segment_records,
        ),
        max_queue_size=8,
    )
    try:
        for frame in iter_microphone_chunks(
            sample_rate=args.sample_rate,
            chunk_seconds=args.live_frame_seconds,
            input_device=parse_input_device(args.input_device),
        ):
            worker.raise_if_failed()
            for segment in segmenter.add_frame(frame):
                worker.submit(segment)
            status_display.update(
                LiveStatusDisplay.STATE_SPEAKING
                if segmenter.is_active
                else LiveStatusDisplay.STATE_LISTENING,
                rms=segmenter.last_rms,
                threshold=segmenter.effective_threshold,
                segment_s=segmenter.segment_seconds,
                queue_depth=worker.pending_count,
                last_latency_s=worker.last_latency_s,
            )
    except KeyboardInterrupt:
        exit_code = _drain_live_worker(segmenter, worker, status_display, output_path)
        _write_live_profile_json(
            args, execution_path=execution_path, segment_records=segment_records
        )
        return exit_code
    except Exception:
        worker.close(drain=False)
        status_display.clear()
        raise

    worker.close(drain=True)
    worker.raise_if_failed()
    status_display.clear()
    finish_live_output(output_path)
    _write_live_profile_json(args, execution_path=execution_path, segment_records=segment_records)
    return 0


def emit_live_text(
    text: str,
    *,
    output_path: Path | None,
    language: str,
    segment: AudioSegment | None,
    filter_enabled: bool,
    write_progress_dot: bool = True,
) -> None:
    cleaned = text.strip()
    if not should_emit_live_text(
        cleaned,
        language=language,
        segment=segment,
        filter_enabled=filter_enabled,
    ):
        return
    if output_path is None:
        sys.stdout.write(f"{cleaned}\n")
        sys.stdout.flush()
    else:
        append_live_markdown_chunk(output_path, cleaned)
        if write_progress_dot:
            print(".", end="", file=sys.stderr, flush=True)


def finish_live_output(output_path: Path | None) -> None:
    _ = output_path
