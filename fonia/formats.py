from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from fonia.markdown import build_markdown

OUTPUT_FORMATS: tuple[str, ...] = ("txt", "md", "json", "srt", "vtt")
TIMESTAMP_FORMATS: frozenset[str] = frozenset({"srt", "vtt"})
_NO_SPACE_LANGUAGES: frozenset[str] = frozenset({"ja", "zh"})
_SENTENCE_END_CHARS: frozenset[str] = frozenset({".", "?", "!", "\u3002", "\uff1f", "\uff01"})
_EXTENSION_TO_FORMAT: dict[str, str] = {
    ".txt": "txt",
    ".md": "md",
    ".markdown": "md",
    ".json": "json",
    ".srt": "srt",
    ".vtt": "vtt",
}


def _coerce_float(value: object, default: float = 0.0) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return default
    return float(value)


@dataclass(frozen=True)
class WordTimestamp:
    word: str
    start: float
    end: float

    def to_dict(self) -> dict[str, object]:
        return {
            "word": self.word,
            "start": round(self.start, 3),
            "end": round(self.end, 3),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> WordTimestamp:
        raw_word = data.get("word", data.get("text", ""))
        return cls(
            word=str(raw_word),
            start=_coerce_float(data.get("start"), 0.0),
            end=_coerce_float(data.get("end"), 0.0),
        )


@dataclass(frozen=True)
class TranscriptSegment:
    start: float
    end: float
    text: str
    words: tuple[WordTimestamp, ...] = ()

    def to_dict(self) -> dict[str, object]:
        payload: dict[str, object] = {
            "start": round(self.start, 3),
            "end": round(self.end, 3),
            "text": self.text,
        }
        if self.words:
            payload["words"] = [word.to_dict() for word in self.words]
        return payload

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> TranscriptSegment:
        raw_words = data.get("words")
        words: list[WordTimestamp] = []
        if isinstance(raw_words, list):
            for item in raw_words:
                if isinstance(item, Mapping):
                    words.append(WordTimestamp.from_dict(item))
        return cls(
            start=_coerce_float(data.get("start"), 0.0),
            end=_coerce_float(data.get("end"), 0.0),
            text=str(data.get("text", "")),
            words=tuple(words),
        )


def resolve_output_format(
    explicit_format: str | None,
    output_path: Path | None = None,
    out_dir: Path | None = None,
) -> str:
    if explicit_format is not None:
        normalized = explicit_format.strip().lower()
        if normalized not in OUTPUT_FORMATS:
            valid = ", ".join(OUTPUT_FORMATS)
            raise ValueError(f"Unsupported output format {explicit_format!r}. Choose from: {valid}")
        return normalized
    if output_path is not None:
        return _EXTENSION_TO_FORMAT.get(output_path.suffix.lower(), "md")
    if out_dir is not None:
        return "txt"
    return "txt"


def format_timestamp(seconds: float, *, decimal_sep: str) -> str:
    total_ms = max(0, round(seconds * 1000.0))
    hours, rem = divmod(total_ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, millis = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}{decimal_sep}{millis:03d}"


def format_srt_timestamp(seconds: float) -> str:
    return format_timestamp(seconds, decimal_sep=",")


def format_vtt_timestamp(seconds: float) -> str:
    return format_timestamp(seconds, decimal_sep=".")


def _is_cjk_char(char: str) -> bool:
    code = ord(char)
    return 0x4E00 <= code <= 0x9FFF or 0x3040 <= code <= 0x309F or 0x30A0 <= code <= 0x30FF


def _uses_no_space(language: str, text: str) -> bool:
    if language in _NO_SPACE_LANGUAGES:
        return True
    if language != "auto":
        return False
    letters = 0
    cjk = 0
    for ch in text:
        if ch.isalpha():
            letters += 1
            if _is_cjk_char(ch):
                cjk += 1
    return letters > 0 and cjk * 2 >= letters


def _wrap_cue_text(text: str, *, max_line_chars: int, no_space: bool) -> str:
    cleaned = text.strip()
    if len(cleaned) <= max_line_chars:
        return cleaned
    if no_space:
        split_at = len(cleaned) // 2
        return f"{cleaned[:split_at]}\n{cleaned[split_at:]}"

    words = cleaned.split()
    if len(words) < 2:
        return cleaned

    target = len(cleaned) / 2.0
    best_idx = 1
    best_dist = float("inf")
    running = 0
    for idx in range(1, len(words)):
        running += len(words[idx - 1]) + (1 if idx > 1 else 0)
        dist = abs(running - target)
        if dist < best_dist:
            best_dist = dist
            best_idx = idx
    return f"{' '.join(words[:best_idx])}\n{' '.join(words[best_idx:])}"


def _group_words_into_cues(
    words: Sequence[WordTimestamp],
    *,
    no_space: bool,
    max_chars: int,
    max_line_chars: int,
    max_duration_s: float,
    pause_break_s: float,
) -> list[tuple[float, float, str]]:
    cues: list[tuple[float, float, str]] = []
    sep = "" if no_space else " "
    buf: list[WordTimestamp] = []
    buf_len = 0

    def _flush() -> None:
        nonlocal buf_len
        if not buf:
            return
        cue_text = sep.join(w.word.strip() for w in buf if w.word.strip()).strip()
        if cue_text:
            start = max(0.0, buf[0].start)
            end = max(start + 0.05, buf[-1].end)
            wrapped = _wrap_cue_text(cue_text, max_line_chars=max_line_chars, no_space=no_space)
            cues.append((start, end, wrapped))
        buf.clear()
        buf_len = 0

    for item in words:
        token = item.word.strip()
        if not token:
            continue
        if buf:
            gap = item.start - buf[-1].end
            projected_len = buf_len + len(sep) + len(token)
            projected_dur = item.end - buf[0].start
            if gap >= pause_break_s or projected_len > max_chars or projected_dur > max_duration_s:
                _flush()

        buf.append(item)
        buf_len = len(token) if len(buf) == 1 else buf_len + len(sep) + len(token)

        if token[-1] in _SENTENCE_END_CHARS and buf_len >= 20:
            _flush()

    _flush()
    return cues


def build_subtitle_cues(
    segments: Sequence[TranscriptSegment],
    *,
    text: str = "",
    duration_seconds: float = 0.0,
    language: str = "auto",
    max_chars: int = 84,
    max_line_chars: int = 42,
    max_duration_s: float = 6.0,
    pause_break_s: float = 0.7,
) -> list[tuple[float, float, str]]:
    sample_text = text or " ".join(seg.text for seg in segments if seg.text)
    no_space = _uses_no_space(language, sample_text)

    cues: list[tuple[float, float, str]] = []
    for seg in segments:
        if seg.words:
            cues.extend(
                _group_words_into_cues(
                    seg.words,
                    no_space=no_space,
                    max_chars=max_chars,
                    max_line_chars=max_line_chars,
                    max_duration_s=max_duration_s,
                    pause_break_s=pause_break_s,
                )
            )
        elif seg.text.strip():
            start = max(0.0, seg.start)
            end = max(start + 0.1, seg.end)
            wrapped = _wrap_cue_text(
                seg.text.strip(),
                max_line_chars=max_line_chars,
                no_space=no_space,
            )
            cues.append((start, end, wrapped))

    if not cues and text.strip():
        end = max(0.1, duration_seconds)
        wrapped = _wrap_cue_text(
            text.strip(),
            max_line_chars=max_line_chars,
            no_space=no_space,
        )
        cues.append((0.0, end, wrapped))

    return cues


def format_srt(
    segments: Sequence[TranscriptSegment],
    *,
    text: str = "",
    duration_seconds: float = 0.0,
    language: str = "auto",
) -> str:
    cues = build_subtitle_cues(
        segments,
        text=text,
        duration_seconds=duration_seconds,
        language=language,
    )
    if not cues:
        return ""
    blocks = [
        f"{idx}\n{format_srt_timestamp(start)} --> {format_srt_timestamp(end)}\n{cue_text}"
        for idx, (start, end, cue_text) in enumerate(cues, start=1)
    ]
    return "\n\n".join(blocks) + "\n"


def format_vtt(
    segments: Sequence[TranscriptSegment],
    *,
    text: str = "",
    duration_seconds: float = 0.0,
    language: str = "auto",
) -> str:
    cues = build_subtitle_cues(
        segments,
        text=text,
        duration_seconds=duration_seconds,
        language=language,
    )
    if not cues:
        return "WEBVTT\n"
    blocks = [
        f"{format_vtt_timestamp(start)} --> {format_vtt_timestamp(end)}\n{cue_text}"
        for start, end, cue_text in cues
    ]
    return "WEBVTT\n\n" + "\n\n".join(blocks) + "\n"


def build_json_payload(
    *,
    source: str,
    model_id: str,
    language: str,
    transcript_mode: str,
    duration_seconds: float,
    text: str,
    segments: Sequence[TranscriptSegment] = (),
) -> dict[str, object]:
    return {
        "source": source,
        "model": model_id,
        "language": language,
        "transcript_mode": transcript_mode,
        "duration_seconds": round(duration_seconds, 3),
        "text": text.strip(),
        "segments": [seg.to_dict() for seg in segments],
    }


def format_transcript(
    fmt: str,
    *,
    source: Path | str,
    model_id: str,
    language: str,
    transcript_mode: str = "clean",
    duration_seconds: float = 0.0,
    text: str,
    segments: Sequence[TranscriptSegment] = (),
    created_at: datetime | None = None,
) -> str:
    normalized = resolve_output_format(fmt)
    source_str = str(source.expanduser().resolve()) if isinstance(source, Path) else str(source)
    if normalized == "txt":
        return text.strip()
    if normalized == "md":
        return build_markdown(
            source_path=source,
            model_id=model_id,
            language=language,
            text=text,
            created_at=created_at,
        )
    if normalized == "json":
        payload = build_json_payload(
            source=source_str,
            model_id=model_id,
            language=language,
            transcript_mode=transcript_mode,
            duration_seconds=duration_seconds,
            text=text,
            segments=segments,
        )
        return json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    if normalized == "srt":
        return format_srt(
            segments,
            text=text,
            duration_seconds=duration_seconds,
            language=language,
        )
    return format_vtt(
        segments,
        text=text,
        duration_seconds=duration_seconds,
        language=language,
    )


def write_formatted_output(output_path: Path, content: str) -> Path:
    destination = output_path.expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    text_out = content if (not content or content.endswith("\n")) else content + "\n"
    destination.write_text(text_out, encoding="utf-8")
    return destination
