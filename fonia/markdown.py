from datetime import UTC, datetime
from pathlib import Path


def build_markdown(
    *,
    source_path: Path | str,
    model_id: str,
    language: str,
    text: str,
    created_at: datetime | None = None,
) -> str:
    timestamp = (created_at or datetime.now(UTC)).astimezone().isoformat(timespec="seconds")
    source = (
        str(source_path.expanduser().resolve())
        if isinstance(source_path, Path)
        else str(source_path)
    )
    return "\n".join(
        [
            "# Transcript",
            "",
            f"- Source: `{source}`",
            f"- Model: `{model_id}`",
            f"- Language: `{language}`",
            f"- Generated: `{timestamp}`",
            "",
            "## Text",
            "",
            text.strip(),
            "",
        ]
    )


def write_markdown(
    output_path: Path,
    *,
    source_path: Path,
    model_id: str,
    language: str,
    text: str,
) -> Path:
    destination = output_path.expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        build_markdown(
            source_path=source_path,
            model_id=model_id,
            language=language,
            text=text,
        ),
        encoding="utf-8",
    )
    return destination
