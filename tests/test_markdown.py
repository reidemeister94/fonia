import tempfile
import unittest
from datetime import UTC, datetime
from pathlib import Path

from fonia.markdown import build_markdown, write_markdown


class MarkdownTests(unittest.TestCase):
    def test_build_markdown_contains_metadata_and_text(self) -> None:
        markdown = build_markdown(
            source_path=Path("/tmp/audio.m4a"),
            model_id="model/id",
            language="it",
            text="Ciao mondo.",
            created_at=datetime(2026, 7, 6, 12, 0, tzinfo=UTC),
        )

        self.assertIn("# Transcript", markdown)
        self.assertIn("- Source: `", markdown)
        self.assertIn("- Model: `model/id`", markdown)
        self.assertIn("- Language: `it`", markdown)
        self.assertIn("Ciao mondo.", markdown)

    def test_build_markdown_defaults_created_at_to_now(self) -> None:
        markdown = build_markdown(
            source_path=Path("/tmp/audio.m4a"),
            model_id="model/id",
            language="it",
            text="  Testo con spazi.  ",
            created_at=None,
        )

        self.assertIn("- Generated: `", markdown)
        self.assertIn("## Text\n\nTesto con spazi.\n", markdown)

    def test_write_markdown_creates_parent_directories(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir) / "nested" / "dir" / "transcript.md"
            written = write_markdown(
                output_path,
                source_path=Path(temp_dir) / "sample.wav",
                model_id="model/id",
                language="it",
                text="Ciao dal file.",
            )

            self.assertEqual(written, output_path.resolve())
            self.assertTrue(written.exists())
            content = written.read_text(encoding="utf-8")
            self.assertIn("# Transcript", content)
            self.assertIn("## Text", content)
            self.assertIn("Ciao dal file.", content)


if __name__ == "__main__":
    unittest.main()
