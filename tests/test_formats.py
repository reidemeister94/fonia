import json
import tempfile
import unittest
from datetime import UTC, datetime
from pathlib import Path

from fonia.formats import (
    TranscriptSegment,
    WordTimestamp,
    build_subtitle_cues,
    format_srt,
    format_srt_timestamp,
    format_transcript,
    format_vtt,
    format_vtt_timestamp,
    resolve_output_format,
    write_formatted_output,
)


class FormatsTests(unittest.TestCase):
    def test_resolve_output_format_inference_and_validation(self) -> None:
        self.assertEqual(resolve_output_format(None), "txt")
        self.assertEqual(resolve_output_format(None, out_dir=Path("/tmp/out")), "txt")
        self.assertEqual(resolve_output_format(None, output_path=Path("out.md")), "md")
        self.assertEqual(resolve_output_format(None, output_path=Path("out.unknown")), "md")
        self.assertEqual(resolve_output_format(None, output_path=Path("out.txt")), "txt")
        self.assertEqual(resolve_output_format(None, output_path=Path("out.json")), "json")
        self.assertEqual(resolve_output_format(None, output_path=Path("out.srt")), "srt")
        self.assertEqual(resolve_output_format(None, output_path=Path("out.vtt")), "vtt")
        self.assertEqual(resolve_output_format("VTT", output_path=Path("out.txt")), "vtt")
        with self.assertRaises(ValueError):
            resolve_output_format("docx")

    def test_timestamp_formatting_and_rounding(self) -> None:
        self.assertEqual(format_srt_timestamp(-1.0), "00:00:00,000")
        self.assertEqual(format_srt_timestamp(59.9999), "00:01:00,000")
        self.assertEqual(format_srt_timestamp(3661.25), "01:01:01,250")
        self.assertEqual(format_vtt_timestamp(61.5), "00:01:01.500")

    def test_segment_and_word_round_trip(self) -> None:
        seg = TranscriptSegment(
            start=1.2345,
            end=3.4567,
            text="Hello world.",
            words=(
                WordTimestamp(word="Hello", start=1.2345, end=1.8),
                WordTimestamp(word="world.", start=1.9, end=3.4567),
            ),
        )
        as_dict = seg.to_dict()
        restored = TranscriptSegment.from_dict(as_dict)
        self.assertEqual(restored.text, "Hello world.")
        self.assertEqual(len(restored.words), 2)
        self.assertEqual(restored.words[0].word, "Hello")
        self.assertAlmostEqual(restored.start, 1.234, places=2)

    def test_srt_and_vtt_group_words_with_pauses_and_wrapping(self) -> None:
        words = (
            WordTimestamp("This", 0.0, 0.2),
            WordTimestamp("is", 0.2, 0.35),
            WordTimestamp("a", 0.35, 0.45),
            WordTimestamp("moderately", 0.45, 0.9),
            WordTimestamp("long", 0.9, 1.1),
            WordTimestamp("first", 1.1, 1.3),
            WordTimestamp("subtitle", 1.3, 1.7),
            WordTimestamp("sentence.", 1.7, 2.1),
            WordTimestamp("After", 3.5, 3.8),
            WordTimestamp("pause.", 3.8, 4.2),
        )
        seg = TranscriptSegment(
            start=0.0,
            end=4.2,
            text="This is a moderately long first subtitle sentence. After pause.",
            words=words,
        )

        srt = format_srt([seg], language="en")
        self.assertIn("1\n00:00:00,000 --> 00:00:02,100\n", srt)
        self.assertIn("2\n00:00:03,500 --> 00:00:04,200\nAfter pause.\n", srt)
        # First cue exceeds 42 chars so it wraps onto 2 lines.
        first_block = srt.split("\n\n")[0]
        self.assertEqual(len(first_block.splitlines()), 4)

        vtt = format_vtt([seg], language="en")
        self.assertTrue(vtt.startswith("WEBVTT\n\n"))
        self.assertIn("00:00:00.000 --> 00:00:02.100", vtt)
        self.assertIn("00:00:03.500 --> 00:00:04.200", vtt)

    def test_cjk_subtitle_cues_omit_spaces_and_fallback_without_words(self) -> None:
        cjk_words = (
            WordTimestamp("東京", 0.0, 0.5),
            WordTimestamp("です。", 0.5, 1.0),
        )
        cues = build_subtitle_cues(
            [TranscriptSegment(start=0.0, end=1.0, text="東京です。", words=cjk_words)],
            language="ja",
        )
        self.assertEqual(cues, [(0.0, 1.0, "東京です。")])

        fallback = build_subtitle_cues([], text="Fallback line.", duration_seconds=2.5)
        self.assertEqual(fallback, [(0.0, 2.5, "Fallback line.")])

    def test_format_transcript_all_formats_and_write_output(self) -> None:
        seg = TranscriptSegment(start=0.0, end=2.0, text="Hello world.")
        created = datetime(2026, 12, 19, 12, 0, tzinfo=UTC)

        txt = format_transcript(
            "txt",
            source="stdin",
            model_id="m/id",
            language="en",
            duration_seconds=2.0,
            text="  Hello world. ",
            segments=[seg],
        )
        self.assertEqual(txt, "Hello world.")

        md = format_transcript(
            "md",
            source="stdin",
            model_id="m/id",
            language="en",
            duration_seconds=2.0,
            text="Hello world.",
            segments=[seg],
            created_at=created,
        )
        self.assertIn("- Source: `stdin`", md)

        raw_json = format_transcript(
            "json",
            source="stdin",
            model_id="m/id",
            language="en",
            transcript_mode="verbatim",
            duration_seconds=2.0,
            text="Hello world.",
            segments=[seg],
        )
        parsed = json.loads(raw_json)
        self.assertEqual(parsed["source"], "stdin")
        self.assertEqual(parsed["transcript_mode"], "verbatim")
        self.assertEqual(parsed["segments"][0]["text"], "Hello world.")

        with tempfile.TemporaryDirectory() as tmp:
            out = write_formatted_output(Path(tmp) / "sub" / "out.txt", "Hello")
            self.assertEqual(out.read_text(encoding="utf-8"), "Hello\n")


if __name__ == "__main__":
    unittest.main()
