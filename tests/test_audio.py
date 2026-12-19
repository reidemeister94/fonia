import shutil
import stat
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import soundfile as sf

from fonia.audio import (
    TARGET_SAMPLE_RATE,
    AudioPreparationError,
    LoadedAudio,
    PreparedAudio,
    build_ffmpeg_command,
    build_ffmpeg_pipe_command,
    find_ffmpeg,
    load_audio_from_bytes,
    load_audio_waveform,
    prepare_audio,
)


def _write_sine_wav(
    path: Path,
    *,
    sample_rate: int = TARGET_SAMPLE_RATE,
    channels: int = 1,
    duration_seconds: float = 0.5,
) -> np.ndarray:
    frame_count = int(sample_rate * duration_seconds)
    t = np.arange(frame_count, dtype=np.float32) / float(sample_rate)
    mono = (0.25 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    data = mono if channels == 1 else np.column_stack([mono] * channels)
    sf.write(str(path), data, sample_rate, subtype="PCM_16")
    return data


class AudioTests(unittest.TestCase):
    def test_build_ffmpeg_command_normalizes_to_16k_mono_wav(self) -> None:
        command = build_ffmpeg_command(
            Path("/tmp/source.m4a"),
            Path("/tmp/out.wav"),
            "ffmpeg",
        )

        self.assertEqual(
            command,
            [
                "ffmpeg",
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                "/tmp/source.m4a",
                "-ac",
                "1",
                "-ar",
                "16000",
                "-vn",
                "/tmp/out.wav",
            ],
        )

    def test_build_ffmpeg_pipe_command_exact_flags(self) -> None:
        command = build_ffmpeg_pipe_command(
            Path("/tmp/spatial.qta"),
            "/opt/homebrew/bin/ffmpeg",
        )

        self.assertEqual(
            command,
            [
                "/opt/homebrew/bin/ffmpeg",
                "-hide_banner",
                "-loglevel",
                "error",
                "-i",
                "/tmp/spatial.qta",
                "-map",
                "0:a:0",
                "-vn",
                "-sn",
                "-dn",
                "-af",
                "aresample=rematrix_maxval=1.0",
                "-ac",
                "1",
                "-ar",
                "16000",
                "-f",
                "f32le",
                "-acodec",
                "pcm_f32le",
                "pipe:1",
            ],
        )

    def test_find_ffmpeg_prefers_which_then_homebrew_fallback(self) -> None:
        with patch("fonia.audio.shutil.which", return_value="/usr/bin/ffmpeg"):
            self.assertEqual(find_ffmpeg(), "/usr/bin/ffmpeg")

        with tempfile.TemporaryDirectory() as tmp:
            fake_ffmpeg = Path(tmp) / "ffmpeg"
            fake_ffmpeg.write_text("#!/bin/sh\n", encoding="utf-8")
            fake_ffmpeg.chmod(fake_ffmpeg.stat().st_mode | stat.S_IXUSR)

            with (
                patch("fonia.audio.shutil.which", return_value=None),
                patch("fonia.audio._FFMPEG_FALLBACK_PATHS", (fake_ffmpeg,)),
            ):
                self.assertEqual(find_ffmpeg(), str(fake_ffmpeg))

    def test_find_ffmpeg_raises_when_missing(self) -> None:
        with (
            patch("fonia.audio.shutil.which", return_value=None),
            patch(
                "fonia.audio._FFMPEG_FALLBACK_PATHS",
                (Path("/nonexistent/homebrew/ffmpeg"),),
            ),
            self.assertRaises(AudioPreparationError) as ctx,
        ):
            find_ffmpeg()

        self.assertIn(
            "ffmpeg is not installed. Install with: brew install ffmpeg",
            str(ctx.exception),
        )

    def test_prepare_audio_rejects_missing_file_before_ffmpeg(self) -> None:
        with self.assertRaises(AudioPreparationError) as ctx:
            prepare_audio(Path("/tmp/does-not-exist-for-transcriber.m4a"))
        self.assertIn("Audio file not found:", str(ctx.exception))

    def test_prepare_audio_rejects_directory(self) -> None:
        with (
            tempfile.TemporaryDirectory() as tmp,
            self.assertRaises(AudioPreparationError) as ctx,
        ):
            prepare_audio(Path(tmp))
        self.assertIn("Path is not an audio file:", str(ctx.exception))

    def test_prepare_audio_rejects_missing_ffmpeg(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "clip.m4a"
            source.write_bytes(b"fake")
            with (
                patch("fonia.audio.shutil.which", return_value=None),
                patch("fonia.audio._FFMPEG_FALLBACK_PATHS", ()),
                self.assertRaises(AudioPreparationError) as ctx,
            ):
                prepare_audio(source)

            self.assertIn(
                "ffmpeg is not installed. Install with: brew install ffmpeg",
                str(ctx.exception),
            )

    def test_prepare_audio_keep_wav_overwrite_guard_and_parent_creation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "clip.wav"
            source.write_bytes(b"fake")

            with self.assertRaises(AudioPreparationError) as ctx:
                prepare_audio(source, keep_wav=source)
            self.assertIn("--keep-wav cannot overwrite the source file.", str(ctx.exception))

            nested_out = Path(tmp) / "nested" / "dir" / "out.wav"
            ok = subprocess.CompletedProcess(args=["ffmpeg"], returncode=0, stdout="", stderr="")
            with (
                patch("fonia.audio.find_ffmpeg", return_value="ffmpeg"),
                patch("fonia.audio.subprocess.run", return_value=ok),
            ):
                prepared = prepare_audio(source, keep_wav=nested_out)

            self.assertTrue(nested_out.parent.is_dir())
            self.assertEqual(prepared.path, nested_out.resolve())
            self.assertIsNone(prepared.temp_dir)

    def test_prepare_audio_cleans_temp_dir_on_ffmpeg_error(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "clip.m4a"
            source.write_bytes(b"fake")
            created_dirs: list[Path] = []
            real_temp_dir = tempfile.TemporaryDirectory

            def track_temp_dir(prefix: str | None = None) -> tempfile.TemporaryDirectory[str]:
                td = real_temp_dir(prefix=prefix)
                created_dirs.append(Path(td.name))
                return td

            failed = subprocess.CompletedProcess(
                args=["ffmpeg"], returncode=1, stdout="", stderr="invalid data found"
            )
            with (
                patch("fonia.audio.find_ffmpeg", return_value="ffmpeg"),
                patch("fonia.audio.tempfile.TemporaryDirectory", track_temp_dir),
                patch("fonia.audio.subprocess.run", return_value=failed),
                self.assertRaises(AudioPreparationError) as ctx,
            ):
                prepare_audio(source)

            self.assertIn("Audio decoding failed: invalid data found", str(ctx.exception))
            self.assertEqual(len(created_dirs), 1)
            self.assertTrue(created_dirs[0].name.startswith("fonia-"))
            self.assertFalse(created_dirs[0].exists())

    def test_prepared_audio_cleanup_is_idempotent(self) -> None:
        temp_dir = MagicMock(spec=tempfile.TemporaryDirectory)
        prepared = PreparedAudio(path=Path("/tmp/a.wav"), temp_dir=temp_dir)

        with prepared:
            prepared.cleanup()
        prepared.cleanup()

        temp_dir.cleanup.assert_called_once()
        self.assertIsNone(prepared.temp_dir)

    def test_load_audio_waveform_rejects_missing_directory_and_overwrite(self) -> None:
        with self.assertRaises(AudioPreparationError):
            load_audio_waveform(Path("/tmp/does-not-exist-waveform.wav"))

        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(AudioPreparationError):
                load_audio_waveform(Path(tmp))

            wav_path = Path(tmp) / "same.wav"
            _write_sine_wav(wav_path)
            with self.assertRaises(AudioPreparationError) as ctx:
                load_audio_waveform(wav_path, keep_wav=wav_path)
            self.assertIn("--keep-wav cannot overwrite the source file.", str(ctx.exception))

    def test_load_audio_waveform_wav_fast_path_skips_ffmpeg(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wav_path = Path(tmp) / "mono16k.wav"
            expected = _write_sine_wav(
                wav_path, sample_rate=16000, channels=1, duration_seconds=0.25
            )

            with (
                patch("fonia.audio.find_ffmpeg") as mock_find,
                patch("fonia.audio.subprocess.run") as mock_run,
            ):
                loaded = load_audio_waveform(wav_path)

            mock_find.assert_not_called()
            mock_run.assert_not_called()
            self.assertIsInstance(loaded, LoadedAudio)
            self.assertEqual(loaded.strategy, "wav_fast_path")
            self.assertEqual(loaded.sample_rate, 16000)
            self.assertAlmostEqual(loaded.duration_seconds, 0.25, places=6)
            samples = loaded.samples
            self.assertIsInstance(samples, np.ndarray)
            assert isinstance(samples, np.ndarray)
            self.assertEqual(samples.dtype, np.float32)
            self.assertEqual(samples.ndim, 1)
            self.assertTrue(samples.flags.c_contiguous)
            self.assertEqual(samples.shape[0], expected.shape[0])

    def test_load_audio_waveform_flac_fast_path_skips_ffmpeg(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            flac_path = Path(tmp) / "mono16k.flac"
            data = np.linspace(-0.2, 0.2, 1600, dtype=np.float32)
            sf.write(str(flac_path), data, 16000, format="FLAC")

            with patch("fonia.audio.subprocess.run") as mock_run:
                loaded = load_audio_waveform(flac_path)

            mock_run.assert_not_called()
            self.assertEqual(loaded.strategy, "flac_fast_path")
            self.assertAlmostEqual(loaded.duration_seconds, 0.1, places=6)

    def test_load_audio_waveform_skips_libsndfile_for_ogg(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ogg_path = Path(tmp) / "voice.ogg"
            ogg_path.write_bytes(b"OggS-fake")
            pcm = np.array([0.1, -0.2, 0.3, -0.4], dtype=np.float32).tobytes()
            ok = subprocess.CompletedProcess(args=["ffmpeg"], returncode=0, stdout=pcm, stderr=b"")

            with (
                patch("soundfile.info") as mock_sf_info,
                patch("fonia.audio.find_ffmpeg", return_value="ffmpeg"),
                patch("fonia.audio.subprocess.run", return_value=ok),
            ):
                loaded = load_audio_waveform(ogg_path)

            mock_sf_info.assert_not_called()
            self.assertEqual(loaded.strategy, "ffmpeg_pipe")
            assert isinstance(loaded.samples, np.ndarray)
            self.assertEqual(loaded.samples.shape, (4,))

    def test_load_audio_waveform_falls_back_on_corrupt_wav(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            corrupt_wav = Path(tmp) / "corrupt.wav"
            corrupt_wav.write_bytes(b"not a valid riff header")
            # Include 2 trailing non-aligned bytes to verify safe truncation.
            pcm = np.array([0.25, -0.25], dtype=np.float32).tobytes() + b"\x00\x01"
            ok = subprocess.CompletedProcess(args=["ffmpeg"], returncode=0, stdout=pcm, stderr=b"")

            with (
                patch("fonia.audio.find_ffmpeg", return_value="ffmpeg"),
                patch("fonia.audio.subprocess.run", return_value=ok),
            ):
                loaded = load_audio_waveform(corrupt_wav)

            self.assertEqual(loaded.strategy, "ffmpeg_pipe")
            assert isinstance(loaded.samples, np.ndarray)
            self.assertEqual(loaded.samples.shape, (2,))
            np.testing.assert_allclose(loaded.samples, np.array([0.25, -0.25], dtype=np.float32))

    def test_load_audio_waveform_skips_fast_path_for_48k_stereo_wav(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            wav_path = Path(tmp) / "stereo48k.wav"
            _write_sine_wav(wav_path, sample_rate=48000, channels=2, duration_seconds=0.1)
            pcm = np.zeros(1600, dtype=np.float32).tobytes()
            ok = subprocess.CompletedProcess(args=["ffmpeg"], returncode=0, stdout=pcm, stderr=b"")

            with (
                patch("fonia.audio.find_ffmpeg", return_value="ffmpeg"),
                patch("fonia.audio.subprocess.run", return_value=ok) as mock_run,
            ):
                loaded = load_audio_waveform(wav_path)

            mock_run.assert_called_once()
            self.assertEqual(loaded.strategy, "ffmpeg_pipe")
            self.assertEqual(loaded.sample_rate, 16000)
            self.assertAlmostEqual(loaded.duration_seconds, 0.1, places=6)

    def test_load_audio_waveform_handles_ffmpeg_error_and_empty_stdout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "clip.m4a"
            source.write_bytes(b"fake")

            failed = subprocess.CompletedProcess(
                args=["ffmpeg"], returncode=1, stdout=b"", stderr=b"decoder failed"
            )
            with (
                patch("fonia.audio.find_ffmpeg", return_value="ffmpeg"),
                patch("fonia.audio.subprocess.run", return_value=failed),
                self.assertRaises(AudioPreparationError) as ctx,
            ):
                load_audio_waveform(source)
            self.assertIn("Audio decoding failed: decoder failed", str(ctx.exception))

            for short_stdout in (b"", b"\x00\x01\x02"):
                empty_ok = subprocess.CompletedProcess(
                    args=["ffmpeg"], returncode=0, stdout=short_stdout, stderr=b""
                )
                with (
                    patch("fonia.audio.find_ffmpeg", return_value="ffmpeg"),
                    patch("fonia.audio.subprocess.run", return_value=empty_ok),
                    self.assertRaises(AudioPreparationError) as empty_ctx,
                ):
                    load_audio_waveform(source)
                self.assertEqual(str(empty_ctx.exception), "Decoded audio stream is empty.")

    @unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg not available in PATH")
    def test_load_audio_waveform_real_ffmpeg_smoke_48k_stereo_and_keep_wav(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "stereo48k.wav"
            _write_sine_wav(source, sample_rate=48000, channels=2, duration_seconds=0.5)
            kept = Path(tmp) / "exported" / "normalized.wav"

            loaded = load_audio_waveform(source, keep_wav=kept)

            self.assertEqual(loaded.strategy, "ffmpeg_pipe")
            self.assertEqual(loaded.sample_rate, 16000)
            assert isinstance(loaded.samples, np.ndarray)
            self.assertEqual(loaded.samples.dtype, np.float32)
            self.assertEqual(loaded.samples.ndim, 1)
            self.assertEqual(loaded.samples.shape[0], 8000)
            self.assertAlmostEqual(loaded.duration_seconds, 0.5, places=4)
            self.assertLessEqual(float(np.max(np.abs(loaded.samples))), 1.0)

            self.assertTrue(kept.is_file())
            kept_info = sf.info(str(kept))
            self.assertEqual(kept_info.format, "WAV")
            self.assertEqual(kept_info.subtype, "PCM_16")
            self.assertEqual(kept_info.samplerate, 16000)
            self.assertEqual(kept_info.channels, 1)
            self.assertEqual(kept_info.frames, 8000)

    def test_load_audio_from_bytes_rejects_empty_and_spools_on_pipe_error(self) -> None:
        with self.assertRaisesRegex(AudioPreparationError, "No audio data received on stdin"):
            load_audio_from_bytes(b"")

        pcm = np.zeros(1600, dtype=np.float32).tobytes()
        pipe_fail = subprocess.CompletedProcess(
            args=["ffmpeg"], returncode=1, stdout=b"", stderr=b"moov atom not found"
        )
        spool_ok = subprocess.CompletedProcess(
            args=["ffmpeg"], returncode=0, stdout=pcm, stderr=b""
        )
        with (
            patch("fonia.audio.find_ffmpeg", return_value="ffmpeg"),
            patch("fonia.audio.subprocess.run", side_effect=[pipe_fail, spool_ok]) as run_mock,
        ):
            loaded = load_audio_from_bytes(b"fake-m4a-bytes")

        self.assertEqual(loaded.strategy, "stdin_ffmpeg_spool")
        self.assertEqual(loaded.sample_rate, 16000)
        self.assertAlmostEqual(loaded.duration_seconds, 0.1, places=4)
        self.assertEqual(run_mock.call_count, 2)

    @unittest.skipUnless(shutil.which("ffmpeg"), "ffmpeg not available in PATH")
    def test_load_audio_from_bytes_real_ffmpeg_pipe(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "clip.wav"
            _write_sine_wav(source, sample_rate=16000, channels=1, duration_seconds=0.25)
            loaded = load_audio_from_bytes(source.read_bytes())

        self.assertEqual(loaded.strategy, "stdin_ffmpeg_pipe")
        self.assertEqual(loaded.sample_rate, 16000)
        self.assertAlmostEqual(loaded.duration_seconds, 0.25, places=3)


if __name__ == "__main__":
    unittest.main()
