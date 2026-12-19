# Render with: brew install vhs && vhs docs/demo.tape
# Pre-warm the daemon first (`fonia daemon start`) and point SAMPLE_AUDIO to a real clip.

Output docs/assets/demo.gif

Require fonia

Set Shell "zsh"
Set FontFamily "JetBrains Mono"
Set FontSize 16
Set Width 980
Set Height 520
Set Padding 20
Set Theme "TokyoNight"
Set TypingSpeed 40ms

Type "# 1. Transcribe a 4-minute voice memo with profiling (warm daemon, 88x RT)"
Enter
Sleep 400ms
Type "fonia sample.m4a --profile -o transcript.md"
Enter
Sleep 3.5s

Type "# 2. Generate word-timed SRT subtitles on demand"
Enter
Sleep 400ms
Type "fonia sample.m4a --format srt | head -n 12"
Enter
Sleep 3.5s

Type "# 3. Pipe audio from stdin to structured JSON"
Enter
Sleep 400ms
Type "cat clip.wav | fonia - --format json | jq '{duration: .duration_seconds, text}'"
Enter
Sleep 2.5s
