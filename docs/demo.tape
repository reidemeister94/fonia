# Render with: brew install vhs && vhs docs/demo.tape
# Prepare a demo directory with a 3-minute audio file (`chapter.wav`) and a 5 s clip (`clip.wav`),
# and start the warm daemon (`fonia daemon start`) before recording.

Output docs/assets/demo.gif

Set Shell "zsh"
Set FontFamily "Menlo"
Set FontSize 16
Set Width 1120
Set Height 580
Set Padding 22
Set Framerate 24
Set Theme "Catppuccin Mocha"
Set TypingSpeed 35ms

Hide
Type "export PS1='$ '"
Enter
Type "cd /tmp/fonia-demo && clear"
Enter
Sleep 300ms
Show

Sleep 300ms
Type "fonia chapter.wav --profile -o chapter.md"
Enter
Sleep 4.2s

Type "fonia clip.wav --format srt"
Enter
Sleep 2.5s

Type "cat clip.wav | fonia - --format json | jq '{duration: .duration_seconds, text}'"
Enter
Sleep 2.5s
