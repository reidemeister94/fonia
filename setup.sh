#!/usr/bin/env bash
set -euo pipefail

# uv-based setup for fonia on macOS Apple Silicon.
# System dependencies provided by Homebrew: ffmpeg + portaudio.

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$ROOT_DIR"

# 1) Verify uv is installed.
if ! command -v uv >/dev/null 2>&1; then
  cat >&2 <<'EOF'
uv not found.
Install it with:
  curl -LsSf https://astral.sh/uv/install.sh | sh
Then reopen your terminal and re-run:
  ./setup.sh
EOF
  exit 1
fi

# 2) Install system dependencies via Homebrew.
#    - ffmpeg: in-memory audio decoding and resampling
#    - portaudio: live microphone capture (used by sounddevice)
if command -v brew >/dev/null 2>&1; then
  for pkg in ffmpeg portaudio; do
    if ! brew list "$pkg" >/dev/null 2>&1; then
      echo "Installing $pkg via Homebrew..."
      brew install "$pkg"
    fi
  done
else
  cat >&2 <<'EOF'
Warning: Homebrew not found.
Make sure ffmpeg and portaudio are installed on your system, for example:
  brew install ffmpeg portaudio
EOF
fi

# 3) Stop any running daemon before updating the virtual environment.
OLD_PYTHON_BIN="$ROOT_DIR/.venv/bin/python"
if [[ -x "$OLD_PYTHON_BIN" ]]; then
  "$OLD_PYTHON_BIN" -m fonia.daemon stop >/dev/null 2>&1 || true
fi

# 4) Sync .venv with the exact versions pinned in uv.lock.
uv sync --locked

PYTHON_BIN="$ROOT_DIR/.venv/bin/python"
BIN_DIR="${FONIA_BIN_DIR:-"$HOME/.local/bin"}"
mkdir -p "$BIN_DIR"
RUNTIME_DIR="${FONIA_RUNTIME_DIR:-"$HOME/.cache/fonia"}"
mkdir -p "$RUNTIME_DIR"

install_global_command() {
  local command_name="$1"
  local target_path="$BIN_DIR/$command_name"

  if [[ -e "$target_path" && ! -L "$target_path" ]]; then
    if [[ "${FONIA_OVERWRITE_GLOBAL:-0}" != "1" ]] && ! grep -q "fonia" "$target_path" 2>/dev/null; then
      cat >&2 <<EOF
Existing global command does not belong to fonia: $target_path
Skipping overwrite. To replace it:
  FONIA_OVERWRITE_GLOBAL=1 ./setup.sh
EOF
      return 0
    fi
    rm -f "$target_path"
  fi
  [[ -L "$target_path" ]] && rm -f "$target_path"

  cat > "$target_path" <<EOF
#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="$ROOT_DIR/.venv/bin/python"
if [[ -x "\$PYTHON_BIN" ]]; then
  exec "\$PYTHON_BIN" -m fonia "\$@"
fi

exec uv run --frozen --no-sync --project "$ROOT_DIR" python -m fonia "\$@"
EOF
  chmod +x "$target_path"
}

install_global_command "fonia"

# LaunchAgent to keep the warm MLX daemon ready at macOS login.
LAUNCH_AGENT_DIR="$HOME/Library/LaunchAgents"
LAUNCH_AGENT_PLIST="$LAUNCH_AGENT_DIR/io.fonia.daemon.plist"
mkdir -p "$LAUNCH_AGENT_DIR"
cat > "$LAUNCH_AGENT_PLIST" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key>
  <string>io.fonia.daemon</string>
  <key>ProgramArguments</key>
  <array>
    <string>$PYTHON_BIN</string>
    <string>-m</string>
    <string>fonia.daemon</string>
    <string>serve</string>
  </array>
  <key>EnvironmentVariables</key>
  <dict>
    <key>PATH</key>
    <string>/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin</string>
    <key>HF_HUB_DISABLE_PROGRESS_BARS</key>
    <string>1</string>
  </dict>
  <key>RunAtLoad</key>
  <true/>
  <key>StandardOutPath</key>
  <string>$RUNTIME_DIR/daemon.launchd.log</string>
  <key>StandardErrorPath</key>
  <string>$RUNTIME_DIR/daemon.launchd.log</string>
</dict>
</plist>
EOF

# Reload the LaunchAgent so launchd uses the updated plist and environment.
LAUNCH_DOMAIN="gui/$(id -u)"
if command -v launchctl >/dev/null 2>&1; then
  launchctl bootout "$LAUNCH_DOMAIN" "$LAUNCH_AGENT_PLIST" 2>/dev/null || true
  if launchctl bootstrap "$LAUNCH_DOMAIN" "$LAUNCH_AGENT_PLIST" 2>/dev/null; then
    for _ in 1 2 3 4 5 6 7 8 9 10; do
      if "$PYTHON_BIN" -m fonia.daemon status >/dev/null 2>&1; then
        break
      fi
      sleep 0.5
    done
  fi
fi

# Short-circuits if already ready; otherwise starts the daemon directly.
"$PYTHON_BIN" -m fonia.daemon start || true

cat <<'EOF'

Setup complete.

The default 8-bit model (mlx-community/cohere-transcribe-2.0-8bit, ~2.6 GB, Apache 2.0)
downloads automatically on first use with no login required.

Quick examples:
  fonia "Voice Memo.m4a"
  fonia live
  fonia models
  fonia daemon status
  fonia config set language en

LaunchAgent installed for login startup:
  ~/Library/LaunchAgents/io.fonia.daemon.plist
EOF

case ":${PATH:-}:" in
  *":$BIN_DIR:"*) ;;
  *)
    cat <<EOF

Note: $BIN_DIR is not in your current PATH.
Add this line to ~/.zshrc:
  export PATH="$BIN_DIR:\$PATH"
Then open a new terminal.
EOF
    ;;
esac
