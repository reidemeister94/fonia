# Copy to https://github.com/reidemeister94/homebrew-tap as Formula/fonia.rb
# Update url and sha256 on each tagged release:
#   curl -sL https://github.com/reidemeister94/fonia/archive/refs/tags/v0.2.1.tar.gz | shasum -a 256

class Fonia < Formula
  desc "Local multilingual speech-to-text CLI and warm daemon for Apple Silicon"
  homepage "https://github.com/reidemeister94/fonia"
  url "https://github.com/reidemeister94/fonia/archive/refs/tags/v0.2.1.tar.gz"
  sha256 "af7df49a441adb5545e1668339e67bbd883ed19242f23639b9771d32b3c677d6"
  license "MIT"

  depends_on :macos
  depends_on arch: :arm64
  depends_on "ffmpeg"
  depends_on "portaudio"
  depends_on "python@3.12"
  depends_on "uv"

  def install
    python = Formula["python@3.12"].opt_bin/"python3.12"
    uv = Formula["uv"].opt_bin/"uv"

    system uv, "venv", "--python", python, libexec
    system uv, "pip", "install",
           "--python", libexec/"bin/python",
           "--no-cache",
           buildpath
    bin.install_symlink libexec/"bin/fonia"
  end

  test do
    assert_match "fonia #{version}", shell_output("#{bin}/fonia --version")
    assert_match "cohere-transcribe-2.0-8bit", shell_output("#{bin}/fonia models")
  end
end
