##
# Homebrew formula for LMD.
#
# Install via a tap:
#   brew tap agoodkind/tap
#   brew install lmd
#
# This formula is template ready. Replace the `url` and `sha256` lines
# with a tagged release tarball hash before shipping to users. Until
# that first tag, run `brew install --HEAD lmd` which builds straight
# from `main`.
##
class Lmd < Formula
  desc "Local video inference and NVIDIA embeddings on Apple silicon"
  homepage "https://github.com/agoodkind/lmd"
  license "MIT"

  # Stable release. Replace with an annotated tag when cutting the
  # first public version.
  url "https://github.com/agoodkind/lmd/archive/refs/tags/v0.1.0.tar.gz"
  sha256 "REPLACE_WITH_RELEASE_TARBALL_SHA256"
  version "0.1.0"

  head "https://github.com/agoodkind/lmd.git", branch: "main"

  depends_on xcode: ["15.0", :build]
  depends_on macos: :tahoe

  def install
    system "make", "build", "CONFIG=Release"
    build_dir = "Products/Build/Release"
    bin.install "#{build_dir}/lmd", "#{build_dir}/lmd-serve", "#{build_dir}/lmd-model-host"
    bin.install "#{build_dir}/default.metallib", "#{build_dir}/mlx-swift_Cmlx.bundle"

    # LaunchAgent template. Users copy it into
    # ~/Library/LaunchAgents/ and bootstrap manually. Homebrew does
    # not install into that path on its own.
    (share/"lmd").install "deploy/io.goodkind.lmd.serve.plist.example"
  end

  def caveats
    <<~EOS
      To run the broker as a LaunchAgent:
        sed "s|{{LMD_SERVE_PATH}}|#{opt_bin}/lmd-serve|g" \\
          #{opt_share}/lmd/io.goodkind.lmd.serve.plist.example \\
          > ~/Library/LaunchAgents/io.goodkind.lmd.serve.plist
        launchctl bootstrap gui/$(id -u) \\
          ~/Library/LaunchAgents/io.goodkind.lmd.serve.plist

      Tail unified logs:
        log stream --subsystem io.goodkind.lmd --info

      Run lmd status to inspect loaded models.
    EOS
  end

  test do
    # Minimum viable sanity: the binary starts, prints help, exits 0.
    assert_match "lmd", shell_output("#{bin}/lmd --help")
  end
end
