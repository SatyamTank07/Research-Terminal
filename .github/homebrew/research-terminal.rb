cask "research-terminal" do
  version "VERSION"
  sha256 "SHA256"

  url "https://github.com/SatyamTank07/Research-Terminal/releases/download/v#{version}/research_terminal-#{version}-py3-none-any.whl"
  name "Research Terminal"
  desc "Equity research on SEC filings, on your own computer"
  homepage "https://github.com/SatyamTank07/Research-Terminal"

  depends_on formula: "uv"
  depends_on :macos
  # The package is a Python wheel. uv installs it with a Python of its own, all inside this cask's folder.
  container type: :naked

  installer script: {
    executable: "/usr/bin/env",
    args:       [
      "UV_TOOL_DIR=#{staged_path}/tools", "UV_TOOL_BIN_DIR=#{staged_path}/bin",
      "UV_PYTHON_INSTALL_DIR=#{staged_path}/python", "UV_PYTHON_PREFERENCE=only-managed", "UV_NO_CONFIG=1",
      "#{HOMEBREW_PREFIX}/bin/uv", "tool", "install", "--quiet", "--no-cache", "--python", "3.11", "--no-build",
      "#{staged_path}/research_terminal-#{version}-py3-none-any.whl"
    ],
  }
  binary "#{staged_path}/bin/research-terminal"

  zap trash: "~/.research-terminal"
end
