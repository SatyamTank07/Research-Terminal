# Installs Research Terminal on Windows, or updates it, and opens it.
# Everything goes into .research-terminal in your user folder; only the command itself is put in .local\bin there.

function Install-ResearchTerminal {
    $ErrorActionPreference = 'Stop'
    $ProgressPreference = 'SilentlyContinue' # drawing the progress bar makes downloads many times slower
    [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12

    $repo = 'https://github.com/SatyamTank07/Research-Terminal'
    $uvVersion = '0.14.0'
    $uvSha256 = '4599e5fcab7f4eb1c1524c2ead0a95f825971b5d32015cdc22477193b4b7e27f'
    $folder = if ($env:RESEARCH_TERMINAL_HOME) { $env:RESEARCH_TERMINAL_HOME } else { Join-Path $env:USERPROFILE '.research-terminal' }
    $program = Join-Path $folder 'program'
    $commands = Join-Path $env:USERPROFILE '.local\bin'
    $uv = Join-Path $program 'uv\uv.exe'

    if (-not [Environment]::Is64BitOperatingSystem) { throw 'Research Terminal needs a 64-bit Windows.' }
    $portFile = Join-Path $folder 'running.port'
    if (Test-Path -LiteralPath $portFile) {
        $running = $false
        try {
            $port = [IO.File]::ReadAllText($portFile).Trim()
            $running = (Invoke-WebRequest -UseBasicParsing -TimeoutSec 5 "http://127.0.0.1:$port/health").StatusCode -eq 200
        } catch { $running = $false } # left by a start that crashed
        if ($running) { throw 'Research Terminal is running. Press Ctrl+C in its window, then run this line again.' }
    }

    # The package of the latest release. RESEARCH_TERMINAL_PACKAGE: another one, to try it before a release.
    $package = $env:RESEARCH_TERMINAL_PACKAGE
    if (-not $package) {
        try { $reply = (Invoke-WebRequest -UseBasicParsing "$repo/releases/latest").BaseResponse }
        catch { throw 'GitHub could not be reached. Check your internet connection.' }
        $page = if ($reply.ResponseUri) { $reply.ResponseUri } else { $reply.RequestMessage.RequestUri } # Windows PowerShell, PowerShell 7
        $tag = $page.Segments[-1]
        if (-not $tag.StartsWith('v')) { throw 'There is no release of Research Terminal yet.' }
        $package = "$repo/releases/download/$tag/research_terminal-$($tag.Substring(1))-py3-none-any.whl"
    }

    Write-Host 'Installing Research Terminal. This takes a minute or two...'
    [void][IO.Directory]::CreateDirectory($program)

    # uv brings the right Python along, so neither has to be on the computer. Both stay inside our folder.
    if (-not (Test-Path -LiteralPath $uv) -or (& $uv --version) -notlike "uv $uvVersion*") {
        $zip = Join-Path $program 'uv.zip'
        try { Invoke-WebRequest -UseBasicParsing "https://github.com/astral-sh/uv/releases/download/$uvVersion/uv-x86_64-pc-windows-msvc.zip" -OutFile $zip }
        catch { throw 'The installer could not be downloaded. Check your internet connection.' }
        $hash = [BitConverter]::ToString([Security.Cryptography.SHA256]::Create().ComputeHash([IO.File]::ReadAllBytes($zip))).Replace('-', '')
        if ($hash -ne $uvSha256) { throw 'The downloaded installer is not the expected file. Nothing was installed.' }
        $uvFolder = Split-Path $uv
        if (Test-Path -LiteralPath $uvFolder) { Remove-Item -LiteralPath $uvFolder -Recurse -Force }
        Add-Type -AssemblyName System.IO.Compression.FileSystem
        [IO.Compression.ZipFile]::ExtractToDirectory($zip, $uvFolder)
        Remove-Item -LiteralPath $zip
    }

    $settings = @{
        UV_TOOL_DIR = Join-Path $program 'tools'; UV_PYTHON_INSTALL_DIR = Join-Path $program 'python'
        UV_CACHE_DIR = Join-Path $program 'cache'; UV_TOOL_BIN_DIR = $commands
        UV_NO_CONFIG = '1'; UV_PYTHON_PREFERENCE = 'only-managed'
    }
    try {
        foreach ($name in $settings.Keys) { [Environment]::SetEnvironmentVariable($name, $settings[$name]) }
        # Not every package exists for ARM; Windows runs these on both
        & $uv tool install --quiet --python cpython-3.11-windows-x86_64-none --force --no-build $package
        if ($LASTEXITCODE -ne 0) { throw 'The installation did not finish. Run the line again; your chats and filings are safe.' }
        Remove-Item -LiteralPath $settings.UV_CACHE_DIR -Recurse -Force -ErrorAction SilentlyContinue
        if (($env:PATH -split ';') -notcontains $commands) {
            & $uv tool update-shell --quiet
            if ($LASTEXITCODE -ne 0) { Write-Host "Add $commands to your PATH to use the command." }
            $env:PATH = "$commands;$env:PATH"
        }
    } finally {
        foreach ($name in $settings.Keys) { [Environment]::SetEnvironmentVariable($name, $null) } # this window stays open
    }

    Write-Host 'Research Terminal is installed.'
    Write-Host 'From now on, type research-terminal in any new PowerShell window to open it.'
    if (-not $env:RESEARCH_TERMINAL_NO_START) { & (Join-Path $commands 'research-terminal.exe') }
}

# `exit` would close the person's window, so an error is only written. Last, so that half a download runs nothing.
try { Install-ResearchTerminal } catch { Write-Host "`n$($_.Exception.Message)" -ForegroundColor Red }
