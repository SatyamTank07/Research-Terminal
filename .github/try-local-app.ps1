# Does on Windows what try-local-app.sh does on Mac and Linux, in a user folder with a space and an accent in its name.
# Then it ends the app the hard way, as a crash would, and starts it again on the same database.
$ErrorActionPreference = 'Stop'
$env:RESEARCH_TERMINAL_HOME = Join-Path $env:USERPROFILE ('Ren' + [char]0xE9 + ' Test\.research-terminal')
[void][IO.Directory]::CreateDirectory($env:RESEARCH_TERMINAL_HOME)
[IO.File]::WriteAllText("$env:RESEARCH_TERMINAL_HOME\vercel-key", "vck_made_up_for_this_test`n")
$portFile = "$env:RESEARCH_TERMINAL_HOME\running.port"

foreach ($try in 1, 2) {
    $app = Start-Process "$env:USERPROFILE\.local\bin\research-terminal.exe" '--no-browser' -PassThru -NoNewWindow -RedirectStandardOutput app.out -RedirectStandardError app.err
    try {
        for ($i = 0; -not (Test-Path -LiteralPath $portFile); $i++) {
            if ($i -ge 120 -or $app.HasExited) { throw 'The app did not start.' }
            Start-Sleep 1
        }
        $address = 'http://localhost:' + [IO.File]::ReadAllText($portFile)
        $page = (Invoke-WebRequest -UseBasicParsing "$address/").Content
        if ($page -notmatch '<div id="root">') { throw 'The page is missing.' }
        $script = [regex]::Match($page, '/assets/[^"]+\.js').Value
        if ((Invoke-WebRequest -UseBasicParsing "$address$script").Headers['Content-Type'] -notmatch 'javascript') { throw 'The page script has the wrong type.' }
        if ((Invoke-RestMethod "$address/health").database.status -ne 'connected') { throw 'The database does not answer.' }
        if ((Invoke-RestMethod "$address/local/account").exists -ne $false) { throw 'There should be no account yet.' }
        Write-Host "Start ${try}: the local app works."
    } finally {
        taskkill /F /T /PID $app.Id | Out-Null
        Get-Content app.out, app.err
        Get-Content "$env:RESEARCH_TERMINAL_HOME\app.log", "$env:RESEARCH_TERMINAL_HOME\database\log" -Tail 15 -ErrorAction SilentlyContinue
    }
    Start-Sleep 2
    Remove-Item -LiteralPath $portFile -ErrorAction SilentlyContinue
}
