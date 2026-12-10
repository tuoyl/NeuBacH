# Opens the shared connection to the HXMT server that the scripts of this directory use (socket /tmp/neubach-ihep in
# WSL) and stays in the foreground to watch it. Run it in a PowerShell window and leave the window open (minimised):
#     powershell -ExecutionPolicy Bypass -File scripts\server\connect.ps1
# It asks for the password once; nothing is stored. The connection itself runs in the background of WSL without a
# remote shell (so an idle shell cannot end it) and sends a keep-alive every 30 s; the loop below keeps WSL running
# and says when the connection is gone. It cannot log in again by itself: that needs the password.
# The account and the login host are not in the repository: scripts/server/local.env (ignored by git) holds
# NEUBACH_SERVER_ACCOUNT=... and NEUBACH_SERVER_HOST=... ; the environment variables of the same names win.
$cfg = @{}
$envFile = Join-Path $PSScriptRoot "local.env"
if (Test-Path $envFile) { Get-Content $envFile | ForEach-Object { if ($_ -match "^\s*([A-Z_]+)=(.*)$") { $cfg[$Matches[1]] = $Matches[2].Trim() } } }
foreach ($k in "NEUBACH_SERVER_ACCOUNT", "NEUBACH_SERVER_HOST") { $v = [Environment]::GetEnvironmentVariable($k); if ($v) { $cfg[$k] = $v } }
if (-not $cfg["NEUBACH_SERVER_ACCOUNT"] -or -not $cfg["NEUBACH_SERVER_HOST"]) { Write-Host "Set NEUBACH_SERVER_ACCOUNT and NEUBACH_SERVER_HOST in scripts\server\local.env"; exit 2 }
$server = "$($cfg["NEUBACH_SERVER_ACCOUNT"])@$($cfg["NEUBACH_SERVER_HOST"])"
$sock = "/tmp/neubach-ihep"
wsl -d Ubuntu ssh -S $sock -O check $server 2>$null
if ($LASTEXITCODE -ne 0) {
    wsl -d Ubuntu ssh -fN -M -S $sock -o ControlPersist=yes -o ServerAliveInterval=30 -o ServerAliveCountMax=20 -o TCPKeepAlive=yes $server
}
wsl -d Ubuntu bash -c "while ssh -S $sock -O check $server 2>/dev/null; do sleep 60; done; echo; echo connection lost at; date"
Write-Host "The connection to the server is closed. Run this script again to open it."
