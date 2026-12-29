$ErrorActionPreference = 'Stop'
$root = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$dest = Join-Path $root 'models'
if (Test-Path -LiteralPath $dest) {
    if ((Get-Item -LiteralPath $dest).Attributes -band [IO.FileAttributes]::ReparsePoint) { throw 'Model directory cannot be a symlink.' }
} else { New-Item -ItemType Directory -Path $dest | Out-Null }
$pins = Get-Content -LiteralPath (Join-Path $root 'docs/model-pins.json') -Raw | ConvertFrom-Json
if ($pins.Count -ne 12) { throw 'Unexpected model manifest.' }
foreach ($p in $pins) {
    if ($p.repo -ne 'openai/whisper-tiny' -or $p.revision -ne '169d4a4341b33bc18d8881c4b69c2e104e1cc0af' -or $p.file -notmatch '^[A-Za-z0-9_.-]+$' -or $p.file -in @('.','..') -or $p.sha256 -notmatch '^[0-9a-f]{64}$') { throw 'Invalid manifest entry.' }
    $url = "https://huggingface.co/openai/whisper-tiny/resolve/169d4a4341b33bc18d8881c4b69c2e104e1cc0af/$($p.file)"
    if ($url -ne $p.source) { throw 'Untrusted URL.' }
    $file = Join-Path $dest $p.file
    if (Test-Path -LiteralPath $file) {
        if ((Get-Item -LiteralPath $file).Attributes -band [IO.FileAttributes]::ReparsePoint) { throw 'Model file cannot be a symlink.' }
        if ((Get-Item -LiteralPath $file).Length -eq $p.bytes -and (Get-FileHash -LiteralPath $file).Hash -eq $p.sha256) { Write-Host "Verified $($p.file)"; continue }
        throw "Existing file does not match: $($p.file). Preserve or move it manually before retrying."
    }
    $tmp = $file + '.download-' + [guid]::NewGuid().ToString('N')
    Invoke-WebRequest -Uri $url -OutFile $tmp
    if ((Get-Item -LiteralPath $tmp).Length -ne $p.bytes -or (Get-FileHash -LiteralPath $tmp).Hash -ne $p.sha256) { throw "Hash or length mismatch: $($p.file)" }
    Move-Item -LiteralPath $tmp -Destination $file
    Write-Host "Verified $($p.file)"
}
