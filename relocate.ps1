param([Parameter(Mandatory=$true)][string]$Destination)
$ErrorActionPreference = 'Stop'
$source = (Get-Location).Path
$dest = [IO.Path]::GetFullPath($Destination)
if (Test-Path -LiteralPath $dest) { throw "Destination already exists. No files overwritten: $dest" }
if ($dest.StartsWith($source + '\', [StringComparison]::OrdinalIgnoreCase)) { throw "Choose a separate destination." }
Get-Command git,uv -ErrorAction Stop | Out-Null
$changes = git status --porcelain
if ($LASTEXITCODE -or $changes) { throw "Commit or review source changes before relocating." }
$manifest = Get-Content -LiteralPath model-checksums.json -Raw | ConvertFrom-Json
foreach ($item in $manifest.PSObject.Properties) {
    $file = [IO.Path]::GetFullPath((Join-Path $source $item.Name))
    if (!$file.StartsWith($source + '\', [StringComparison]::OrdinalIgnoreCase) -or $item.Name -notmatch '^(models/default/|dhwaj-weights/tts/)[A-Za-z0-9_./-]+$' -or $item.Name.Contains('..')) { throw "Invalid asset path" }
    if ((Get-FileHash -LiteralPath $file).Hash -ne $item.Value) { throw "Source model mismatch: $file" }
}
git clone --no-local -- "$source" "$dest"
if ($LASTEXITCODE) { throw "Local Git clone failed." }
git -C "$dest" remote remove origin
if ($LASTEXITCODE) { throw "Could not detach local origin." }
foreach ($item in $manifest.PSObject.Properties) {
    $to = Join-Path $dest $item.Name
    [IO.Directory]::CreateDirectory([IO.Path]::GetDirectoryName($to)) | Out-Null
    [IO.File]::Copy((Join-Path $source $item.Name), $to, $false)
}
Set-Location -LiteralPath $dest
$env:DHWAJ_MODELS = Join-Path $dest 'models\default'
$env:TTS_HOME = Join-Path $dest 'dhwaj-weights'
& .\Setup-Studio.cmd
if ($LASTEXITCODE) { throw "Setup incomplete. Run Setup-Studio.cmd in $dest to retry." }
& .\.venv\Scripts\python.exe -B setup_models.py
if ($LASTEXITCODE) { throw "Destination model verification failed." }
$changes = git status --porcelain
if ($LASTEXITCODE -or $changes) { throw "Review destination Git status: $changes" }
Write-Output "Verified local models, dependencies and clean Git status."
