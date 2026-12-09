<#
  Removes leftovers from earlier copy/extract steps. Shows the list first and asks before deleting.
  NEVER touches .git, .env or .venv.
      .\scripts\cleanup.ps1          # list, then ask
      .\scripts\cleanup.ps1 -Yes     # delete without asking
#>
param([switch]$Yes)
Set-Location (Split-Path -Parent $PSScriptRoot)
$targets = @()

# A nested copy of the project (grounded-assistant\grounded-assistant) left by extracting a ZIP twice.
$nested = Join-Path (Get-Location) "grounded-assistant"
if (Test-Path $nested) {
    if ((Test-Path "$nested\.git") -or (Test-Path "$nested\.env")) {
        Write-Host "SKIPPED nested folder: it contains .git or .env. Inspect it yourself: $nested" -ForegroundColor Yellow
    } else { $targets += $nested }
}
# Task 03 files that no longer belong in this project, and generated bundles.
foreach ($relative in "src\rag_pipeline.py", "tests\test_rag_pipeline.py", "documents\sample.txt", "verification_bundle.zip") {
    if (Test-Path $relative) { $targets += (Resolve-Path $relative).Path }
}
# Python cache folders (outside .venv).
Get-ChildItem -Recurse -Directory -Filter "__pycache__" -ErrorAction SilentlyContinue |
    Where-Object { $_.FullName -notmatch "\\\.venv\\" -and $_.FullName -notmatch "\\\.git\\" } |
    ForEach-Object { $targets += $_.FullName }

if ($targets.Count -eq 0) { Write-Host "Nothing to clean."; exit 0 }
Write-Host "These will be deleted:"
$targets | ForEach-Object { Write-Host "  $_" }
if (-not $Yes) {
    $answer = Read-Host "Delete them? (y/N)"
    if ($answer -ne "y") { Write-Host "Nothing deleted."; exit 0 }
}
foreach ($target in $targets) { Remove-Item $target -Recurse -Force -ErrorAction SilentlyContinue }
Write-Host "Done."
