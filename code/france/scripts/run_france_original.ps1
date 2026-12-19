param([int]$Workers = 1)
$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)
$taskPython = Join-Path (Get-Location) '.venv\Scripts\python.exe'
if (!(Test-Path -LiteralPath $taskPython)) { throw 'Run scripts/setup.ps1 first.' }

# Reuse the existing test index and trained full model. This path deliberately
# omits --deadline-fast and asks inference to process France alone.
& $taskPython -u -m src.index --split test --index artifacts/test.sqlite --aliases artifacts/aliases.json
if ($LASTEXITCODE -ne 0) { throw 'Test index check failed.' }
& $taskPython -u -m src.predict --country france --workers $Workers
if ($LASTEXITCODE -ne 0) { throw 'France inference failed or paused; completed batches are preserved.' }
& $taskPython -u -m src.export_country --country france --out output/france_only_original
if ($LASTEXITCODE -ne 0) { throw 'France export/validation failed; inspect its error before retrying.' }
