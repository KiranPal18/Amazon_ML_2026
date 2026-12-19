param([int]$Workers = 12)
$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)
$taskPython = Join-Path (Get-Location) '.venv\Scripts\python.exe'
$taskExisting = @(Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match '-m\s+src\.predict(?:\s|$)' })
if ($taskExisting.Count -gt 0) { throw 'A prediction process is still running. Press Ctrl+C in its terminal and wait for the prompt before retrying this script.' }
# One BLAS/OpenMP thread per process avoids oversubscribing the CPU.
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:NUMEXPR_NUM_THREADS = '1'
Write-Host 'Resume: saved model, completed checkpoints, deadline filtering, automatic TSV validation.'
Write-Host "Workers: $Workers. Keep this PowerShell window open. Codex and VS Code can be closed."
& $taskPython -u -m src.finish_run --workers $Workers --deadline-fast --cache-records 10000 2>&1 | Tee-Object -FilePath 'artifacts/runtime/deadline-live.log' -Append
if ($LASTEXITCODE -ne 0) { throw "Run stopped with exit code $LASTEXITCODE. Completed checkpoints are preserved." }
