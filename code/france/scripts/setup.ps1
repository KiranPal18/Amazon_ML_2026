param([string]$Python = "")
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot -Parent)
if (!(Test-Path -LiteralPath '.venv/Scripts/python.exe')) {
    if (!$Python) {
        $bundlePython = Join-Path $env:USERPROFILE '.cache/codex-runtimes/codex-primary-runtime/dependencies/python/python.exe'
        if (Test-Path -LiteralPath $bundlePython) { $Python = $bundlePython }
        else { throw 'Pass -Python with the path to a Python 3.12 executable.' }
    }
    & $Python -m venv .venv
    if ($LASTEXITCODE -ne 0) { throw 'Virtual environment creation failed.' }
}
& ./.venv/Scripts/python.exe -m pip install -r requirements.txt
if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed.' }
& ./.venv/Scripts/python.exe -m src.doctor
if ($LASTEXITCODE -ne 0) { throw 'Environment check failed.' }
