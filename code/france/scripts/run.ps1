param(
    [Parameter(Mandatory=$true)]
    [ValidateSet('Pilot','Train','Predict','Submit')]
    [string]$Stage,
    [int]$Workers = 1,
    [switch]$OrganizerValidator
)
$ErrorActionPreference = 'Stop'
Set-Location (Split-Path $PSScriptRoot -Parent)
$taskPython = Join-Path (Get-Location) '.venv/Scripts/python.exe'
if (!(Test-Path -LiteralPath $taskPython)) { throw 'Run scripts/setup.ps1 first.' }
function Run-Python {
    param([string[]]$Arguments)
    Write-Host ('Running: python ' + ($Arguments -join ' '))
    & $taskPython @Arguments
    if ($LASTEXITCODE -ne 0) { throw ('Stage failed: ' + ($Arguments -join ' ')) }
}
if ($Stage -in @('Pilot','Train')) {
    if (!(Test-Path -LiteralPath 'reports/eda/labeled_sample.json')) {
        Run-Python -Arguments @('-u','-m','src.eda','--sample','4000')
        Run-Python -Arguments @('-u','-m','src.sample_analysis')
    }
    if (!(Test-Path -LiteralPath 'artifacts/aliases.json')) {
        Run-Python -Arguments @('-u','-m','src.learn_aliases')
    }
    Run-Python -Arguments @('-u','-m','src.index','--split','train','--index','artifacts/train.sqlite','--aliases','artifacts/aliases.json')
    if ($Stage -eq 'Pilot') {
        Run-Python -Arguments @('-u','-m','src.prepare','--sample','2000','--workers',"$Workers",'--out','artifacts/pilot_pairs')
        if (!(Test-Path -LiteralPath 'artifacts/pilot_model/bundle.json')) {
            Run-Python -Arguments @('-u','-m','src.train','--pairs','artifacts/pilot_pairs','--out','artifacts/pilot_model','--seeds','42','--iterations','1000','--max-fit-pairs','100000','--ablate')
        }
        Run-Python -Arguments @('-u','-m','src.diagnose','--pairs','artifacts/pilot_pairs','--out','reports/pilot_diagnostics')
    } else {
        Run-Python -Arguments @('-u','-m','src.prepare','--sample','12000','--workers',"$Workers",'--out','artifacts/pairs')
        if (!(Test-Path -LiteralPath 'artifacts/model/bundle.json')) {
            Run-Python -Arguments @('-u','-m','src.train','--ablate')
        }
        Run-Python -Arguments @('-u','-m','src.diagnose')
    }
}
if ($Stage -eq 'Predict') {
    Run-Python -Arguments @('-u','-m','src.index','--split','test','--index','artifacts/test.sqlite','--aliases','artifacts/aliases.json')
    Run-Python -Arguments @('-u','-m','src.speed_cache','--index','artifacts/test.sqlite','--compact','--countries')
    Run-Python -Arguments @('-u','-m','src.predict','--workers',"$Workers",'--batch-size','128')
}
if ($Stage -eq 'Submit') {
    Run-Python -Arguments @('-u','-m','src.submit')
    # src.submit checks every ID and row with bounded memory. The supplied
    # validator materializes the entire candidate mapping and can exceed 8 GB.
    if ($OrganizerValidator) {
        Run-Python -Arguments @('dataset/student_resource/utils/validate_submission.py','--matching','output/matching_results.tsv','--candidate','output/candidate_pairs.tsv','--test-dir','dataset/student_resource/dataset/test')
    }
}
