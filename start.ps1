param(
    [string]$Python,
    [ValidateRange(1, 65535)]
    [int]$Port = 8000
)

$ErrorActionPreference = 'Stop'
if (-not $Python) {
    $candidates = @(
        (Join-Path $PSScriptRoot '.venv\Scripts\python.exe'),
        (Join-Path $PSScriptRoot '..\..\work\capstone-venv\Scripts\python.exe')
    )
    $Python = $candidates | Where-Object { Test-Path -LiteralPath $_ } | Select-Object -First 1
    if ($Python) { $Python = (Resolve-Path -LiteralPath $Python).Path }
    else { $Python = (Get-Command python -ErrorAction Stop).Source }
}

Push-Location -LiteralPath $PSScriptRoot
try {
    $env:PYTHONPATH = '.'
    $env:PYTHONUTF8 = '1'
    & $Python -c 'import fastapi, uvicorn, chromadb, sklearn, joblib'
    if ($LASTEXITCODE -ne 0) { throw 'Install the project dependencies from requirements.txt before launching.' }
    if (!(Test-Path -LiteralPath 'chroma_store/chroma.sqlite3') -or !(Test-Path -LiteralPath 'models/support_settings.json')) {
        & $Python scripts/partD_build_index.py
        if ($LASTEXITCODE -ne 0) { throw 'The support index could not be rebuilt.' }
        & $Python scripts/partD_evaluate.py
        if ($LASTEXITCODE -ne 0) { throw 'The support assistant could not be configured.' }
    }
    Write-Host "Open http://127.0.0.1:$Port/ in your browser."
    & $Python -m uvicorn app.main:app --host 127.0.0.1 --port $Port
    if ($LASTEXITCODE -ne 0) { throw "The server failed to start on port $Port." }
}
finally {
    Pop-Location
}
