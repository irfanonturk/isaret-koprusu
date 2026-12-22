param()
$ErrorActionPreference = 'Stop'
$tidProjectRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$tidPython = Join-Path $tidProjectRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $tidPython)) {
    throw 'Proje sanal ortamı bulunamadı. README.md kurulum adımlarını izleyin.'
}
Push-Location -LiteralPath $tidProjectRoot
try {
    $tidTargets = @('src', 'tests', 'tid', 'tools', 'app.py', 'pipeline.py')
    & $tidPython -m ruff check @tidTargets
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    & $tidPython -m ruff format --check @tidTargets
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    & $tidPython -m unittest discover -s tests -v
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    & $tidPython -m pip check
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    Push-Location -LiteralPath (Join-Path $tidProjectRoot 'frontend')
    try {
        & npm.cmd run check
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
        & npm.cmd run build
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    } finally {
        Pop-Location
    }
} finally {
    Pop-Location
}
