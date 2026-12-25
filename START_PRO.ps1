param(
    [ValidateRange(1024,65535)][int]$Port = 8766,
    [string]$Python = $env:DOH_SENTINEL_PYTHON
)
$ErrorActionPreference = 'Stop'
if (-not $Python) {
    foreach ($candidate in @('.venv\Scripts\python.exe', 'runtime\python38_portable\python.exe')) {
        $path = Join-Path $PSScriptRoot $candidate
        if (Test-Path -LiteralPath $path) { $Python = $path; break }
    }
}
if (-not $Python) { throw 'Install the Python 3.8 environment described in README.md.' }
Push-Location $PSScriptRoot
try {
    & $Python -B 'backend/server.py' --host 127.0.0.1 --port $Port
    if ($LASTEXITCODE -ne 0) { throw "Backend exited with code $LASTEXITCODE." }
} finally {
    Pop-Location
}
