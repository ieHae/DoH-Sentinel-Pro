param(
    [string]$DataDir = (Join-Path $PSScriptRoot '..\data\Total_CSVs'),
    [string]$Models = 'fcn,lstm,bilstm,gru,deeprnn',
    [int]$Epochs = 25,
    [int]$RefitEpochs = 100,
    [int]$Patience = 5,
    [int]$RefitPatience = 12,
    [switch]$SkipExperiments
)

$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
$python = Join-Path $root 'output\phase4\environment\python38_portable\python.exe'
$acceptance = Join-Path $root 'output\active_reconstruction\ACCEPTANCE.json'
if (-not (Test-Path -LiteralPath $python)) { throw "Pinned Python runtime not found: $python" }
foreach ($file in @('l1-doh.csv','l1-nondoh.csv','l2-benign.csv','l2-malicious.csv')) {
    if (-not (Test-Path -LiteralPath (Join-Path $DataDir $file))) { throw "Required CSV missing: $(Join-Path $DataDir $file)" }
}

if (-not $SkipExperiments) {
    & $python (Join-Path $root 'active_reconstruction.py') --data-dir $DataDir --models $Models --epochs $Epochs --patience $Patience
    if ($LASTEXITCODE -ne 0) { throw "Active candidate experiments failed with exit code $LASTEXITCODE" }
    & $python (Join-Path $root 'active_refit_selected.py') --data-dir $DataDir --epochs $RefitEpochs --patience $RefitPatience
    if ($LASTEXITCODE -ne 0) { throw "Validation-selected refit failed with exit code $LASTEXITCODE" }
}

& $python (Join-Path $root 'verify_active_reconstruction.py') --data-dir $DataDir
if ($LASTEXITCODE -ne 0) { throw "Active reconstruction acceptance checks failed with exit code $LASTEXITCODE" }
& $python (Join-Path $root 'package_best_reconstruction.py')
if ($LASTEXITCODE -ne 0) { throw "BEST_RECONSTRUCTION packaging failed with exit code $LASTEXITCODE" }
$renderArgs = @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File',
    (Join-Path $root 'phase6_render_png.ps1'),
    '-OutputDir', (Join-Path $root 'output\BEST_RECONSTRUCTION\active_figures'))
New-Item -ItemType Directory -Path (Join-Path $root 'output\BEST_RECONSTRUCTION\active_figures\figures') -Force | Out-Null
& powershell.exe @renderArgs
if ($LASTEXITCODE -ne 0) { throw "Active figure PNG rendering failed with exit code $LASTEXITCODE" }
& $python (Join-Path $root 'refresh_best_manifest.py')
if ($LASTEXITCODE -ne 0) { throw "BEST_RECONSTRUCTION structural/file-hash acceptance failed with exit code $LASTEXITCODE" }
Write-Host "Best reconstruction package: $(Join-Path $root 'output\BEST_RECONSTRUCTION')"
