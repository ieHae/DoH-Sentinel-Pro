param(
    [ValidateSet("quick", "full")][string]$Mode = "full",
    [string]$DataDir = (Join-Path $PSScriptRoot "..\CSVs\CSVs\Total_CSVs"),
    [string]$OutputDir = (Join-Path $PSScriptRoot "output\phase6_l2_tuning"),
    [string]$BaselineResultsDir = (Join-Path $PSScriptRoot "output\final_reconstruction\experiment_results"),
    [string]$BaselineL1Root = (Join-Path $PSScriptRoot "output\phase5\layer1_tf241"),
    [string]$BaselineL2Root = (Join-Path $PSScriptRoot "output\phase5\paper_test_only_tf241"),
    [string]$Models = "fcn,lstm,gru,deeprnn",
    [int]$Trials = 0,
    [int]$Epochs = 0
)
$python = Join-Path $PSScriptRoot "output\phase4\environment\python38_portable\python.exe"
if (-not (Test-Path -LiteralPath $python)) { throw "Pinned Python 3.8 / TensorFlow 2.4.1 environment not found: $python" }
$arguments = @((Join-Path $PSScriptRoot "phase6_tune_l2.py"), "--mode", $Mode,
    "--data-dir", $DataDir, "--output-dir", $OutputDir, "--models", $Models,
    "--baseline-l2-root", $BaselineL2Root)
if ($Trials -gt 0) { $arguments += @("--trials", "$Trials") }
if ($Epochs -gt 0) { $arguments += @("--epochs", "$Epochs") }
& $python @arguments
if ($LASTEXITCODE -ne 0) { throw "Phase-6 Layer-2 tuning failed with exit code $LASTEXITCODE" }
$publicationDir = Join-Path $OutputDir "publication_reconstruction"
$finalizeArgs = @((Join-Path $PSScriptRoot "phase6_finalize.py"), "--phase6-dir", $OutputDir,
    "--output-dir", $publicationDir, "--baseline-results-dir", $BaselineResultsDir,
    "--baseline-l1-root", $BaselineL1Root, "--baseline-l2-root", $BaselineL2Root)
& $python @finalizeArgs
if ($LASTEXITCODE -ne 0) { throw "Phase-6 report generation failed with exit code $LASTEXITCODE" }
$pngArgs = @("-NoProfile", "-ExecutionPolicy", "Bypass", "-File", (Join-Path $PSScriptRoot "phase6_render_png.ps1"), "-OutputDir", $publicationDir)
& powershell @pngArgs
if ($LASTEXITCODE -ne 0) { throw "Phase-6 PNG rendering failed with exit code $LASTEXITCODE" }
$verifyArgs = @((Join-Path $PSScriptRoot "verify_phase6.py"), "--phase6-dir", $OutputDir,
    "--baseline-l2-root", $BaselineL2Root)
& $python @verifyArgs
if ($LASTEXITCODE -ne 0) { throw "Phase-6 verification failed with exit code $LASTEXITCODE" }
