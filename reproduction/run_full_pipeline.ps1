param(
    [string]$DataDir = (Join-Path $PSScriptRoot "..\CSVs\CSVs\Total_CSVs"),
    [string]$OutputDir = (Join-Path $PSScriptRoot "output\final_reconstruction\experiment_results"),
    [string]$Models = "fcn,lstm,bilstm,gru,deeprnn",
    [string]$Seeds = "1,2,3,4,5",
    [int]$Epochs = 100,
    [string]$Layer1Runs = "",
    [string]$Layer2Runs = "",
    [switch]$SkipMissingTraining
)

$python = Join-Path $PSScriptRoot "output\phase4\environment\python38_portable\python.exe"
if (-not (Test-Path -LiteralPath $python)) {
    throw "Pinned Python 3.8 / TensorFlow 2.4.1 environment not found: $python"
}
$arguments = @(
    (Join-Path $PSScriptRoot "run_full_pipeline.py"),
    "--data-dir", $DataDir,
    "--output-dir", $OutputDir,
    "--models", $Models,
    "--seeds", $Seeds,
    "--epochs", "$Epochs"
)
if ($SkipMissingTraining) { $arguments += "--skip-missing-training" }
if ($Layer1Runs -or $Layer2Runs) {
    if (-not ($Layer1Runs -and $Layer2Runs)) { throw "Supply both -Layer1Runs and -Layer2Runs." }
    $arguments += @("--layer1-runs", $Layer1Runs, "--layer2-runs", $Layer2Runs)
}
& $python @arguments
if ($LASTEXITCODE -ne 0) { throw "DT027 experiment pipeline failed with exit code $LASTEXITCODE" }
