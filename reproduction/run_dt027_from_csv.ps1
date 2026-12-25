param(
    [ValidateSet("quick", "full")][string]$Mode = "quick",
    [string]$DataDir = (Join-Path $PSScriptRoot "..\CSVs\CSVs\Total_CSVs"),
    [string]$BaselineOutputDir = "",
    [string]$Phase6OutputDir = ""
)

if (-not $BaselineOutputDir) {
    $runTag = Get-Date -Format "yyyyMMdd_HHmmss"
    $BaselineOutputDir = Join-Path $PSScriptRoot "output\csv_retraining\baseline_${Mode}_$runTag"
}
if (-not $Phase6OutputDir) {
    if (-not $runTag) { $runTag = Get-Date -Format "yyyyMMdd_HHmmss" }
    $Phase6OutputDir = Join-Path $PSScriptRoot "output\csv_retraining\phase6_${Mode}_$runTag"
}
$baselineL1 = Join-Path $BaselineOutputDir "models\layer1"
$baselineL2 = Join-Path $BaselineOutputDir "models\layer2"
$python = Join-Path $PSScriptRoot "output\phase4\environment\python38_portable\python.exe"
if (-not (Test-Path -LiteralPath $python)) { throw "Pinned Python 3.8 / TensorFlow 2.4.1 environment not found: $python" }
if ($Mode -eq "quick") {
    $seeds = "1"
    $epochs = 3
    $phase6Mode = "quick"
} else {
    $seeds = "1,2,3,4,5"
    $epochs = 100
    $phase6Mode = "full"
}

$common = @("--data-dir", $DataDir, "--models", "fcn,lstm,bilstm,gru,deeprnn", "--seeds", $seeds, "--epochs", "$epochs")
$l1Args = $common + @("--output-dir", $baselineL1)
& $python (Join-Path $PSScriptRoot "phase5_l1_runner.py") @l1Args
if ($LASTEXITCODE -ne 0) { throw "Fresh CSV Layer-1 training failed with exit code $LASTEXITCODE" }
$l2Args = $common + @("--layer1-runs", $baselineL1, "--output-dir", $baselineL2,
    "--separate-validation", "--oversample-train-to-target")
& $python (Join-Path $PSScriptRoot "paper_test_only_resplit.py") @l2Args
if ($LASTEXITCODE -ne 0) { throw "Fresh CSV Layer-2 baseline training failed with exit code $LASTEXITCODE" }

& (Join-Path $PSScriptRoot "run_full_pipeline.ps1") -DataDir $DataDir -OutputDir $BaselineOutputDir `
    -Models "fcn,lstm,bilstm,gru,deeprnn" -Seeds $seeds -Epochs $epochs `
    -Layer1Runs $baselineL1 -Layer2Runs $baselineL2
if ($LASTEXITCODE -ne 0) { throw "Fresh CSV baseline report generation failed with exit code $LASTEXITCODE" }

& (Join-Path $PSScriptRoot "run_phase6_l2.ps1") -Mode $phase6Mode -DataDir $DataDir `
    -OutputDir $Phase6OutputDir -BaselineResultsDir $BaselineOutputDir `
    -BaselineL1Root $baselineL1 -BaselineL2Root $baselineL2 -Models "fcn,lstm,gru,deeprnn"
if ($LASTEXITCODE -ne 0) { throw "CSV-to-Phase-6 pipeline failed with exit code $LASTEXITCODE" }

Write-Output "CSV-to-retrained-publication pipeline complete: $Phase6OutputDir"
