param(
    [int]$Epochs = 80,
    [int]$Patience = 9
)
$ErrorActionPreference = 'Stop'
$root = $PSScriptRoot
$python = Join-Path $root 'output\phase4\environment\python38_portable\python.exe'
if (-not (Test-Path -LiteralPath $python)) { throw "Pinned Python 3.8 / TensorFlow 2.4.1 environment missing: $python" }
$branch = Join-Path $root 'output\final_audit_branch'
$experiment = Join-Path $branch 'phase6_final_five_seed'
$bilstmSelection = Join-Path $branch 'phase6_bilstm_selection'
$publication = Join-Path $branch 'phase6_publication'
$final = Join-Path $branch 'FINAL'
$data = Join-Path $root '..\CSVs\CSVs\Total_CSVs'

& $python (Join-Path $branch 'protocol_feasibility_audit.py')
if ($LASTEXITCODE -ne 0) { throw 'Protocol count/ID audit failed.' }
& $python (Join-Path $branch 'audit_validation_orders.py')
if ($LASTEXITCODE -ne 0) { throw 'Phase-5 validation-order audit failed.' }

$bilstmManifest = Join-Path $bilstmSelection 'run_manifest.json'
if (-not (Test-Path -LiteralPath $bilstmManifest)) {
    & (Join-Path $root 'run_phase6_l2.ps1') -Mode full -Models bilstm -OutputDir $bilstmSelection `
        -DataDir $data -BaselineL1Root (Join-Path $root 'output\phase5\layer1_tf241') `
        -BaselineL2Root (Join-Path $root 'output\phase5\paper_test_only_tf241') `
        -BaselineResultsDir (Join-Path $root 'output\final_reconstruction\experiment_results')
    if ($LASTEXITCODE -ne 0) { throw 'BiLSTM validation search failed.' }
}

& $python (Join-Path $root 'phase6_repeat_selected.py') --data-dir $data `
    --baseline-l2-root (Join-Path $root 'output\phase5\paper_test_only_tf241') `
    --output-dir $experiment --epochs $Epochs --patience $Patience
if ($LASTEXITCODE -ne 0) { throw 'Five-seed Phase-6 confirmation failed.' }
Copy-Item -LiteralPath (Join-Path $root 'output\phase6_l2_tuning\tables\paper_metric_definition_audit.csv') `
    -Destination (Join-Path $experiment 'tables\paper_metric_definition_audit.csv') -Force

& $python (Join-Path $root 'phase6_finalize.py') --phase6-dir $experiment --output-dir $publication `
    --baseline-results-dir (Join-Path $root 'output\final_reconstruction\experiment_results') `
    --baseline-l1-root (Join-Path $root 'output\phase5\layer1_tf241') `
    --baseline-l2-root (Join-Path $root 'output\phase5\paper_test_only_tf241')
if ($LASTEXITCODE -ne 0) { throw 'Final paper-shaped tables/figures generation failed.' }

& (Join-Path $root 'phase6_render_png.ps1') -OutputDir $publication
if ($LASTEXITCODE -ne 0) { throw 'Figure PNG rendering failed.' }
& $python (Join-Path $branch 'build_final_package.py') --publication-dir $publication --final-dir $final
if ($LASTEXITCODE -ne 0) { throw 'FINAL package assembly failed.' }
& $python (Join-Path $root 'verify_final_completion.py') --experiment-dir $experiment --final-dir $final `
    --data-dir $data --baseline-l2-root (Join-Path $root 'output\phase5\paper_test_only_tf241')
if ($LASTEXITCODE -ne 0) { throw 'Final completion acceptance audit failed.' }
Write-Output "DT027 final technical package ready: $final\index.html"
