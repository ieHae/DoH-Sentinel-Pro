$ErrorActionPreference = 'Stop'
$base = if ($env:DOH_SENTINEL_URL) { $env:DOH_SENTINEL_URL.TrimEnd('/') } else { 'http://127.0.0.1:8766' }
$demo = Join-Path $PSScriptRoot 'data\demo'
$status = Invoke-RestMethod "$base/api/status"
if ($status.status -ne 'ok') { throw 'API health check failed' }
$homePage = Invoke-WebRequest -UseBasicParsing "$base/"
$jsPage = Invoke-WebRequest -UseBasicParsing "$base/app.js"
$cssPage = Invoke-WebRequest -UseBasicParsing "$base/styles.css"
if ($homePage.StatusCode -ne 200 -or $homePage.Content -notmatch 'DoH Sentinel') { throw 'Dashboard asset did not load' }
foreach ($route in @('overview','analyze','compare','alerts','history','models','research','pcap','monitor')) {
  if ($jsPage.Content -notmatch "page==='$route'" -and $jsPage.Content -notmatch "function ${route}Page") { throw "Frontend route is missing: $route" }
}
if ($cssPage.StatusCode -ne 200 -or $cssPage.Content -notmatch '@media') { throw 'Responsive styles did not load' }
$reportAsset = Invoke-WebRequest -UseBasicParsing "$base/api/research/shared_cascade_v1/SHARED_CASCADE_TECHNICAL_REPORT.md"
if ($reportAsset.StatusCode -ne 200 -or $reportAsset.Content -notmatch 'confusion matrices') { throw 'Shared-test report artifact is unavailable' }
$results = @()
foreach ($model in @('fcn','lstm','bilstm','gru','deeprnn')) {
  $raw = curl.exe -s -F "file=@$demo\demo_mixed.csv" -F "model=$model" "$base/api/analyze"
  $run = $raw | ConvertFrom-Json
  if ($run.rows -ne 540) { throw "${model}: unexpected input row count $($run.rows)" }
  $l1 = $run.metrics.layer1
  $l2 = $run.metrics.layer2_on_known_doh_rows_reached_by_gate
  $l1n = ($l1.confusion_matrix[0][0]+$l1.confusion_matrix[0][1]+$l1.confusion_matrix[1][0]+$l1.confusion_matrix[1][1])
  $l2n = ($l2.confusion_matrix[0][0]+$l2.confusion_matrix[0][1]+$l2.confusion_matrix[1][0]+$l2.confusion_matrix[1][1])
  if ($l1n -ne $l1.samples) { throw "${model}: Layer 1 confusion matrix does not match support" }
  if ($l2n -ne $l2.samples) { throw "${model}: Layer 2 confusion matrix does not match support" }
  if ($run.layer2.gate_rows -ne $run.layer1.doh) { throw "${model}: Layer 2 gate row count mismatch" }
  if ($null -eq $l1.roc_auc -or $null -eq $l2.roc_auc) { throw "${model}: expected ROC-AUC from labeled demo" }
  $results += [pscustomobject]@{Model=$model; Rows=$run.rows; DoH=$run.layer1.doh; L2Gate=$run.layer2.gate_rows; Alerts=$run.alerts; L1CM=$l1n; L2CM=$l2n; L1Accuracy=$l1.accuracy; L1MacroF1=$l1.f1_macro; L1ROCAUC=$l1.roc_auc; L1PRAUC=$l1.pr_auc; L2Accuracy=$l2.accuracy; L2MacroF1=$l2.f1_macro; L2ROCAUC=$l2.roc_auc; L2PRAUC=$l2.pr_auc; Seconds=[math]::Round($run.duration_seconds,2)}
}
$sharedProfiles = @($status.shared_variants)
if ($sharedProfiles.Count -ne 2 -or @($sharedProfiles | Where-Object { -not $_.checkpoint_available }).Count -gt 0) { throw 'Shared BiLSTM baseline/improved checkpoints are not available through the app registry' }
$sharedAnalyzeRuns = @()
foreach ($profile in @('bilstm_shared_baseline','bilstm_shared_improved')) {
  $run = curl.exe -s -F "file=@$demo\demo_mixed.csv" -F "model=$profile" "$base/api/analyze" | ConvertFrom-Json
  if ($run.rows -ne 540 -or -not $run.model_display_name -or $run.layer2.gate_rows -ne $run.layer1.doh) { throw "${profile}: shared checkpoint did not complete the two-stage analyze flow" }
  $sharedAnalyzeRuns += [pscustomobject]@{model=$profile;display_name=$run.model_display_name;rows=$run.rows;gate_rows=$run.layer2.gate_rows;alerts=$run.alerts;seconds=$run.model_inference_seconds}
}
$sharedCompare = curl.exe -s -F "file=@$demo\demo_mixed.csv" "$base/api/compare-shared" | ConvertFrom-Json
if ($sharedCompare.rows -ne 540 -or -not $sharedCompare.scored) { throw 'Shared baseline/improved same-upload comparison did not score the complete labeled demo' }
$sharedCompareScores = @{}
foreach ($profile in @('bilstm_shared_baseline','bilstm_shared_improved')) {
  $m = $sharedCompare.input_comparison.$profile.metrics; $sum=0
  foreach ($row in $m.confusion_matrix) { foreach ($v in $row) { $sum += [int]$v } }
  if ($m.confusion_matrix.Count -ne 3 -or $sum -ne 540) { throw "${profile}: shared comparison confusion matrix support mismatch" }
  $sharedCompareScores[$profile]=$m
}
$missReduction = 100*($sharedCompareScores.bilstm_shared_baseline.malicious_missed_rows-$sharedCompareScores.bilstm_shared_improved.malicious_missed_rows)/[math]::Max(1,$sharedCompareScores.bilstm_shared_baseline.malicious_missed_rows)
if ([math]::Abs($missReduction-$sharedCompare.delta.malicious_missed_reduction_percent) -gt 0.000001) { throw 'Shared comparison missed-row reduction does not recompute from the returned matrices' }
$sharedUnlabeled = curl.exe -s -F "file=@$demo\demo_unlabeled.csv" "$base/api/compare-shared" | ConvertFrom-Json
if ($sharedUnlabeled.scored -or $sharedUnlabeled.input_comparison.bilstm_shared_baseline.metrics) { throw 'Unlabeled shared-cascade comparison produced metrics' }
$unlabeled = curl.exe -s -F "file=@$demo\demo_unlabeled.csv" -F 'model=bilstm' "$base/api/analyze" | ConvertFrom-Json
if ($unlabeled.label_column -or $unlabeled.metrics.layer1) { throw 'Unlabeled CSV produced ground-truth metrics' }
$invalid = curl.exe -s -w "`n%{http_code}" -F "file=@$demo\demo_invalid_missing_feature.csv" -F 'model=fcn' "$base/api/analyze"
$invalidParts = $invalid -split "`n"
$invalidCode = $invalidParts[-1]
$invalidBody = $invalidParts[0] | ConvertFrom-Json
if ($invalidCode -ne '400' -or $invalidBody.error -notmatch 'Missing required features') { throw 'Invalid schema validation did not return expected HTTP 400' }
$compareRaw = curl.exe -s -F "file=@$demo\demo_mixed.csv" "$base/api/compare"
$comparison = $compareRaw | ConvertFrom-Json
if ($comparison.rows -ne 540 -or @($comparison.summary.models.PSObject.Properties).Count -ne 5) { throw 'Five-model comparison did not process the shared 540-row input' }
foreach ($model in @('fcn','lstm','bilstm','gru','deeprnn')) {
  $m = $comparison.summary.models.$model
  if ($m.rows -ne 540 -or $m.metrics.confusion_matrix.Count -ne 3) { throw "${model}: comparison did not return its 3-class evaluation" }
  $cmTotal = 0; foreach ($row in $m.metrics.confusion_matrix) { foreach ($v in $row) { $cmTotal += [int]$v } }
  if ($cmTotal -ne 540) { throw "${model}: 3-class confusion matrix does not match input support" }
}
$comparisonReport = Invoke-WebRequest -UseBasicParsing "$base/api/comparison-report/$($comparison.comparison_id)"
$comparisonExport = Invoke-WebRequest -UseBasicParsing "$base/api/comparison-export/$($comparison.comparison_id)"
if ($comparisonReport.StatusCode -ne 200 -or $comparisonReport.Content -notmatch 'five-model comparison') { throw 'Comparison HTML report export failed' }
if ($comparisonExport.StatusCode -ne 200 -or $comparisonExport.Content -notmatch 'row_index') { throw 'Disagreement CSV export failed' }
$unlabeledCompare = curl.exe -s -F "file=@$demo\demo_unlabeled.csv" "$base/api/compare" | ConvertFrom-Json
if ($unlabeledCompare.summary.scored -or $unlabeledCompare.summary.models.fcn.metrics) { throw 'Unlabeled comparison produced metrics' }
$overview = Invoke-RestMethod -UseBasicParsing "$base/api/overview"
$history = @(Invoke-RestMethod -UseBasicParsing "$base/api/history" | ForEach-Object { $_ })
$alerts = @(Invoke-RestMethod -UseBasicParsing "$base/api/alerts" | ForEach-Object { $_ })
$researchResults = Invoke-RestMethod -UseBasicParsing "$base/api/research/shared_cascade_v1/RESULTS.json"
$provenance = Invoke-WebRequest -UseBasicParsing "$base/api/research/ARTIFACT_PROVENANCE.csv"
if ($overview.totals.sessions -lt 1 -or $history.Count -lt 1 -or @($status.models.PSObject.Properties).Count -ne 5) { throw 'Overview, history or five-model registry data endpoint failed' }
if ($researchResults.variants.Count -ne 3 -or $provenance.StatusCode -ne 200) { throw 'Research evidence API endpoints failed' }
$reviewTogglePass = $false
if ($alerts.Count -gt 0) {
  $alert = $alerts[0]; $priorReviewed = [bool]$alert.reviewed; $testReviewed = -not $priorReviewed
  try {
    Invoke-RestMethod -UseBasicParsing -Method Post -ContentType 'application/json' -Body (@{reviewed=$testReviewed} | ConvertTo-Json -Compress) "$base/api/review/$($alert.id)" | Out-Null
    $updated = @(Invoke-RestMethod -UseBasicParsing "$base/api/alerts?q=$($alert.id)" | ForEach-Object { $_ }) | Where-Object { $_.id -eq $alert.id } | Select-Object -First 1
    if ($null -eq $updated -or [bool]$updated.reviewed -ne $testReviewed) { throw 'Alert review state did not update' }
    $reviewTogglePass = $true
  } finally {
    Invoke-RestMethod -UseBasicParsing -Method Post -ContentType 'application/json' -Body (@{reviewed=$priorReviewed} | ConvertTo-Json -Compress) "$base/api/review/$($alert.id)" | Out-Null
  }
}
$researchReport = Invoke-WebRequest -UseBasicParsing "$base/api/research/TECHNICAL_REPORT_LATEST.md"
if (-not $researchReport.Content.Contains('shared-test BiLSTM cascade')) { throw 'Consolidated research report is unavailable' }
$acceptance = [ordered]@{checked_at=(Get-Date).ToString('o'); tensorflow=$status.tensorflow; frontend_assets=@{home=$homePage.StatusCode;js=$jsPage.StatusCode;css=$cssPage.StatusCode;routes=@('overview','analyze','compare','alerts','history','models','research','pcap','monitor')}; model_runs=$results; unlabeled_scores_suppressed=($null -eq $unlabeled.metrics.layer1); invalid_schema_http_status=[int]$invalidCode; invalid_schema_message=$invalidBody.error; comparison_id=$comparison.comparison_id; comparison_rows=$comparison.rows; comparison_models=@($comparison.summary.models.PSObject.Properties.Name); comparison_unanimous_rows=$comparison.summary.unanimous_rows; comparison_disagreement_rows=$comparison.summary.disagreement_rows; comparison_report_export_http_status=$comparisonReport.StatusCode; disagreement_csv_export_http_status=$comparisonExport.StatusCode; comparison_unlabeled_scores_suppressed=(-not $unlabeledCompare.summary.scored); pass=$true}
$acceptance.page_data_endpoints=@{overview=$true;history=$true;alerts=$true;model_registry=(@($status.models.PSObject.Properties).Count -eq 5);shared_research_results=($researchResults.variants.Count -eq 3);provenance_http_status=$provenance.StatusCode;latest_report_http_status=$researchReport.StatusCode;alert_review_toggle_reverted=$reviewTogglePass}
$acceptance.shared_profiles=$sharedAnalyzeRuns
$acceptance.shared_pair_comparison=@{rows=$sharedCompare.rows;scored=$sharedCompare.scored;models=@('bilstm_shared_baseline','bilstm_shared_improved');baseline_accuracy=$sharedCompareScores.bilstm_shared_baseline.accuracy;improved_accuracy=$sharedCompareScores.bilstm_shared_improved.accuracy;baseline_macro_f1=$sharedCompareScores.bilstm_shared_baseline.macro_f1;improved_macro_f1=$sharedCompareScores.bilstm_shared_improved.macro_f1;baseline_malicious_missed=$sharedCompareScores.bilstm_shared_baseline.malicious_missed_rows;improved_malicious_missed=$sharedCompareScores.bilstm_shared_improved.malicious_missed_rows;missed_reduction_percent=$missReduction;request_seconds=$sharedCompare.request_elapsed_seconds}
$acceptance.shared_pair_unlabeled_scores_suppressed=(-not $sharedUnlabeled.scored)
$runDir = Join-Path $PSScriptRoot 'runs'
New-Item -ItemType Directory -Force -Path $runDir | Out-Null
$acceptance | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath (Join-Path $runDir ('APP_ACCEPTANCE_' + (Get-Date -Format 'yyyyMMdd_HHmmss') + '.json')) -Encoding utf8
Write-Host "API health: PASS · TensorFlow $($status.tensorflow)" -ForegroundColor Green
$results | Format-Table -AutoSize
Write-Host 'Unlabeled input: PASS · invalid schema: PASS · stage confusion supports: PASS · five-model compare: PASS · unlabeled comparison: PASS' -ForegroundColor Green

