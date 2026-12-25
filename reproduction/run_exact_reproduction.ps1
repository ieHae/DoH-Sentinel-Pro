param(
    [switch]$Resume,
    [switch]$ForceAudit,
    [string]$DataDir = (Join-Path $PSScriptRoot '..\data\Total_CSVs')
)

$ErrorActionPreference = 'Stop'
$projectRoot = $PSScriptRoot
$python = Join-Path $projectRoot 'output/phase4/environment/python38_portable/python.exe'
$outDir = Join-Path $projectRoot 'output/exact_reproduction'
$statePath = Join-Path $outDir 'EXECUTION_STATE.json'
$auditPath = Join-Path $outDir 'layer2_alignment_audit.json'
$constraintPath = Join-Path $outDir 'index_protocol_constraints.json'
$reconciliationPath = Join-Path $outDir 'constraint_reconciliation.json'
$rnnProtocolPath = Join-Path $outDir 'rnn_protocol_reconciliation.json'
$artifactIntakePath = Join-Path $outDir 'AUTHOR_ARTIFACT_INTAKE.json'
$finalPath = Join-Path $projectRoot 'output/final_audit_branch/FINAL'

if (-not (Test-Path -LiteralPath $python)) { throw "Pinned Python runtime not found: $python" }
foreach ($file in @('l1-doh.csv','l1-nondoh.csv','l2-benign.csv','l2-malicious.csv')) {
    if (-not (Test-Path -LiteralPath (Join-Path $DataDir $file))) { throw "Required CSV missing: $(Join-Path $DataDir $file)" }
}
if (-not (Test-Path -LiteralPath $finalPath)) { throw "Preserved FINAL package missing: $finalPath" }
New-Item -ItemType Directory -Path $outDir -Force | Out-Null

$resumeSkip = $false
if ($Resume -and -not $ForceAudit -and (Test-Path -LiteralPath $statePath) -and (Test-Path -LiteralPath $auditPath)) {
    $state = Get-Content -LiteralPath $statePath -Raw -Encoding utf8 | ConvertFrom-Json
    $resumeSkip = $state.completed_tasks -contains 'layer2_dataframe_alignment_identity_audit'
}

if ($resumeSkip) {
    Write-Host 'Resume: identity audit already completed; keeping saved audit outputs.'
} else {
    & $python (Join-Path $projectRoot 'exact_reproduction_audit.py') `
        --data-dir $DataDir `
        --predictions-dir (Join-Path $projectRoot 'output/runs_full/layer1') `
        --out-dir $outDir
    if ($LASTEXITCODE -ne 0) { throw "Layer-2 alignment audit failed with exit code $LASTEXITCODE" }
}

if ($ForceAudit -or -not (Test-Path -LiteralPath $constraintPath)) {
    & $python (Join-Path $projectRoot 'layer2_index_protocol_constraints.py') `
        --project-root $projectRoot `
        --out-dir 'output/exact_reproduction'
    if ($LASTEXITCODE -ne 0) { throw "Published index-constraint audit failed with exit code $LASTEXITCODE" }
}

if ($ForceAudit -or -not (Test-Path -LiteralPath $reconciliationPath)) {
    & $python (Join-Path $projectRoot 'constraint_reconciliation.py') `
        --project-root $projectRoot `
        --out-dir 'output/exact_reproduction'
    if ($LASTEXITCODE -ne 0) { throw "Published count/metric/architecture reconciliation failed with exit code $LASTEXITCODE" }
}

if ($ForceAudit -or -not (Test-Path -LiteralPath $rnnProtocolPath)) {
    & $python (Join-Path $projectRoot 'rnn_protocol_reconciliation.py')
    if ($LASTEXITCODE -ne 0) { throw "RNN protocol reconciliation failed with exit code $LASTEXITCODE" }
}

# Inventory new author-supplied files on every resume. This hashes files and
# records provenance status only; it never executes notebooks or loads models.
& $python (Join-Path $projectRoot 'author_artifact_intake.py')
if ($LASTEXITCODE -ne 0) { throw "Author-artifact intake failed with exit code $LASTEXITCODE" }

$required = @(
    (Join-Path $outDir 'EXECUTION_STATE.json'),
    (Join-Path $outDir 'layer2_alignment_audit.json'),
    (Join-Path $outDir 'layer2_alignment_hypotheses.csv'),
    (Join-Path $outDir 'layer2_alignment_row_identity.csv.gz'),
    (Join-Path $outDir 'index_protocol_constraints.json'),
    (Join-Path $outDir 'index_protocol_constraints.csv'),
    (Join-Path $outDir 'constraint_reconciliation.json'),
    (Join-Path $outDir 'confusion_constraint_matrix.csv'),
    (Join-Path $outDir 'architecture_formula_constraints.csv'),
    (Join-Path $outDir 'feature_count_constraints.csv'),
    (Join-Path $outDir 'rnn_protocol_reconciliation.json'),
    $artifactIntakePath,
    (Join-Path $outDir 'author_source_followup.csv'),
    (Join-Path $outDir 'AUTHOR_ARTIFACT_REQUEST.md')
)
foreach ($path in $required) { if (-not (Test-Path -LiteralPath $path)) { throw "Acceptance artifact missing: $path" } }

$state = Get-Content -LiteralPath $statePath -Raw -Encoding utf8 | ConvertFrom-Json
if ($state.exact_reproduction_status -ne 'not_verified') {
    throw "Unexpected exact-reproduction state: $($state.exact_reproduction_status)"
}
if ($state.status -eq 'BLOCKED_BY_MISSING_AUTHOR_ARTIFACTS') {
    throw 'Stale blocked state detected; reconcile EXECUTION_STATE.json before continuing.'
}
Write-Host "Exact-reproduction evidence task completed. Existing FINAL remains at: $finalPath"
Write-Host "Audit state: $statePath"
Write-Host "Author artifact intake: $artifactIntakePath"
