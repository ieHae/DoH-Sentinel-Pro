param([Parameter(ValueFromRemainingArguments=$true)][string[]]$PythonArgs)
$python = Join-Path $PSScriptRoot 'output/phase4/environment/python38_portable/python.exe'
if (-not (Test-Path -LiteralPath $python)) { throw "TF 2.4.1 portable runtime not found: $python" }
& $python @PythonArgs
exit $LASTEXITCODE
