# All settings and actions are read from the application rve.toml.
$ErrorActionPreference = 'Stop'
$appRoot = Split-Path $PSScriptRoot -Parent
Set-Location -LiteralPath $appRoot
& "$appRoot/.venv/Scripts/python.exe" "$appRoot/REAL-Video-Enhancer.py"
exit $LASTEXITCODE
