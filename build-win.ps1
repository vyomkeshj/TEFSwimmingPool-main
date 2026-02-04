# Build Windows executable (backend + Electron)
# Requires: Python 3 with PyInstaller, Node.js, Yarn

$ErrorActionPreference = "Stop"
$root = $PSScriptRoot

Write-Host "=== 1. Building backend (PyInstaller) ===" -ForegroundColor Cyan
Set-Location "$root\backend"
python -m pip install -q -r requirements.txt pyinstaller 2>$null
python -m PyInstaller api-server.spec
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

Write-Host "`n=== 2. Building Electron app ===" -ForegroundColor Cyan
Set-Location $root
yarn install
yarn build:win

Write-Host "`nDone. Installer: dist\Pool Image Processing 1.0.0.exe" -ForegroundColor Green
