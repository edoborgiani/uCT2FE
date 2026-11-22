# Build the Windows executables into dist\uCT2FE\ (run from the repository root).
#   powershell -ExecutionPolicy Bypass -File packaging\build_exe.ps1
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

if (-not (Test-Path .venv)) { python -m venv .venv }
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"

Push-Location packaging
..\.venv\Scripts\python.exe -m PyInstaller uct2fe.spec --noconfirm --distpath ..\dist --workpath ..\build
Pop-Location

Compress-Archive -Path dist\uCT2FE\* -DestinationPath dist\uCT2FE-windows.zip -Force
Write-Host "Built dist\uCT2FE\uCT2FE.exe and dist\uCT2FE-windows.zip"
