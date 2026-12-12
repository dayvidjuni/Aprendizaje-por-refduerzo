$root = Split-Path -Parent $PSScriptRoot
Push-Location $root
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\pip.exe install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
.\.venv\Scripts\pip.exe install -r backend\requirements.txt
Push-Location frontend
npm.cmd ci
if ($LASTEXITCODE -ne 0) { throw "No se pudieron instalar las dependencias de frontend." }
npm.cmd run build
if ($LASTEXITCODE -ne 0) { throw "No se pudo compilar el frontend." }
Pop-Location
Pop-Location
Write-Host "Instalación completa. Ejecute scripts\iniciar.ps1"
