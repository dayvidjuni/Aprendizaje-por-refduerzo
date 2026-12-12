$root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $root ".venv\Scripts\python.exe"
if (-not (Test-Path $python)) {
    Write-Host "No se encontró el entorno virtual. Ejecute primero scripts\instalar.ps1"
    exit 1
}
$dist = Join-Path $root "frontend\dist\index.html"
if (-not (Test-Path $dist)) {
    Push-Location (Join-Path $root "frontend")
    npm run build
    Pop-Location
}
Start-Process "http://127.0.0.1:8000"
Push-Location (Join-Path $root "backend")
& $python -m uvicorn rl_lab.api.main:app --host 127.0.0.1 --port 8000
Pop-Location
