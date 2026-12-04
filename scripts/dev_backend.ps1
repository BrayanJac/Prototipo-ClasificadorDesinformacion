# =============================================================================
# Levanta la API en el host usando .venv (sin Docker, sin reconstruir imagenes).
#
# Uso:
#   powershell -ExecutionPolicy Bypass -File scripts/dev_backend.ps1
#
# --reload vigila backend/ y config/ y reinicia solo cuando cambia el codigo.
# =============================================================================
$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $root ".venv\Scripts\python.exe"

if (-not (Test-Path $python)) {
    throw "No existe .venv. Ejecuta primero: powershell -File scripts/setup_venv.ps1"
}

$env:PYTHONPATH = Join-Path $root "backend"

Push-Location $root
try {
    & $python -m uvicorn app.api:app `
        --host 0.0.0.0 `
        --port 8000 `
        --reload `
        --reload-dir (Join-Path $root "backend") `
        --reload-dir (Join-Path $root "config")
}
finally {
    Pop-Location
}
