# =============================================================================
# Levanta el frontend React con el servidor de desarrollo de Vite + pnpm.
#
# Uso:
#   powershell -ExecutionPolicy Bypass -File scripts/dev_frontend.ps1
#
# No construye imagenes: los cambios se recargan en caliente en el navegador.
# El proxy de Vite reenvia /api a http://localhost:8000.
# =============================================================================
$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $PSScriptRoot
$frontend = Join-Path $root "frontend"

Push-Location $frontend
try {
    if (-not (Test-Path (Join-Path $frontend "node_modules"))) {
        & pnpm install
    }
    & pnpm dev
}
finally {
    Pop-Location
}
