# =============================================================================
# Crea/actualiza el entorno virtual local del backend (.venv).
#
# Uso (una sola vez, o cuando cambie requirements.txt):
#   powershell -ExecutionPolicy Bypass -File scripts/setup_venv.ps1
#
# Por defecto instala PyTorch con CUDA 12.6 para usar la GPU con DEVICE=auto.
# Si no tienes GPU NVIDIA:
#   powershell -ExecutionPolicy Bypass -File scripts/setup_venv.ps1 -Torch cpu
#
# No requiere Docker: las dependencias quedan en .venv y los cambios de codigo
# se aplican al reiniciar uvicorn (con --reload, ni siquiera eso).
# =============================================================================
param(
    [ValidateSet("cu126", "cpu")]
    [string]$Torch = "cu126"
)

$ErrorActionPreference = "Stop"

$root = Split-Path -Parent $PSScriptRoot
$venv = Join-Path $root ".venv"
$python = Join-Path $venv "Scripts\python.exe"

if (-not (Test-Path $python)) {
    Write-Host "Creando .venv ..."
    $launcher = Get-Command py -ErrorAction SilentlyContinue
    if ($launcher) {
        # 3.12 tiene wheels estables de torch/opencv/ctranslate2 en Windows.
        & py -3.12 -m venv $venv
    }
    else {
        & python -m venv $venv
    }
}

if (-not (Test-Path $python)) {
    throw "No se pudo crear .venv. Instala Python 3.10-3.12 y reintenta."
}

Write-Host "Usando $python"
& $python -m pip install --upgrade pip

if ($Torch -eq "cpu") {
    Write-Host "PyTorch: CPU (sin CUDA)"
}
else {
    Write-Host "PyTorch: CUDA ($Torch)"
    # En Windows el wheel de PyPI para torch es solo CPU; la build CUDA vive en
    # el indice oficial de PyTorch. Se instala antes de requirements para que
    # `torch>=2.1` ya quede satisfecho y no se sustituya por la version CPU.
    & $python -m pip install --index-url "https://download.pytorch.org/whl/$Torch" torch torchvision
}

& $python -m pip install -r (Join-Path $root "requirements.txt")

Write-Host ""
Write-Host "Entorno listo:" -NoNewline
& $python --version
& $python -c "import torch; print('torch', torch.__version__, '| cuda', torch.cuda.is_available())"
Write-Host "Siguiente paso:  powershell -File scripts/dev_backend.ps1"
