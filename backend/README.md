# Backend

API y pipeline de análisis (FastAPI + agentes + reglas R0–R7 + expedientes).

## Estructura

```text
backend/
├── app/            # API REST (api.py) y CLI (cli.py)
├── agents/         # Agentes de análisis (audio/vision/text) + orquestador
├── config/         # Carga de configuración (.env + thresholds.yaml)
├── core/           # Esquemas, reglas R0-R7, taxonomía, utilidades
├── dossier/        # Construcción y exportación de expedientes (JSON/MD/HTML)
├── pipeline/       # Ingesta, preproceso y caché
└── tests/          # Pruebas pytest
```

## Ejecución local

Desde la raíz del proyecto (con `.venv` creado):

```powershell
$env:PYTHONPATH = "backend"
..\.venv\Scripts\python.exe -m uvicorn app.api:app --host 0.0.0.0 --port 8000 --reload --reload-dir backend --reload-dir config
```

En `cmd`:

```cmd
cd /d D:\COMPUTADORA\Tesis\prototipo\backend
..\.venv\Scripts\python.exe -m uvicorn app.api:app --host 0.0.0.0 --port 8000 --reload --reload-dir . --reload-dir ..\config
```

API: `http://localhost:8000` · Swagger: `http://localhost:8000/docs`.

## CLI

```powershell
$env:PYTHONPATH = "backend"
.\.venv\Scripts\python.exe -m app.cli doctor
.\.venv\Scripts\python.exe -m app.cli analyze data/samples/video1.mp4 --mode both
```

Modos: `as-is`, `to-be`, `both`.

## Configuración

La configuración se carga desde variables de entorno / `.env` y `config/thresholds.yaml` (ver `.env.example`).

- `DEVICE=auto` usa GPU si está disponible.
- `ENABLE_EXTERNAL_FACTCHECK=true` (habilitada por defecto) activa verificación externa **local y sin API key** (Wikipedia pública + NLI local).
- Modelos/umbrales se ajustan por `.env` (ver `config/settings.py`).

## Verificación de contenido (sin API key)

El módulo `agents/text/` transcribe con Whisper, extrae afirmaciones y (si está activado) contrasta con evidencia de Wikipedia usando NLI local. El resultado es evidencial (`supported` / `refuted` / `not_enough_evidence`); la ausencia de evidencia no confirma veracidad.

## Pruebas

```powershell
$env:PYTHONPATH='backend'; .\.venv\Scripts\python.exe -m pytest backend/tests -q
```
