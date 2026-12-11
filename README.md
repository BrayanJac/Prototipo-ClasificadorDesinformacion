# Prototipo de clasificación de desinformación audiovisual

Prototipo de tesis que analiza videos y compara dos lecturas de la Matriz de First Draft:

- **As-Is (vista directa)**: clasifica con la taxonomía clásica, sin modelar de forma explícita la hibridación tecnológica.
- **To-Be (vista con IA)**: primero determina la hibridación (`organic`, `augmented`, `synthetic`, `inconclusive`) con reglas deterministas **R0–R7** y luego asigna una categoría First Draft compatible.

El mismo video se procesa una sola vez (ingesta, preprocesamiento y agentes) y se generan dos expedientes comparables.

## Qué hace

- Extrae metadatos y hash SHA-256 del video.
- Analiza señales visuales (manipulación/generación), audio (voz sintética/calidad/sincronía) y texto (transcripción Whisper + afirmaciones).
- Contrasta afirmaciones con evidencia externa **sin API key**: Wikipedia (API pública) + verificación NLI local.
- Aplica reglas R0–R7 (To-Be) y produce un expediente JSON/Markdown/HTML auditable.

> Las señales son probabilidades aproximadas, no veredictos absolutos. La ausencia de evidencia externa (`not_found`) no prueba que una afirmación sea verdadera.

## Estructura

```text
prototipo/
├── backend/
│   ├── agents/
│   │   ├── audio/          # AASIST + RawNet2, calidad, anomalías, lip-sync
│   │   ├── vision/         # VideoMAE + Effort/Xception/LipForensics
│   │   ├── text/           # Whisper, claims, Wikipedia + NLI (sin API key)
│   │   ├── base.py
│   │   └── orchestrator.py
│   ├── app/                # API FastAPI + CLI
│   ├── config/             # settings (.env + thresholds.yaml)
│   ├── core/               # schemas, rules_engine R0-R7, taxonomy
│   ├── dossier/            # construcción/exportación de expedientes
│   ├── pipeline/           # ingesta, preproceso, caché
│   └── tests/
├── frontend/               # React + Vite + pnpm (UI web)
├── config/thresholds.yaml
├── data/                   # local, NO versionado (samples/cache/outputs/uploads)
├── models/                 # pesos locales, NO versionado
├── docs/                   # documentación de tesis/decisiones
├── scripts/
├── .env.example
├── docker-compose.yml
└── README.md
```

## Requisitos

- Python 3.10–3.12 (recomendado 3.12).
- `ffmpeg` y `ffprobe` en PATH (o rutas en `.env`).
- Node.js 22+ y `pnpm` para el frontend.
- GPU NVIDIA opcional (4 GB+ recomendada). Sin GPU funciona en CPU (más lento).

## Inicio rápido (local, recomendado)

### 1) Backend

```powershell
copy .env.example .env
powershell -ExecutionPolicy Bypass -File scripts/setup_venv.ps1
powershell -ExecutionPolicy Bypass -File scripts/dev_backend.ps1
```

API: `http://localhost:8000` (Swagger: `/docs`).

En `cmd` (sin configurar variables de entorno):

```cmd
cd /d D:\COMPUTADORA\Tesis\prototipo\backend
..\.venv\Scripts\python.exe -m uvicorn app.api:app --host 0.0.0.0 --port 8000 --reload --reload-dir . --reload-dir ..\config
```

### 2) Frontend

```powershell
cd frontend
corepack enable
pnpm install
pnpm dev
```

UI: `http://localhost:5173`.

## Configuración (.env)

Copia `.env.example` a `.env`. Precedencia: variables de entorno > `.env` > `config/thresholds.yaml` > defaults.

Variables relevantes:

| Variable | Default | Nota |
|---|---:|---|
| `DEVICE` | `auto` | `auto` usa CUDA si está disponible |
| `ENABLE_EXTERNAL_FACTCHECK` | `true` | Activa contraste externo local (Wikipedia + NLI), **sin API key** |
| `VISION_GEN_MODEL` | vacío | Ruta/id del modelo de generación (VideoMAE) |
| `AUDIO_SYNTH_MODEL` | vacío | Ruta del checkpoint AASIST |
| `WHISPER_MODEL` | `small` | Modelo de transcripción |
| `TAU_MEDIO` / `TAU_ALTO` | `0.45` / `0.75` | Umbrales de decisión |

Verificación externa (local, sin clave): habilitada por defecto (`ENABLE_EXTERNAL_FACTCHECK=true`), el sistema busca evidencia en Wikipedia y la evalúa con un modelo NLI local. No se usa ninguna API key.

## CLI

```powershell
$env:PYTHONPATH = "backend"
.\.venv\Scripts\python.exe -m app.cli doctor
.\.venv\Scripts\python.exe -m app.cli analyze data/samples/video1.mp4 --mode both
```

## Docker

```powershell
copy .env.example .env
docker compose up --build
```

Con GPU:

```powershell
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build
```

## Pruebas

```powershell
$env:PYTHONPATH='backend'; .\.venv\Scripts\python.exe -m pytest backend/tests -q
```

## Documentación

- `docs/matriz_hibridacion_first_draft.md`: matriz First Draft × hibridación.
- `docs/verificacion_contenido_audio.md`: verificación de contenido del audio (sin API key).
- `docs/ejemplos_prompts_videos.md`: ejemplos de prompts.
- `backend/agents/README.md`: detalle de agentes.

## Limitaciones

- Los scores son señales aproximadas, no prueba legal ni veredicto absoluto.
- Sin modelos/pesos configurados el sistema degrada con avisos y revisión humana.
- La ausencia de evidencia externa no confirma veracidad.
- El modelo NLI puede descargar pesos en la primera ejecución (local, sin clave).
