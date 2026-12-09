# Prototipo de clasificación de desinformación audiovisual

[![CI](https://github.com/BrayanJac/Prototipo-ClasificadorDesinformacion/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/BrayanJac/Prototipo-ClasificadorDesinformacion/actions/workflows/ci.yml)

Prototipo de tesis que clasifica videos de desinformación audiovisual comparando
dos configuraciones de la Matriz de First Draft:

- **As-Is**: taxonomía clásica de ocho categorías, sin operar explícitamente la
  dimensión de hibridación tecnológica.
- **To-Be**: determina primero la hibridación (`organic`, `augmented`,
  `synthetic`, `inconclusive`) con el motor determinista **R0–R7** (incluye
  `R1a` y `R1b`) y después asigna una categoría compatible con esa hibridación.

El mismo video se procesa una sola vez (ingesta, preproceso y agentes) y se
emiten dos expedientes comparables. La hipótesis central es que To-Be evita
categorías que presuponen una base real cuando la evidencia técnica indica
generación sintética pura: por ejemplo, un registro `synthetic` no puede ser
`contenido manipulado` ni `falso contexto`.

El proyecto tiene dos aplicaciones separadas, cada una con su propio Dockerfile:

- `backend/`: API REST FastAPI + pipeline multimodal, agentes, reglas R0–R7,
  taxonomía y expedientes JSON.
- `frontend/`: interfaz React + TypeScript + Vite administrada con `pnpm`.

---

## 1. Estructura final

```text
prototipo/
├── backend/
│   ├── Dockerfile                 # API FastAPI (uvicorn, puerto 8000)
│   ├── agents/
│   │   ├── audio_av_agent.py      # S_aud, lip sync, calidad, anomalías
│   │   ├── base.py
│   │   ├── fact_lookup.py         # Google Fact Check (opcional)
│   │   ├── orchestrator.py        # Ejecución de agentes y fusión tardía
│   │   ├── text_pln_agent.py      # Whisper + PLN heurístico
│   │   └── vision_agent.py        # S_man, S_gen, cobertura, regiones XAI
│   ├── app/
│   │   ├── api.py                 # API REST FastAPI
│   │   ├── cli.py                 # CLI analyze / batch / doctor / config
│   │   └── ui_streamlit.py        # Interfaz legada opcional
│   ├── config/
│   │   └── settings.py            # Settings tipados, .env, YAML, DEVICE=auto
│   ├── core/
│   │   ├── rules_engine.py        # Fusión determinista R0-R7
│   │   ├── schemas.py             # Modelos Pydantic compartidos
│   │   ├── taxonomy.py            # First Draft + compatibilidad
│   │   ├── utils.py
│   │   └── version.py
│   ├── dossier/
│   │   ├── batch.py               # Lote y métricas As-Is vs To-Be
│   │   ├── builder.py             # AnalysisResult -> Dossier
│   │   └── exporters.py           # JSON, Markdown, HTML
│   ├── pipeline/
│   │   ├── cache.py
│   │   ├── ingest.py              # SHA-256 y metadatos
│   │   └── preprocess.py          # Fotogramas + audio + caché
│   └── tests/
├── frontend/
│   ├── Dockerfile                 # Build Vite + Nginx (puerto 80)
│   ├── nginx.conf                 # SPA + proxy /api -> api:8000
│   ├── package.json
│   ├── pnpm-lock.yaml
│   ├── pnpm-workspace.yaml
│   ├── src/
│   │   ├── api.ts                 # Cliente REST
│   │   ├── App.tsx                # UI: selección, modos, expediente
│   │   ├── types.ts               # Contrato TypeScript del dossier
│   │   └── styles.css
│   └── index.html
├── config/
│   └── thresholds.yaml
├── data/                          # local, NO se versiona
│   ├── samples/
│   ├── cache/
│   ├── outputs/
│   │   └── dossiers/              # expedientes JSON persistidos por la API
│   └── uploads/
├── models/                        # pesos locales, NO se versiona
├── scripts/
│   ├── download_models.py
│   ├── setup_venv.ps1            # crea .venv e instala requirements (una vez)
│   ├── dev_backend.ps1           # API local con --reload (sin Docker)
│   └── dev_frontend.ps1          # Vite + pnpm en caliente (sin Docker)
├── requirements.txt
├── .env.example
├── docker-compose.yml
├── docker-compose.dev.yml        # override: codigo montado + --reload (sin rebuild)
├── docker-compose.gpu.yml
└── README.md
```

> `data/` y `models/` pueden contener videos, muestras o pesos sensibles. Están
> en `.gitignore` y **no se suben al repositorio**. Docker crea las subcarpetas
> al iniciar y monta `./data:/app/data` y `./models:/app/models`.

`backend/` usa paquetes de espacio de nombres (PEP 420): no hay `__init__.py`.
Los imports son absolutos (`from core.schemas import ...`) y `PYTHONPATH` debe
apuntar a `backend/`.

Flujo:

```text
video
  -> ingesta (SHA-256, metadatos)
  -> preproceso (fotogramas muestreados, audio WAV, caché por hash)
  -> agentes en paralelo (visión, audio/AV, texto/PLN)
  -> contraste externo opcional (Google Fact Check)
  -> reglas R0-R7 (solo To-Be)
  -> taxonomía First Draft (As-Is directa / To-Be con restricciones)
  -> expediente JSON persistido + Markdown/HTML/CLI
```

Los imports pesados (`torch`, `cv2`, `faster_whisper`, `transformers`) son
perezosos. Sin pesos o sin `ffmpeg`, el sistema degrada de forma explícita:
marca `degraded` o `inconclusive`, registra advertencias y fuerza revisión
humana cuando corresponde.

---

## 2. Inicio rápido con Docker (CPU)

Requisitos: Docker Engine 24+ y Docker Compose v2 (recomendado >= 2.30).

```powershell
copy .env.example .env
docker compose up --build
```

Servicios:

| Servicio | URL | Descripción |
|---|---|---|
| `frontend` | http://localhost:5173 | React + Vite servido por Nginx |
| `api` | http://localhost:8000 | FastAPI (`/docs` para Swagger) |

Comprobación rápida:

```powershell
curl.exe http://localhost:8000/api/health
```

El frontend llama a `/api` en el mismo origen y Nginx lo reenvía al servicio
`api`. No hace falta configurar CORS en Docker.

Comandos útiles:

```powershell
docker compose up --build -d          # segundo plano
docker compose logs -f api            # logs del backend
docker compose down                   # detener
docker compose down -v                # detener y borrar contenedores
```

### 2.1 GPU con Docker

Requisitos:

1. Driver NVIDIA actualizado en el host.
2. [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/).
3. Docker Compose >= 2.30 (soporte `gpus: all`).

Prueba de GPU:

```powershell
docker run --rm --gpus all nvidia/cuda:12.1.1-base-ubuntu22.04 nvidia-smi
```

Levanta API + frontend con GPU:

```powershell
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build
```

El override aplica `gpus: all` y `DEVICE=${DEVICE:-auto}` al servicio `api`
(y a `cli`). `DEVICE=auto` selecciona CUDA si está disponible y cae a CPU si no.
Sin GPU no uses el override: `docker-compose.yml` funciona en CPU.

### 2.2 CLI y pruebas con Docker

```powershell
docker compose run --rm cli doctor
docker compose run --rm cli config
docker compose run --rm cli analyze /app/data/samples/video.mp4 --mode both
docker compose run --rm cli batch /app/data/samples --recursive
docker compose run --rm test
```

`cli` y `test` tienen el perfil `tools`: no arrancan con `docker compose up`,
pero se pueden invocar explícitamente con `docker compose run`.

---

## 3. Desarrollo local con `.venv` (recomendado, sin reconstruir imágenes)

Para iterar sobre agentes, reglas o la API **no hace falta reconstruir la imagen
de Docker**. Las dependencias se instalan una sola vez en `.venv` y los cambios
se aplican en caliente con `--reload` (backend) y Vite (frontend). Docker queda
para GPU/producción (secciones 2 y 2.1).

Requisitos en el host:

- Python 3.10–3.12 (recomendado 3.12).
- `ffmpeg` y `ffprobe` en `PATH`, o binarios absolutos en `.env`
  (`FFMPEG_BINARY` / `FFPROBE_BINARY`). En Windows:
  `winget install --id Gyan.FFmpeg -e`.
- Node.js 22+ y `pnpm` 12.21.0 (`corepack enable`).

### 3.1 Backend (instalación única)

```powershell
copy .env.example .env
powershell -ExecutionPolicy Bypass -File scripts/setup_venv.ps1
```

El script crea `.venv` con Python 3.12, actualiza pip e instala
`requirements.txt`. En Windows instala **PyTorch con CUDA 12.6** desde el índice
oficial de PyTorch (el wheel de PyPI para Windows es solo CPU), de modo que
`DEVICE=auto` usa la GPU. Es el único paso lento; después no se reinstala nada
salvo que cambie `requirements.txt`.

Sin GPU NVIDIA:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/setup_venv.ps1 -Torch cpu
```

Arranca la API con recarga en caliente:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/dev_backend.ps1
```

Equivale a:

```powershell
$env:PYTHONPATH = "backend"
.\.venv\Scripts\python.exe -m uvicorn app.api:app --host 0.0.0.0 --port 8000 --reload --reload-dir backend --reload-dir config
```

La API queda en `http://localhost:8000` y Swagger en `http://localhost:8000/docs`.
La CLI usa el mismo entorno:

```powershell
$env:PYTHONPATH = "backend"
.\.venv\Scripts\python.exe -m app.cli doctor
.\.venv\Scripts\python.exe -m app.cli analyze data/samples/video.mp4 --mode both
```

En bash/Linux/macOS:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
PYTHONPATH=backend uvicorn app.api:app --host 0.0.0.0 --port 8000 --reload
```

### 3.2 Frontend React con pnpm

En otra terminal:

```powershell
powershell -ExecutionPolicy Bypass -File scripts/dev_frontend.ps1
```

Equivale a:

```powershell
cd frontend
corepack enable
pnpm install
pnpm dev
```

Abre `http://localhost:5173`. El proxy de Vite reenvía `/api` a
`http://localhost:8000` (configurable con `VITE_API_PROXY`). Vite recarga en
caliente: no hay que reconstruir ni la imagen ni el bundle durante el desarrollo.

Si el backend está en otro host:

```powershell
$env:VITE_API_BASE_URL = "http://192.168.1.50:8000"
pnpm dev
```

Build de producción:

```powershell
pnpm typecheck
pnpm build
pnpm preview        # http://localhost:4173
```

Variables del frontend en `frontend/.env.example`.

### 3.3 Modelos forenses

Sin pesos configurados el pipeline funciona en modo degradado (heurísticas y
revisión humana). El repositorio incluye dos detectores listos para usar
(los pesos no se versionan):

```dotenv
# Detector visual global real/fake: VideoMAE (16 fotogramas, 224x224).
VISION_GEN_MODEL=models/vision/videomae
# Detector de voz sintética: checkpoint AASIST (16 kHz, 64600 muestras).
AUDIO_SYNTH_MODEL=models/audio/aasist/AASIST.pth
# Opcional: detector de manipulación facial localizada.
VISION_MANIP_MODEL=
```

- `VISION_GEN_MODEL` puede apuntar a un directorio Hugging Face con
  `config.json` cuyo `model_type` sea `videomae`. En ese caso el agente muestrea
  16 fotogramas del video original y marca el estado `ok`.
- `AUDIO_SYNTH_MODEL` acepta un checkpoint `.pth`/`.pt` (se carga con la
  arquitectura AASIST vendorizada en `backend/agents/aasist_net.py`, en CPU para
  no competir con VideoMAE/Whisper) o un id/directorio de Hugging Face con
  `pipeline(audio-classification)`.
  - `S_aud` es la probabilidad de **spoof** (`logits[:, 0]`); `logits[:, 1]` es
    `bona fide`, tal como define el wrapper oficial del checkpoint.
  - La configuración de AASIST (`first_conv=128`,
    `pool_ratios=[0.5,0.7,0.5,0.5]`, `temperatures=[2.0,2.0,100.0,100.0]`) no
    está en el `state_dict`: si no coincide con el checkpoint, el modelo carga
    sin error pero produce puntuaciones degeneradas.
  - AASIST se entrenó en ASVspoof2019 LA; su generalización a audio real
    comprimido es limitada (ver limitaciones del expediente).
- Si `VISION_MANIP_MODEL` queda vacío, `S_man` sigue siendo heurístico y se
  documenta en las notas y limitaciones del expediente; `S_gen` sí es una señal
  forense real.
- `real_scene` solo se afirma cuando un modelo real produjo `S_gen`. Un valor
  bajo de `S_gen` significa "sin evidencia de generación", no "video auténtico":
  VideoMAE puede no reconocer generadores fuera de su corpus de entrenamiento.

Whisper y los modelos de Hugging Face usan `models/huggingface_cache/` gracias a
`MODELS_DIR`. El script `scripts/download_models.py` contiene descargas de
referencia para los checkpoints del prototipo; revisa sus rutas antes de usarlo
en una configuración nueva. Los pesos nunca se versionan.

### 3.4 Docker en desarrollo (opcional, sin rebuild)

Si prefieres el contenedor pero no quieres reconstruir la imagen en cada cambio,
usa el override `docker-compose.dev.yml`: monta `backend/` y `config/` como
volumen y ejecuta uvicorn con `--reload`. La imagen se construye una vez (con las
dependencias) y el código se toma del host.

```powershell
# CPU
docker compose -f docker-compose.yml -f docker-compose.dev.yml up

# GPU
docker compose -f docker-compose.yml -f docker-compose.dev.yml -f docker-compose.gpu.yml up
```

Solo ejecuta `docker compose ... up --build` cuando cambien
`requirements.txt`, el `Dockerfile` o las dependencias del frontend.

---

## 4. Configuración `.env`

Copia `.env.example` a `.env`. La precedencia es:

1. Variables de entorno reales.
2. Archivo `.env`.
3. `config/thresholds.yaml` (solo umbrales no definidos por entorno).
4. Defaults del código.

### 4.1 Umbrales y lógica

| Variable | Default | Uso |
|---|---:|---|
| `TAU_MEDIO` | `0.45` | Límite inferior de zona gris |
| `TAU_ALTO` | `0.75` | Umbral de señal fuerte |
| `MIN_FACE_COVERAGE` | `0.25` | Cobertura facial mínima |
| `MIN_AUDIO_QUALITY` | `0.30` | Calidad mínima de audio |
| `LIP_SYNC_THRESHOLD` | `0.50` | Desincronización labial |
| `CONFIDENCE_LOW_THRESHOLD` | `0.55` | Confianza baja -> revisión |
| `CONFIDENCE_HIGH_THRESHOLD` | `0.75` | Confianza alta |

Se valida `TAU_MEDIO < TAU_ALTO` y
`CONFIDENCE_LOW_THRESHOLD <= CONFIDENCE_HIGH_THRESHOLD`.

### 4.2 Hardware, rutas y API

| Variable | Default | Notas |
|---|---|---|
| `DEVICE` | `auto` | `auto` detecta CUDA/MPS y cae a CPU |
| `SAMPLE_FPS` | `1.5` | Muestreo de fotogramas |
| `MAX_FRAMES` | `120` | Tope de fotogramas |
| `AUDIO_SAMPLE_RATE` | `16000` | Audio mono para ASR/análisis |
| `DATA_DIR` | `./data` | Videos disponibles para la API |
| `CACHE_DIR` | `./data/cache` | Caché de preproceso |
| `OUTPUT_DIR` | `./data/outputs` | Salidas y `dossiers/` |
| `UPLOADS_DIR` | `./data/uploads` | Videos subidos por HTTP |
| `MODELS_DIR` | `./models` | Pesos y caché HuggingFace |
| `FRONTEND_ORIGINS` | `http://localhost:5173,...` | CORS para desarrollo local |

Dentro del contenedor las rutas son `/app/data` y `/app/models`. Las rutas
relativas se resuelven contra la raíz del proyecto.

---

## 5. API REST

| Método | Ruta | Uso |
|---|---|---|
| `GET` | `/api/health` | Estado, dispositivo, umbrales y nº de expedientes |
| `GET` | `/api/videos` | Videos disponibles dentro de `DATA_DIR` |
| `POST` | `/api/analyze` | Sube un video (`multipart`: `file`, `mode`) |
| `POST` | `/api/analyze/path` | Analiza un video existente (`path`, `mode`) |
| `GET` | `/api/dossiers` | Lista expedientes JSON persistidos |
| `GET` | `/api/dossiers/{id}` | Devuelve un expediente |
| `GET` | `/api/dossiers/{id}/download` | Descarga el JSON |

`mode` acepta `as-is`, `to-be` o `both`. Los expedientes se guardan en
`OUTPUT_DIR/dossiers/<id>.json` y se pueden descargar desde la UI.

Ejemplos:

```powershell
curl.exe -F "file=@data/samples/video.mp4" -F "mode=both" http://localhost:8000/api/analyze
```

```powershell
curl.exe -X POST http://localhost:8000/api/analyze/path `
  -H "Content-Type: application/json" `
  -d '{\"path\":\"samples/video.mp4\",\"mode\":\"both\"}'
```

---

## 6. Cómo probar un video en ambos modos

### 6.1 Desde la interfaz React

1. Levanta backend y frontend (`docker compose up --build` o ejecución local).
2. Abre `http://localhost:5173`.
3. Elige un video de la lista del servidor (por ejemplo `samples/video.mp4`) o
   sube un archivo.
4. Selecciona **Comparativa** (equivale a `both`) y pulsa **Ejecutar análisis**.
5. Revisa las pestañas **As-Is** y **To-Be**:
   - categoría First Draft y justificación;
   - hibridación y regla R0–R7 activada (solo To-Be);
   - evidencia de visión, audio, texto y contraste externo;
   - confianza, revisión humana, advertencias y limitaciones.
6. Usa **Descargar JSON** para obtener el expediente auditable.

### 6.2 Desde la CLI

```powershell
docker compose run --rm cli analyze /app/data/samples/video.mp4 --mode both
```

o, en local:

```powershell
$env:PYTHONPATH = "backend"
python -m app.cli analyze data/samples/video.mp4 --mode both
```

Los expedientes quedan en:

```text
data/outputs/<sha12>_<modo>_<nombre>.json
data/outputs/<sha12>_<modo>_<nombre>.md
data/outputs/<sha12>_<modo>_<nombre>.html
```

Opciones útiles: `--no-export`, `--print-json`, `--fail-on-review`,
`--tau-medio`, `--tau-alto`, `--formats json,md,html`.

### 6.3 Video sintético de prueba

Como `data/` no se versiona, puedes generar un clip dentro del contenedor. Este
ejemplo no incluye audio para que el agente de texto se omita y no descargue
Whisper durante una prueba rápida:

```powershell
docker compose run --rm --entrypoint bash api -c "
  mkdir -p /app/data/samples &&
  ffmpeg -hide_banner -loglevel error -y \
    -f lavfi -i testsrc=duration=3:size=320x240:rate=10 \
    -c:v mpeg4 -pix_fmt yuv420p \
    /app/data/samples/demo.mp4
"
```

Para una prueba multimodal completa, usa un video con voz y asegúrate de tener
Whisper y los modelos forenses disponibles en `models/` antes de analizarlo.

Después analiza el clip desde la UI o con la CLI. Sin modelos configurados el
resultado será degradado/inconclusivo, pero el flujo completo y el expediente
JSON quedan demostrados.

---

## 7. Motor de reglas R0–R7

| Regla | Condición resumida | Hibridación |
|---|---|---|
| `R0` | Sin rostro usable ni audio analizable, o fallo crítico | `inconclusive` |
| `R1a` | `S_aud >= TAU_ALTO` sobre base real sin edición fuerte | `augmented` |
| `R1b` | `S_aud >= TAU_ALTO` sin base real de cámara | `synthetic` |
| `R2` | `S_gen >= TAU_ALTO` y `S_man < TAU_ALTO` | `synthetic` |
| `R3` | `S_gen` y `S_man >= TAU_ALTO` | `synthetic` (+ `augmented` secundario) |
| `R4` | `S_man >= TAU_ALTO`, `S_gen < TAU_MEDIO`, sin audio alto | `augmented` |
| `R5` | Audio alto + edición visual/desincronización sobre base real | `augmented` |
| `R6` | Las tres señales `< TAU_MEDIO` con cobertura suficiente | `organic` |
| `R7` | Zona gris, contradicción o cobertura insuficiente | `inconclusive` |

El orden es `R0`, `R1a`, `R1b`, `R2`, `R3`, `R4`, `R5`, `R6`, `R7`. Cuando hay
audio sintético y edición visual combinados, `R5` reporta la evidencia compuesta.

Compatibilidad To-Be:

- `synthetic` permite `satire_or_parody`, `impostor_content` y
  `fabricated_content`.
- `organic` excluye categorías de manipulación/fabricación.
- `augmented` excluye `fabricated_content`.
- `inconclusive` conserva la mejor lectura y exige revisión humana.

As-Is no aplica reglas R0–R7: mapea la evidencia directamente a la taxonomía
clásica.

---

## 8. Pruebas

Backend dentro de Docker (recomendado, no depende del host):

```powershell
docker compose run --rm test
docker compose run --rm test -m "not network"
docker compose run --rm test --cov=backend --cov-report=term-missing
```

Backend en local:

```powershell
$env:PYTHONPATH = "backend"
python -m pytest backend/tests -q
```

Frontend:

```powershell
cd frontend
pnpm typecheck
pnpm build
```

La suite cubre:

- reglas R0–R7, umbrales, determinismo y prioridades;
- restricciones de compatibilidad As-Is/To-Be;
- ingesta, caché de preproceso, agentes y orquestador;
- expedientes JSON/Markdown/HTML, escapado y lote comparativo;
- configuración, precedencia `.env`/YAML y CLI;
- API REST (subida, ruta existente, listado, detalle, descarga y errores);
- interfaz Streamlit legada con `AppTest`.

No se requiere GPU ni red: las pruebas usan agentes deterministas inyectados,
heurísticas y archivos temporales. Las pruebas marcadas `network` están
excluidas por defecto.

En GitHub Actions, `.github/workflows/ci.yml` valida Compose, construye la imagen
del backend, ejecuta `pytest`, corre `doctor`, hace un análisis de humo con un
video generado por `ffmpeg`, y para el frontend ejecuta `pnpm install
--frozen-lockfile`, `pnpm typecheck`, `pnpm build` y el build de la imagen Nginx.

### 8.1 Ramas y promoción

```text
feature/*  ->  dev  ->  test  ->  main
hotfix/*   ------------------->  main
```

| Rama | Propósito | Checks obligatorios sugeridos |
|---|---|---|
| `dev` | Integración diaria | CI completo |
| `test` | Validación previa | `Validate promotion path`, `Backend (build + pytest)`, `Frontend (pnpm build)` |
| `main` | Versión estable | Los mismos checks |

Configura la protección de ramas en GitHub:

1. `Settings → Branches → Add branch protection rule`.
2. Aplica la regla a `test` y `main`.
3. Activa **Require a pull request before merging**.
4. Activa **Require status checks to pass before merging** y selecciona los
   checks anteriores.
5. Activa **Require branches to be up to date before merging**.
6. Restringe force pushes y borrado de la rama.

---

## 9. Estructura del expediente

Cada expediente (`Dossier`) incluye:

- ID reproducible, SHA-256 y metadatos del video;
- modo (`As-Is` / `To-Be`);
- nivel de hibridación y regla activada (solo To-Be);
- categoría First Draft, definición, justificación y restricciones aplicadas;
- evidencia de visión (`S_man`, `S_gen`, cobertura, regiones XAI), audio
  (`S_aud`, lip sync, calidad, anomalías), texto (transcripción, afirmaciones,
  encuadre, banderas) y contraste externo;
- confianza, nivel de confianza y `requires_human_review`;
- estado de agentes, advertencias, limitaciones, configuración reproducible y
  tiempos.

Salida por video (CLI/exportadores):

```text
<sha12>_<modo>_<nombre>.json
<sha12>_<modo>_<nombre>.md
<sha12>_<modo>_<nombre>.html
```

Salida persistida por la API:

```text
data/outputs/dossiers/<id>.json
```

---

## 10. Solución de problemas

| Síntoma | Causa probable | Acción |
|---|---|---|
| `ffmpeg no esta disponible` | Imagen incompleta o comando fuera del contenedor | Reconstruye la imagen o instala `ffmpeg` en el host |
| `ffmpeg no esta disponible` en `.venv` | No esta en PATH del host | `winget install --id Gyan.FFmpeg -e` o define `FFMPEG_BINARY`/`FFPROBE_BINARY` absolutos en `.env` |
| `ModuleNotFoundError: app` al usar `.venv` | Falta `PYTHONPATH=backend` | Usa `scripts/dev_backend.ps1` o exporta `PYTHONPATH=backend` |
| Rebuild de Docker muy lento | Se reconstruye toda la imagen | Desarrolla con `.venv` (§3) o usa `docker-compose.dev.yml` (§3.4) |
| `cv2` sin `CascadeClassifier` | OpenCV 5 instalado (elimino la API Haar) | `pip install "opencv-python>=4.8,<5"` |
| `open() got ... 'metadata_errors'` | PyAV 19 con faster-whisper 1.2 | `pip install "av>=18,<19"` |
| `cublas64_12.dll is not found` | CTranslate2 no ve las DLL de CUDA de torch en Windows | Reinstala con `scripts/setup_venv.ps1` (torch CUDA); el backend registra `torch/lib` automáticamente |
| `OpenCV no disponible` | Dependencias no instaladas | `pip install -r requirements.txt` |
| `S_aud`/`S_man` nulos | Sin audio/rostro o modelos ausentes | Revisa `doctor` y descarga modelos |
| GPU no detectada | Driver/CUDA o falta el override | Usa `docker-compose.gpu.yml` y revisa `DEVICE` |
| Memoria GPU insuficiente | `large-v3`/modelos grandes | Usa modelos menores, `int8`, menos frames |
| `docker compose` pide `.env` | No existe el archivo | `copy .env.example .env` |
| Frontend muestra `API no disponible` | Backend apagado o puerto distinto | Revisa `http://localhost:8000/api/health` y `VITE_API_PROXY` |
| `pnpm install` falla por builds | Política estricta de pnpm 12 | Revisa `frontend/pnpm-workspace.yaml` (`allowBuilds`) |

### Límites conocidos

- Las puntuaciones `S_*` son probabilidades aproximadas, no veredictos.
- Sin pesos forenses validados, la heurística solo demuestra el flujo y la
  trazabilidad, no precisión forense.
- La ausencia de evidencia externa no prueba veracidad.
- La Matriz de First Draft es interpretativa; el expediente documenta la regla,
  la evidencia y los ajustes para auditoría.
- Toda decisión de alto impacto requiere revisión humana y contexto editorial.

---

## 11. Referencias internas

- `Indicaciones.md` / `Indicaciones2.md`: requisitos de la tesis.
- `config/thresholds.yaml`: umbrales y notas de diseño.
- `.env.example`: todas las variables documentadas.
- `requirements.txt`: dependencias del backend.
- `scripts/download_models.py`: descarga de modelos.
- `backend/core/taxonomy.py`: definiciones First Draft y compatibilidad.
- `backend/core/rules_engine.py`: implementación R0–R7.
- `backend/app/api.py`: contrato REST.
- `frontend/src/types.ts`: contrato TypeScript del expediente.
