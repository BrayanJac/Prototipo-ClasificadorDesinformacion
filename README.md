# Prototipo de clasificación de desinformación audiovisual

[![CI](https://github.com/BrayanJac/Prototipo-ClasificadorDesinformacion/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/BrayanJac/Prototipo-ClasificadorDesinformacion/actions/workflows/ci.yml)

Prototipo de tesis que clasifica videos de desinformación audiovisual comparando
dos configuraciones de la Matriz de First Draft:

- **As-Is**: taxonomía clásica de ocho categorías, sin operar explícitamente la
  dimensión de hibridación tecnológica.
- **To-Be**: determinación previa de la hibridación (`organic`, `augmented`,
  `synthetic`, `inconclusive`) mediante el motor determinista **R0–R7**
  (con `R1a` y `R1b`) y posterior asignación de categoría con **restricciones de
  compatibilidad taxonómica**.

El mismo video se procesa una sola vez (ingesta, preproceso y agentes) y se emiten
dos expedientes comparables. La hipótesis central es que To-Be evita categorías
que presuponen una base real cuando la evidencia técnica indica generación
sintética pura (por ejemplo, un registro `synthetic` no puede ser
`contenido manipulado` ni `falso contexto`).

> **Ejecución oficial: solo Docker.** No se requiere Python, `ffmpeg` ni librerías
> del sistema en el host. Todo corre dentro de la imagen.

---

## 1. Arquitectura

```text
prototipo/
├── requirements.txt
├── .env.example
├── .gitignore
├── .dockerignore
├── Dockerfile
├── docker-compose.yml
├── docker-compose.gpu.yml
├── README.md
├── config/
│   └── thresholds.yaml
├── backend/
│   ├── agents/
│   │   ├── audio_av_agent.py    # S_aud, lip sync, calidad, anomalías
│   │   ├── base.py
│   │   ├── fact_lookup.py       # Google Fact Check
│   │   ├── orchestrator.py      # Supervisión y fusión
│   │   ├── text_pln_agent.py    # Whisper + PLN heurístico
│   │   └── vision_agent.py      # S_man, S_gen, face_coverage, XAI
│   ├── app/
│   │   ├── cli.py
│   │   └── ui_streamlit.py
│   ├── config/
│   │   └── settings.py          # Settings tipados, .env, YAML, DEVICE=auto
│   ├── core/
│   │   ├── rules_engine.py      # Fusión determinista R0-R7
│   │   ├── schemas.py           # Modelos Pydantic compartidos
│   │   ├── taxonomy.py          # First Draft + compatibilidad
│   │   ├── utils.py
│   │   └── version.py
│   ├── dossier/
│   │   ├── batch.py             # Lote y métricas As-Is vs To-Be
│   │   ├── builder.py           # AnalysisResult -> Dossier
│   │   └── exporters.py         # JSON, Markdown, HTML
│   ├── pipeline/
│   │   ├── cache.py
│   │   ├── ingest.py            # SHA-256 y metadatos
│   │   └── preprocess.py        # Fotogramas + audio + caché
│   └── tests/
└── data/               # local, NO se versiona
    ├── samples/
    ├── cache/
    ├── outputs/
    └── uploads/
```

> `data/` puede contener videos y muestras sensibles. Por eso **toda la carpeta
> está en `.gitignore`** y no se sube al repositorio. Cada persona la crea
> localmente (Docker genera las subcarpetas al iniciar).

`backend/` se instala como paquetes de espacio de nombres (PEP 420): **no hay
`__init__.py`**. Los imports son absolutos (`from core.schemas import ...`) y el
punto de entrada es `app.cli:main`.

Flujo:

```text
video
  -> ingesta (SHA-256, metadatos)
  -> preproceso (fotogramas muestreados, audio WAV, caché por hash)
  -> agentes en paralelo (visión, audio/AV, texto/PLN)
  -> contraste externo (Google Fact Check)
  -> reglas R0-R7 (solo To-Be)
  -> taxonomía First Draft (As-Is directa / To-Be con restricciones)
  -> expediente JSON + Markdown + HTML
```

Los imports pesados (`torch`, `cv2`, `faster_whisper`, `transformers`) son
perezosos. Sin pesos o sin `ffmpeg`, el sistema degrada de forma explícita:
marca `degraded`, registra advertencias y fuerza revisión humana cuando
corresponde.

---

## 2. Inicio rápido con Docker

Requisitos:

- Docker Engine 24+ y Docker Compose v2.
- GPU opcional: driver NVIDIA + NVIDIA Container Toolkit.

Abre una terminal en la raíz del proyecto (`prototipo/`) y ejecuta:

```powershell
copy .env.example .env
docker compose build
```

Build completo (incluye modelos ML, Streamlit y pruebas):

```powershell
docker compose build
```

Build ligero para demos o CI (sin pesos ML):

```powershell
$env:INSTALL_EXTRAS = "ui,dev"
docker compose build
```

> `data/` es local y no se versiona: no hace falta crearla a mano. Docker monta
> `./data:/app/data` y el `Dockerfile` prepara `samples/`, `cache/`, `outputs/`
> y `uploads/` dentro de la imagen. Si la carpeta no existe en el host, Compose
> la crea al levantar el servicio.

Verificación del entorno:

```powershell
docker compose run --rm cli doctor
docker compose run --rm cli doctor --json
docker compose run --rm cli config
```

`doctor` revisa Python, dependencias, `ffmpeg`/`ffprobe`, GPU, permisos de
escritura en `/app/data`, verificación externa y, opcionalmente, red.
Devuelve código de salida `1` si falta un requisito marcado como obligatorio.

---

## 3. Configuración `.env`

Copia `.env.example` a `.env`. Docker Compose lo inyecta en los servicios y el
volumen `./data:/app/data` conserva caché, muestras y expedientes.

La precedencia es:

1. Variables de entorno reales.
2. Archivo `.env`.
3. `config/thresholds.yaml` (solo umbrales no definidos por entorno).
4. Defaults del código.

### 3.1 Umbrales y lógica

|| Variable | Default | Uso |
||---|---:|---|
|| `TAU_MEDIO` | `0.45` | Límite inferior de zona gris |
|| `TAU_ALTO` | `0.75` | Umbral de señal fuerte |
|| `MIN_FACE_COVERAGE` | `0.25` | Cobertura facial mínima |
|| `MIN_AUDIO_QUALITY` | `0.30` | Calidad mínima de audio |
|| `LIP_SYNC_THRESHOLD` | `0.50` | Desincronización labial |
|| `CONFIDENCE_LOW_THRESHOLD` | `0.55` | Confianza baja -> revisión |
|| `CONFIDENCE_HIGH_THRESHOLD` | `0.75` | Confianza alta |

`TAU_MEDIO < TAU_ALTO` y `CONFIDENCE_LOW_THRESHOLD <= CONFIDENCE_HIGH_THRESHOLD`
se validan al cargar la configuración.

### 3.2 Hardware y preprocesamiento

|| Variable | Default | Notas |
||---|---|---|
|| `DEVICE` | `auto` | `auto` detecta CUDA/MPS y cae a CPU |
|| `SAMPLE_FPS` | `1.5` | Muestreo de fotogramas |
|| `MAX_FRAMES` | `120` | Tope de fotogramas |
|| `AUDIO_SAMPLE_RATE` | `16000` | Audio mono para ASR/análisis |
|| `ALLOW_HEURISTIC_FALLBACK` | `true` | Si un modelo falla, heurística declarada |

Los modelos se descargan automáticamente usando el script `scripts/download_models.py`.

### 3.3 Rutas

|| Variable | Default |
||---|---|
|| `DATA_DIR` | `./data` |
|| `CACHE_DIR` | `./data/cache` |
|| `OUTPUT_DIR` | `./data/outputs` |
|| `UPLOADS_DIR` | `./data/uploads` |
|| `MODELS_DIR` | `./models` |
|| `THRESHOLDS_FILE` | `config/thresholds.yaml` |

**Descarga de modelos:**

Para descargar todos los modelos configurados al directorio `models/`:

```bash
# Después de instalar dependencias
python scripts/download_models.py

# O usando el comando instalado
disinfo-download-models

# Opciones disponibles
python scripts/download_models.py --models-dir ./models --device cuda
```

Los modelos se guardan en:
- `models/whisper/` - Modelos Faster-Whisper
- `models/huggingface_cache/` - Modelos de HuggingFace (visión, audio)

El script configura automáticamente las variables de entorno para que todas las librerías usen este directorio centralizado en lugar de `~/.cache/huggingface/`.

Dentro del contenedor, `DATA_DIR=/app/data`. Las rutas relativas se resuelven
contra la raíz del proyecto.

---

## 4. Motor de reglas R0–R7

|| Regla | Condición resumida | Hibridación |
||---|---|---|
|| `R0` | Sin rostro usable ni audio analizable, o fallo crítico | `inconclusive` |
|| `R1a` | `S_aud >= TAU_ALTO` sobre base real sin edición fuerte | `augmented` |
|| `R1b` | `S_aud >= TAU_ALTO` sin base real de cámara | `synthetic` |
|| `R2` | `S_gen >= TAU_ALTO` y `S_man < TAU_ALTO` | `synthetic` |
|| `R3` | `S_gen` y `S_man >= TAU_ALTO` | `synthetic` (+ `augmented` secundario) |
|| `R4` | `S_man >= TAU_ALTO`, `S_gen < TAU_MEDIO`, sin audio alto | `augmented` |
|| `R5` | Audio alto + edición visual/desincronización sobre base real | `augmented` |
|| `R6` | Las tres señales `< TAU_MEDIO` con cobertura suficiente | `organic` |
|| `R7` | Zona gris, contradicción o cobertura insuficiente | `inconclusive` |

El orden es `R0`, `R1a`, `R1b`, `R2`, `R3`, `R4`, `R5`, `R6`, `R7`. Cuando hay
audio sintético y edición visual combinados, `R5` reporta la evidencia compuesta.
`config/thresholds.yaml` documenta los parámetros y notas de diseño.

Compatibilidad To-Be:

- `synthetic` permite `satire_or_parody`, `impostor_content` y
  `fabricated_content`.
- `organic` excluye categorías de manipulación/fabricación.
- `augmented` excluye `fabricated_content`.
- `inconclusive` conserva la mejor lectura y exige revisión humana.

---

## 5. Uso

Todos los comandos se ejecutan en el contenedor. Las rutas internas empiezan con
`/app/data`, que corresponde a `./data` en el host.

### 5.1 Un video

```powershell
# Modo por defecto (DEFAULT_MODE)
docker compose run --rm cli analyze /app/data/samples/video.mp4

# Comparar ambos modos en una sola pasada
docker compose run --rm cli analyze /app/data/samples/video.mp4 --mode both

# Solo As-Is o solo To-Be
docker compose run --rm cli analyze /app/data/samples/video.mp4 --mode as-is
docker compose run --rm cli analyze /app/data/samples/video.mp4 --mode to-be
```

Opciones útiles:

```powershell
docker compose run --rm cli analyze /app/data/samples/video.mp4 `
  --mode both `
  --tau-medio 0.40 `
  --tau-alto 0.80 `
  --formats json,md,html `
  --output /app/data/outputs/tesis `
  --fail-on-review
```

- `--fail-on-review` devuelve código `3` si se requiere revisión.
- `--print-json` imprime los expedientes JSON en stdout.
- `--no-export` no escribe archivos.

Los expedientes quedan en el host:

```text
data/outputs/<sha12>_<modo>_<nombre>.json
data/outputs/<sha12>_<modo>_<nombre>.md
data/outputs/<sha12>_<modo>_<nombre>.html
```

### 5.2 Lote con métricas comparativas

```powershell
docker compose run --rm cli batch /app/data/samples --recursive --limit 20
docker compose run --rm cli batch /app/data/samples --output /app/data/outputs/lote_demo
```

Cada lote genera:

```text
data/outputs/<timestamp>_<nombre>/
├── dossiers/          # JSON, MD y HTML por video y modo
├── metrics.json       # BatchMetrics tipado
├── comparison.csv     # Una fila por video
└── summary.md         # Lectura comparativa
```

Métricas incluidas: acuerdo de categoría, cambios de categoría, confianza media
y mediana por modo, tasa de revisión humana, distribución de categorías,
distribución de hibridación/reglas y duración media.

### 5.3 Interfaz Streamlit

```powershell
docker compose up ui
# http://localhost:8501
```

La interfaz permite:

- subir un video o indicar una ruta dentro de `/app/data`;
- ajustar umbrales, `DEVICE`, verificación externa y parámetros de
  preprocesamiento;
- comparar As-Is frente a To-Be;
- revisar evidencia por agente, regiones XAI, transcripción, afirmaciones y
  contraste externo;
- descargar JSON, Markdown y HTML de cada expediente.

### 5.4 Muestras de prueba

Como `data/` no se versiona, las muestras se crean de forma local. Puedes generar
un clip sintético con `ffmpeg` (dentro del contenedor) o copiar tus propios videos
a `data/samples/` en el host.

---

## 6. Docker: CPU, GPU y build

Características:

- `ffmpeg`, `ffprobe` y `libsndfile1` dentro de la imagen.
- Variables desde `.env`.
- Volumen persistente `./data:/app/data`.
- CPU por defecto; GPU mediante el override `docker-compose.gpu.yml`.
- `shm_size` ampliado para cargas multimodales.

### 6.1 GPU

Requisitos:

1. Driver NVIDIA actualizado en el host.
2. [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/).
3. Docker Compose moderno con soporte `gpus: all`.

Prueba:

```bash
docker run --rm --gpus all nvidia/cuda:12.1.1-base-ubuntu22.04 nvidia-smi
```

Con GPU, añade el override a cualquier comando:

```powershell
docker compose -f docker-compose.yml -f docker-compose.gpu.yml run --rm cli doctor
docker compose -f docker-compose.yml -f docker-compose.gpu.yml run --rm cli analyze /app/data/samples/video.mp4 --mode both
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up ui
```

Sin GPU no uses el override: `docker-compose.yml` funciona en CPU y
`DEVICE=auto` cae a `cpu`. Los wheels de PyTorch para Linux publicados en PyPI
incluyen soporte CUDA; para una versión CUDA concreta, ajusta la instalación en
el `Dockerfile`.

Instalación local con pip:

```bash
pip install -r requirements.txt
```

---

## 7. Pruebas

La suite corre dentro de la imagen, sin depender del host:

```powershell
docker compose run --rm test
docker compose run --rm test -m "not network"
docker compose run --rm test --cov=src --cov-report=term-missing
```

Las pruebas cubren:

- reglas R0–R7, umbrales, determinismo y prioridades;
- restricciones de compatibilidad As-Is/To-Be;
- ingesta, caché de preproceso, agentes y orquestador;
- expedientes JSON/Markdown/HTML, escapado y lote comparativo;
- carga de configuración, precedencia de `.env`/YAML y CLI;
- interfaz Streamlit con `AppTest`.

No se requiere GPU ni red: el entorno de pruebas usa heurísticas y archivos
temporales. Las pruebas marcadas `network` están excluidas por defecto.

En GitHub Actions, `.github/workflows/ci.yml` valida Compose, construye la imagen
ligera (`ui,dev`), ejecuta `pytest`, corre `doctor` y hace un análisis de humo.
Como `data/` no se versiona, el video de humo se **genera en tiempo de
ejecución** con `ffmpeg` dentro de la imagen.

### 7.1 Ramas y promoción

El flujo de trabajo es:

```text
feature/*  ->  dev  ->  test  ->  main
hotfix/*   ------------------->  main
```

|| Rama | Propósito | Checks obligatorios para fusionar |
||---|---|---|
|| `dev` | Integración de trabajo diario | CI (build + pruebas) |
|| `test` | Validación previa a producción; solo acepta PRs desde `dev` | `Validate promotion path`, `Build container image`, `Build and test (Docker, CPU)` |
|| `main` | Versión estable; solo acepta PRs desde `test` o `hotfix/*` | `Validate promotion path`, `Build container image`, `Build and test (Docker, CPU)` |

El job `Validate promotion path` rechaza cualquier PR que no respete esa ruta.
Para que las reglas se apliquen de verdad, configura la protección de ramas en
GitHub:

1. `Settings → Branches → Add branch protection rule`.
2. Aplica la regla a `test` y a `main`.
3. Activa **Require a pull request before merging**.
4. Activa **Require status checks to pass before merging** y selecciona:
   `Validate promotion path`, `Build container image` y
   `Build and test (Docker, CPU)`.
5. Activa **Require branches to be up to date before merging**.
6. Restringe force pushes y borrado de la rama.

---

## 8. Estructura del expediente

Cada expediente (`Dossier`) incluye:

- ID reproducible, SHA-256 y metadatos del video;
- modo (`As-Is` / `To-Be`);
- nivel de hibridación y regla activada;
- categoría First Draft, definición, justificación y restricciones aplicadas;
- evidencia de visión (`S_man`, `S_gen`, cobertura, regiones XAI), audio
  (`S_aud`, lip sync, calidad, anomalías), texto (transcripción, afirmaciones,
  encuadre, banderas) y contraste externo;
- confianza, nivel de confianza y `requires_human_review`;
- estado de agentes, advertencias, limitaciones, configuración reproducible y
  tiempos.

Salida por video:

```text
<sha12>_<modo>_<nombre>.json
<sha12>_<modo>_<nombre>.md
<sha12>_<modo>_<nombre>.html
```

---

## 9. Solución de problemas

|| Síntoma | Causa probable | Acción |
||---|---|---|
|| `ffmpeg no esta disponible` | Imagen incompleta o comando fuera del contenedor | Reconstruye la imagen y ejecuta con `docker compose run` |
|| `OpenCV no disponible` | Dependencias no instaladas | Reinstala con `pip install -r requirements.txt` |
|| `S_aud`/`S_man` nulos | Sin audio/rostro o modelos ausentes | Revisa `doctor` y descarga modelos con el script |
|| GPU no detectada | Driver/CUDA o falta el override | Usa `docker-compose.gpu.yml` y revisa `DEVICE` |
|| Memoria GPU insuficiente | `large-v3`/modelos grandes | Usa modelos menores, `int8`, menos frames |
|| `docker compose` pide `.env` | No existe el archivo | `copy .env.example .env` |

### Límites conocidos

- Las puntuaciones `S_*` son probabilidades aproximadas, no veredictos.
- Sin pesos forenses validados, la heurística solo demuestra el flujo y la
  trazabilidad, no precisión forense.
- La ausencia de evidencia externa no prueba veracidad.
- La Matriz de First Draft es interpretativa; el expediente documenta la regla,
  la evidencia y los ajustes para auditoría.
- Toda decisión de alto impacto requiere revisión humana y contexto editorial.

---

## 10. Referencias internas

- `Indicaciones.md` (raíz del repositorio): requisitos originales de la tesis.
- `config/thresholds.yaml`: umbrales y notas de diseño.
- `.env.example`: todas las variables documentadas.
- `requirements.txt`: dependencias del proyecto.
- `scripts/download_models.py`: script para descargar los modelos necesarios.
- `backend/core/taxonomy.py`: definiciones First Draft y compatibilidad.
- `backend/core/rules_engine.py`: implementación R0–R7.
