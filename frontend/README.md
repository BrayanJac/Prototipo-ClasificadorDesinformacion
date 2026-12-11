# Frontend

Interfaz web (React + TypeScript + Vite) para subir/seleccionar videos, ejecutar el análisis y ver el expediente.

## Estructura

```text
frontend/
├── src/
│   ├── api.ts                 # Cliente de la API
│   ├── types.ts               # Tipos compartidos (dossier/respuestas)
│   ├── utils.ts               # Formateo y utilidades de UI
│   ├── App.tsx                # Estado principal y composición de la pantalla
│   ├── components/
│   │   ├── DossierView.tsx    # Vista del resultado/expediente
│   │   ├── LoadingReview.tsx  # Indicador de análisis en curso
│   │   ├── Metric.tsx         # Tarjeta de métrica
│   │   └── RuleTrack.tsx      # Visualización de reglas R0-R7
│   ├── styles.css             # Estilos
│   └── main.tsx               # Entrada
├── index.html
├── package.json
└── vite.config.ts
```

## Ejecución local

Requiere Node.js 22+ y `pnpm`.

```powershell
cd frontend
corepack enable
pnpm install
pnpm dev
```

UI: `http://localhost:5173`

El proxy de Vite reenvía `/api` al backend (`http://localhost:8000` por defecto, configurable con `VITE_API_PROXY`).

## Comandos

```powershell
pnpm dev        # desarrollo
pnpm typecheck  # verificación TypeScript
pnpm build      # build de producción
pnpm preview    # vista previa del build
```

## Notas

- El nombre del archivo subido se conserva (no se antepone fecha).
- Durante el análisis se bloquean las acciones de inicio/carga para evitar ejecuciones duplicadas.
- El historial se muestra/oculta con el botón "Ver historial".
