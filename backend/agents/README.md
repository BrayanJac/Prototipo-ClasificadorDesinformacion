# Agentes (`backend/agents`)

Agentes de análisis que producen evidencia tipada (`core/schemas.py`). El orquestador los ejecuta y la decisión final la toman las reglas/taxonomía (fusión tardía), no un único modelo.

## Estructura

```text
agents/
├── base.py                 # Contrato BaseAgent + AgentContext/AgentRun
├── orchestrator.py         # Ejecuta agentes, consulta evidencia externa, aplica reglas
├── audio/                  # Audio + coherencia audiovisual
│   ├── audio_av_agent.py   # S_aud, lip-sync, calidad, anomalías; fusión AASIST+RawNet2
│   ├── aasist_net.py       # Arquitectura AASIST
│   └── rawnet2_net.py      # Arquitectura RawNet2
├── vision/                 # Señales visuales
│   ├── vision_agent.py     # S_man, S_gen, cobertura facial, regiones; fusión por máximo
│   ├── xception_net.py
│   ├── effort_net.py
│   └── lipforensics_net.py
└── text/                   # Texto/PLN + contraste externo
    ├── text_pln_agent.py   # ASR (faster-whisper/whisper) + extracción heurística de claims
    ├── fact_lookup.py      # Orquesta la verificación externa local
    ├── evidence_retriever.py # Recupera evidencia desde Wikipedia (API pública, sin API key)
    └── fact_verifier.py    # Verifica claim↔evidencia con NLI local
```

## Notas

- **Degradación controlada**: si un modelo no está disponible o falla, el agente cae a heurística y se marca `degraded` (nunca éxito silencioso). La ausencia de evidencia externa (`not_found`) no equivale a "verdadero".
- **GPU**: las inferencias pesadas se serializan con `core/gpu.py` (`GPU_LOCK`) para evitar OOM en GPUs de 4 GB. AASIST corre en CPU; Xception/Effort/LipForensics se fuerzan a CPU en el agente de visión.
- **Verificación de contenido (sin API key)**: `text/fact_lookup.py` consulta Wikipedia (sin token) y usa un modelo NLI local para clasificar la relación evidencia↔afirmación (`supported` / `refuted` / `not_enough_evidence`). Se activa con `ENABLE_EXTERNAL_FACTCHECK=true`.
- **Modelos**: los checkpoints se descubren en `models/` o por variables en `config/settings.py`. Los pesos no se versionan.
