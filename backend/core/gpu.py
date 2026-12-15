"""Serializa el uso intensivo de GPU entre agentes.

El orquestador ejecuta agentes en paralelo. En una GPU de 4 GB, cargar VideoMAE
y Whisper al mismo tiempo puede provocar OOM. Este candado deja que los agentes
de CPU sigan en paralelo, pero garantiza que las inferencias/modelos de GPU no
coincidan.
"""

from __future__ import annotations

import threading

GPU_LOCK = threading.RLock()
