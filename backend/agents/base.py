"""Contrato comun de agentes y manejo uniforme de fallos."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from core.schemas import (
    AgentReport,
    AgentStatus,
    MediaMetadata,
    PreprocessResult,
)
from core.utils import Stopwatch


@dataclass(slots=True)
class AgentContext:
    media: MediaMetadata
    preprocess: PreprocessResult
    settings: Any

    @property
    def sha256(self) -> str:
        return self.media.sha256


@dataclass(slots=True)
class AgentRun:
    evidence: Any
    report: AgentReport
    warnings: list[str]


class BaseAgent(ABC):
    """Ejecuta un agente y convierte cualquier excepcion en un reporte fallido."""

    name = "base"

    def execute(self, context: AgentContext) -> AgentRun:
        watch = Stopwatch()
        try:
            evidence, status, warnings, error = self._run(context)
        except Exception as exc:  # noqa: BLE001 - el orquestador debe sobrevivir
            evidence = self.fallback()
            status = AgentStatus.FAILED
            warnings = []
            error = f"{type(exc).__name__}: {exc}"
        report = AgentReport(
            agent=self.name,
            status=status,
            duration_ms=watch.elapsed_ms,
            error=error,
            warnings=warnings,
        )
        return AgentRun(evidence=evidence, report=report, warnings=warnings)

    @abstractmethod
    def _run(
        self, context: AgentContext
    ) -> tuple[Any, AgentStatus, list[str], str | None]:
        """Devuelve (evidencia, estado, warnings, error)."""

    @abstractmethod
    def fallback(self) -> Any:
        """Evidencia vacia si el agente falla por completo."""
