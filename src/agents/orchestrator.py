"""Orquestador: ejecuta agentes, fusiona evidencia y clasifica As-Is/To-Be."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from typing import Any

from agents.audio_av_agent import AudioAVAgent
from agents.base import AgentContext, AgentRun, BaseAgent
from agents.fact_lookup import lookup_external_evidence
from agents.text_pln_agent import TextPLNAgent
from agents.vision_agent import VisionAgent
from config.settings import Settings
from core.rules_engine import (
    RuleSignals,
    evaluate_rules,
    thresholds_from_settings,
)
from core.schemas import (
    AgentReport,
    AgentStatus,
    AnalysisResult,
    AnalysisTimings,
    ConfidenceLevel,
    EvidenceBundle,
    ExternalEvidence,
    ExternalFactStatus,
    Mode,
    TaxonomyDecision,
)
from core.taxonomy import ClassificationSignals, classify_category
from core.utils import Stopwatch, clamp
from pipeline.ingest import ingest_video
from pipeline.preprocess import preprocess_video


class Orchestrator:
    def __init__(
        self,
        settings: Settings,
        *,
        vision: BaseAgent | None = None,
        audio: BaseAgent | None = None,
        text: BaseAgent | None = None,
    ) -> None:
        self.settings = settings
        self.vision = vision or VisionAgent()
        self.audio = audio or AudioAVAgent()
        self.text = text or TextPLNAgent()
        settings.ensure_directories()

    def analyze(
        self, video_path: str, modes: list[Mode] | tuple[Mode, ...] | None = None
    ) -> dict[Mode, AnalysisResult]:
        requested = list(modes) if modes else [self.settings.default_mode]
        selected: list[Mode] = []
        for mode in requested:
            if mode not in selected:
                selected.append(mode)

        total_watch = Stopwatch()
        ingest_watch = Stopwatch()
        ingest = ingest_video(video_path, self.settings)
        ingest_ms = ingest_watch.elapsed_ms

        preprocess_watch = Stopwatch()
        preprocess = preprocess_video(ingest, self.settings)
        preprocess_ms = preprocess_watch.elapsed_ms

        context = AgentContext(
            media=ingest.media,
            preprocess=preprocess,
            settings=self.settings,
        )
        runs = self._run_agents(context)

        external_watch = Stopwatch()
        try:
            external = lookup_external_evidence(runs["text"].evidence, self.settings)
        except Exception as exc:  # noqa: BLE001
            external = ExternalEvidence(
                status=ExternalFactStatus.ERROR,
                errors=[f"{type(exc).__name__}: {exc}"],
                notes=["La verificacion externa fallo y se excluye de la evidencia."],
            )
        external_ms = external_watch.elapsed_ms

        warnings: list[str] = []
        warnings.extend(ingest.warnings)
        warnings.extend(preprocess.warnings)
        for run in runs.values():
            warnings.extend(run.warnings)
            if run.report.error:
                warnings.append(f"{run.report.agent}: {run.report.error}")

        evidence = EvidenceBundle(
            vision=runs["vision"].evidence,
            audio=runs["audio_av"].evidence,
            text=runs["text"].evidence,
            external=external,
            warnings=_dedupe(warnings),
        )
        statuses = {name: run.report.status for name, run in runs.items()}

        mock = bool(self.settings.use_mock_models) or any(
            bool(getattr(run.evidence, "mock", False)) for run in runs.values()
        )
        if mock:
            warnings.append(
                "MODO MOCK activo: las puntuaciones son simuladas y no son evidencia forense."
            )

        rule_signals = self._rule_signals(evidence)
        threshold_watch = Stopwatch()
        threshold = thresholds_from_settings(self.settings)
        contradiction = _contradiction(evidence, self.settings)
        rule_signals.contradictory_signals = contradiction
        rule_signals.critical_failure = (
            statuses.get("vision") == AgentStatus.FAILED
            and statuses.get("audio_av") == AgentStatus.FAILED
        )

        rule_decision = None
        if Mode.TO_BE in selected:
            rule_decision = evaluate_rules(rule_signals, threshold)

        classification_signals = self._classification_signals(
            evidence, rule_signals, contradiction
        )
        fingerprint = self.settings.config_fingerprint()

        results: dict[Mode, AnalysisResult] = {}
        for mode in selected:
            if mode == Mode.TO_BE:
                hybrid = rule_decision.hybridization if rule_decision else None
            else:
                hybrid = None
            taxonomy = classify_category(
                mode,
                hybrid,
                classification_signals,
                tau_medio=self.settings.tau_medio,
                tau_alto=self.settings.tau_alto,
                confidence_low_threshold=self.settings.confidence_low_threshold,
            )
            confidence, review = _final_confidence_and_review(
                mode=mode,
                taxonomy=taxonomy,
                rule=rule_decision if mode == Mode.TO_BE else None,
                statuses=statuses,
                external=external,
                mock=mock,
                settings=self.settings,
            )
            timings = AnalysisTimings(
                ingest_ms=ingest_ms,
                preprocess_ms=preprocess_ms,
                vision_ms=runs["vision"].report.duration_ms,
                audio_ms=runs["audio_av"].report.duration_ms,
                text_ms=runs["text"].report.duration_ms,
                external_ms=external_ms,
                rules_ms=threshold_watch.elapsed_ms,
                total_ms=total_watch.elapsed_ms,
            )
            results[mode] = AnalysisResult(
                schema_version=self.settings.dossier_schema_version,
                video=ingest.media,
                mode=mode,
                rule=rule_decision if mode == Mode.TO_BE else None,
                classification=taxonomy,
                confidence=confidence,
                confidence_level=_confidence_level(confidence, self.settings),
                requires_human_review=review,
                evidence=evidence,
                agent_status=statuses,
                warnings=_dedupe(warnings),
                timings=timings,
                mock=mock,
                config_fingerprint=fingerprint,
            )
        return results

    def analyze_one(self, video_path: str, mode: Mode) -> AnalysisResult:
        return self.analyze(video_path, [mode])[mode]

    def compare(self, video_path: str) -> dict[Mode, AnalysisResult]:
        return self.analyze(video_path, [Mode.AS_IS, Mode.TO_BE])

    # ------------------------------------------------------------------
    def _run_agents(self, context: AgentContext) -> dict[str, AgentRun]:
        agents = {"vision": self.vision, "audio_av": self.audio, "text": self.text}
        executor = ThreadPoolExecutor(max_workers=3, thread_name_prefix="agent")
        futures = {
            name: executor.submit(agent.execute, context) for name, agent in agents.items()
        }
        runs: dict[str, AgentRun] = {}
        try:
            for name, future in futures.items():
                try:
                    runs[name] = future.result(timeout=self.settings.agent_timeout_seconds)
                except FuturesTimeoutError:
                    agent = agents[name]
                    runs[name] = AgentRun(
                        evidence=agent.fallback(),
                        report=AgentReport(
                            agent=name,
                            status=AgentStatus.FAILED,
                            duration_ms=self.settings.agent_timeout_seconds * 1000,
                            error="Tiempo de ejecucion agotado.",
                        ),
                        warnings=[f"Timeout del agente {name}."],
                    )
                except Exception as exc:  # noqa: BLE001
                    agent = agents[name]
                    runs[name] = AgentRun(
                        evidence=agent.fallback(),
                        report=AgentReport(
                            agent=name,
                            status=AgentStatus.FAILED,
                            error=f"{type(exc).__name__}: {exc}",
                        ),
                        warnings=[f"Fallo del agente {name}."],
                    )
        finally:
            executor.shutdown(wait=False, cancel_futures=True)
        return runs

    def _rule_signals(self, evidence: EvidenceBundle) -> RuleSignals:
        return RuleSignals(
            s_aud=evidence.audio.s_aud,
            s_gen=evidence.vision.s_gen,
            s_man=evidence.vision.s_man,
            lip_sync_score=evidence.audio.lip_sync_score,
            face_coverage=evidence.vision.face_coverage,
            audio_quality=evidence.audio.audio_quality,
            real_scene=evidence.vision.real_scene,
        )

    def _classification_signals(
        self,
        evidence: EvidenceBundle,
        signals: RuleSignals,
        contradictory: bool,
    ) -> ClassificationSignals:
        face_ok = (
            signals.face_coverage is not None
            and signals.face_coverage >= self.settings.min_face_coverage
        )
        audio_ok = (
            signals.audio_quality is not None
            and signals.audio_quality >= self.settings.min_audio_quality
            and signals.s_aud is not None
        )
        has_real_base = (
            face_ok
            and signals.real_scene is not False
            and signals.s_gen is not None
            and signals.s_gen < self.settings.tau_medio
        )
        return ClassificationSignals(
            s_aud=signals.s_aud,
            s_gen=signals.s_gen,
            s_man=signals.s_man,
            lip_sync_score=signals.lip_sync_score,
            face_coverage=signals.face_coverage,
            audio_quality=signals.audio_quality,
            has_real_base=has_real_base,
            coverage_sufficient=face_ok and audio_ok,
            contradictory_signals=contradictory,
            external_status=evidence.external.status,
            flags=dict(evidence.text.flags),
            claims_count=len(evidence.text.claims),
        )


def _contradiction(evidence: EvidenceBundle, settings: Settings) -> bool:
    face_ok = (
        evidence.vision.face_coverage is not None
        and evidence.vision.face_coverage >= settings.min_face_coverage
    )
    lip_sync = evidence.audio.lip_sync_score
    if not face_ok or lip_sync is None or lip_sync >= settings.lip_sync_threshold:
        return False
    values = [evidence.audio.s_aud, evidence.vision.s_gen, evidence.vision.s_man]
    if all(value is not None and value < settings.tau_medio for value in values):
        return True
    return False


def _final_confidence_and_review(
    *,
    mode: Mode,
    taxonomy: TaxonomyDecision,
    rule: Any,
    statuses: dict[str, AgentStatus],
    external: ExternalEvidence,
    mock: bool,
    settings: Settings,
) -> tuple[float, bool]:
    if mode == Mode.TO_BE and rule is not None:
        confidence = round(clamp(min(rule.confidence, taxonomy.confidence)), 3)
        review = bool(rule.requires_human_review or taxonomy.requires_human_review)
    else:
        confidence = taxonomy.confidence
        review = bool(taxonomy.requires_human_review)

    review = review or confidence < settings.confidence_low_threshold
    degraded = any(
        status in {AgentStatus.FAILED, AgentStatus.DEGRADED}
        for status in statuses.values()
    )
    skipped = any(status == AgentStatus.SKIPPED for status in statuses.values())
    review = review or degraded or skipped or mock
    if external.status == ExternalFactStatus.ERROR:
        review = True
    return confidence, review


def _confidence_level(value: float, settings: Settings) -> ConfidenceLevel:
    if value < settings.confidence_low_threshold:
        return ConfidenceLevel.LOW
    if value >= settings.confidence_high_threshold:
        return ConfidenceLevel.HIGH
    return ConfidenceLevel.MEDIUM


def _dedupe(items: list[str]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        if not item:
            continue
        if item in seen:
            continue
        seen.add(item)
        result.append(item)
    return result
