"""Construccion del Expediente de Verificacion a partir de un Analisis."""

from __future__ import annotations

from config.settings import Settings
from core.schemas import (
    AnalysisResult,
    ConfigSnapshot,
    Dossier,
    Mode,
    ModelBackend,
    RuleId,
)
from core.utils import safe_slug


def config_snapshot(settings: Settings) -> ConfigSnapshot:
    return ConfigSnapshot(
        device=settings.device,
        resolved_device=settings.resolved_device,
        thresholds=settings.thresholds(),
        models=settings.models(),
        paths={
            "data": str(settings.data_dir),
            "cache": str(settings.cache_dir),
            "outputs": str(settings.output_dir),
        },
        external_factcheck=settings.enable_external_factcheck,
        sample_fps=settings.sample_fps,
        max_frames=settings.max_frames,
        audio_sample_rate=settings.audio_sample_rate,
        fingerprint=settings.config_fingerprint(),
    )


def _dossier_id(result: AnalysisResult) -> str:
    mode = "asis" if result.mode == Mode.AS_IS else "tobe"
    return f"FD-{mode}-{result.video.sha256[:12]}-{result.config_fingerprint[:6]}"


def build_dossier(result: AnalysisResult, settings: Settings) -> Dossier:
    rule = result.rule
    if result.mode == Mode.AS_IS or rule is None:
        rule_id = RuleId.AS_IS
        rule_explanation = (
            "Modo As-Is: la categoria se asigna mediante mapeo directo de evidencia "
            "técnica y semántica, sin operar la dimension de hibridacion tecnologica."
        )
        hybridization = None
        secondary = None
        tags: list[str] = ["as_is_direct_mapping"]
    else:
        rule_id = rule.rule_id
        rule_explanation = rule.explanation
        hybridization = rule.hybridization
        secondary = rule.secondary_hybridization
        tags = list(rule.evidence_tags)

    notes = list(result.classification.constraints_applied)
    if not notes:
        notes = ["Sin restricciones de compatibilidad aplicadas."]

    limitations = [
        "Las puntuaciones S_aud, S_gen, S_man y lip_sync son probabilidades "
        "aproximadas, no veredictos absolutos.",
        "La ausencia de coincidencias externas ('not_found') no demuestra que una "
        "afirmacion sea verdadera.",
        "La Matriz de First Draft es interpretativa: el expediente documenta la "
        "regla, la evidencia y los ajustes para permitir auditoria.",
    ]
    if result.mode == Mode.AS_IS:
        limitations.append(
            "As-Is no calcula hibridacion tecnologica; por diseño puede asignar "
            "categorias que presuponen una base real sin verificarla."
        )
    backends = {
        result.evidence.vision.backend,
        result.evidence.audio.backend,
    }
    if ModelBackend.HEURISTIC in backends or ModelBackend.HEURISTIC_GPU in backends:
        limitations.append(
            "Uno o mas agentes usaron una linea base heuristica al no disponer de "
            "pesos forenses validados; el resultado requiere revision."
        )
    vision_notes = " ".join(result.evidence.vision.notes or [])
    if "S_man heurístico" in vision_notes:
        limitations.append(
            "La deteccion de manipulacion facial localizada (S_man) uso una linea "
            "base heuristica aunque S_gen provenga de un modelo real; interpretar "
            "S_man con cautela."
        )
    if result.evidence.vision.backend == ModelBackend.TRANSFORMERS:
        limitations.append(
            "VideoMAE solo reconoce la generacion visual dentro de su corpus de "
            "entrenamiento; un S_gen bajo no prueba autenticidad ni descarta "
            "generadores fuera de su distribucion."
        )
    if result.evidence.audio.backend == ModelBackend.PYTORCH:
        limitations.append(
            "AASIST fue entrenado en ASVspoof2019 LA; su generalizacion a audio "
            "real comprimido o de redes sociales es limitada y no descarta por si "
            "sola una edicion."
        )
    if result.evidence.external.disabled:
        limitations.append(
            "La verificacion externa estuvo deshabilitada (configuracion)."
        )
    if result.evidence.external.status.value in {"error", "not_found"}:
        limitations.append(
            "El contraste externo no aporto coincidencias concluyentes; no se infiere "
            "veracidad ni falsedad a partir de ello."
        )

    warnings = list(result.warnings)
    if result.requires_human_review:
        warnings.append("requires_human_review=true: revisar antes de usar como decision.")

    return Dossier(
        schema_version=settings.dossier_schema_version,
        id=_dossier_id(result),
        generated_at=result.generated_at,
        video=result.video,
        mode=result.mode,
        hybridization=hybridization,
        rule_id=rule_id,
        rule_explanation=rule_explanation,
        secondary_hybridization=secondary,
        rule_evidence_tags=tags,
        category=result.classification.category,
        category_label=result.classification.category_label,
        category_definition=result.classification.definition,
        category_rationale=result.classification.rationale,
        compatibility_notes=notes,
        confidence=result.confidence,
        confidence_level=result.confidence_level,
        requires_human_review=result.requires_human_review,
        evidence=result.evidence,
        external_fact_status=result.evidence.external.status,
        agent_status=result.agent_status,
        warnings=warnings,
        limitations=limitations,
        config=config_snapshot(settings),
        timings=result.timings,
    )


def dossier_slug(dossier: Dossier) -> str:
    mode = "asis" if dossier.mode == Mode.AS_IS else "tobe"
    return safe_slug(f"{dossier.video.sha256[:12]}_{mode}_{dossier.video.filename}", 110)
