"""Motor determinista de fusion tardia R0-R7.

Entradas: S_aud, S_gen, S_man, lip_sync_score, cobertura y calidad.
Salida: nivel de hibridacion + regla + evidencia + confianza.

Las reglas se evaluan en el orden R0, R1a, R1b, R2, R3, R4, R5, R6, R7.
R4 exige que el audio no este en nivel alto; cuando audio sintetico y edicion
visual coexisten, R5 reporta la evidencia combinada.
"""

from __future__ import annotations

from typing import Any

from pydantic import Field

from core.schemas import BaseSchema, Hybridization, RuleDecision, RuleId
from core.utils import clamp


class RuleThresholds(BaseSchema):
    tau_medio: float = Field(default=0.51, ge=0, le=1)
    tau_alto: float = Field(default=0.75, ge=0, le=1)
    # Umbrales visuales calibrados por eje; evitar que un solo TAU_MEDIO
    # obligue a todas las muestras a zona gris.
    tau_gen_alto: float = Field(default=0.52, ge=0, le=1)
    tau_man_medio: float = Field(default=0.28, ge=0, le=1)
    tau_man_alto: float = Field(default=0.68, ge=0, le=1)
    min_face_coverage: float = Field(default=0.25, ge=0, le=1)
    min_audio_quality: float = Field(default=0.30, ge=0, le=1)
    lip_sync_threshold: float = Field(default=0.50, ge=0, le=1)
    confidence_low_threshold: float = Field(default=0.55, ge=0, le=1)


class RuleSignals(BaseSchema):
    s_aud: float | None = Field(default=None, ge=0, le=1)
    s_gen: float | None = Field(default=None, ge=0, le=1)
    s_man: float | None = Field(default=None, ge=0, le=1)
    lip_sync_score: float | None = Field(default=None, ge=0, le=1)
    face_coverage: float | None = Field(default=None, ge=0, le=1)
    audio_quality: float | None = Field(default=None, ge=0, le=1)
    real_scene: bool | None = None
    critical_failure: bool = False
    contradictory_signals: bool = False
    # Señal D3 integrada al canal S_gen (se conserva para trazabilidad).
    s_gen_d3: float | None = Field(default=None, ge=0, le=1)


def _fmt(value: float | None) -> str:
    return "n/d" if value is None else f"{value:.2f}"


def _high_confidence(value: float, tau_alto: float, base: float = 0.78) -> float:
    if tau_alto >= 1.0:
        return 0.95
    margin = (value - tau_alto) / (1.0 - tau_alto)
    return round(clamp(base + 0.18 * margin, 0.0, 0.98), 3)


def _decision(
    rule_id: RuleId,
    hybridization: Hybridization,
    explanation: str,
    confidence: float,
    tags: list[str],
    signals: dict[str, Any],
    thresholds: RuleThresholds,
    *,
    secondary: Hybridization | None = None,
    requires_human_review: bool | None = None,
    gray_zone: bool = False,
) -> RuleDecision:
    review = (
        requires_human_review
        if requires_human_review is not None
        else confidence < thresholds.confidence_low_threshold
    )
    return RuleDecision(
        rule_id=rule_id,
        hybridization=hybridization,
        secondary_hybridization=secondary,
        evidence_tags=tags,
        explanation=explanation,
        confidence=round(confidence, 3),
        requires_human_review=review,
        gray_zone=gray_zone,
        signals_used=signals,
    )


def evaluate_rules(signals: RuleSignals, thresholds: RuleThresholds | None = None) -> RuleDecision:
    """Aplica R0-R7 de forma determinista y devuelve la decision de fusion."""

    th = thresholds or RuleThresholds()
    face_ok = signals.face_coverage is not None and signals.face_coverage >= th.min_face_coverage
    audio_ok = (
        signals.audio_quality is not None
        and signals.audio_quality >= th.min_audio_quality
        and signals.s_aud is not None
    )
    coverage = face_ok and audio_ok

    s_aud = signals.s_aud
    s_gen = signals.s_gen
    s_man = signals.s_man
    audio_high = s_aud is not None and s_aud >= th.tau_alto
    gen_high = s_gen is not None and s_gen >= th.tau_gen_alto
    man_high = s_man is not None and s_man >= th.tau_man_alto
    gen_low = s_gen is not None and s_gen < th.tau_medio
    man_low = s_man is not None and s_man < th.tau_man_medio
    audio_low = s_aud is not None and s_aud < th.tau_medio
    gen_mid_or_high = s_gen is not None and s_gen >= th.tau_medio
    lip_sync_low = (
        signals.lip_sync_score is not None
        and signals.lip_sync_score < th.lip_sync_threshold
    )
    # ``real_scene`` solo es True si un detector forense real valido la base.
    # En modo heuristico queda None y no debe habilitar reglas de "base real".
    real_base = face_ok and signals.real_scene is True and gen_low

    derived: dict[str, Any] = {
        "s_aud": s_aud,
        "s_gen": s_gen,
        "s_man": s_man,
        "lip_sync_score": signals.lip_sync_score,
        "face_coverage": signals.face_coverage,
        "audio_quality": signals.audio_quality,
        "real_scene": signals.real_scene,
        "face_ok": face_ok,
        "audio_ok": audio_ok,
        "coverage_sufficient": coverage,
        "has_real_base": real_base,
        "audio_high": audio_high,
        "gen_high": gen_high,
        "man_high": man_high,
        "gray_zone": (
            (s_aud is not None and th.tau_medio <= s_aud < th.tau_alto)
            or (s_gen is not None and th.tau_medio <= s_gen < th.tau_gen_alto)
            or (s_man is not None and th.tau_man_medio <= s_man < th.tau_man_alto)
        ),
        # D3 (integrado): score propio registrado para trazabilidad; su efecto entra por S_gen.
        "s_gen_d3": signals.s_gen_d3,
        "d3_used": signals.s_gen_d3 is not None,
    }

    # R0 -------------------------------------------------------------------
    if signals.critical_failure or (not face_ok and not audio_ok):
        tags: list[str] = []
        if not face_ok:
            tags.append("no_usable_face")
        if not audio_ok:
            tags.append("no_analyzable_audio")
        if signals.critical_failure:
            tags.append("critical_model_failure")
        reasons: list[str] = []
        if not face_ok:
            reasons.append(
                f"no hay rostro usable (face_coverage={_fmt(signals.face_coverage)} "
                f"< {th.min_face_coverage:.2f})"
            )
        if not audio_ok:
            reasons.append(
                f"no hay audio analizable (audio_quality={_fmt(signals.audio_quality)} "
                f"< {th.min_audio_quality:.2f})"
            )
        if signals.critical_failure:
            reasons.append("fallo crítico de modelos")
        return _decision(
            RuleId.R0,
            Hybridization.INCONCLUSIVE,
            "R0: " + "; ".join(reasons) + ". Se exige revisión humana obligatoria.",
            0.10,
            tags or ["insufficient_evidence"],
            derived,
            th,
            requires_human_review=True,
        )

    # R1a ------------------------------------------------------------------
    if audio_high and man_low and gen_low and real_base and not lip_sync_low:
        confidence = _high_confidence(s_aud or 0.0, th.tau_alto, base=0.78)
        return _decision(
            RuleId.R1A,
            Hybridization.AUGMENTED,
            (
                f"R1a: S_aud={_fmt(s_aud)} ≥ {th.tau_alto:.2f} sobre una base real de cámara "
                f"(S_man={_fmt(s_man)} < {th.tau_man_medio:.2f}, S_gen={_fmt(s_gen)} < {th.tau_medio:.2f}) "
                f"y sincronía labial aceptable (lip_sync={_fmt(signals.lip_sync_score)} ≥ {th.lip_sync_threshold:.2f}). "
                "Voz sintetizada sobre escena real."
            ),
            confidence,
            ["synthetic_voice", "real_camera_base"],
            derived,
            th,
            requires_human_review=not coverage or confidence < th.confidence_low_threshold,
        )

    # R1b ------------------------------------------------------------------
    no_camera_base = signals.real_scene is False or (gen_mid_or_high and not face_ok)
    if audio_high and not real_base and no_camera_base:
        confidence = _high_confidence(s_aud or 0.0, th.tau_alto, base=0.80)
        tags = ["synthetic_voice", "no_real_camera_base"]
        if signals.real_scene is False:
            tags.append("generated_or_static_scene")
        return _decision(
            RuleId.R1B,
            Hybridization.SYNTHETIC,
            (
                f"R1b: S_aud={_fmt(s_aud)} ≥ {th.tau_alto:.2f} sin base real de cámara "
                f"(real_scene={signals.real_scene}, S_gen={_fmt(s_gen)} ≥ {th.tau_medio:.2f}, "
                f"face_coverage={_fmt(signals.face_coverage)}). "
                "Voz sintética sobre imagen generada o escena no real."
            ),
            confidence,
            tags,
            derived,
            th,
            requires_human_review=not coverage or confidence < th.confidence_low_threshold,
        )

    # R2 -------------------------------------------------------------------
    if gen_high and not man_high:
        confidence = _high_confidence(s_gen or 0.0, th.tau_gen_alto, base=0.82)
        return _decision(
            RuleId.R2,
            Hybridization.SYNTHETIC,
            (
                f"R2: S_gen={_fmt(s_gen)} ≥ {th.tau_gen_alto:.2f} y S_man={_fmt(s_man)} "
                f"< {th.tau_man_alto:.2f}. Generación visual sintética global."
            ),
            confidence,
            ["synthetic_visual", "global_generation"],
            derived,
            th,
            requires_human_review=not coverage or confidence < th.confidence_low_threshold,
        )

    # R3 -------------------------------------------------------------------
    if gen_high and man_high:
        confidence = max(
            _high_confidence(s_gen or 0.0, th.tau_gen_alto, base=0.82),
            _high_confidence(s_man or 0.0, th.tau_man_alto, base=0.82),
        )
        return _decision(
            RuleId.R3,
            Hybridization.SYNTHETIC,
            (
                f"R3: S_gen={_fmt(s_gen)} ≥ {th.tau_gen_alto:.2f} y S_man={_fmt(s_man)} ≥ {th.tau_man_alto:.2f}. "
                "Generación global con manipulación facial localizada; "
                "'augmented' queda como candidato secundario."
            ),
            confidence,
            ["synthetic_visual", "facial_manipulation"],
            derived,
            th,
            secondary=Hybridization.AUGMENTED,
            requires_human_review=not coverage or confidence < th.confidence_low_threshold,
        )

    # R4 -------------------------------------------------------------------
    if man_high and gen_low and not audio_high:
        confidence = _high_confidence(s_man or 0.0, th.tau_man_alto, base=0.79)
        return _decision(
            RuleId.R4,
            Hybridization.AUGMENTED,
            (
                f"R4: S_man={_fmt(s_man)} ≥ {th.tau_man_alto:.2f} y S_gen={_fmt(s_gen)} < {th.tau_medio:.2f}, "
                "sin voz sintética alta (S_aud={_fmt(s_aud)} < {th.tau_alto:.2f}). "
                "Manipulación facial localizada sobre base real."
            ),
            confidence,
            ["facial_manipulation", "localized_edit"],
            derived,
            th,
            requires_human_review=not coverage or confidence < th.confidence_low_threshold,
        )

    # R5 -------------------------------------------------------------------
    if audio_high and real_base and (man_high or lip_sync_low):
        tags = ["synthetic_voice", "visual_edit", "real_camera_base"]
        if lip_sync_low:
            tags.append("lip_sync_mismatch")
        if man_high:
            tags.append("facial_manipulation")
        confidence = _high_confidence(s_aud or 0.0, th.tau_alto, base=0.80)
        return _decision(
            RuleId.R5,
            Hybridization.AUGMENTED,
            (
                f"R5: S_aud={_fmt(s_aud)} ≥ {th.tau_alto:.2f} sobre base real, con "
                f"S_man={_fmt(s_man)} / lip_sync={_fmt(signals.lip_sync_score)} < {th.lip_sync_threshold:.2f}. "
                "Voz sintética más edición visual."
            ),
            confidence,
            tags,
            derived,
            th,
            requires_human_review=confidence < th.confidence_low_threshold,
        )

    # R6 -------------------------------------------------------------------
    if (
        coverage
        and signals.real_scene is True
        and audio_low
        and gen_low
        and man_low
        and not signals.contradictory_signals
    ):
        strongest = max(s_aud or 0.0, s_gen or 0.0, s_man or 0.0)
        margin = (th.tau_medio - strongest) / th.tau_medio if th.tau_medio > 0 else 0.0
        confidence = round(clamp(0.64 + 0.30 * margin, 0.0, 0.96), 3)
        return _decision(
            RuleId.R6,
            Hybridization.ORGANIC,
            (
                f"R6: S_aud={_fmt(s_aud)} < {th.tau_medio:.2f}, S_gen={_fmt(s_gen)} < {th.tau_medio:.2f} "
                f"y S_man={_fmt(s_man)} < {th.tau_man_medio:.2f} con cobertura suficiente "
                f"(rostro y audio) y base real validada por un detector forense. "
                "Sin señales de hibridación."
            ),
            confidence,
            ["organic_av", "full_coverage"],
            derived,
            th,
        )

    # R7 -------------------------------------------------------------------
    reasons: list[str] = []
    if signals.contradictory_signals:
        reasons.append("contradicción entre modalidades")
    if not coverage:
        reasons.append("cobertura insuficiente")
    if derived["gray_zone"]:
        reasons.append(f"señales en zona gris [{th.tau_medio:.2f}, {th.tau_alto:.2f})")
    if not reasons:
        reasons.append("combinación de señales no cubierta por una regla concluyente")
    return _decision(
        RuleId.R7,
        Hybridization.INCONCLUSIVE,
        "R7: " + "; ".join(reasons) + ". Se recomienda revisión humana.",
        0.35 if not signals.contradictory_signals else 0.25,
        ["gray_zone" if derived["gray_zone"] else "unresolved_signals", "manual_review"],
        derived,
        th,
        requires_human_review=True,
        gray_zone=bool(derived["gray_zone"]),
    )


def thresholds_from_settings(settings: Any) -> RuleThresholds:
    """Adaptador para no acoplar el motor a pydantic-settings."""

    defaults = RuleThresholds()
    return RuleThresholds(
        tau_medio=settings.tau_medio,
        tau_alto=settings.tau_alto,
        tau_gen_alto=getattr(settings, "tau_gen_alto", defaults.tau_gen_alto),
        tau_man_medio=getattr(settings, "tau_man_medio", defaults.tau_man_medio),
        tau_man_alto=getattr(settings, "tau_man_alto", defaults.tau_man_alto),
        min_face_coverage=settings.min_face_coverage,
        min_audio_quality=settings.min_audio_quality,
        lip_sync_threshold=settings.lip_sync_threshold,
        confidence_low_threshold=settings.confidence_low_threshold,
    )
