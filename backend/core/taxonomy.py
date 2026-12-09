"""Taxonomia First Draft y compatibilidad con la hibridacion tecnologica.

Modo As-Is: mapea evidencia tecnica/semantica directamente a una de las ocho
categorias clasicas, sin operar la dimension de hibridacion.

Modo To-Be: primero se determina la hibridacion (R0-R7) y luego se restringe la
categoria a las compatibles con esa hibridacion. Ejemplo central de la tesis:
un registro ``synthetic`` puro no puede ser ``contenido manipulado`` ni
``falso contexto`` porque ambas categorias presuponen una base real.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from core.schemas import (
    BaseSchema,
    ExternalFactStatus,
    FirstDraftCategory,
    Hybridization,
    Mode,
    TaxonomyDecision,
)
from core.utils import clamp


class CategoryDefinition(BaseModel):
    label: str
    summary: str
    requires_real_base: bool
    key_question: str


CATEGORY_DEFINITIONS: dict[FirstDraftCategory, CategoryDefinition] = {
    FirstDraftCategory.SATIRE: CategoryDefinition(
        label="Sátira o parodia",
        summary=(
            "Uso de humor, exageracion o parodia sin intencion de dano; el publico "
            "deberia reconocer el caracter ficcional."
        ),
        requires_real_base=False,
        key_question="¿El contenido se presenta como parodia o sátira?",
    ),
    FirstDraftCategory.FALSE_CONNECTION: CategoryDefinition(
        label="Falsa conexión",
        summary=(
            "Titulares, subtitulos o imagenes no guardan relacion con el contenido "
            "real al que se conectan."
        ),
        requires_real_base=True,
        key_question="¿Las piezas (titulo, imagen, audio) fueron conectadas sin sustento?",
    ),
    FirstDraftCategory.MISLEADING: CategoryDefinition(
        label="Contenido engañoso",
        summary=(
            "Uso engañoso de informacion real: se selecciona, recorta o enmarca un "
            "hecho para sostener una conclusion falsa."
        ),
        requires_real_base=True,
        key_question="¿Se usa informacion real de forma engañosa?",
    ),
    FirstDraftCategory.FALSE_CONTEXT: CategoryDefinition(
        label="Falso contexto",
        summary=(
            "Contenido genuino compartido con una ubicacion, fecha o contexto falsos."
        ),
        requires_real_base=True,
        key_question="¿El material es real pero se presenta fuera de su contexto original?",
    ),
    FirstDraftCategory.IMPOSTOR: CategoryDefinition(
        label="Contenido impostor",
        summary=(
            "Suplantacion de personas, medios o instituciones reales (cuentas o "
            "identidades falsas, con o sin sintesis de voz/imagen)."
        ),
        requires_real_base=False,
        key_question="¿Se hace pasar por una fuente, persona o institución genuina?",
    ),
    FirstDraftCategory.MANIPULATED: CategoryDefinition(
        label="Contenido manipulado",
        summary=(
            "Informacion o imagen real alterada (edicion, deepfake facial, clonacion "
            "de voz) para engañar."
        ),
        requires_real_base=True,
        key_question="¿Existe una base real que fue alterada?",
    ),
    FirstDraftCategory.FABRICATED: CategoryDefinition(
        label="Contenido fabricado",
        summary=(
            "Contenido completamente falso, sin base real de camara: escenas, "
            "personas o voces generadas por IA."
        ),
        requires_real_base=False,
        key_question="¿El contenido fue creado de cero por IA sin material real?",
    ),
    FirstDraftCategory.FALSE_ATTRIBUTION: CategoryDefinition(
        label="Falsa atribución",
        summary=(
            "Contenido real atribuido a una persona, medio o fuente que no lo produjo."
        ),
        requires_real_base=True,
        key_question="¿La fuente atribuida es incorrecta?",
    ),
}


# Categorias permitidas segun hibridacion. La restriccion evita contradicciones
# logicas: lo puramente sintetico no puede ser 'manipulado' ni 'falso contexto'.
ALLOWED_BY_HYBRIDIZATION: dict[Hybridization, frozenset[FirstDraftCategory]] = {
    Hybridization.ORGANIC: frozenset(
        {
            FirstDraftCategory.SATIRE,
            FirstDraftCategory.FALSE_CONNECTION,
            FirstDraftCategory.MISLEADING,
            FirstDraftCategory.FALSE_CONTEXT,
            FirstDraftCategory.IMPOSTOR,
            FirstDraftCategory.FALSE_ATTRIBUTION,
        }
    ),
    Hybridization.AUGMENTED: frozenset(
        {
            FirstDraftCategory.SATIRE,
            FirstDraftCategory.FALSE_CONNECTION,
            FirstDraftCategory.MISLEADING,
            FirstDraftCategory.FALSE_CONTEXT,
            FirstDraftCategory.IMPOSTOR,
            FirstDraftCategory.MANIPULATED,
            FirstDraftCategory.FALSE_ATTRIBUTION,
        }
    ),
    Hybridization.SYNTHETIC: frozenset(
        {
            FirstDraftCategory.SATIRE,
            FirstDraftCategory.IMPOSTOR,
            FirstDraftCategory.FABRICATED,
        }
    ),
    Hybridization.INCONCLUSIVE: frozenset(FirstDraftCategory),
}

REQUIRES_REAL_BASE: frozenset[FirstDraftCategory] = frozenset(
    category
    for category, definition in CATEGORY_DEFINITIONS.items()
    if definition.requires_real_base
)

FLAG_LABELS: dict[str, str] = {
    "satire": "sátira/parodia",
    "impersonation": "suplantación de identidad",
    "false_connection": "falsa conexión",
    "false_context": "falso contexto",
    "false_attribution": "falsa atribución",
    "misleading": "encuadre engañoso",
}


class ClassificationSignals(BaseSchema):
    """Evidencia resumida que consume el clasificador taxonomico."""

    s_aud: float | None = Field(default=None, ge=0, le=1)
    s_gen: float | None = Field(default=None, ge=0, le=1)
    s_man: float | None = Field(default=None, ge=0, le=1)
    lip_sync_score: float | None = Field(default=None, ge=0, le=1)
    face_coverage: float | None = Field(default=None, ge=0, le=1)
    audio_quality: float | None = Field(default=None, ge=0, le=1)
    has_real_base: bool = False
    coverage_sufficient: bool = False
    contradictory_signals: bool = False
    external_status: ExternalFactStatus = ExternalFactStatus.NOT_FOUND
    flags: dict[str, bool] = Field(default_factory=dict)
    claims_count: int = Field(default=0, ge=0)


def category_label(category: FirstDraftCategory) -> str:
    return CATEGORY_DEFINITIONS[category].label


def allowed_categories(hybridization: Hybridization) -> frozenset[FirstDraftCategory]:
    return ALLOWED_BY_HYBRIDIZATION[hybridization]


def _external_false(status: ExternalFactStatus) -> bool:
    return status in {ExternalFactStatus.FALSE, ExternalFactStatus.MIXED}


def _candidate(
    signals: ClassificationSignals,
    tau_medio: float,
    tau_alto: float,
) -> FirstDraftCategory:
    flags = signals.flags
    if flags.get("satire"):
        return FirstDraftCategory.SATIRE
    if flags.get("impersonation"):
        return FirstDraftCategory.IMPOSTOR

    # En As-Is la manipulacion facial localizada tiene prioridad sobre la
    # generacion global: es la lectura clasica de la matriz.
    if signals.s_man is not None and signals.s_man >= tau_alto:
        return FirstDraftCategory.MANIPULATED
    if signals.s_gen is not None and signals.s_gen >= tau_alto:
        return FirstDraftCategory.FABRICATED
    if signals.s_aud is not None and signals.s_aud >= tau_alto:
        return FirstDraftCategory.MANIPULATED
    if flags.get("false_context") and signals.has_real_base:
        return FirstDraftCategory.FALSE_CONTEXT
    if flags.get("false_connection"):
        return FirstDraftCategory.FALSE_CONNECTION
    if _external_false(signals.external_status) and signals.has_real_base:
        return FirstDraftCategory.FALSE_CONTEXT
    if flags.get("false_attribution"):
        return FirstDraftCategory.FALSE_ATTRIBUTION
    if _external_false(signals.external_status):
        return FirstDraftCategory.MISLEADING
    return FirstDraftCategory.MISLEADING


def _constraint_fallback(
    hybridization: Hybridization,
    candidate: FirstDraftCategory,
    signals: ClassificationSignals,
    tau_medio: float,
    tau_alto: float,
) -> FirstDraftCategory:
    flags = signals.flags
    if hybridization == Hybridization.SYNTHETIC:
        if flags.get("impersonation"):
            return FirstDraftCategory.IMPOSTOR
        return FirstDraftCategory.FABRICATED
    if hybridization == Hybridization.ORGANIC:
        if _external_false(signals.external_status):
            return FirstDraftCategory.FALSE_CONTEXT
        return FirstDraftCategory.MISLEADING
    if hybridization == Hybridization.AUGMENTED:
        if (signals.s_man is not None and signals.s_man >= tau_alto) or (
            signals.s_aud is not None and signals.s_aud >= tau_alto
        ):
            return FirstDraftCategory.MANIPULATED
        return FirstDraftCategory.MISLEADING
    return candidate


def _confidence(
    category: FirstDraftCategory,
    signals: ClassificationSignals,
    mode: Mode,
    hybridization: Hybridization | None,
    adjusted: bool,
    tau_alto: float,
    confidence_low_threshold: float,
) -> float:
    flags = signals.flags
    external_false = _external_false(signals.external_status)

    relevant = 0.0
    if category == FirstDraftCategory.MANIPULATED:
        relevant = max(signals.s_man or 0.0, signals.s_aud or 0.0)
    elif category == FirstDraftCategory.FABRICATED:
        relevant = signals.s_gen or 0.0
    elif category == FirstDraftCategory.IMPOSTOR:
        relevant = 0.65 if flags.get("impersonation") else 0.45
    elif category == FirstDraftCategory.SATIRE:
        relevant = 0.6 if flags.get("satire") else 0.4

    if relevant >= tau_alto and tau_alto < 1.0:
        base = 0.62 + 0.30 * ((relevant - tau_alto) / (1.0 - tau_alto))
    elif external_false:
        base = 0.68 + (0.06 if signals.claims_count else 0.0)
    elif any(flags.get(name) for name in FLAG_LABELS):
        base = 0.60
    else:
        base = 0.36

    if signals.external_status == ExternalFactStatus.TRUE:
        base -= 0.15
    elif signals.external_status == ExternalFactStatus.MIXED:
        base -= 0.03
    if not signals.coverage_sufficient:
        base = min(base, 0.50)
    if adjusted:
        base -= 0.04
    if mode == Mode.AS_IS:
        base += 0.01
    if hybridization == Hybridization.INCONCLUSIVE:
        base = min(base, 0.49)
    if signals.contradictory_signals:
        base = min(base, confidence_low_threshold - 0.01)
    return round(clamp(base, 0.05, 0.98), 3)


def _technical_summary(signals: ClassificationSignals, tau_medio: float, tau_alto: float) -> str:
    parts: list[str] = []
    for label, value in (
        ("S_man", signals.s_man),
        ("S_gen", signals.s_gen),
        ("S_aud", signals.s_aud),
    ):
        if value is None:
            parts.append(f"{label}=n/d")
        elif value >= tau_alto:
            parts.append(f"{label}={value:.2f} (alto)")
        elif value >= tau_medio:
            parts.append(f"{label}={value:.2f} (zona gris)")
        else:
            parts.append(f"{label}={value:.2f} (bajo)")
    if signals.lip_sync_score is not None:
        parts.append(f"lip_sync={signals.lip_sync_score:.2f}")
    if signals.face_coverage is not None:
        parts.append(f"face_coverage={signals.face_coverage:.2f}")
    return ", ".join(parts)


def classify_category(
    mode: Mode,
    hybridization: Hybridization | None,
    signals: ClassificationSignals,
    tau_medio: float = 0.45,
    tau_alto: float = 0.75,
    confidence_low_threshold: float = 0.55,
) -> TaxonomyDecision:
    """Clasifica una categoria First Draft en modo As-Is o To-Be."""

    candidate = _candidate(signals, tau_medio, tau_alto)
    category = candidate
    constraints: list[str] = []
    adjustment: FirstDraftCategory | None = None

    if mode == Mode.TO_BE and hybridization is not None:
        if hybridization == Hybridization.INCONCLUSIVE:
            constraints.append(
                "Hibridación inconclusa: se conserva la mejor categoría disponible "
                "como lectura preliminar y se exige revisión humana."
            )
        else:
            allowed = ALLOWED_BY_HYBRIDIZATION[hybridization]
            if candidate not in allowed:
                category = _constraint_fallback(
                    hybridization, candidate, signals, tau_medio, tau_alto
                )
                adjustment = candidate
                constraints.append(
                    f"Restricción taxonómica: con hibridación '{hybridization.value}' "
                    f"no se permite '{candidate.value}'"
                    + (
                        " porque presupone una base real."
                        if candidate in REQUIRES_REAL_BASE
                        else "."
                    )
                )
                constraints.append(
                    f"Se reasignó a '{category.value}', compatible con la evidencia "
                    "técnica observada."
                )

    confidence = _confidence(
        category=category,
        signals=signals,
        mode=mode,
        hybridization=hybridization,
        adjusted=adjustment is not None,
        tau_alto=tau_alto,
        confidence_low_threshold=confidence_low_threshold,
    )

    flags_present = [FLAG_LABELS.get(name, name) for name, value in signals.flags.items() if value]
    rationale_parts = [
        f"Evidencia técnica: {_technical_summary(signals, tau_medio, tau_alto)}."
    ]
    if flags_present:
        rationale_parts.append("Indicadores semánticos: " + ", ".join(flags_present) + ".")
    if signals.external_status == ExternalFactStatus.FALSE:
        rationale_parts.append(
            "El contraste externo reportó coincidencias con calificaciones de falsedad "
            "(no se infiere veracidad por ausencia de resultados)."
        )
    elif signals.external_status == ExternalFactStatus.TRUE:
        rationale_parts.append(
            "El contraste externo reportó coincidencias con calificaciones de veracidad."
        )
    elif signals.external_status == ExternalFactStatus.NOT_FOUND:
        rationale_parts.append(
            "Sin coincidencias externas concluyentes: se registra 'not_found' y no se "
            "asume veracidad."
        )
    elif signals.external_status == ExternalFactStatus.DISABLED:
        rationale_parts.append("Verificación externa deshabilitada por configuración.")
    elif signals.external_status == ExternalFactStatus.ERROR:
        rationale_parts.append("La verificación externa falló; no se usa como evidencia.")
    if adjustment is not None:
        rationale_parts.append(
            f"La categoría inicial '{adjustment.value}' se ajustó por incompatibilidad "
            f"con la hibridación '{hybridization.value if hybridization else 'n/d'}'."
        )
    if not signals.coverage_sufficient:
        rationale_parts.append(
            "Cobertura insuficiente: la confianza se limita y se recomienda revisión."
        )
    if signals.contradictory_signals:
        rationale_parts.append("Se detectaron señales contradictorias entre modalidades.")

    definition = CATEGORY_DEFINITIONS[category]
    review = (
        confidence < confidence_low_threshold
        or not signals.coverage_sufficient
        or signals.contradictory_signals
        or (mode == Mode.TO_BE and hybridization == Hybridization.INCONCLUSIVE)
    )

    return TaxonomyDecision(
        category=category,
        category_label=definition.label,
        definition=definition.summary,
        rationale=" ".join(rationale_parts),
        constraints_applied=constraints,
        compatibility_adjustment=adjustment,
        confidence=confidence,
        requires_human_review=review,
    )
