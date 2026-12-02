"""Esquemas de datos del prototipo.

Todos los agentes, el motor de reglas, la taxonomia y los exportadores comparten
estos modelos tipados para que un expediente sea reproducible y auditable.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, computed_field

from core.utils import utc_now


class StrEnum(str, Enum):
    """Enum compatible con Python 3.10 y serializable como string."""

    def __str__(self) -> str:  # pragma: no cover - cosmetico
        return self.value


class Mode(StrEnum):
    AS_IS = "As-Is"
    TO_BE = "To-Be"


class Hybridization(StrEnum):
    ORGANIC = "organic"
    AUGMENTED = "augmented"
    SYNTHETIC = "synthetic"
    INCONCLUSIVE = "inconclusive"


class FirstDraftCategory(StrEnum):
    SATIRE = "satire_or_parody"
    FALSE_CONNECTION = "false_connection"
    MISLEADING = "misleading_content"
    FALSE_CONTEXT = "false_context"
    IMPOSTOR = "impostor_content"
    MANIPULATED = "manipulated_content"
    FABRICATED = "fabricated_content"
    FALSE_ATTRIBUTION = "false_attribution"


class RuleId(StrEnum):
    AS_IS = "As-Is"
    R0 = "R0"
    R1A = "R1a"
    R1B = "R1b"
    R2 = "R2"
    R3 = "R3"
    R4 = "R4"
    R5 = "R5"
    R6 = "R6"
    R7 = "R7"


class AgentStatus(StrEnum):
    OK = "ok"
    DEGRADED = "degraded"
    FAILED = "failed"
    SKIPPED = "skipped"


class ModelBackend(StrEnum):
    MOCK = "mock"
    TRANSFORMERS = "transformers"
    HEURISTIC = "heuristic"
    HEURISTIC_GPU = "heuristic_gpu"
    NONE = "none"


class ExternalFactStatus(StrEnum):
    FALSE = "false"
    TRUE = "true"
    MIXED = "mixed"
    FOUND = "found"
    NOT_FOUND = "not_found"
    DISABLED = "disabled"
    ERROR = "error"


class ConfidenceLevel(StrEnum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class BaseSchema(BaseModel):
    model_config = ConfigDict(extra="ignore", validate_assignment=True)


# ---------------------------------------------------------------------------
# Ingesta y preprocesamiento
# ---------------------------------------------------------------------------


class MediaMetadata(BaseSchema):
    filename: str
    path: str | None = None
    sha256: str
    size_bytes: int = Field(ge=0)
    duration_seconds: float | None = Field(default=None, ge=0)
    width: int | None = Field(default=None, ge=0)
    height: int | None = Field(default=None, ge=0)
    fps: float | None = Field(default=None, ge=0)
    video_codec: str | None = None
    audio_codec: str | None = None
    container: str | None = None
    has_audio: bool | None = None
    probe_backend: str | None = None

    @computed_field  # type: ignore[prop-decorator]
    @property
    def resolution(self) -> str | None:
        if self.width and self.height:
            return f"{self.width}x{self.height}"
        return None


class IngestResult(BaseSchema):
    media: MediaMetadata
    warnings: list[str] = Field(default_factory=list)


class FrameArtifact(BaseSchema):
    index: int = Field(ge=0)
    timestamp: float = Field(ge=0)
    path: str
    width: int | None = Field(default=None, ge=0)
    height: int | None = Field(default=None, ge=0)


class AudioArtifact(BaseSchema):
    path: str
    sample_rate: int = Field(default=16000, gt=0)
    channels: int = Field(default=1, ge=1)
    duration_seconds: float | None = Field(default=None, ge=0)


class PreprocessResult(BaseSchema):
    frames: list[FrameArtifact] = Field(default_factory=list)
    audio: AudioArtifact | None = None
    warnings: list[str] = Field(default_factory=list)
    backends: dict[str, str] = Field(default_factory=dict)
    from_cache: bool = False


# ---------------------------------------------------------------------------
# Evidencia por agente
# ---------------------------------------------------------------------------


class AlertRegion(BaseSchema):
    frame_index: int = Field(ge=0)
    timestamp: float = Field(ge=0)
    x: float = Field(ge=0, le=1)
    y: float = Field(ge=0, le=1)
    width: float = Field(gt=0, le=1)
    height: float = Field(gt=0, le=1)
    score: float = Field(ge=0, le=1)
    label: str = "visual_anomaly"

    def as_bbox(self) -> tuple[float, float, float, float]:
        return (self.x, self.y, self.width, self.height)


class VisionEvidence(BaseSchema):
    s_man: float | None = Field(default=None, ge=0, le=1)
    s_gen: float | None = Field(default=None, ge=0, le=1)
    face_coverage: float | None = Field(default=None, ge=0, le=1)
    real_scene: bool | None = None
    scene_is_static_generated: bool = False
    alert_regions: list[AlertRegion] = Field(default_factory=list)
    backend: ModelBackend = ModelBackend.NONE
    model_manip: str | None = None
    model_gen: str | None = None
    frames_analyzed: int = Field(default=0, ge=0)
    mock: bool = False
    notes: list[str] = Field(default_factory=list)


class AnomalousSegment(BaseSchema):
    start: float = Field(ge=0)
    end: float = Field(ge=0)
    reason: str
    severity: float = Field(default=0.5, ge=0, le=1)


class AudioEvidence(BaseSchema):
    s_aud: float | None = Field(default=None, ge=0, le=1)
    lip_sync_score: float | None = Field(default=None, ge=0, le=1)
    audio_quality: float | None = Field(default=None, ge=0, le=1)
    speech_detected: bool | None = None
    anomalies: list[AnomalousSegment] = Field(default_factory=list)
    backend: ModelBackend = ModelBackend.NONE
    model_synth: str | None = None
    lip_sync_backend: str | None = None
    mock: bool = False
    notes: list[str] = Field(default_factory=list)


class TranscriptSegment(BaseSchema):
    start: float = Field(ge=0)
    end: float = Field(ge=0)
    text: str


class Claim(BaseSchema):
    text: str
    start: float | None = Field(default=None, ge=0)
    end: float | None = Field(default=None, ge=0)
    verifiable: bool = True
    confidence: float = Field(default=0.5, ge=0, le=1)
    entities: list[str] = Field(default_factory=list)
    search_queries: list[str] = Field(default_factory=list)


class TextEvidence(BaseSchema):
    language: str | None = None
    transcript: str = ""
    segments: list[TranscriptSegment] = Field(default_factory=list)
    claims: list[Claim] = Field(default_factory=list)
    framing: str | None = None
    coherence_score: float | None = Field(default=None, ge=0, le=1)
    flags: dict[str, bool] = Field(default_factory=dict)
    entities: list[str] = Field(default_factory=list)
    llm_backend: str | None = None
    asr_backend: str | None = None
    mock: bool = False
    notes: list[str] = Field(default_factory=list)


class FactCheckHit(BaseSchema):
    claim_text: str
    rating: str | None = None
    publisher: str | None = None
    url: str | None = None
    review_date: str | None = None
    claim_reviewed: str | None = None


class WikipediaHit(BaseSchema):
    title: str
    url: str | None = None
    snippet: str | None = None
    query: str | None = None


class ExternalEvidence(BaseSchema):
    status: ExternalFactStatus = ExternalFactStatus.NOT_FOUND
    fact_check_hits: list[FactCheckHit] = Field(default_factory=list)
    wikipedia_hits: list[WikipediaHit] = Field(default_factory=list)
    queries: list[str] = Field(default_factory=list)
    checked_claims: int = Field(default=0, ge=0)
    disabled: bool = False
    errors: list[str] = Field(default_factory=list)
    notes: list[str] = Field(default_factory=list)

    @property
    def false_signal(self) -> bool:
        return self.status == ExternalFactStatus.FALSE

    @property
    def any_hit(self) -> bool:
        return bool(self.fact_check_hits or self.wikipedia_hits)


class EvidenceBundle(BaseSchema):
    vision: VisionEvidence = Field(default_factory=VisionEvidence)
    audio: AudioEvidence = Field(default_factory=AudioEvidence)
    text: TextEvidence = Field(default_factory=TextEvidence)
    external: ExternalEvidence = Field(default_factory=ExternalEvidence)
    warnings: list[str] = Field(default_factory=list)


class AgentReport(BaseSchema):
    agent: str
    status: AgentStatus
    duration_ms: float = Field(default=0, ge=0)
    error: str | None = None
    warnings: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Fusion, reglas y taxonomia
# ---------------------------------------------------------------------------


class RuleDecision(BaseSchema):
    rule_id: RuleId
    hybridization: Hybridization
    secondary_hybridization: Hybridization | None = None
    evidence_tags: list[str] = Field(default_factory=list)
    explanation: str
    confidence: float = Field(ge=0, le=1)
    requires_human_review: bool = False
    gray_zone: bool = False
    signals_used: dict[str, Any] = Field(default_factory=dict)


class TaxonomyDecision(BaseSchema):
    category: FirstDraftCategory
    category_label: str
    definition: str
    rationale: str
    constraints_applied: list[str] = Field(default_factory=list)
    compatibility_adjustment: FirstDraftCategory | None = None
    confidence: float = Field(ge=0, le=1)
    requires_human_review: bool = False


class AnalysisTimings(BaseSchema):
    ingest_ms: float = Field(default=0, ge=0)
    preprocess_ms: float = Field(default=0, ge=0)
    vision_ms: float = Field(default=0, ge=0)
    audio_ms: float = Field(default=0, ge=0)
    text_ms: float = Field(default=0, ge=0)
    external_ms: float = Field(default=0, ge=0)
    rules_ms: float = Field(default=0, ge=0)
    total_ms: float = Field(default=0, ge=0)


class AnalysisResult(BaseSchema):
    schema_version: str = "1.0"
    video: MediaMetadata
    mode: Mode
    rule: RuleDecision | None = None
    classification: TaxonomyDecision
    confidence: float = Field(ge=0, le=1)
    confidence_level: ConfidenceLevel
    requires_human_review: bool = False
    evidence: EvidenceBundle = Field(default_factory=EvidenceBundle)
    agent_status: dict[str, AgentStatus] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    timings: AnalysisTimings = Field(default_factory=AnalysisTimings)
    mock: bool = False
    config_fingerprint: str = ""
    generated_at: datetime = Field(default_factory=utc_now)

    @computed_field  # type: ignore[prop-decorator]
    @property
    def hybridization(self) -> Hybridization | None:
        return self.rule.hybridization if self.rule else None

    @computed_field  # type: ignore[prop-decorator]
    @property
    def rule_id(self) -> RuleId:
        return self.rule.rule_id if self.rule else RuleId.AS_IS


# ---------------------------------------------------------------------------
# Expediente y lote
# ---------------------------------------------------------------------------


class ConfigSnapshot(BaseSchema):
    device: str
    resolved_device: str
    mock_models: bool
    mock_data: bool
    thresholds: dict[str, float] = Field(default_factory=dict)
    models: dict[str, str | None] = Field(default_factory=dict)
    llm: dict[str, str | None] = Field(default_factory=dict)
    paths: dict[str, str] = Field(default_factory=dict)
    external_factcheck: bool = True
    sample_fps: float = 1.5
    max_frames: int = 120
    audio_sample_rate: int = 16000
    fingerprint: str = ""


class Dossier(BaseSchema):
    schema_version: str = "1.0"
    id: str
    generated_at: datetime = Field(default_factory=utc_now)
    video: MediaMetadata
    mode: Mode
    hybridization: Hybridization | None = None
    rule_id: RuleId
    rule_explanation: str = ""
    secondary_hybridization: Hybridization | None = None
    rule_evidence_tags: list[str] = Field(default_factory=list)
    category: FirstDraftCategory
    category_label: str
    category_definition: str = ""
    category_rationale: str = ""
    compatibility_notes: list[str] = Field(default_factory=list)
    confidence: float = Field(ge=0, le=1)
    confidence_level: ConfidenceLevel
    requires_human_review: bool
    evidence: EvidenceBundle = Field(default_factory=EvidenceBundle)
    external_fact_status: ExternalFactStatus = ExternalFactStatus.NOT_FOUND
    agent_status: dict[str, AgentStatus] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    config: ConfigSnapshot
    timings: AnalysisTimings = Field(default_factory=AnalysisTimings)
    mock: bool = False

    @computed_field  # type: ignore[prop-decorator]
    @property
    def sha256(self) -> str:
        return self.video.sha256


class VideoComparison(BaseSchema):
    filename: str
    sha256: str
    as_is_category: FirstDraftCategory | None = None
    to_be_category: FirstDraftCategory | None = None
    categories_agree: bool | None = None
    as_is_confidence: float | None = None
    to_be_confidence: float | None = None
    as_is_review: bool | None = None
    to_be_review: bool | None = None
    hybridization: Hybridization | None = None
    rule_id: RuleId | None = None
    error: str | None = None


class ModeMetrics(BaseSchema):
    mode: Mode
    total: int = Field(default=0, ge=0)
    completed: int = Field(default=0, ge=0)
    failed: int = Field(default=0, ge=0)
    mean_confidence: float | None = None
    median_confidence: float | None = None
    human_review_rate: float | None = None
    mock_rate: float | None = None
    category_distribution: dict[str, int] = Field(default_factory=dict)
    hybridization_distribution: dict[str, int] = Field(default_factory=dict)
    rule_distribution: dict[str, int] = Field(default_factory=dict)
    mean_duration_seconds: float | None = None


class BatchMetrics(BaseSchema):
    generated_at: datetime = Field(default_factory=utc_now)
    input_dir: str
    total_videos: int = Field(default=0, ge=0)
    completed: int = Field(default=0, ge=0)
    failed: int = Field(default=0, ge=0)
    agreement_rate: float | None = None
    category_changes: int = Field(default=0, ge=0)
    review_increase: int = Field(default=0)
    as_is: ModeMetrics
    to_be: ModeMetrics
    comparisons: list[VideoComparison] = Field(default_factory=list)
    errors: list[dict[str, str]] = Field(default_factory=list)


class EnvironmentCheck(BaseSchema):
    name: str
    status: Literal["ok", "warning", "error", "info"]
    detail: str
    required: bool = False
