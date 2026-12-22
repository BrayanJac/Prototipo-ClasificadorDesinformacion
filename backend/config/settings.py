"""Configuración centralizada con pydantic-settings y fallback sin dependencia.

Precedencia:
1. Variables de entorno reales.
2. Archivo ``.env``.
3. ``config/thresholds.yaml`` para umbrales no definidos por entorno.
4. Defaults declarados aquí.
"""

from __future__ import annotations

import os
from functools import cached_property, lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import Field, field_validator, model_validator

try:  # pragma: no cover - depende del entorno
    from pydantic_settings import BaseSettings, SettingsConfigDict

    _HAS_PYDANTIC_SETTINGS = True
except ImportError:  # pragma: no cover - fallback documentado
    from pydantic import BaseModel

    BaseSettings = BaseModel  # type: ignore[assignment,misc]
    SettingsConfigDict = dict  # type: ignore[assignment,misc]
    _HAS_PYDANTIC_SETTINGS = False

from core.schemas import Mode
from core.utils import find_project_root, stable_hash


def _settings_config() -> Any:
    if _HAS_PYDANTIC_SETTINGS:
        return SettingsConfigDict(
            env_file=".env",
            env_file_encoding="utf-8",
            case_sensitive=False,
            extra="ignore",
            validate_default=True,
        )
    return {"extra": "ignore"}


def _load_dotenv_fallback() -> None:
    """Carga .env si python-dotenv esta disponible; si no, parser minimo."""

    try:
        from dotenv import load_dotenv

        load_dotenv(override=False)
        return
    except ImportError:  # pragma: no cover
        pass

    env_path = Path.cwd() / ".env"
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)


def _env_values() -> dict[str, Any]:
    values: dict[str, Any] = {}
    for field_name in Settings.model_fields:
        env_name = field_name.upper()
        if env_name in os.environ:
            values[field_name] = os.environ[env_name]
    return values


class Settings(BaseSettings):
    """Parametros efectivos de ejecucion."""

    model_config = _settings_config()

    # ---- Proyecto / entorno ------------------------------------------------
    project_root: Path = Field(default_factory=find_project_root, exclude=True)
    environment: str = "local"
    log_level: str = "INFO"

    # ---- Modo y hardware ---------------------------------------------------
    default_mode: Mode = Mode.TO_BE
    device: Literal["auto", "cuda", "mps", "cpu"] = "auto"

    # ---- Modelos y preprocesamiento ---------------------------------------
    whisper_model: str = "large-v3"
    whisper_compute_type: str = "float16"
    sample_fps: float = Field(default=1.5, gt=0)
    max_frames: int = Field(default=120, gt=0)
    audio_sample_rate: int = Field(default=16000, gt=0)
    vision_max_frames: int = Field(default=16, gt=0)
    xai_grid: int = Field(default=4, ge=2, le=8)
    vision_manip_model: str = ""
    vision_gen_model: str = ""
    audio_synth_model: str = ""
    audio_rawnet_model: str = ""
    # Calibraci?n de detectores de audio (ver docs/funcionamiento_sistema.md):
    # modelos saturados o fuera de dominio se reportan como evidencia, pero no
    # pueden decidir S_aud. RawNet2 da spoof~1 incluso en videos org?nicos.
    unreliable_audio_models: str = "rawnet2"
    vision_xception_model: str = ""
    vision_effort_model: str = ""
    vision_lipforensics_model: str = ""
    allow_heuristic_fallback: bool = True
    max_claims: int = Field(default=5, ge=1, le=10)

    # ---- Detector D3 (generación visual, integrado) ------------------------
    enable_d3: bool = True
    d3_repo_path: Path = Path("models/external/D3")
    d3_checkpoint: Path = Path("models/external/D3/ckpt/classifier.pth")
    d3_arch: str = "CLIP:ViT-L/14"
    d3_max_frames: int = Field(default=16, ge=1, le=64)

    # ---- Umbrales ----------------------------------------------------------
    # Umbrales calibrados con la verdad de terreno de las 10 muestras de tesis.
    # tau_medio aplica a S_gen (y a la decision de "real_scene"); tau_alto sigue
    # siendo el umbral alto de S_aud. Los ejes visuales tienen umbrales propios.
    tau_medio: float = Field(default=0.50, ge=0, le=1)
    tau_alto: float = Field(default=0.75, ge=0, le=1)
    tau_gen_alto: float = Field(default=0.52, ge=0, le=1)
    tau_man_medio: float = Field(default=0.28, ge=0, le=1)
    tau_man_alto: float = Field(default=0.68, ge=0, le=1)
    min_face_coverage: float = Field(default=0.25, ge=0, le=1)
    min_audio_quality: float = Field(default=0.30, ge=0, le=1)
    lip_sync_threshold: float = Field(default=0.50, ge=0, le=1)
    confidence_low_threshold: float = Field(default=0.55, ge=0, le=1)
    confidence_high_threshold: float = Field(default=0.75, ge=0, le=1)
    thresholds_file: Path = Path("config/thresholds.yaml")

    # ---- Rutas -------------------------------------------------------------
    data_dir: Path = Path("./data")
    cache_dir: Path = Path("./data/cache")
    output_dir: Path = Path("./data/outputs")
    uploads_dir: Path = Path("./data/uploads")
    models_dir: Path = Path("./models")

    # ---- Verificacion externa (local, sin API key) ----------------------
    enable_external_factcheck: bool = True
    external_timeout_seconds: float = Field(default=10, gt=0)
    external_cache_ttl_hours: float = Field(default=168, ge=0)
    external_max_claims: int = Field(default=5, ge=1, le=10)
    # Verificacion local sin API key (Wikipedia + NLI)
    fact_retrieval_lang: str = "es,en"
    fact_retrieval_max_results: int = Field(default=8, ge=1, le=15)
    fact_nli_model: str = "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"
    fact_rerank_model: str = "BAAI/bge-m3"
    fact_use_reranker: bool = False
    fact_min_support_score: float = Field(default=0.55, ge=0, le=1)
    fact_min_refute_score: float = Field(default=0.55, ge=0, le=1)

    # ---- Operacion ---------------------------------------------------------
    agent_timeout_seconds: float = Field(default=600, gt=0)
    dossier_schema_version: str = "1.0"
    ffmpeg_binary: str = "ffmpeg"
    ffprobe_binary: str = "ffprobe"

    # ---- Validadores -------------------------------------------------------
    @field_validator("default_mode", mode="before")
    @classmethod
    def _normalize_mode(cls, value: Any) -> Any:
        if isinstance(value, Mode):
            return value
        text = str(value).strip().lower().replace("_", "-")
        if text in {"as-is", "asis", "as is"}:
            return Mode.AS_IS
        if text in {"to-be", "tobe", "to be"}:
            return Mode.TO_BE
        raise ValueError("DEFAULT_MODE debe ser 'As-Is' o 'To-Be'")

    @field_validator("device", mode="before")
    @classmethod
    def _normalize_device(cls, value: Any) -> Any:
        text = str(value).strip().lower()
        if text not in {"auto", "cuda", "mps", "cpu"}:
            raise ValueError("DEVICE debe ser auto, cuda, mps o cpu")
        return text

    @field_validator("log_level")
    @classmethod
    def _normalize_log_level(cls, value: str) -> str:
        return value.strip().upper()

    @model_validator(mode="after")
    def _validate_ranges(self) -> "Settings":
        if self.tau_medio >= self.tau_alto:
            raise ValueError("TAU_MEDIO debe ser menor que TAU_ALTO")
        # Si TAU_MEDIO se sube por env/yaml, mantener coherencia del eje visual.
        if self.tau_gen_alto <= self.tau_medio:
            object.__setattr__(
                self,
                "tau_gen_alto",
                min(1.0, round(self.tau_medio + 0.01, 4)),
            )
        if self.tau_man_medio >= self.tau_man_alto:
            raise ValueError("TAU_MAN_MEDIO debe ser menor que TAU_MAN_ALTO")
        if self.confidence_low_threshold > self.confidence_high_threshold:
            raise ValueError(
                "CONFIDENCE_LOW_THRESHOLD no puede superar a CONFIDENCE_HIGH_THRESHOLD"
            )
        return self

    def model_post_init(self, __context: Any) -> None:
        """Resuelve rutas y aplica thresholds.yaml sin pisar variables env."""

        root = Path(self.project_root).expanduser().resolve()
        object.__setattr__(self, "project_root", root)
        for field_name in (
            "data_dir",
            "cache_dir",
            "output_dir",
            "uploads_dir",
            "thresholds_file",
            "models_dir",
            "d3_repo_path",
            "d3_checkpoint",
        ):
            value = Path(getattr(self, field_name)).expanduser()
            if not value.is_absolute():
                value = (root / value).resolve()
            object.__setattr__(self, field_name, value)

        # Configurar cache de HuggingFace para usar models_dir
        hf_cache = self.models_dir / "huggingface_cache"
        hf_cache.mkdir(parents=True, exist_ok=True)
        os.environ.setdefault("HF_HOME", str(hf_cache))
        os.environ.setdefault("TRANSFORMERS_CACHE", str(hf_cache))
        os.environ.setdefault("HF_HUB_CACHE", str(hf_cache / "hub"))

        self._apply_thresholds_yaml()

        if self.tau_medio >= self.tau_alto:
            raise ValueError("TAU_MEDIO debe ser menor que TAU_ALTO (revisa thresholds.yaml)")
        if self.tau_gen_alto <= self.tau_medio:
            object.__setattr__(
                self,
                "tau_gen_alto",
                min(1.0, round(self.tau_medio + 0.01, 4)),
            )
        if self.tau_man_medio >= self.tau_man_alto:
            raise ValueError("TAU_MAN_MEDIO debe ser menor que TAU_MAN_ALTO (revisa thresholds.yaml)")
        if self.confidence_low_threshold > self.confidence_high_threshold:
            raise ValueError("Umbrales de confianza inconsistentes en thresholds.yaml")

    def _apply_thresholds_yaml(self) -> None:
        path = Path(self.thresholds_file)
        if not path.exists():
            return
        try:
            payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        except (OSError, yaml.YAMLError):
            return
        if not isinstance(payload, dict):
            return

        mapping: dict[tuple[str, str], str] = {
            ("fusion", "tau_medio"): "tau_medio",
            ("fusion", "tau_alto"): "tau_alto",
            ("calibration", "tau_gen_alto"): "tau_gen_alto",
            ("calibration", "tau_man_medio"): "tau_man_medio",
            ("calibration", "tau_man_alto"): "tau_man_alto",
            ("coverage", "min_face_coverage"): "min_face_coverage",
            ("coverage", "min_audio_quality"): "min_audio_quality",
            ("coverage", "lip_sync_threshold"): "lip_sync_threshold",
            ("confidence", "low_threshold"): "confidence_low_threshold",
            ("confidence", "high_threshold"): "confidence_high_threshold",
        }
        for (group, key), field_name in mapping.items():
            group_payload = payload.get(group)
            if not isinstance(group_payload, dict) or key not in group_payload:
                continue
            # Variables de entorno y argumentos explicitos tienen prioridad.
            if field_name in self.model_fields_set:
                continue
            try:
                raw = float(group_payload[key])
            except (TypeError, ValueError):
                continue
            if not 0.0 <= raw <= 1.0:
                continue
            object.__setattr__(self, field_name, raw)

    # ---- Propiedades -------------------------------------------------------

    @cached_property
    def resolved_device(self) -> str:
        return resolve_device(self.device)[0]

    @cached_property
    def device_reason(self) -> str:
        return resolve_device(self.device)[1]

    def ensure_directories(self) -> None:
        for path in (self.data_dir, self.cache_dir, self.output_dir, self.uploads_dir, self.models_dir):
            Path(path).mkdir(parents=True, exist_ok=True)

    def thresholds(self) -> dict[str, float]:
        return {
            "tau_medio": self.tau_medio,
            "tau_alto": self.tau_alto,
            "tau_gen_alto": self.tau_gen_alto,
            "tau_man_medio": self.tau_man_medio,
            "tau_man_alto": self.tau_man_alto,
            "min_face_coverage": self.min_face_coverage,
            "min_audio_quality": self.min_audio_quality,
            "lip_sync_threshold": self.lip_sync_threshold,
            "confidence_low_threshold": self.confidence_low_threshold,
            "confidence_high_threshold": self.confidence_high_threshold,
        }

    def models(self) -> dict[str, str | None]:
        return {
            "whisper": self.whisper_model,
            "vision_manip": self.vision_manip_model or None,
            "vision_gen": self.vision_gen_model or None,
            "audio_synth": self.audio_synth_model or None,
            "audio_rawnet": self.audio_rawnet_model or None,
            "audio_unreliable": self.unreliable_audio_models or None,
            "vision_xception": self.vision_xception_model or None,
            "vision_effort": self.vision_effort_model or None,
            "vision_lipforensics": self.vision_lipforensics_model or None,
            "fact_nli": self.fact_nli_model or None,
            "fact_rerank": self.fact_rerank_model or None,
            "d3": str(self.d3_checkpoint) if self.enable_d3 else None,
        }

    def config_fingerprint(self) -> str:
        payload = {
            "thresholds": self.thresholds(),
            "device": self.device,
            "resolved_device": self.resolved_device,
            "models": self.models(),
            "audio_unreliable": self.unreliable_audio_models,
            "sample_fps": self.sample_fps,
            "max_frames": self.max_frames,
            "audio_sample_rate": self.audio_sample_rate,
            "vision_max_frames": self.vision_max_frames,
            "d3_max_frames": self.d3_max_frames,
            "whisper_compute_type": self.whisper_compute_type,
            "d3_enabled": self.enable_d3,
        }
        return stable_hash(payload)[:16]

    def masked_dict(self) -> dict[str, Any]:
        return {
            "environment": self.environment,
            "default_mode": self.default_mode.value,
            "device": self.device,
            "resolved_device": self.resolved_device,
            "device_reason": self.device_reason,
            "thresholds": self.thresholds(),
            "models": self.models(),
            "paths": {
                "data": str(self.data_dir),
                "cache": str(self.cache_dir),
                "outputs": str(self.output_dir),
                "uploads": str(self.uploads_dir),
                "thresholds": str(self.thresholds_file),
                "models": str(self.models_dir),
            },
            "preprocess": {
                "sample_fps": self.sample_fps,
                "max_frames": self.max_frames,
                "audio_sample_rate": self.audio_sample_rate,
            },
            "audio_calibration": {
                "excluded_from_s_aud": [
                    name.strip().lower()
                    for name in self.unreliable_audio_models.split(",")
                    if name.strip()
                ]
            },
            "external": {
                "enabled": self.enable_external_factcheck,
                "mode": "local_wikipedia_nli",
            },
            "d3": {
                "enabled": self.enable_d3,
                "repo": str(self.d3_repo_path),
                "checkpoint": str(self.d3_checkpoint),
                "arch": self.d3_arch,
                "max_frames": self.d3_max_frames,
            },
            "config_fingerprint": self.config_fingerprint(),
        }

    def with_overrides(self, **overrides: Any) -> "Settings":
        """Copia validada para la UI (sin tocar .env ni cache global)."""

        payload = self.model_dump()
        payload["project_root"] = self.project_root
        payload.update(overrides)
        return Settings(**payload)


def resolve_device(requested: str = "auto") -> tuple[str, str]:
    """Devuelve (dispositivo, motivo). Nunca falla si falta torch."""

    requested = requested.strip().lower()
    if requested == "cpu":
        return "cpu", "DEVICE=cpu (seleccion explicita)"
    try:  # pragma: no cover - depende del hardware
        import torch
    except ImportError:
        return "cpu", "torch no esta instalado; se usa CPU"

    if requested in {"auto", "cuda"}:
        try:
            available = bool(torch.cuda.is_available())
        except Exception:  # pragma: no cover - drivers rotos
            available = False
        if available:
            try:
                name = torch.cuda.get_device_name(0)
                count = torch.cuda.device_count()
                return "cuda", f"CUDA disponible: {name} ({count} GPU)"
            except Exception:  # pragma: no cover
                return "cuda", "CUDA disponible"
        if requested == "cuda":
            return "cpu", "DEVICE=cuda solicitado pero CUDA no esta disponible; fallback CPU"

    if requested in {"auto", "mps"}:
        try:
            mps = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_available())
        except Exception:  # pragma: no cover
            mps = False
        if mps:
            return "mps", "Metal (MPS) disponible"
        if requested == "mps":
            return "cpu", "DEVICE=mps solicitado pero MPS no esta disponible; fallback CPU"

    return "cpu", "Sin acelerador disponible; se usa CPU"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    if _HAS_PYDANTIC_SETTINGS:
        return Settings()
    _load_dotenv_fallback()
    return Settings(**_env_values())


def reset_settings() -> None:
    """Limpia la cache (util en pruebas y en la UI al cambiar umbrales)."""

    get_settings.cache_clear()
