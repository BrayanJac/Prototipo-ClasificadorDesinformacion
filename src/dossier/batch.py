"""Analisis por lote y metricas comparativas As-Is frente a To-Be.

El lote reutiliza una sola ingesta/preproceso por video y calcula ambos modos en
la misma pasada. Cada video produce dos expedientes (As-Is y To-Be) y el lote
genera ``metrics.json``, ``comparison.csv`` y ``summary.md``.
"""

from __future__ import annotations

import csv
import io
import statistics
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Sequence

from agents.orchestrator import Orchestrator
from config.settings import Settings
from core.schemas import (
    BatchMetrics,
    Dossier,
    FirstDraftCategory,
    Mode,
    ModeMetrics,
    VideoComparison,
)
from core.utils import atomic_write_json, atomic_write_text, safe_slug, utc_now
from dossier.builder import build_dossier
from dossier.exporters import write_dossier
from pipeline.ingest import VIDEO_EXTENSIONS

ProgressCallback = Callable[[int, int, Path], None]


@dataclass(slots=True)
class BatchRun:
    """Resultado de un lote con rutas de artefactos y expedientes generados."""

    metrics: BatchMetrics
    directory: Path
    dossiers: list[Dossier] = field(default_factory=list)
    exports: list[dict[str, Path]] = field(default_factory=list)
    metrics_json: Path | None = None
    comparison_csv: Path | None = None
    summary_md: Path | None = None


def discover_videos(input_dir: str | Path, *, recursive: bool = False) -> list[Path]:
    """Lista videos conocidos, ordenados y sin duplicados."""

    root = Path(input_dir).expanduser()
    if not root.exists():
        raise FileNotFoundError(f"No existe el directorio de entrada: {root}")
    if not root.is_dir():
        raise ValueError(f"La entrada no es un directorio: {root}")
    iterator: Iterable[Path] = root.rglob("*") if recursive else root.glob("*")
    videos = [
        path
        for path in iterator
        if path.is_file() and path.suffix.lower() in VIDEO_EXTENSIONS
    ]
    return sorted(videos, key=lambda item: str(item).lower())


def _parse_formats(formats: Sequence[str] | str | None) -> tuple[str, ...]:
    if formats is None:
        return ("json", "md", "html")
    if isinstance(formats, str):
        items = [item.strip().lower() for item in formats.split(",")]
    else:
        items = [item.strip().lower() for item in formats]
    allowed = {"json", "md", "html"}
    selected = tuple(item for item in items if item in allowed)
    return selected or ("json", "md", "html")


def _mean(values: list[float]) -> float | None:
    return round(statistics.fmean(values), 4) if values else None


def _median(values: list[float]) -> float | None:
    return round(statistics.median(values), 4) if values else None


def _rate(count: int, total: int) -> float | None:
    return round(count / total, 4) if total else None


def _mode_metrics(
    mode: Mode,
    total: int,
    dossiers: list[Dossier],
) -> ModeMetrics:
    completed = len(dossiers)
    confidences = [dossier.confidence for dossier in dossiers]
    categories = Counter(dossier.category.value for dossier in dossiers)
    hybridizations = Counter(
        dossier.hybridization.value
        for dossier in dossiers
        if dossier.hybridization is not None
    )
    rules = Counter(dossier.rule_id.value for dossier in dossiers)
    durations = [
        dossier.video.duration_seconds
        for dossier in dossiers
        if dossier.video.duration_seconds is not None
    ]
    reviews = sum(1 for dossier in dossiers if dossier.requires_human_review)
    mocks = sum(1 for dossier in dossiers if dossier.mock)
    return ModeMetrics(
        mode=mode,
        total=total,
        completed=completed,
        failed=max(0, total - completed),
        mean_confidence=_mean(confidences),
        median_confidence=_median(confidences),
        human_review_rate=_rate(reviews, completed),
        mock_rate=_rate(mocks, completed),
        category_distribution=dict(sorted(categories.items())),
        hybridization_distribution=dict(sorted(hybridizations.items())),
        rule_distribution=dict(sorted(rules.items())),
        mean_duration_seconds=_mean([float(value) for value in durations]),
    )


def _comparison(
    dossier_as_is: Dossier | None,
    dossier_to_be: Dossier | None,
    *,
    filename: str,
    sha256: str,
    error: str | None,
) -> VideoComparison:
    as_is_category: FirstDraftCategory | None = (
        dossier_as_is.category if dossier_as_is else None
    )
    to_be_category: FirstDraftCategory | None = (
        dossier_to_be.category if dossier_to_be else None
    )
    agree = (
        as_is_category == to_be_category
        if as_is_category is not None and to_be_category is not None
        else None
    )
    return VideoComparison(
        filename=filename,
        sha256=sha256,
        as_is_category=as_is_category,
        to_be_category=to_be_category,
        categories_agree=agree,
        as_is_confidence=dossier_as_is.confidence if dossier_as_is else None,
        to_be_confidence=dossier_to_be.confidence if dossier_to_be else None,
        as_is_review=dossier_as_is.requires_human_review if dossier_as_is else None,
        to_be_review=dossier_to_be.requires_human_review if dossier_to_be else None,
        hybridization=dossier_to_be.hybridization if dossier_to_be else None,
        rule_id=dossier_to_be.rule_id if dossier_to_be else None,
        error=error,
    )


def _comparison_rows(comparisons: list[VideoComparison]) -> list[list[object]]:
    rows: list[list[object]] = []
    for item in comparisons:
        rows.append(
            [
                item.filename,
                item.sha256[:12],
                item.as_is_category.value if item.as_is_category else "n/d",
                item.to_be_category.value if item.to_be_category else "n/d",
                _bool_text(item.categories_agree),
                _num(item.as_is_confidence),
                _num(item.to_be_confidence),
                item.hybridization.value if item.hybridization else "n/d",
                item.rule_id.value if item.rule_id else "n/d",
                _bool_text(item.as_is_review),
                _bool_text(item.to_be_review),
                item.error or "",
            ]
        )
    return rows


def _bool_text(value: bool | None) -> str:
    if value is None:
        return "n/d"
    return "si" if value else "no"


def _num(value: float | None) -> str:
    return "" if value is None else f"{value:.3f}"


def _md_cell(value: object) -> str:
    if value is None:
        return "n/d"
    return str(value).replace("|", "\\|").replace("\n", " ")


def _md_table(headers: Sequence[str], rows: Iterable[Sequence[object]]) -> str:
    header = "| " + " | ".join(_md_cell(item) for item in headers) + " |"
    separator = "| " + " | ".join("---" for _ in headers) + " |"
    body = [
        "| " + " | ".join(_md_cell(item) for item in row) + " |" for row in rows
    ]
    return "\n".join([header, separator, *body])


def _metrics_summary(metrics: BatchMetrics) -> str:
    as_is = metrics.as_is
    to_be = metrics.to_be
    agreement = (
        "n/d" if metrics.agreement_rate is None else f"{metrics.agreement_rate * 100:.1f}%"
    )
    rows = [
        ["Videos descubiertos", metrics.total_videos, metrics.total_videos],
        ["Procesados en ambos modos", metrics.completed, metrics.completed],
        ["Fallidos", metrics.failed, metrics.failed],
        ["Confianza media", _num(as_is.mean_confidence), _num(to_be.mean_confidence)],
        ["Confianza mediana", _num(as_is.median_confidence), _num(to_be.median_confidence)],
        [
            "Tasa de revision humana",
            _pct(as_is.human_review_rate),
            _pct(to_be.human_review_rate),
        ],
        ["Tasa de expedientes mock", _pct(as_is.mock_rate), _pct(to_be.mock_rate)],
        ["Duracion media (s)", _num(as_is.mean_duration_seconds), _num(to_be.mean_duration_seconds)],
    ]
    lines = [
        "# Metricas comparativas As-Is vs To-Be",
        "",
        f"**Generado (UTC):** {metrics.generated_at.isoformat()}  ",
        f"**Directorio de entrada:** `{metrics.input_dir}`  ",
        f"**Acuerdo de categoria:** {agreement}  ",
        f"**Cambios de categoria:** {metrics.category_changes}  ",
        f"**Diferencia de revisiones (To-Be - As-Is):** {metrics.review_increase:+d}",
        "",
        _md_table(["Metrica", "As-Is", "To-Be"], rows),
        "",
        "## Distribucion de categorias",
        "",
        _md_table(
            ["Categoria First Draft", "As-Is", "To-Be"],
            _distribution_rows(as_is.category_distribution, to_be.category_distribution),
        ),
        "",
        "## Hibridacion y reglas (To-Be)",
        "",
        _md_table(
            ["Nivel de hibridacion", "Videos"],
            [[key or "n/d", value] for key, value in to_be.hybridization_distribution.items()]
            or [["sin datos", 0]],
        ),
        "",
        _md_table(
            ["Regla", "As-Is", "To-Be"],
            _distribution_rows(as_is.rule_distribution, to_be.rule_distribution),
        ),
        "",
        "## Comparacion por video",
        "",
        _md_table(
            [
                "Video",
                "SHA-256",
                "As-Is",
                "To-Be",
                "Acuerdo",
                "Conf. As-Is",
                "Conf. To-Be",
                "Hibridacion",
                "Regla",
                "Revision As-Is",
                "Revision To-Be",
                "Error",
            ],
            _comparison_rows(metrics.comparisons),
        )
        or "Sin videos procesados.",
        "",
    ]
    if metrics.errors:
        lines.extend(["## Errores", ""])
        for error in metrics.errors:
            lines.append(f"- `{error.get('filename', 'n/d')}`: {error.get('error', 'error')}")
        lines.append("")
    lines.extend(
        [
            "## Lectura de resultados",
            "",
            "- El acuerdo mide solo videos con categoria valida en ambos modos.",
            "- Un cambio de categoria no es un error: la hipotesis de tesis espera que "
            "To-Be restrinja categorias incompatibles con la hibridacion detectada.",
            "- La diferencia de revisiones es informativa; un valor positivo indica que "
            "To-Be exige mas revision humana en este lote.",
            "- Los resultados mock (`mock=true`) son simulados y no constituyen evidencia "
            "forense.",
            "",
        ]
    )
    return "\n".join(lines)


def _pct(value: float | None) -> str:
    return "n/d" if value is None else f"{value * 100:.1f}%"


def _distribution_rows(
    left: dict[str, int], right: dict[str, int]
) -> list[list[object]]:
    keys = sorted(set(left) | set(right))
    return [[key, left.get(key, 0), right.get(key, 0)] for key in keys] or [["sin datos", 0, 0]]


def _comparison_csv(metrics: BatchMetrics) -> str:
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(
        [
            "filename",
            "sha256",
            "as_is_category",
            "to_be_category",
            "categories_agree",
            "as_is_confidence",
            "to_be_confidence",
            "as_is_review",
            "to_be_review",
            "hybridization",
            "rule_id",
            "error",
        ]
    )
    for item in metrics.comparisons:
        writer.writerow(
            [
                item.filename,
                item.sha256,
                item.as_is_category.value if item.as_is_category else "",
                item.to_be_category.value if item.to_be_category else "",
                "" if item.categories_agree is None else str(item.categories_agree).lower(),
                _num(item.as_is_confidence),
                _num(item.to_be_confidence),
                "" if item.as_is_review is None else str(item.as_is_review).lower(),
                "" if item.to_be_review is None else str(item.to_be_review).lower(),
                item.hybridization.value if item.hybridization else "",
                item.rule_id.value if item.rule_id else "",
                item.error or "",
            ]
        )
    return buffer.getvalue()


def run_batch(
    input_dir: str | Path,
    settings: Settings,
    *,
    recursive: bool = False,
    limit: int | None = None,
    output_dir: str | Path | None = None,
    formats: Sequence[str] | str | None = None,
    orchestrator: Orchestrator | None = None,
    progress: ProgressCallback | None = None,
) -> BatchRun:
    """Procesa un lote en As-Is y To-Be y escribe metricas y expedientes."""

    root = Path(input_dir).expanduser().resolve()
    videos = discover_videos(root, recursive=recursive)
    if limit is not None:
        if limit < 1:
            raise ValueError("limit debe ser mayor o igual a 1")
        videos = videos[:limit]
    if not videos:
        raise ValueError(
            f"No se encontraron videos en {root}. Extensiones: "
            + ", ".join(sorted(VIDEO_EXTENSIONS))
        )

    settings.ensure_directories()
    selected_formats = _parse_formats(formats)
    stamp = utc_now().strftime("%Y%m%dT%H%M%S%f")
    base_output = (
        Path(output_dir).expanduser().resolve()
        if output_dir is not None
        else Path(settings.output_dir) / "batches"
    )
    batch_dir = base_output / f"{stamp}_{safe_slug(root.name or 'lote', 40)}"
    dossiers_dir = batch_dir / "dossiers"
    dossiers_dir.mkdir(parents=True, exist_ok=True)

    runner = orchestrator or Orchestrator(settings)
    comparisons: list[VideoComparison] = []
    dossiers: list[Dossier] = []
    exports: list[dict[str, Path]] = []
    errors: list[dict[str, str]] = []
    completed = 0

    total = len(videos)
    for index, video in enumerate(videos, start=1):
        if progress is not None:
            progress(index, total, video)
        try:
            results = runner.analyze(str(video), [Mode.AS_IS, Mode.TO_BE])
            dossier_as_is = build_dossier(results[Mode.AS_IS], settings)
            dossier_to_be = build_dossier(results[Mode.TO_BE], settings)
            exported: dict[str, Path] = {}
            for dossier in (dossier_as_is, dossier_to_be):
                exported.update(
                    {
                        f"{dossier.mode.value.lower()}_{key}": path
                        for key, path in write_dossier(
                            dossier, dossiers_dir, formats=selected_formats
                        ).items()
                    }
                )
                dossiers.append(dossier)
            exports.append(exported)
            comparisons.append(
                _comparison(
                    dossier_as_is,
                    dossier_to_be,
                    filename=video.name,
                    sha256=results[Mode.TO_BE].video.sha256,
                    error=None,
                )
            )
            completed += 1
        except Exception as exc:  # noqa: BLE001 - un video no debe romper el lote
            message = f"{type(exc).__name__}: {exc}"
            errors.append({"filename": video.name, "error": message})
            comparisons.append(
                _comparison(
                    None,
                    None,
                    filename=video.name,
                    sha256="",
                    error=message,
                )
            )

    as_is_dossiers = [dossier for dossier in dossiers if dossier.mode == Mode.AS_IS]
    to_be_dossiers = [dossier for dossier in dossiers if dossier.mode == Mode.TO_BE]
    as_is = _mode_metrics(Mode.AS_IS, total, as_is_dossiers)
    to_be = _mode_metrics(Mode.TO_BE, total, to_be_dossiers)

    comparable = [item for item in comparisons if item.categories_agree is not None]
    agreement_rate = _rate(
        sum(1 for item in comparable if item.categories_agree), len(comparable)
    )
    category_changes = sum(
        1 for item in comparable if item.categories_agree is False
    )
    as_is_reviews = sum(1 for item in comparable if item.as_is_review)
    to_be_reviews = sum(1 for item in comparable if item.to_be_review)
    review_increase = to_be_reviews - as_is_reviews

    metrics = BatchMetrics(
        input_dir=str(root),
        total_videos=total,
        completed=completed,
        failed=total - completed,
        agreement_rate=agreement_rate,
        category_changes=category_changes,
        review_increase=review_increase,
        as_is=as_is,
        to_be=to_be,
        comparisons=comparisons,
        errors=errors,
    )

    metrics_json = atomic_write_json(
        batch_dir / "metrics.json", metrics.model_dump(mode="json")
    )
    comparison_csv = atomic_write_text(
        batch_dir / "comparison.csv", _comparison_csv(metrics)
    )
    summary_md = atomic_write_text(
        batch_dir / "summary.md", _metrics_summary(metrics)
    )

    return BatchRun(
        metrics=metrics,
        directory=batch_dir,
        dossiers=dossiers,
        exports=exports,
        metrics_json=metrics_json,
        comparison_csv=comparison_csv,
        summary_md=summary_md,
    )


__all__ = [
    "BatchRun",
    "discover_videos",
    "run_batch",
]
