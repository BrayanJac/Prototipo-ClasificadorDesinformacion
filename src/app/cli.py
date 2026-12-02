"""Interfaz de linea de comandos del prototipo."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import platform
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Sequence

from agents.orchestrator import Orchestrator
from config.settings import Settings, get_settings, reset_settings, resolve_device
from core.schemas import Dossier, EnvironmentCheck, Mode
from core.utils import atomic_write_text, human_duration, utc_now
from core.version import __version__
from dossier.batch import run_batch
from dossier.builder import build_dossier
from dossier.exporters import write_dossier

APP_DIR = Path(__file__).resolve().parent
UI_SCRIPT = APP_DIR / "ui_streamlit.py"


# ---------------------------------------------------------------------------
# Utilidades de configuracion
# ---------------------------------------------------------------------------
def _normalize_mode(value: str) -> str:
    text = value.strip().lower().replace("_", "-")
    if text in {"as-is", "asis", "as is"}:
        return "as-is"
    if text in {"to-be", "tobe", "to be"}:
        return "to-be"
    if text in {"both", "ambos", "compare"}:
        return "both"
    raise argparse.ArgumentTypeError("Modo invalido: usa as-is, to-be o both")


def _mode_argument(args: argparse.Namespace, settings: Settings) -> list[Mode]:
    selected = getattr(args, "mode", None)
    if selected == "both":
        return [Mode.AS_IS, Mode.TO_BE]
    if selected == "as-is":
        return [Mode.AS_IS]
    if selected == "to-be":
        return [Mode.TO_BE]
    return [settings.default_mode]


def _threshold_overrides(args: argparse.Namespace) -> dict[str, float]:
    mapping = {
        "tau_medio": getattr(args, "tau_medio", None),
        "tau_alto": getattr(args, "tau_alto", None),
        "min_face_coverage": getattr(args, "min_face_coverage", None),
        "min_audio_quality": getattr(args, "min_audio_quality", None),
        "lip_sync_threshold": getattr(args, "lip_sync_threshold", None),
        "confidence_low_threshold": getattr(args, "confidence_low", None),
    }
    return {key: float(value) for key, value in mapping.items() if value is not None}


def _settings_from_args(args: argparse.Namespace) -> Settings:
    env_file = getattr(args, "env_file", None)
    if env_file:
        path = Path(env_file).expanduser()
        if not path.exists():
            raise FileNotFoundError(f"No existe el archivo de entorno: {path}")
        settings = Settings(_env_file=str(path))
    else:
        settings = get_settings()

    overrides: dict[str, Any] = _threshold_overrides(args)
    if getattr(args, "mock", None) is not None:
        overrides["use_mock_models"] = bool(args.mock)
    if getattr(args, "device", None) is not None:
        overrides["device"] = args.device
    if getattr(args, "output", None) is not None:
        overrides["output_dir"] = Path(args.output).expanduser().resolve()
    if getattr(args, "cache_dir", None) is not None:
        overrides["cache_dir"] = Path(args.cache_dir).expanduser().resolve()
    if getattr(args, "data_dir", None) is not None:
        overrides["data_dir"] = Path(args.data_dir).expanduser().resolve()
    if overrides:
        settings = settings.with_overrides(**overrides)
    settings.ensure_directories()
    return settings


def _formats(value: str) -> tuple[str, ...]:
    items = tuple(
        item.strip().lower() for item in value.split(",") if item.strip()
    )
    allowed = {"json", "md", "html"}
    invalid = [item for item in items if item not in allowed]
    if invalid:
        raise argparse.ArgumentTypeError(
            f"Formatos invalidos: {', '.join(invalid)}. Usa json,md,html"
        )
    return items or ("json", "md", "html")


# ---------------------------------------------------------------------------
# Salida legible
# ---------------------------------------------------------------------------
def _print_dossier(dossier: Dossier) -> None:
    print(f"  Modo: {dossier.mode.value}")
    print(f"    Hibridacion : {dossier.hybridization.value if dossier.hybridization else 'no aplica'}")
    print(f"    Regla       : {dossier.rule_id.value}")
    print(f"    Categoria   : {dossier.category_label} ({dossier.category.value})")
    print(f"    Confianza   : {dossier.confidence:.3f} ({dossier.confidence_level.value})")
    print(f"    Revision    : {'si' if dossier.requires_human_review else 'no'}")
    print(f"    Externo     : {dossier.external_fact_status.value}")
    if dossier.mock:
        print("    ADVERTENCIA : expediente mock (datos simulados)")


def _print_analysis(dossiers: list[Dossier], outputs: dict[str, Path]) -> None:
    if not dossiers:
        print("Sin resultados.")
        return
    first = dossiers[0]
    print(f"Video      : {first.video.filename}")
    print(f"SHA-256    : {first.video.sha256}")
    print(f"Duracion   : {human_duration(first.video.duration_seconds)}")
    print(f"Resolucion : {first.video.resolution or 'n/d'}")
    print("")
    for dossier in dossiers:
        _print_dossier(dossier)
        print("")
    if outputs:
        print("Expedientes generados:")
        for key, path in sorted(outputs.items()):
            print(f"  {key}: {path}")
    else:
        print("No se exportaron archivos (--no-export).")


# ---------------------------------------------------------------------------
# Subcomando analyze
# ---------------------------------------------------------------------------
def cmd_analyze(args: argparse.Namespace) -> int:
    settings = _settings_from_args(args)
    video = Path(args.video).expanduser()
    if not video.exists():
        print(f"ERROR: no existe el video: {video}", file=sys.stderr)
        return 2

    modes = _mode_argument(args, settings)
    orchestrator = Orchestrator(settings)
    results = orchestrator.analyze(str(video), modes)
    dossiers = [build_dossier(results[mode], settings) for mode in modes]

    outputs: dict[str, Path] = {}
    if not args.no_export:
        for dossier in dossiers:
            mode_key = dossier.mode.value.lower().replace("-", "_")
            for fmt, path in write_dossier(
                dossier, settings.output_dir, formats=args.formats
            ).items():
                outputs[f"{mode_key}_{fmt}"] = path

    if args.print_json:
        payload = {
            dossier.mode.value: dossier.model_dump(mode="json") for dossier in dossiers
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        _print_analysis(dossiers, outputs)

    if args.fail_on_review and any(dossier.requires_human_review for dossier in dossiers):
        return 3
    return 0


# ---------------------------------------------------------------------------
# Subcomando batch
# ---------------------------------------------------------------------------
def cmd_batch(args: argparse.Namespace) -> int:
    settings = _settings_from_args(args)
    output = Path(args.output).expanduser().resolve() if args.output else None
    if output is not None:
        output.mkdir(parents=True, exist_ok=True)

    def progress(index: int, total: int, video: Path) -> None:
        if not args.quiet:
            print(f"[{index}/{total}] {video.name}")

    try:
        batch = run_batch(
            args.input_dir,
            settings,
            recursive=args.recursive,
            limit=args.limit,
            output_dir=output,
            formats=args.formats,
            progress=None if args.quiet else progress,
        )
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    metrics = batch.metrics
    print("")
    print("Lote procesado")
    print(f"  Directorio : {batch.directory}")
    print(f"  Videos     : {metrics.total_videos} (completados {metrics.completed}, fallidos {metrics.failed})")
    print(f"  Acuerdo    : {_fmt_pct(metrics.agreement_rate)}")
    print(f"  Cambios    : {metrics.category_changes}")
    print(
        "  Revision   : "
        f"{_fmt_pct(metrics.as_is.human_review_rate)} As-Is vs "
        f"{_fmt_pct(metrics.to_be.human_review_rate)} To-Be"
    )
    print(f"  Metricas   : {batch.metrics_json}")
    print(f"  CSV        : {batch.comparison_csv}")
    print(f"  Resumen    : {batch.summary_md}")
    if metrics.errors:
        print("  Errores:")
        for error in metrics.errors:
            print(f"    - {error['filename']}: {error['error']}")
    return 0 if metrics.completed > 0 else 1


def _fmt_pct(value: float | None) -> str:
    return "n/d" if value is None else f"{value * 100:.1f}%"


# ---------------------------------------------------------------------------
# Subcomando doctor
# ---------------------------------------------------------------------------
def _which(binary: str) -> str | None:
    path = Path(binary)
    if path.is_absolute() or path.parent != Path("."):
        return str(path) if path.exists() else None
    return shutil.which(binary)


def _check_import(module: str) -> tuple[bool, str]:
    try:
        spec = importlib.util.find_spec(module)
    except (ImportError, ValueError):
        return False, "modulo no encontrado"
    if spec is None:
        return False, "modulo no instalado"
    try:
        loaded = __import__(module)
        version = getattr(loaded, "__version__", None)
        return True, f"instalado{f' {version}' if version else ''}"
    except Exception as exc:  # noqa: BLE001
        return False, f"import falla: {type(exc).__name__}: {exc}"


def _check_binary(name: str, args: list[str]) -> tuple[bool, str]:
    resolved = _which(name)
    if not resolved:
        return False, "no encontrado en PATH"
    try:
        completed = subprocess.run(
            [resolved, *args],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
            check=False,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return True, f"{resolved} (no se pudo ejecutar: {exc})"
    first = ((completed.stdout or completed.stderr or "").strip().splitlines() or [""])[0]
    return True, f"{resolved} ({first[:110]})"


def _http_check(url: str, timeout: float = 3.0) -> tuple[bool, str]:
    request = urllib.request.Request(url, headers={"User-Agent": "disinfo-doctor/1.0"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
            return True, f"HTTP {response.status}"
    except (urllib.error.URLError, OSError, ValueError) as exc:
        return False, f"sin respuesta: {exc}"


def _collect_checks(settings: Settings, *, network: bool) -> list[EnvironmentCheck]:
    checks: list[EnvironmentCheck] = []
    version = sys.version_info
    py_status = "ok" if (3, 10) <= (version.major, version.minor) < (3, 13) else "warning"
    checks.append(
        EnvironmentCheck(
            name="python",
            status=py_status,
            detail=f"{platform.python_version()} en {platform.platform()}",
            required=True,
        )
    )

    for module, required, label in (
        ("pydantic", True, "pydantic"),
        ("pydantic_settings", True, "pydantic-settings"),
        ("yaml", True, "PyYAML"),
        ("dotenv", False, "python-dotenv"),
        ("numpy", False, "numpy"),
        ("cv2", False, "opencv"),
        ("torch", False, "torch"),
        ("faster_whisper", False, "faster-whisper"),
        ("transformers", False, "transformers"),
        ("streamlit", False, "streamlit"),
        ("pandas", False, "pandas"),
        ("soundfile", False, "soundfile"),
        ("librosa", False, "librosa"),
    ):
        ok, detail = _check_import(module)
        if ok:
            status = "ok"
        elif required:
            status = "error"
        else:
            status = "warning"
        checks.append(
            EnvironmentCheck(
                name=label,
                status=status,  # type: ignore[arg-type]
                detail=detail,
                required=required,
            )
        )

    ffmpeg_ok, ffmpeg_detail = _check_binary(settings.ffmpeg_binary, ["-version"])
    checks.append(
        EnvironmentCheck(
            name="ffmpeg",
            status="ok" if ffmpeg_ok else "error",
            detail=ffmpeg_detail,
            required=True,
        )
    )
    ffprobe_ok, ffprobe_detail = _check_binary(settings.ffprobe_binary, ["-version"])
    checks.append(
        EnvironmentCheck(
            name="ffprobe",
            status="ok" if ffprobe_ok else "warning",
            detail=ffprobe_detail,
            required=False,
        )
    )

    resolved, reason = resolve_device(settings.device)
    checks.append(
        EnvironmentCheck(
            name="gpu",
            status="ok" if resolved != "cpu" else "warning",
            detail=f"DEVICE={settings.device} -> {resolved}. {reason}",
            required=False,
        )
    )

    settings.ensure_directories()
    for label, path in (
        ("data_dir", settings.data_dir),
        ("cache_dir", settings.cache_dir),
        ("output_dir", settings.output_dir),
        ("uploads_dir", settings.uploads_dir),
    ):
        try:
            path.mkdir(parents=True, exist_ok=True)
            probe = path / f".doctor_{utc_now().strftime('%Y%m%d%H%M%S%f')}.tmp"
            probe.write_text("ok", encoding="utf-8")
            probe.unlink(missing_ok=True)
            checks.append(
                EnvironmentCheck(
                    name=label,
                    status="ok",
                    detail=f"{path} (escritura correcta)",
                    required=True,
                )
            )
        except OSError as exc:
            checks.append(
                EnvironmentCheck(
                    name=label,
                    status="error",
                    detail=f"{path}: {exc}",
                    required=True,
                )
            )

    env_path = Path.cwd() / ".env"
    checks.append(
        EnvironmentCheck(
            name=".env",
            status="ok" if env_path.exists() else "info",
            detail=str(env_path) if env_path.exists() else "no hay .env en el directorio actual; se usan defaults/YAML",
            required=False,
        )
    )
    checks.append(
        EnvironmentCheck(
            name="mock",
            status="warning" if settings.use_mock_models else "ok",
            detail="USE_MOCK_MODELS=true: resultados simulados" if settings.use_mock_models else "modelos reales habilitados",
            required=False,
        )
    )
    checks.append(
        EnvironmentCheck(
            name="factcheck",
            status="ok" if settings.enable_external_factcheck else "warning",
            detail=(
                f"Google key={'configurada' if settings.google_api_key else 'no configurada'}; "
                f"Wikipedia={settings.wikipedia_lang}; estado="
                f"{'habilitado' if settings.enable_external_factcheck else 'deshabilitado'}"
            ),
            required=False,
        )
    )

    if network:
        ollama_ok, ollama_detail = _http_check(f"{settings.ollama_base_url.rstrip('/')}/api/tags")
        checks.append(
            EnvironmentCheck(
                name="ollama",
                status="ok" if ollama_ok else "warning",
                detail=f"{settings.ollama_base_url}: {ollama_detail}",
                required=False,
            )
        )
        wiki_ok, wiki_detail = _http_check(
            f"https://{settings.wikipedia_lang}.wikipedia.org/w/api.php?action=query&meta=siteinfo&format=json"
        )
        checks.append(
            EnvironmentCheck(
                name="wikipedia",
                status="ok" if wiki_ok else "warning",
                detail=f"{settings.wikipedia_lang}.wikipedia.org: {wiki_detail}",
                required=False,
            )
        )
    return checks


_STATUS_LABELS = {
    "ok": "[OK]  ",
    "info": "[INFO]",
    "warning": "[WARN]",
    "error": "[ERR] ",
}


def cmd_doctor(args: argparse.Namespace) -> int:
    settings = _settings_from_args(args)
    checks = _collect_checks(settings, network=args.network)
    errors = [
        check for check in checks if check.status == "error" and check.required
    ]
    if args.json:
        payload = {
            "generated_at": utc_now().isoformat(),
            "version": __version__,
            "ok": not errors,
            "checks": [check.model_dump(mode="json") for check in checks],
            "settings": settings.masked_dict(),
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
    else:
        print("Verificacion de entorno")
        print(f"  Proyecto : {settings.project_root}")
        print(f"  Version  : {__version__}")
        print("")
        for check in checks:
            label = _STATUS_LABELS.get(check.status, check.status)
            print(f"{label} {check.name:<16} {check.detail}")
        print("")
        print("Resumen:")
        print(f"  OK       : {sum(1 for c in checks if c.status == 'ok')}")
        print(f"  Warnings : {sum(1 for c in checks if c.status == 'warning')}")
        print(f"  Errores  : {sum(1 for c in checks if c.status == 'error')}")
        print(f"  GPU      : {settings.resolved_device} ({settings.device_reason})")
        if errors:
            print("  Resultado: revisar los errores requeridos antes de ejecutar.")
        else:
            print("  Resultado: entorno listo (las advertencias son opcionales).")
    return 1 if errors else 0


# ---------------------------------------------------------------------------
# Subcomando config
# ---------------------------------------------------------------------------
def cmd_config(args: argparse.Namespace) -> int:
    settings = _settings_from_args(args)
    payload = settings.masked_dict()
    text = json.dumps(payload, ensure_ascii=False, indent=2)
    if args.write:
        path = atomic_write_text(Path(args.write).expanduser(), text + "\n")
        print(f"Configuracion escrita en: {path}")
    else:
        print(text)
    return 0


# ---------------------------------------------------------------------------
# Subcomando ui
# ---------------------------------------------------------------------------
def cmd_ui(args: argparse.Namespace) -> int:
    settings = _settings_from_args(args)
    if not UI_SCRIPT.exists():
        print(f"ERROR: no existe la interfaz: {UI_SCRIPT}", file=sys.stderr)
        return 2
    if importlib.util.find_spec("streamlit") is None:
        print(
            "ERROR: streamlit no esta instalado en la imagen. "
            "Reconstruye con INSTALL_EXTRAS=ui,dev o all.",
            file=sys.stderr,
        )
        return 2
    command = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(UI_SCRIPT),
        "--server.port",
        str(args.port),
        "--server.address",
        args.address,
    ]
    if args.headless:
        command.append("--server.headless=true")
    env = dict(os.environ)
    env["DISINFO_PROJECT_ROOT"] = str(settings.project_root)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(settings.project_root / "src"), env.get("PYTHONPATH", "")]
    ).rstrip(os.pathsep)
    env.setdefault("DATA_DIR", str(settings.data_dir))
    env.setdefault("CACHE_DIR", str(settings.cache_dir))
    env.setdefault("OUTPUT_DIR", str(settings.output_dir))
    env.setdefault("UPLOADS_DIR", str(settings.uploads_dir))
    print(f"Iniciando Streamlit en http://{args.address}:{args.port}")
    try:
        return subprocess.call(command, env=env)
    except KeyboardInterrupt:  # pragma: no cover - interactivo
        return 130


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------
def _add_common(parser: argparse.ArgumentParser, *, paths: bool = True) -> None:
    parser.add_argument("--env-file", help="Archivo .env alternativo")
    parser.add_argument(
        "--mock",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Activa/desactiva USE_MOCK_MODELS para esta ejecucion",
    )
    parser.add_argument(
        "--device",
        choices=["auto", "cuda", "mps", "cpu"],
        default=None,
        help="Sobrescribe DEVICE",
    )
    if paths:
        parser.add_argument("--data-dir", help="Sobrescribe DATA_DIR")
        parser.add_argument("--cache-dir", help="Sobrescribe CACHE_DIR")
        parser.add_argument("--output", help="Sobrescribe OUTPUT_DIR")
    parser.add_argument("--tau-medio", type=float, help="Sobrescribe TAU_MEDIO")
    parser.add_argument("--tau-alto", type=float, help="Sobrescribe TAU_ALTO")
    parser.add_argument("--min-face-coverage", type=float, help="Sobrescribe MIN_FACE_COVERAGE")
    parser.add_argument("--min-audio-quality", type=float, help="Sobrescribe MIN_AUDIO_QUALITY")
    parser.add_argument("--lip-sync-threshold", type=float, help="Sobrescribe LIP_SYNC_THRESHOLD")
    parser.add_argument("--confidence-low", type=float, help="Sobrescribe CONFIDENCE_LOW_THRESHOLD")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="disinfo",
        description=(
            "Clasificacion de desinformacion audiovisual con la Matriz de First Draft "
            "y hibridacion tecnologica (As-Is vs To-Be)."
        ),
    )
    parser.add_argument("--version", action="version", version=f"disinfo {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    analyze = subparsers.add_parser("analyze", help="Analiza un video")
    analyze.add_argument("video", help="Ruta del video")
    analyze.add_argument(
        "--mode",
        type=_normalize_mode,
        choices=["as-is", "to-be", "both"],
        default=None,
        help="Modo(s) a ejecutar; por defecto DEFAULT_MODE",
    )
    analyze.add_argument(
        "--formats",
        type=_formats,
        default=("json", "md", "html"),
        help="Formatos de exportacion separados por coma (json,md,html)",
    )
    analyze.add_argument("--no-export", action="store_true", help="No escribir expedientes")
    analyze.add_argument(
        "--print-json", action="store_true", help="Imprime los expedientes JSON en stdout"
    )
    analyze.add_argument(
        "--fail-on-review",
        action="store_true",
        help="Devuelve codigo 3 si se requiere revision humana",
    )
    _add_common(analyze)
    analyze.set_defaults(handler=cmd_analyze)

    batch = subparsers.add_parser("batch", help="Analiza un lote y compara As-Is vs To-Be")
    batch.add_argument("input_dir", help="Directorio con videos")
    batch.add_argument("--recursive", action="store_true", help="Buscar en subdirectorios")
    batch.add_argument("--limit", type=int, default=None, help="Maximo de videos")
    batch.add_argument(
        "--formats",
        type=_formats,
        default=("json", "md", "html"),
        help="Formatos por expediente (json,md,html)",
    )
    batch.add_argument("--quiet", action="store_true", help="Sin progreso por video")
    _add_common(batch)
    batch.set_defaults(handler=cmd_batch)

    doctor = subparsers.add_parser("doctor", help="Verifica Python, dependencias, GPU, ffmpeg y rutas")
    doctor.add_argument("--json", action="store_true", help="Salida JSON")
    doctor.add_argument(
        "--network", action="store_true", help="Comprueba Ollama y Wikipedia"
    )
    _add_common(doctor, paths=True)
    doctor.set_defaults(handler=cmd_doctor)

    config = subparsers.add_parser("config", help="Muestra la configuracion efectiva (secretos enmascarados)")
    config.add_argument("--write", help="Escribe el JSON en un archivo")
    _add_common(config, paths=True)
    config.set_defaults(handler=cmd_config)

    ui = subparsers.add_parser("ui", help="Abre la interfaz Streamlit")
    ui.add_argument("--port", type=int, default=8501)
    ui.add_argument("--address", default="localhost")
    ui.add_argument("--headless", action="store_true")
    _add_common(ui, paths=True)
    ui.set_defaults(handler=cmd_ui)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        reset_settings()
        return int(args.handler(args))
    except KeyboardInterrupt:  # pragma: no cover - interactivo
        print("Interrumpido por el usuario.", file=sys.stderr)
        return 130
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    except Exception as exc:  # noqa: BLE001 - la CLI no debe mostrar trazas por defecto
        print(f"ERROR inesperado: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
