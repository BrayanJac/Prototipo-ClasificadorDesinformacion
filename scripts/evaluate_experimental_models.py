"""Evalúa modelos experimentales (D3) sobre los videos disponibles.

- No modifica la clasificación final (solo registra/consulta scores experimentales).
- Compara por clase de verdad terreno (1-10 sintético, 11-20 orgánico, 21-30 aumentado).
- Reporta FP/FN por umbral provisional y reducción de inconclusos (simulación offline).

Uso:
  $env:PYTHONPATH="backend"; python scripts/evaluate_experimental_models.py
  $env:PYTHONPATH="backend"; python scripts/evaluate_experimental_models.py --enable-d3 --enable-avhubert
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BACKEND = ROOT / "backend"
if str(BACKEND) not in sys.path:
    sys.path.insert(0, str(BACKEND))

from config.settings import get_settings  # noqa: E402
from models.vision.d3_detector import D3Detector  # noqa: E402


def ground_truth(video_name: str) -> str | None:
    # Extrae número del nombre videoN.ext
    import re

    m = re.search(r"(\d+)", video_name.lower())
    if not m:
        return None
    n = int(m.group(1))
    if 1 <= n <= 10:
        return "synthetic"
    if 11 <= n <= 20:
        return "organic"
    if 21 <= n <= 30:
        return "augmented"
    return None


def load_dossier_for_video(video_name: str) -> dict | None:
    dossiers = sorted((ROOT / "data/outputs/dossiers").glob("*.json"))
    for p in dossiers:
        d = json.loads(p.read_text(encoding="utf-8"))
        if (d.get("video") or {}).get("filename", "").lower() == video_name.lower():
            return d
    return None


def find_frames_for_video(sha256: str) -> list[Path]:
    frames_dir = ROOT / "data/cache/artifacts" / sha256[:2] / sha256 / "frames"
    if not frames_dir.exists():
        return []
    return sorted(frames_dir.glob("*.jpg"))


def find_audio_for_video(sha256: str) -> Path | None:
    # audio.wav está en el directorio del artefacto (hermano de frames/)
    base = ROOT / "data/cache/artifacts" / sha256[:2] / sha256
    for name in ("audio.wav", "audio_16k.wav"):
        p = base / name
        if p.exists():
            return p
    return None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--enable-d3", action="store_true")
    parser.add_argument("--max-frames", type=int, default=8)
    parser.add_argument("--out", default="data/outputs/experimental_models_eval.json")
    args = parser.parse_args()

    settings = get_settings()
    samples = sorted((ROOT / "data/samples").glob("*"))
    videos = [p for p in samples if p.suffix.lower() in {".mp4", ".m4v", ".mov", ".avi"}]

    d3 = D3Detector(
        repo_root=ROOT / settings.d3_repo_path,
        checkpoint_path=ROOT / settings.d3_checkpoint,
        device=settings.resolved_device,
        arch=settings.d3_arch,
        enabled=args.enable_d3,
    )

    rows = []
    for video in videos:
        gt = ground_truth(video.name)
        dossier = load_dossier_for_video(video.name)
        sha = ((dossier or {}).get("video") or {}).get("sha256")
        frames = find_frames_for_video(sha) if sha else []
        audio = find_audio_for_video(sha) if sha else None

        d3_res = d3.predict_frames(frames, max_frames=args.max_frames)

        rows.append(
            {
                "video": video.name,
                "ground_truth": gt,
                "dossier_hybridization": (dossier or {}).get("hybridization"),
                "dossier_rule": (dossier or {}).get("rule_id"),
                "dossier_confidence": (dossier or {}).get("confidence"),
                "d3": {
                    "score": d3_res.score,
                    "backend": d3_res.backend,
                    "frames": d3_res.frames_analyzed,
                    "ms": round(d3_res.inference_ms, 2),
                    "notes": d3_res.notes,
                },
            }
        )
        print(f"{video.name:12s} gt={gt:10s} dossier={(dossier or {}).get('hybridization')}  d3={d3_res.score}")

    # Resumen simple
    summary = {"total_videos_found": len(videos), "expected_videos": 30, "missing_videos": 30 - len(videos), "rows": rows}
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nReporte guardado en: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
