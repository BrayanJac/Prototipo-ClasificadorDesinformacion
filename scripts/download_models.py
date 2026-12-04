"""
Download all model checkpoints used by the prototype into data/models/cache.

The cache is partitioned by modality so it is obvious which model belongs to
which pipeline stage:

    data/models/cache/audio/   AASIST, RawNet2   (synthetic speech detection)
    data/models/cache/video/   Xception, VideoMAE, Effort, LipForensics
    data/models/cache/text/    Whisper           (speech-to-text)
    data/models/cache/tools/   ffmpeg CLI        (no model, copied on demand)

Usage:
  python scripts/download_models.py                  # download everything
  python scripts/download_models.py --name aasist
  python scripts/download_models.py --name xception --url <URL>
  python scripts/download_models.py --name xception --hf <REPO_ID>
  python scripts/download_models.py --name videomae --hf <REPO_ID>
  python scripts/download_models.py --name whisper --size small

Sources:
  - Audio (AASIST, RawNet2): official Hugging Face repos.
  - Video (Xception, VideoMAE): community Hugging Face mirrors.
  - Text (Whisper): openai-whisper package, fetched from the OpenAI CDN.
  - LipForensics: public Google Drive file.
  - Effort: Google Drive folder (the file must be downloaded manually; see the
    printed instructions).

After downloading, the files land in data/models/cache/<modality>/ and are
picked up by the model_path entries in config/config.yaml (no extra config
needed).
"""

import argparse
import shutil
import sys
from pathlib import Path

CACHE = Path(__file__).parent.parent / "data" / "models" / "cache"

AUDIO = "audio"
VIDEO = "video"
TEXT = "text"

# name: (modality, hf_repo, {repo_file: target_file})
HF_MODELS = {
    "aasist": {
        "modality": AUDIO,
        "repo": "SpeechAntiSpoofingBenchmarks/AASIST",
        "files": {"AASIST.pth": "AASIST.pth"},
    },
    "rawnet2": {
        "modality": AUDIO,
        "repo": "caa-speech-detection-asvspoof2019/rawnet2",
        "files": {"best.pt": "best.pt"},
    },
    "xception": {
        "modality": VIDEO,
        "repo": "RamadhanZome/deepfake-xception",
        "files": {"best_xception.pth": "checkpoint.pth"},
    },
    "videomae": {
        "modality": VIDEO,
        "repo": "Vansh180/VideoMae-ffc23-deepfake-detector",
        "files": {
            "model.safetensors": "model.safetensors",
            "config.json": "config.json",
            "preprocessor_config.json": "preprocessor_config.json",
        },
    },
}

# Whisper sizes supported by openai-whisper, ordered small -> large.
# VRAM needed for fp16 inference: base ~1 GB, small ~2 GB, medium ~5 GB,
# large-v3-turbo ~6 GB, large-v3 ~10 GB.
WHISPER_SIZES = (
    "tiny", "base", "small", "medium",
    "large-v3-turbo", "large-v3", "large", "turbo",
)
DEFAULT_WHISPER_SIZE = "large-v3"

# name: (file_id, target_file inside data/models/cache/video/<name>)
GOOGLE_DRIVE_FILES = {
    "lipforensics": ("1wfZnxZpyNd5ouJs0LjVls7zU0N_W73L7", "lipforensics_ff.pth"),
}

EFFORT_SOURCE = "https://drive.google.com/drive/folders/19kQwGDjF18uk78EnnypxxOLaG4Aa4v1h"
EFFORT_TARGET = "video/effort/effort_clip_L14_trainOn_FaceForensic.pth"


def model_dir(name: str, modality: str) -> Path:
    """Return data/models/cache/<modality>/<name>, creating it."""
    path = CACHE / modality / name
    path.mkdir(parents=True, exist_ok=True)
    return path


def whisper_checkpoint_names(size: str) -> list:
    """Candidate file names for a Whisper size, most specific first.

    The file name is not always `<size>.pt`: whisper aliases `large` and
    `turbo` to `large-v3.pt` and `large-v3-turbo.pt`.
    """
    import whisper

    names = []
    url = whisper._MODELS.get(size)
    if url:
        names.append(url.rsplit("/", 1)[-1])
    for alias in (size, f"{size}.pt"):
        if alias not in names:
            names.append(alias)
    return names


def download_whisper(size: str, force: bool) -> None:
    """Download a Whisper checkpoint into data/models/cache/text/whisper."""
    import whisper

    dest_dir = model_dir("whisper", TEXT)
    names = whisper_checkpoint_names(size)

    if not force:
        for name in names:
            existing = dest_dir / name
            if existing.exists():
                print(f"[skip] {existing} already exists")
                return

    print(f"Downloading Whisper '{size}' checkpoint to {dest_dir} ...")
    whisper.load_model(size, device="cpu", download_root=str(dest_dir))

    saved = next((dest_dir / n for n in names if (dest_dir / n).exists()), None)
    if saved is None:
        print(f"Warning: expected checkpoint not found in {dest_dir}")
        return
    size_mb = saved.stat().st_size / (1024 * 1024)
    print(f"Saved: {saved} ({size_mb:.1f} MB)")


def download_hf(model_name: str, repo_id: str, files: dict, force: bool,
                modality: str = AUDIO) -> None:
    """Download the given repo files into data/models/cache/<modality>/<name>."""
    import os

    from huggingface_hub import hf_hub_download, login

    if os.environ.get("HF_TOKEN"):
        login(token=os.environ["HF_TOKEN"])
    dest_dir = model_dir(model_name, modality)

    for repo_file, target in files.items():
        target_path = dest_dir / target
        if target_path.exists() and not force:
            print(f"[skip] {target_path} already exists")
            continue
        print(f"Downloading {repo_id}/{repo_file} ...")
        path = Path(hf_hub_download(
            repo_id=repo_id,
            filename=repo_file,
            local_dir=str(dest_dir),
        ))
        if path.resolve() != target_path.resolve():
            shutil.copyfile(path, target_path)
            if path.name != target.name:
                path.unlink(missing_ok=True)
        size_mb = target_path.stat().st_size / (1024 * 1024)
        print(f"Saved: {target_path} ({size_mb:.1f} MB)")


def _gdrive_download_url(file_id: str) -> str:
    """Resolve the direct download URL, including the confirmation token for large files."""
    import html
    import re
    import urllib.request

    base = f"https://drive.google.com/uc?export=download&id={file_id}"
    request = urllib.request.Request(base, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request) as response:
        content = response.read().decode("utf-8", errors="replace")
    if re.search(r"application/vnd\.google-apps|confirm=", content):
        match = re.search(r'name="confirm" value="([^"]+)"', content)
        if match:
            token = html.unescape(match.group(1))
            return f"{base}&confirm=t&uuid={token}"
    return base


def download_google_drive(file_id: str, target: Path, force: bool) -> None:
    """Download a public Google Drive file to target."""
    if target.exists() and not force:
        print(f"[skip] {target} already exists")
        return
    import urllib.request

    target.parent.mkdir(parents=True, exist_ok=True)
    url = _gdrive_download_url(file_id)
    print(f"Downloading {url} ...")
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(request) as response, open(target, "wb") as handle:
        shutil.copyfileobj(response, handle)
    size_mb = target.stat().st_size / (1024 * 1024)
    print(f"Saved: {target} ({size_mb:.1f} MB)")


def download_all(force: bool) -> None:
    for name in sorted(HF_MODELS | GOOGLE_DRIVE_FILES):
        download_named(name, force)
    download_named("whisper", force, size=DEFAULT_WHISPER_SIZE)
    download_named("effort", force)


def download_named(name: str, force: bool, url: str = None, hf_repo: str = None,
                   size: str = None) -> None:
    """Download a single model by --name."""
    if name in GOOGLE_DRIVE_FILES:
        if url:
            file_id = url.rsplit("id=", 1)[-1]
            target = model_dir(name, VIDEO) / (name + ".pth")
        else:
            file_id, target_name = GOOGLE_DRIVE_FILES[name]
            target = model_dir(name, VIDEO) / target_name
        download_google_drive(file_id, target, force)
        return

    if name == "effort":
        _print_effort_instructions()
        return

    if name == "whisper":
        download_whisper(size or DEFAULT_WHISPER_SIZE, force)
        return

    spec = HF_MODELS[name]
    download_hf(name, hf_repo or spec["repo"], spec["files"], force,
                modality=spec.get("modality", AUDIO))


def _print_effort_instructions() -> None:
    target = CACHE / EFFORT_TARGET
    print(f"Effort is hosted in a Google Drive folder:\n  {EFFORT_SOURCE}")
    print("It cannot be auto-downloaded by this script. Download manually")
    print(f"effort_clip_L14_trainOn_FaceForensic.pth and place it at:\n  {target}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    all_names = list(HF_MODELS) + list(GOOGLE_DRIVE_FILES) + ["effort", "whisper"]
    parser.add_argument("--name", choices=all_names,
                        help="Model checkpoint to download")
    parser.add_argument("--url", help="Direct / Google Drive download URL")
    parser.add_argument("--hf", metavar="REPO_ID",
                        help="Hugging Face repo override (only together with --name)")
    parser.add_argument("--size", choices=WHISPER_SIZES,
                        help=f"Whisper size (only with --name whisper). "
                             f"Default: {DEFAULT_WHISPER_SIZE}")
    parser.add_argument("--all", action="store_true", help="Download all models")
    parser.add_argument("--force", action="store_true",
                        help="Re-download even if the file already exists")
    args = parser.parse_args()

    if args.size and args.name != "whisper":
        print("--size only applies to --name whisper.")
        return 1

    if not args.name and not args.all:
        parser.print_help()
        return 1

    if args.name:
        if args.hf and args.url:
            print("Use either --hf or --url, not both.")
            return 1
        try:
            download_named(args.name, args.force, url=args.url, hf_repo=args.hf,
                           size=args.size)
        except Exception as exc:  # noqa: BLE001
            print(f"Error downloading {args.name}: {exc}")
            return 1
        return 0

    download_all(args.force)
    return 0


if __name__ == "__main__":
    sys.exit(main())
