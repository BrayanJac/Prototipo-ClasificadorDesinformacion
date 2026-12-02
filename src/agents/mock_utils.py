"""Utilidades deterministas para el modo mock (sin pesos descargados)."""

from __future__ import annotations

import random
import unicodedata

from core.schemas import AlertRegion
from core.utils import clamp, sha256_text

MANIPULATION_KEYWORDS = (
    "deepfake",
    "deep-fake",
    "manipulad",
    "manipulated",
    "rostro",
    "face",
    "cara",
    "cambiazo",
)
SYNTHETIC_KEYWORDS = (
    "synthetic",
    "sintet",
    "generad",
    "generated",
    "diffusion",
    "difusion",
    "ai-",
    "ia-",
    "text2video",
    "text-to-video",
)
ORGANIC_KEYWORDS = (
    "organic",
    "real",
    "original",
    "autentic",
    "authentic",
    "legit",
)
VOICE_KEYWORDS = (
    "voz",
    "voice",
    "audio",
    "clon",
    "clone",
    "tts",
    "speech",
)
NO_FACE_KEYWORDS = ("noface", "sin-rostro", "sin_rostro", "sinrostro")
NO_AUDIO_KEYWORDS = ("noaudio", "sin-audio", "sin_audio", "mudo")


def normalize(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text.lower())
    return "".join(char for char in decomposed if not unicodedata.combining(char))


def contains_any(text: str, keywords: tuple[str, ...]) -> bool:
    normalized = normalize(text)
    return any(keyword in normalized for keyword in keywords)


def filename_profile(filename: str) -> dict[str, bool]:
    text = normalize(filename)
    return {
        "manipulation": contains_any(text, MANIPULATION_KEYWORDS),
        "synthetic": contains_any(text, SYNTHETIC_KEYWORDS),
        "organic": contains_any(text, ORGANIC_KEYWORDS),
        "voice": contains_any(text, VOICE_KEYWORDS),
        "no_face": contains_any(text, NO_FACE_KEYWORDS),
        "no_audio": contains_any(text, NO_AUDIO_KEYWORDS),
    }


def rng_for(sha256: str, agent: str, seed: int = 42) -> random.Random:
    seed_value = int(sha256_text(f"{seed}:{agent}:{sha256}")[:16], 16)
    return random.Random(seed_value)


def uniform(rng: random.Random, low: float, high: float) -> float:
    return round(clamp(rng.uniform(low, high)), 4)


def mock_regions(
    rng: random.Random,
    count: int,
    label: str,
    timestamp: float = 0.0,
    frame_index: int = 0,
) -> list[AlertRegion]:
    regions: list[AlertRegion] = []
    for _ in range(max(0, count)):
        width = round(rng.uniform(0.12, 0.32), 3)
        height = round(rng.uniform(0.12, 0.32), 3)
        x = round(rng.uniform(0.05, max(0.06, 0.95 - width)), 3)
        y = round(rng.uniform(0.05, max(0.06, 0.95 - height)), 3)
        regions.append(
            AlertRegion(
                frame_index=frame_index,
                timestamp=timestamp,
                x=x,
                y=y,
                width=width,
                height=height,
                score=round(rng.uniform(0.55, 0.95), 3),
                label=label,
            )
        )
    return regions
