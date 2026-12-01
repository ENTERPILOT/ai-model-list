"""Helpers for extracting official Google Speech pricing needed for Vertex AI entries."""

from __future__ import annotations

import html
import re
from typing import Any


CHIRP_MARKER = "chirp (Speech-to-Text V2 only)"
# The first usage tier of standard V2 recognition, which is what a single
# request is billed at. Dynamic batch has its own, lower price further down.
STANDARD_FIRST_TIER_PATTERN = re.compile(
    r"Recognition.*?Standard\s+0 minute to [0-9,]+ minute\s+\$(?P<price>[0-9.]+) / 1 minute"
)


def build_google_speech_models_snapshot(html_text: str, source_url: str) -> list[dict[str, Any]]:
    text = _visible_text(html_text)
    match = STANDARD_FIRST_TIER_PATTERN.search(text)
    if CHIRP_MARKER not in text or match is None:
        raise ValueError("unable to locate Chirp pricing in Google Speech docs")

    return [
        {
            "id": "vertex_ai",
            "pricing_urls": [source_url],
            "models": [
                {
                    "id": "chirp",
                    "name": "Chirp",
                    "description": "Speech-to-Text V2 standard recognition model.",
                    "mode": "audio_transcription",
                    "match": {"equals": "chirp"},
                    "prices": {
                        "per_second_input": float(match.group("price")) / 60,
                    },
                }
            ],
        }
    ]


def _visible_text(html_text: str) -> str:
    text = re.sub(r"<(script|style)\b.*?</\1>", " ", html_text, flags=re.S | re.I)
    text = re.sub(r"<[^>]+>", " ", text)
    text = html.unescape(text).replace("\xa0", " ")
    return re.sub(r"\s+", " ", text)
