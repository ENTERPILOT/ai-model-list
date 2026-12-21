"""Helpers for extracting the OpenCode Zen model catalog from docs HTML.

The docs page at https://opencode.ai/docs/zen renders a "Models" table
(``Model | Model ID | Endpoint | AI SDK Package``) alongside pricing tables for
chat (``Model | Input | Output | Cached Read | Cached Write``), image
generation (``Model | Price | Notes``), video generation
(``Model | 480p | 720p | 1080p | Input image``), and embeddings
(``Model | Input``).

The /zen/v1/models JSON endpoint only returns IDs, so the docs page is the
authoritative pricing source. We join the tables on the display name and emit a
snapshot in the same shape consumed by ``normalize_pydantic_genai_rows``.
"""

from __future__ import annotations

import re
from typing import Any


MODELS_TABLE_PATTERN = re.compile(
    r"<table>\s*<thead>\s*<tr>\s*<th>Model</th>\s*<th>Model ID</th>"
    r"\s*<th>Endpoint</th>\s*<th>AI SDK Package</th>\s*</tr>\s*</thead>"
    r"\s*<tbody>(?P<body>.*?)</tbody>\s*</table>",
    re.S,
)
PRICING_TABLE_PATTERN = re.compile(
    r"<table>\s*<thead>\s*<tr>\s*<th>Model</th>\s*<th>Input</th>"
    r"\s*<th>Output</th>\s*<th>Cached Read</th>\s*<th>Cached Write</th>"
    r"\s*</tr>\s*</thead>\s*<tbody>(?P<body>.*?)</tbody>\s*</table>",
    re.S,
)
IMAGE_PRICING_TABLE_PATTERN = re.compile(
    r"<table>\s*<thead>\s*<tr>\s*<th>Model</th>\s*<th>Price</th>"
    r"\s*<th>Notes</th>\s*</tr>\s*</thead>\s*<tbody>(?P<body>.*?)</tbody>\s*</table>",
    re.S,
)
VIDEO_PRICING_TABLE_PATTERN = re.compile(
    r"<table>\s*<thead>\s*<tr>\s*<th>Model</th>\s*<th>480p</th>"
    r"\s*<th>720p</th>\s*<th>1080p</th>\s*<th>Input image</th>"
    r"\s*</tr>\s*</thead>\s*<tbody>(?P<body>.*?)</tbody>\s*</table>",
    re.S,
)
MINIMAX_VIDEO_PRICING_TABLE_PATTERN = re.compile(
    r"<table>\s*<thead>\s*<tr>\s*<th>Model</th>\s*<th>Output video</th>"
    r"\s*<th>Input video</th>\s*<th>Input image</th>"
    r"\s*</tr>\s*</thead>\s*<tbody>(?P<body>.*?)</tbody>\s*</table>",
    re.S,
)
EMBEDDING_PRICING_TABLE_PATTERN = re.compile(
    r"<table>\s*<thead>\s*<tr>\s*<th>Model</th>\s*<th>Input</th>"
    r"\s*</tr>\s*</thead>\s*<tbody>(?P<body>.*?)</tbody>\s*</table>",
    re.S,
)
MODELS_ROW_PATTERN = re.compile(
    r"<tr>\s*<td>(?P<name>[^<]+)</td>"
    r"\s*<td>(?P<id>[^<]+)</td>"
    r"\s*<td>(?P<endpoint>.*?)</td>"
    r"\s*<td>(?P<package>.*?)</td>\s*</tr>",
    re.S,
)
PRICING_ROW_PATTERN = re.compile(
    r"<tr>\s*<td>(?P<name>[^<]+)</td>"
    r"\s*<td>(?P<input>[^<]+)</td>"
    r"\s*<td>(?P<output>[^<]+)</td>"
    r"\s*<td>(?P<cached_read>[^<]+)</td>"
    r"\s*<td>(?P<cached_write>[^<]+)</td>\s*</tr>",
    re.S,
)
IMAGE_PRICING_ROW_PATTERN = re.compile(
    r"<tr>\s*<td>(?P<name>[^<]+)</td>"
    r"\s*<td>(?P<price>[^<]+)</td>"
    r"\s*<td>(?P<notes>.*?)</td>\s*</tr>",
    re.S,
)
VIDEO_PRICING_ROW_PATTERN = re.compile(
    r"<tr>\s*<td>(?P<name>[^<]+)</td>"
    r"\s*<td>(?P<p480>[^<]+)</td>"
    r"\s*<td>(?P<p720>[^<]+)</td>"
    r"\s*<td>(?P<p1080>[^<]+)</td>"
    r"\s*<td>(?P<input_image>[^<]+)</td>\s*</tr>",
    re.S,
)
MINIMAX_VIDEO_PRICING_ROW_PATTERN = re.compile(
    r"<tr>\s*<td>(?P<name>[^<]+)</td>"
    r"\s*<td>(?P<output_video>[^<]+)</td>"
    r"\s*<td>(?P<input_video>[^<]+)</td>"
    r"\s*<td>(?P<input_image>[^<]+)</td>\s*</tr>",
    re.S,
)
MINIMAX_VIDEO_RESOLUTION_PATTERN = re.compile(
    r"^(?P<name>.+?)\s*\((?P<resolution>480P|768P|2K)\)\s*$",
    re.IGNORECASE,
)
EMBEDDING_PRICING_ROW_PATTERN = re.compile(
    r"<tr>\s*<td>(?P<name>[^<]+)</td>"
    r"\s*<td>(?P<input>[^<]+)</td>\s*</tr>",
    re.S,
)
TIER_SUFFIX_PATTERN = re.compile(r"\s*\([^)]*tokens\)\s*$")
ENDPOINT_TEXT_PATTERN = re.compile(r"<code[^>]*>([^<]+)</code>")
DOLLAR_AMOUNT_PATTERN = re.compile(r"\$(\d+(?:\.\d+)?)")
INPUT_IMAGE_FEE_PATTERN = re.compile(r"\$(\d+(?:\.\d+)?)\s+per input image", re.IGNORECASE)
NOTES_TOKEN_FEE_PATTERN = re.compile(
    r"\$(\d+(?:\.\d+)?)\s*/\s*\$(\d+(?:\.\d+)?)\s+per 1M input / output tokens",
    re.IGNORECASE,
)
NOTES_CACHED_INPUT_FEE_PATTERN = re.compile(
    r"\$(\d+(?:\.\d+)?)\s+per 1M cached input tokens",
    re.IGNORECASE,
)


def build_opencode_zen_models_snapshot(html: str, source_url: str) -> list[dict[str, Any]]:
    chat_pricing = _parse_pricing_table(html)
    image_pricing = _parse_image_pricing_table(html)
    video_pricing = _parse_video_pricing_table(html)
    embedding_pricing = _parse_embedding_pricing_table(html)

    models: list[dict[str, Any]] = []
    for row in _iter_model_rows(html):
        name = row["name"]
        mode = _mode_from_endpoint(row["endpoint"])
        prices = chat_pricing.get(name)
        if prices is None and name in image_pricing:
            prices = image_pricing[name]
            if mode == "chat":
                mode = "image_generation"
        elif prices is None and name in video_pricing:
            prices = video_pricing[name]
            if mode == "chat":
                mode = "video_generation"
        elif prices is None and name in embedding_pricing:
            prices = embedding_pricing[name]
            if mode == "chat":
                mode = "embedding"

        model: dict[str, Any] = {
            "id": row["id"],
            "name": name,
            "mode": mode,
        }
        if prices:
            model["prices"] = prices
        models.append(model)

    return [
        {
            "id": "opencode_zen",
            "pricing_urls": [source_url],
            "models": models,
        }
    ]


def _iter_model_rows(html: str):
    match = MODELS_TABLE_PATTERN.search(html)
    if match is None:
        return
    for row_match in MODELS_ROW_PATTERN.finditer(match.group("body")):
        yield {
            "name": row_match.group("name").strip(),
            "id": row_match.group("id").strip(),
            "endpoint": row_match.group("endpoint"),
        }


def _parse_pricing_table(html: str) -> dict[str, dict[str, float]]:
    match = PRICING_TABLE_PATTERN.search(html)
    if match is None:
        return {}

    pricing_by_name: dict[str, dict[str, float]] = {}
    for row_match in PRICING_ROW_PATTERN.finditer(match.group("body")):
        raw_name = row_match.group("name").strip()
        display_name = TIER_SUFFIX_PATTERN.sub("", raw_name).strip()
        if display_name in pricing_by_name:
            continue
        prices = {
            "input_mtok": _parse_dollar(row_match.group("input")),
            "output_mtok": _parse_dollar(row_match.group("output")),
            "cache_read_mtok": _parse_dollar(row_match.group("cached_read")),
            "cache_write_mtok": _parse_dollar(row_match.group("cached_write")),
        }
        pricing_by_name[display_name] = {key: value for key, value in prices.items() if value is not None}
    return pricing_by_name


def _parse_image_pricing_table(html: str) -> dict[str, dict[str, float]]:
    match = IMAGE_PRICING_TABLE_PATTERN.search(html)
    if match is None:
        return {}

    pricing_by_name: dict[str, dict[str, float]] = {}
    for row_match in IMAGE_PRICING_ROW_PATTERN.finditer(match.group("body")):
        name = row_match.group("name").strip()
        price_text = row_match.group("price").strip()
        amounts = [float(value) for value in DOLLAR_AMOUNT_PATTERN.findall(price_text)]
        prices: dict[str, float] = {}
        lowered = price_text.lower()
        if "per 1m tokens" in lowered and len(amounts) == 3:
            notes_lower = row_match.group("notes").lower()
            prices["input_mtok"] = amounts[0]
            # Zen labels the three amounts in the notes column. H3 Image is
            # text input / image input / image output, not text output.
            if "image input" in notes_lower and "text output" not in notes_lower:
                prices["input_image_mtok"] = amounts[1]
                prices["output_image_mtok"] = amounts[2]
            else:
                prices["output_mtok"] = amounts[1]
                prices["output_image_mtok"] = amounts[2]
        elif "/ image" in lowered and amounts:
            prices["per_image"] = amounts[0]

        notes_text = row_match.group("notes")
        input_image_match = INPUT_IMAGE_FEE_PATTERN.search(notes_text)
        if input_image_match is not None:
            prices["input_per_image"] = float(input_image_match.group(1))
        token_fee_match = NOTES_TOKEN_FEE_PATTERN.search(notes_text)
        if token_fee_match is not None:
            prices.setdefault("input_mtok", float(token_fee_match.group(1)))
            prices.setdefault("output_mtok", float(token_fee_match.group(2)))
        cached_input_match = NOTES_CACHED_INPUT_FEE_PATTERN.search(notes_text)
        if cached_input_match is not None:
            prices.setdefault("cache_read_mtok", float(cached_input_match.group(1)))

        pricing_by_name[name] = prices
    return pricing_by_name


def _parse_video_pricing_table(html: str) -> dict[str, dict[str, float]]:
    pricing_by_name: dict[str, dict[str, float]] = {}
    match = VIDEO_PRICING_TABLE_PATTERN.search(html)
    if match is not None:
        for row_match in VIDEO_PRICING_ROW_PATTERN.finditer(match.group("body")):
            name = row_match.group("name").strip()
            prices: dict[str, float] = {}
            for col in ("p480", "p720", "p1080"):
                per_second = _parse_first_dollar(row_match.group(col))
                if per_second is not None:
                    prices["per_second_output"] = per_second
                    break
            input_image = _parse_first_dollar(row_match.group("input_image"))
            if input_image is not None:
                prices["input_per_image"] = input_image
            pricing_by_name[name] = prices

    match = MINIMAX_VIDEO_PRICING_TABLE_PATTERN.search(html)
    if match is None:
        return pricing_by_name

    # The catalog records one per-second rate. MiniMax H3 rows publish a rate
    # per resolution, and the MiniMax catalog uses the 768P rates. A row with
    # no 768P price is left unpriced rather than stored at another resolution.
    # Input images bill only after the first five, so that conditional fee is
    # not stored as an unconditional input_per_image.
    output_rates: dict[str, dict[str, float]] = {}
    input_rates: dict[str, dict[str, float]] = {}
    for row_match in MINIMAX_VIDEO_PRICING_ROW_PATTERN.finditer(match.group("body")):
        raw_name = row_match.group("name").strip()
        resolution_match = MINIMAX_VIDEO_RESOLUTION_PATTERN.match(raw_name)
        if resolution_match is None:
            continue
        name = resolution_match.group("name").strip()
        resolution = resolution_match.group("resolution").upper()
        output_rate = _parse_first_dollar(row_match.group("output_video"))
        if output_rate is not None:
            output_rates.setdefault(name, {})[resolution] = output_rate
        input_rate = _parse_first_dollar(row_match.group("input_video"))
        if input_rate is not None:
            input_rates.setdefault(name, {})[resolution] = input_rate

    for name, rates in output_rates.items():
        if "768P" not in rates:
            continue
        prices = {"per_second_output": rates["768P"]}
        input_rate = input_rates.get(name, {}).get("768P")
        if input_rate is not None:
            prices["per_second_input"] = input_rate
        pricing_by_name[name] = prices
    return pricing_by_name


def _parse_embedding_pricing_table(html: str) -> dict[str, dict[str, float]]:
    match = EMBEDDING_PRICING_TABLE_PATTERN.search(html)
    if match is None:
        return {}

    pricing_by_name: dict[str, dict[str, float]] = {}
    for row_match in EMBEDDING_PRICING_ROW_PATTERN.finditer(match.group("body")):
        name = row_match.group("name").strip()
        input_price = _parse_dollar(row_match.group("input"))
        prices: dict[str, float] = {}
        if input_price is not None:
            prices["input_mtok"] = input_price
        pricing_by_name[name] = prices
    return pricing_by_name


def _parse_dollar(value: str) -> float | None:
    cleaned = value.strip()
    if not cleaned or cleaned in {"-", "—"}:
        return None
    if cleaned.lower() == "free":
        return 0.0
    if cleaned.startswith("$"):
        cleaned = cleaned[1:]
    try:
        return float(cleaned)
    except ValueError:
        return None


def _parse_first_dollar(value: str) -> float | None:
    match = DOLLAR_AMOUNT_PATTERN.search(value)
    if match is None:
        return None
    return float(match.group(1))


def _mode_from_endpoint(endpoint_html: str) -> str:
    match = ENDPOINT_TEXT_PATTERN.search(endpoint_html)
    if match is None:
        return "chat"
    url = match.group(1).rstrip("/")
    if "/embeddings" in url:
        return "embedding"
    if "/images/generations" in url or url.endswith("/images"):
        return "image_generation"
    if "/videos/generations" in url or "/video_generation" in url or url.endswith("/videos"):
        return "video_generation"
    if "/audio/transcriptions" in url or "/audio/translations" in url:
        return "audio_transcription"
    if "/audio/speech" in url:
        return "audio_speech"
    return "chat"
