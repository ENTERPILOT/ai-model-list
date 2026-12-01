"""Drop price values no provider could have published.

The aggregator feeds carry a steady trickle of unit mistakes: a per-search or
per-page price stored as a per-token price, a router's "-1" placeholder, or
cache read and write rates in each other's fields. A consumer multiplies these
by token counts, so one bad value turns into a wildly wrong cost. Removing the
value lets a better source fill the field, or leaves it unknown, which every
consumer already handles.
"""

from __future__ import annotations

from typing import Any, Iterable

from pipeline.types import SourceEvidence

# The dearest real per-token price is in the hundreds of dollars per million
# tokens (reasoning "pro" output, realtime audio). Four digits is always a
# per-request, per-page or per-minute price in the wrong field.
MAX_PLAUSIBLE_TOKEN_PRICE_PER_MTOK = 1000.0
# For models that are never billed per token on their main price, the bar is
# lower still: an OCR model at $500 per million "tokens" is a per-page price.
MAX_PLAUSIBLE_UNIT_MODE_TOKEN_PRICE_PER_MTOK = 100.0
UNIT_PRICED_MODES = frozenset({"rerank", "ocr", "audio_transcription"})
TOKEN_PRICE_SUFFIX = "_per_mtok"
CACHE_FIELDS = ("cached_input_per_mtok", "cache_write_per_mtok", "cache_write_1h_per_mtok")
PRIMARY_TOKEN_FIELDS = ("input_per_mtok", "output_per_mtok")


def sanitize_pricing(pricing: Any, *, modes: Iterable[str] | None = None) -> tuple[Any, list[str]]:
    """Return ``pricing`` without implausible values, plus what was removed."""
    if not isinstance(pricing, dict):
        return pricing, []

    cleaned = dict(pricing)
    issues: list[str] = []

    if any(_is_negative(cleaned.get(field)) for field in PRIMARY_TOKEN_FIELDS):
        # A negative base price marks a router with no price of its own.
        return None, ["negative base price"]
    for field in [field for field, value in cleaned.items() if _is_negative(value)]:
        del cleaned[field]
        issues.append(f"negative {field}")

    ceiling = MAX_PLAUSIBLE_TOKEN_PRICE_PER_MTOK
    mode_set = {mode for mode in modes or () if isinstance(mode, str)}
    if mode_set and mode_set <= UNIT_PRICED_MODES:
        ceiling = MAX_PLAUSIBLE_UNIT_MODE_TOKEN_PRICE_PER_MTOK
    for field in [
        field
        for field, value in cleaned.items()
        if field.endswith(TOKEN_PRICE_SUFFIX) and _is_number(value) and value >= ceiling
    ]:
        del cleaned[field]
        issues.append(f"implausible {field}")

    for field in ("tiers", "time_windows"):
        if field in cleaned and not _nested_rates_plausible(cleaned[field], ceiling):
            # A tier table with one bad rate cannot be trusted for the others.
            del cleaned[field]
            issues.append(f"implausible {field}")

    cached = cleaned.get("cached_input_per_mtok")
    base = cleaned.get("input_per_mtok")
    if _is_number(cached) and _is_number(base) and cached > base:
        # A cache hit never costs more than fresh input; the source has its
        # cache fields mixed up, so none of them can be trusted.
        for field in CACHE_FIELDS:
            if field in cleaned:
                del cleaned[field]
        issues.append("cached input dearer than input")

    if not any(key != "currency" for key in cleaned):
        return None, issues or ["no prices"]
    return cleaned, issues


def sanitize_evidence(evidence: Iterable[SourceEvidence]) -> tuple[list[SourceEvidence], list[dict[str, Any]]]:
    """Sanitize every record's pricing in place and report what was dropped."""
    records = list(evidence)
    dropped: list[dict[str, Any]] = []
    seen: set[int] = set()
    for record in records:
        fields = record.fields
        # Several records can share one fields dict; clean each only once.
        if id(fields) in seen or "pricing" not in fields:
            continue
        seen.add(id(fields))
        cleaned, issues = sanitize_pricing(fields["pricing"], modes=fields.get("modes"))
        if not issues:
            continue
        if cleaned is None:
            del fields["pricing"]
        else:
            fields["pricing"] = cleaned
        dropped.append(
            {
                "source": record.source_name,
                "source_model_id": record.source_model_id,
                "issues": issues,
            }
        )
    return records, dropped


def sanitize_registry(registry: dict[str, Any]) -> list[dict[str, Any]]:
    """Apply the mode-aware checks to merged records, where modes are final."""
    dropped: list[dict[str, Any]] = []
    models = registry.get("models", {})
    for section in ("models", "provider_models"):
        for key, record in registry.get(section, {}).items():
            if "pricing" not in record:
                continue
            model = record if section == "models" else models.get(record.get("model_ref"), {})
            cleaned, issues = sanitize_pricing(record["pricing"], modes=model.get("modes"))
            if not issues:
                continue
            if cleaned is None:
                del record["pricing"]
                record.pop("pricing_source_url", None)
            else:
                record["pricing"] = cleaned
            dropped.append({"source": section, "source_model_id": key, "issues": issues})
    return dropped


def _nested_rates_plausible(entries: Any, ceiling: float) -> bool:
    if not isinstance(entries, list):
        return False
    for entry in entries:
        rates = entry.get("pricing", entry) if isinstance(entry, dict) else {}
        for field, value in rates.items():
            if field.endswith(TOKEN_PRICE_SUFFIX) and _is_number(value) and (value < 0 or value >= ceiling):
                return False
    return True


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_negative(value: Any) -> bool:
    return _is_number(value) and value < 0
