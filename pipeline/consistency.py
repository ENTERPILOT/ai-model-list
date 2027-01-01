"""Make each model record agree with itself.

Sources describe the same fact in different fields and often fill only one of
them: a model lists image input but no vision capability, or an embedding
model arrives labelled as chat because its source had no mode at all. These
rules derive the missing side from the side that is stated. They never
contradict an explicit value, and curated overrides run afterwards.
"""

from __future__ import annotations

import re
from typing import Any

INPUT_MODALITY_CAPABILITIES = {
    "image": "vision",
    "audio": "audio_input",
    "video": "video_input",
    "pdf": "pdf_input",
}
TEXT_MODES = frozenset({"chat", "responses", "completion"})
# Names that say what a model is for, checked only when the sources left it
# as a text model. Kept narrow: "image" or "audio" in a name is not enough.
NAME_IMPLIED_MODES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(?:^|[-_.])(?:embed|embedding|embeddings)(?:$|[-_.])|^bge-"), "embedding"),
    (re.compile(r"(?:^|[-_.])tts(?:$|[-_.])|^orpheus-"), "audio_speech"),
)
MODE_MODALITIES = {
    "embedding": None,
    "audio_speech": {"input": ["text"], "output": ["audio"]},
}


def apply_consistency_rules(registry: dict[str, Any]) -> list[dict[str, str]]:
    """Fix records in place and report each change."""
    changes: list[dict[str, str]] = []
    for key, model in registry.get("models", {}).items():
        for rule in (
            _name_implied_mode,
            _capabilities_from_modalities,
            _implied_capabilities,
            _embedding_has_no_output_price,
        ):
            change = rule(key, model)
            if change:
                changes.append({"model": key, "change": change})

    models = registry.get("models", {})
    for key, provider_model in registry.get("provider_models", {}).items():
        model = models.get(provider_model.get("model_ref"), {})
        if isinstance(provider_model.get("capabilities"), dict):
            pm_view = {
                "modes": model.get("modes"),
                "modalities": model.get("modalities"),
                "capabilities": provider_model["capabilities"],
            }
            for rule in (_capabilities_from_modalities, _implied_capabilities):
                change = rule(key, pm_view)
                if change:
                    provider_model["capabilities"] = pm_view["capabilities"]
                    changes.append({"model": key, "change": change})
        change = _embedding_has_no_output_price(key, {**provider_model, "modes": model.get("modes")}, provider_model)
        if change:
            changes.append({"model": key, "change": change})
    return changes


def _name_implied_mode(key: str, model: dict[str, Any]) -> str | None:
    modes = model.get("modes") or []
    if not modes or not set(modes) <= TEXT_MODES:
        return None
    for pattern, mode in NAME_IMPLIED_MODES:
        if pattern.search(key):
            model["modes"] = [mode]
            modalities = MODE_MODALITIES[mode]
            if modalities is not None:
                model["modalities"] = {direction: list(values) for direction, values in modalities.items()}
            return f"modes {modes} -> ['{mode}']"
    return None


def _capabilities_from_modalities(key: str, model: dict[str, Any]) -> str | None:
    inputs = (model.get("modalities") or {}).get("input") or []
    if not TEXT_MODES & set(model.get("modes") or []):
        return None
    capabilities = model.get("capabilities") or {}
    added = [
        capability
        for modality, capability in INPUT_MODALITY_CAPABILITIES.items()
        if modality in inputs and capability not in capabilities
    ]
    if not added:
        return None
    model["capabilities"] = {**capabilities, **{capability: True for capability in added}}
    return "capabilities + " + ", ".join(added)


def _implied_capabilities(key: str, model: dict[str, Any]) -> str | None:
    capabilities = model.get("capabilities")
    if not isinstance(capabilities, dict) or not capabilities:
        return None
    added: list[str] = []
    if capabilities.get("tool_choice") is True and "function_calling" not in capabilities:
        added.append("function_calling")
    if not added:
        return None
    model["capabilities"] = {**capabilities, **{capability: True for capability in added}}
    return "capabilities + " + ", ".join(added)


def _embedding_has_no_output_price(
    key: str, record: dict[str, Any], target: dict[str, Any] | None = None
) -> str | None:
    target = record if target is None else target
    pricing = target.get("pricing")
    if record.get("modes") != ["embedding"] or not isinstance(pricing, dict) or "output_per_mtok" not in pricing:
        return None
    del pricing["output_per_mtok"]
    return "dropped output price of an embedding model"
