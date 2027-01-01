"""Render registry data into sparse, deterministic output."""

from __future__ import annotations

from typing import Any

INTEGER_VALUE_KEYS = {
    "context_window",
    "max_output_tokens",
    "max_images_per_request",
    "max_audio_length_seconds",
    "max_video_length_seconds",
    "max_videos_per_request",
    "max_audio_per_request",
    "output_vector_size",
    "min_thinking_budget",
    "max_stop_sequences",
    "prompt_cache_min_tokens",
    "rpm",
    "tpm",
    "rpd",
}

_INHERITED_PROVIDER_MODEL_FIELDS = (
    "pricing",
    "context_window",
    "max_output_tokens",
    "capabilities",
)


def render_registry(resolved: dict[str, Any], updated_at: str) -> dict[str, Any]:
    return {
        "version": 1,
        "updated_at": updated_at,
        "providers": _sorted_clean_mapping(resolved.get("providers", {})),
        "models": _sorted_clean_mapping(resolved.get("models", {})),
        "provider_models": _sorted_clean_mapping(resolved.get("provider_models", {})),
    }


def render_runtime_registry(rendered: dict[str, Any]) -> dict[str, Any]:
    """Produce the slim runtime payload written to ``models.min.json``.

    Provenance URLs (``source_url``, ``pricing_source_url``, ``source_urls``),
    ``provider_models`` fields identical to ``models[model_ref]``, and
    ``models.*.aliases`` entries that duplicate an existing ``provider_models``
    key for the same ``model_ref`` are omitted so GoModel downloads and caches
    only runtime-relevant diffs while ``models.json`` retains full audit data.
    """
    raw_models = rendered.get("models", {})
    raw_pms = rendered.get("provider_models", {})

    direct_pm_keys_by_ref: dict[str, set[str]] = {}
    slim_pms: dict[str, Any] = {}
    for pm_key, pm in raw_pms.items():
        model_ref = pm.get("model_ref")
        if isinstance(model_ref, str):
            direct_pm_keys_by_ref.setdefault(model_ref, set()).add(pm_key)
        base_model = raw_models.get(model_ref, {}) if isinstance(model_ref, str) else {}
        slim_pm: dict[str, Any] = {}
        for field, value in pm.items():
            if field in {"source_urls", "pricing_source_url"}:
                continue
            if field in _INHERITED_PROVIDER_MODEL_FIELDS and base_model.get(field) == value:
                continue
            if field == "behavior" and isinstance(value, dict) and isinstance(base_model.get("behavior"), dict):
                base_beh = base_model["behavior"]
                diff_beh = {k: v for k, v in value.items() if base_beh.get(k) != v}
                if not diff_beh:
                    continue
                value = diff_beh
            slim_pm[field] = value
        slim_pms[pm_key] = slim_pm

    slim_models: dict[str, Any] = {}
    for model_key, model in raw_models.items():
        redundant_aliases = direct_pm_keys_by_ref.get(model_key, set())
        slim_model: dict[str, Any] = {}
        for field, value in model.items():
            if field == "source_url":
                continue
            if field == "aliases" and isinstance(value, list):
                kept = [alias for alias in value if alias not in redundant_aliases]
                if not kept:
                    continue
                value = kept
            slim_model[field] = value
        slim_models[model_key] = slim_model

    return {
        "version": rendered.get("version", 1),
        "updated_at": rendered.get("updated_at", "1970-01-01T00:00:00Z"),
        "providers": rendered.get("providers", {}),
        "models": slim_models,
        "provider_models": slim_pms,
    }


def _sorted_clean_mapping(value: dict[str, Any]) -> dict[str, Any]:
    cleaned = {}
    for key in sorted(value):
        stripped = _strip_nulls(value[key], field_name=key)
        if stripped is not None:
            cleaned[key] = stripped
    return cleaned


def _strip_nulls(value: Any, *, field_name: str | None = None) -> Any:
    if isinstance(value, dict):
        cleaned = {
            key: cleaned
            for key, cleaned in ((key, _strip_nulls(item, field_name=key)) for key, item in value.items())
            if cleaned is not None
        }
        return cleaned or None
    if isinstance(value, list):
        cleaned = [cleaned for cleaned in (_strip_nulls(item) for item in value) if cleaned is not None]
        return cleaned or None
    if isinstance(value, tuple):
        cleaned = tuple(cleaned for cleaned in (_strip_nulls(item) for item in value) if cleaned is not None)
        return cleaned or None
    if field_name in INTEGER_VALUE_KEYS and isinstance(value, float) and value.is_integer():
        return int(value)
    return value
