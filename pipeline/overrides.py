"""Verified corrections applied on top of the resolved registry.

``registry/curated/overrides.json`` holds values a curator read on the
provider's own page and found the aggregated registry to disagree with. Each
entry names a ``provider/model`` key, the fields to set or remove, the page the
value came from and the date it was checked.

An override is a patch over upstream data, so it is expected to go away: once
the sources catch up the entry changes nothing and is reported as redundant,
and it should then be deleted.
"""

from __future__ import annotations

from copy import deepcopy
from datetime import date
from typing import Any, Mapping

# Fields that exist on a provider_models entry. Anything else (modes,
# deprecation_date, capabilities, ...) describes the model itself.
PROVIDER_MODEL_FIELDS = frozenset({"pricing", "context_window", "max_output_tokens"})
SCOPES = frozenset({"auto", "provider", "model"})

STATUS_APPLIED = "applied"
STATUS_REDUNDANT = "redundant"
STATUS_MISSING = "missing_target"


def override_errors(overrides: Any) -> list[str]:
    """Return what is wrong with the overrides file, so a bad edit fails early."""
    if not isinstance(overrides, list):
        return ["overrides must be a list"]

    errors: list[str] = []
    seen: set[str] = set()
    for index, entry in enumerate(overrides):
        key = entry.get("key") if isinstance(entry, Mapping) else None
        label = key if isinstance(key, str) and key else f"overrides[{index}]"
        if not isinstance(entry, Mapping) or not isinstance(key, str) or "/" not in key:
            errors.append(f"{label}: key must be a provider/model key")
            continue
        if key in seen:
            errors.append(f"{label}: duplicate key")
        seen.add(key)
        set_fields = entry.get("set", {})
        unset_fields = entry.get("unset", [])
        if not isinstance(set_fields, Mapping) or not isinstance(unset_fields, list):
            errors.append(f"{label}: set must be an object and unset a list")
            continue
        if not set_fields and not unset_fields:
            errors.append(f"{label}: nothing to set or unset")
        if any(value is None for value in set_fields.values()):
            errors.append(f"{label}: use unset to remove a field, not a null in set")
        if set(set_fields) & set(unset_fields):
            errors.append(f"{label}: a field is both set and unset")
        if entry.get("scope", "auto") not in SCOPES:
            errors.append(f"{label}: scope must be one of {sorted(SCOPES)}")
        if not isinstance(entry.get("source_url"), str) or not entry["source_url"].startswith("http"):
            errors.append(f"{label}: source_url must be the page the value was read from")
        try:
            date.fromisoformat(str(entry.get("verified_at")))
        except ValueError:
            errors.append(f"{label}: verified_at must be an ISO date")
    return errors


def apply_overrides(registry: dict[str, Any], overrides: list[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Patch ``registry`` in place and report what each override did."""
    models = registry.get("models", {})
    provider_models = registry.get("provider_models", {})
    providers_by_model: dict[str, set[str]] = {}
    for provider_model_key, provider_model in provider_models.items():
        providers_by_model.setdefault(provider_model.get("model_ref"), set()).add(
            provider_model_key.split("/", 1)[0]
        )

    results: list[dict[str, Any]] = []
    for entry in overrides:
        key = entry["key"]
        provider_model = provider_models.get(key)
        if provider_model is None:
            results.append({"key": key, "status": STATUS_MISSING})
            continue

        provider_slug = key.split("/", 1)[0]
        model_key = provider_model.get("model_ref")
        model = models.get(model_key)
        scope = entry.get("scope", "auto")
        touch_model = model is not None and (
            scope == "model"
            or (
                scope == "auto"
                and (
                    model.get("owned_by") == provider_slug
                    or providers_by_model.get(model_key, set()) <= {provider_slug}
                )
            )
        )

        if scope != "model" and _touches_pricing(entry) and "pricing" not in provider_model and not touch_model:
            # A provider_models price replaces the model's price wholesale, so
            # start from the inherited price instead of a one-field stub.
            inherited = (model or {}).get("pricing")
            if isinstance(inherited, dict):
                provider_model["pricing"] = deepcopy(inherited)

        changed = False
        for path, value in entry.get("set", {}).items():
            if _patches_provider_model(provider_model, path, scope):
                changed |= _set_path(provider_model, path, value)
            if touch_model:
                changed |= _set_path(model, path, value)
        for path in entry.get("unset", []):
            if _patches_provider_model(provider_model, path, scope):
                changed |= _unset_path(provider_model, path)
            if touch_model:
                changed |= _unset_path(model, path)
        for record in (provider_model, model if touch_model else None):
            if record is not None and set(record.get("pricing", {"-": 0})) <= {"currency"}:
                del record["pricing"]
                record.pop("pricing_source_url", None)

        if changed and "pricing" in provider_model and _touches_pricing(entry):
            provider_model["pricing_source_url"] = entry["source_url"]
        results.append({"key": key, "status": STATUS_APPLIED if changed else STATUS_REDUNDANT})
    return results


def _patches_provider_model(provider_model: Mapping[str, Any], path: str, scope: str) -> bool:
    field = path.split(".", 1)[0]
    if scope == "model" or field not in PROVIDER_MODEL_FIELDS:
        return False
    # Without a price of its own the entry inherits the model's, which the
    # same override patches; adding a partial price here would hide the rest.
    return field != "pricing" or "pricing" in provider_model


def _touches_pricing(entry: Mapping[str, Any]) -> bool:
    paths = [*entry.get("set", {}), *entry.get("unset", [])]
    return any(path.split(".", 1)[0] == "pricing" for path in paths)


def _set_path(record: dict[str, Any], path: str, value: Any) -> bool:
    parent, leaf = _walk(record, path, create=True)
    if parent.get(leaf) == value:
        return False
    parent[leaf] = deepcopy(value)
    if path.startswith("pricing."):
        record["pricing"].setdefault("currency", "USD")
    return True


def _unset_path(record: dict[str, Any], path: str) -> bool:
    parent, leaf = _walk(record, path, create=False)
    if parent is None or leaf not in parent:
        return False
    del parent[leaf]
    return True


def _walk(record: dict[str, Any], path: str, *, create: bool) -> tuple[Any, str]:
    parts = path.split(".")
    node: Any = record
    for part in parts[:-1]:
        child = node.get(part)
        if not isinstance(child, dict):
            if not create:
                return None, parts[-1]
            child = {}
            node[part] = child
        node = child
    return node, parts[-1]
