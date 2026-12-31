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
import re
from typing import Any, Mapping

NAME_SEPARATORS = re.compile(r"[^a-z0-9]+")

# Fields that exist on a provider_models entry (including provider-specific
# capabilities and sparse behavior overrides). Anything else (modes,
# deprecation_date, modalities, ...) describes the canonical model itself.
PROVIDER_MODEL_FIELDS = frozenset(
    {
        "pricing",
        "context_window",
        "max_output_tokens",
        "capabilities",
        "behavior",
        "rate_limits",
        "endpoints",
        "regions",
        "provider_model_id",
    }
)
# Of those, the ones a canonical model has no place for.
PROVIDER_ONLY_FIELDS = frozenset({"rate_limits", "endpoints", "regions", "provider_model_id"})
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

        provider_slug, _, model_id = key.partition("/")
        model_key = provider_model.get("model_ref")
        model = models.get(model_key)
        scope = entry.get("scope", "auto")
        # A dated or preview id often shares its canonical model with other
        # ids that have their own prices and retirement dates. Only the id
        # that names the model speaks for it, and only when the provider owns
        # the model or is the one place it is served.
        touch_model = model is not None and (
            scope == "model"
            or (
                scope == "auto"
                and _same_name(model_id, model_key)
                and (
                    model.get("owned_by") == provider_slug
                    or providers_by_model.get(model_key, set()) <= {provider_slug}
                )
            )
        )

        # Patch copies and keep them only if something changed, so an
        # override the sources have caught up with leaves no trace.
        patched_provider_model = deepcopy(provider_model)
        patched_model = deepcopy(model) if touch_model else None
        if scope != "model" and not touch_model and _touches_pricing(entry) and "pricing" not in patched_provider_model:
            # A provider_models price replaces the model's price wholesale, so
            # start from the inherited price instead of a one-field stub.
            inherited = (model or {}).get("pricing")
            patched_provider_model["pricing"] = deepcopy(inherited) if isinstance(inherited, dict) else {}
        if (
            scope != "model"
            and not touch_model
            and _touches_root_field(entry, "capabilities")
            and "capabilities" not in patched_provider_model
        ):
            # A provider_models capabilities map replaces the model's map
            # wholesale, so seed from inherited capabilities before patching.
            inherited_caps = (model or {}).get("capabilities")
            patched_provider_model["capabilities"] = deepcopy(inherited_caps) if isinstance(inherited_caps, dict) else {}

        for path, value in entry.get("set", {}).items():
            if _patches_provider_model(patched_provider_model, path, scope):
                _set_path(patched_provider_model, path, value)
            if patched_model is not None and _patches_model(path):
                _set_path(patched_model, path, value)
        for path in entry.get("unset", []):
            if _patches_provider_model(patched_provider_model, path, scope):
                _unset_path(patched_provider_model, path)
            if patched_model is not None and _patches_model(path):
                _unset_path(patched_model, path)
        for record in (patched_provider_model, patched_model):
            if record is not None and set(record.get("pricing", {"-": 0})) <= {"currency"}:
                del record["pricing"]
                record.pop("pricing_source_url", None)
            if record is not None:
                for map_field in ("capabilities", "behavior"):
                    if record.get(map_field) == {}:
                        del record[map_field]

        changed = _effective(patched_provider_model, model) != _effective(provider_model, model) or (
            patched_model is not None and patched_model != model
        )
        if changed:
            if "pricing" in patched_provider_model and _touches_pricing(entry):
                patched_provider_model["pricing_source_url"] = entry["source_url"]
            provider_models[key] = patched_provider_model
            if patched_model is not None:
                models[model_key] = patched_model
        results.append({"key": key, "status": STATUS_APPLIED if changed else STATUS_REDUNDANT})
    return results


def _effective(provider_model: Mapping[str, Any], model: Mapping[str, Any] | None) -> dict[str, Any]:
    """What a consumer reads for the provider entry: its own fields, else the model's.

    ``behavior`` is a sparse trait delta and merges key-by-key over the base model.
    """
    base = model or {}
    out: dict[str, Any] = {}
    for field in PROVIDER_MODEL_FIELDS:
        if field == "behavior":
            base_beh = base.get("behavior")
            pm_beh = provider_model.get("behavior")
            if isinstance(base_beh, dict) or isinstance(pm_beh, dict):
                merged = {**(base_beh if isinstance(base_beh, dict) else {}), **(pm_beh if isinstance(pm_beh, dict) else {})}
                out[field] = merged or None
            else:
                out[field] = pm_beh if pm_beh is not None else base_beh
        else:
            out[field] = provider_model.get(field, base.get(field))
    return out


def _patches_provider_model(provider_model: Mapping[str, Any], path: str, scope: str) -> bool:
    field = path.split(".", 1)[0]
    if scope == "model" or field not in PROVIDER_MODEL_FIELDS:
        return False
    # Without a price or capability map of its own the entry inherits the
    # model's, which the same override patches; adding a partial stub here
    # would hide the rest. (behavior merges per-key.)
    if field in {"pricing", "capabilities"}:
        return field in provider_model or path == field
    return True


def _same_name(model_id: str, model_key: str | None) -> bool:
    """Whether an id is the model's own name, ignoring case and punctuation ("gpt-5.6" / "gpt-5-6")."""
    return bool(model_key) and NAME_SEPARATORS.sub("", model_id.lower()) == NAME_SEPARATORS.sub("", model_key.lower())


def _patches_model(path: str) -> bool:
    return path.split(".", 1)[0] not in PROVIDER_ONLY_FIELDS


def _touches_root_field(entry: Mapping[str, Any], root: str) -> bool:
    paths = [*entry.get("set", {}), *entry.get("unset", [])]
    return any(path.split(".", 1)[0] == root for path in paths)


def _touches_pricing(entry: Mapping[str, Any]) -> bool:
    return _touches_root_field(entry, "pricing")


def _set_path(record: dict[str, Any], path: str, value: Any) -> None:
    parent, leaf = _walk(record, path, create=True)
    parent[leaf] = deepcopy(value)
    if path.startswith("pricing."):
        record["pricing"].setdefault("currency", "USD")


def _unset_path(record: dict[str, Any], path: str) -> None:
    parent, leaf = _walk(record, path, create=False)
    if parent is not None:
        parent.pop(leaf, None)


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
