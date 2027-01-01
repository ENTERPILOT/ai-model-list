"""Curated provider catalogs: hand-verified copies of a provider's own pricing page.

A catalog lives in ``registry/curated/catalogs/<provider>.json`` and records
what the provider publishes about its models, the pages it was read from and
the date it was last checked against them. It is the source of record for
providers no aggregator tracks, and it does not break when a docs site changes
its markup the way a scraper does.

Two kinds of provider are supported:

``vendor``
    The provider builds the models it serves (Z.ai, MiniMax). Its rows are the
    official data for the canonical model as well as for the provider's own
    ``provider_models`` entry. A vendor catalog row whose model belongs to
    another vendor (Mistral hosting DeepSeek) is treated as a reseller row, so
    the host's price does not become the canonical model's price.

``reseller``
    The provider hosts other vendors' models (CoreWeave, Kimi Code). Its rows
    feed ``provider_models``, so a reseller's price does not replace what the
    vendor or another source says about the canonical model. They describe the
    canonical model only when nothing else does.
"""

from __future__ import annotations

from datetime import date
import json
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from pipeline.normalize import (
    KNOWN_MODES,
    SUPPORTED_MODALITIES,
    SUPPORTED_OUTPUT_MODALITIES,
    _maybe_url,
    extract_official_catalog_fields,
    infer_owned_by,
    is_rejected_model_id,
    normalize_provider_slug,
)
from pipeline.rules import is_canonical_model_key
from pipeline.types import SourceEvidence

CATALOG_KINDS = frozenset({"vendor", "reseller"})
CATALOGS_DIRNAME = "catalogs"
# Fields copied verbatim from a catalog row when the provider states them.
PASSTHROUGH_FIELDS = ("max_output_tokens", "deprecation_date", "release_date", "family")


def load_curated_catalogs(curated_dir: Path) -> list[dict[str, Any]]:
    catalogs_dir = curated_dir / CATALOGS_DIRNAME
    if not catalogs_dir.is_dir():
        return []
    catalogs = []
    for path in sorted(catalogs_dir.glob("*.json")):
        with path.open(encoding="utf-8") as handle:
            catalog = json.load(handle)
        errors = catalog_errors(catalog, expected_provider=path.stem)
        if errors:
            raise ValueError(f"{path}: " + "; ".join(errors))
        catalogs.append(catalog)
    return catalogs


def catalog_errors(catalog: Any, *, expected_provider: str | None = None) -> list[str]:
    """Return what is wrong with a catalog, so a bad edit fails the build early."""
    if not isinstance(catalog, Mapping):
        return ["catalog must be an object"]

    errors: list[str] = []
    provider = catalog.get("provider")
    if not isinstance(provider, str) or not provider:
        errors.append("missing provider")
    elif expected_provider is not None and provider != expected_provider:
        errors.append(f"provider '{provider}' does not match file name '{expected_provider}'")
    if catalog.get("kind") not in CATALOG_KINDS:
        errors.append(f"kind must be one of {sorted(CATALOG_KINDS)}")
    pricing_urls = _string_list(catalog.get("pricing_urls"))
    if not pricing_urls or any(_maybe_url(url) is None for url in pricing_urls):
        errors.append("pricing_urls must list the http(s) pages the catalog was read from")
    if _parse_date(catalog.get("verified_at")) is None:
        errors.append("verified_at must be an ISO date")

    models = catalog.get("models")
    if not isinstance(models, list) or not models:
        errors.append("models must be a non-empty list")
        return errors

    seen_ids: set[str] = set()
    for index, model in enumerate(models):
        label = model.get("id") if isinstance(model, Mapping) else None
        label = label if isinstance(label, str) and label else f"models[{index}]"
        if not isinstance(model, Mapping) or not isinstance(model.get("id"), str) or not model.get("id"):
            errors.append(f"{label}: missing id")
            continue
        if model["id"] in seen_ids:
            errors.append(f"{label}: duplicate id")
        seen_ids.add(model["id"])
        if not isinstance(model.get("mode"), str) or not model.get("mode"):
            errors.append(f"{label}: missing mode")
        elif model["mode"] not in KNOWN_MODES:
            errors.append(f"{label}: unknown mode '{model['mode']}'")
        canonical = catalog_canonical_id(model)
        if not is_canonical_model_key(canonical):
            errors.append(f"{label}: canonical '{canonical}' is not a clean canonical key; set \"canonical\"")
        prices = model.get("prices")
        if prices is not None:
            if not isinstance(prices, Mapping):
                errors.append(f"{label}: prices must be an object")
            else:
                for field, value in prices.items():
                    if field == "tiers":
                        if not _valid_tiers(value):
                            errors.append(
                                f"{label}: prices.tiers must list up_to_tokens, input_mtok and output_mtok"
                            )
                    elif isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
                        errors.append(f"{label}: prices.{field} must be a non-negative number")
    return errors


def catalog_row_owns_canonical(
    provider_slug: str,
    model: Mapping[str, Any],
    canonical_id: str,
    catalog_is_vendor: bool,
) -> bool:
    """Whether this catalog row may describe the canonical model.

    A vendor catalog still hosts some models built by another vendor. Those
    rows price the host's deployment; they must not rewrite the canonical
    model's price, capabilities, or lookup aliases.
    """
    if not catalog_is_vendor:
        return False
    display_name = model.get("name") if isinstance(model.get("name"), str) else None
    owner = infer_owned_by(canonical_id, display_name) or infer_owned_by(str(model.get("id") or ""), display_name)
    return owner is None or owner == provider_slug


def catalog_canonical_id(model: Mapping[str, Any]) -> str:
    """The vendor-neutral key a catalog row describes.

    Defaults to the last path segment of the API id, lower-cased, which turns
    a host's ``openai/gpt-oss-120b`` or ``zai-org/GLM-5.3`` into the spelling
    the rest of the registry uses.
    """
    canonical = model.get("canonical")
    if isinstance(canonical, str) and canonical:
        return canonical
    return str(model.get("id", "")).rsplit("/", 1)[-1].lower()


def catalog_age_days(catalog: Mapping[str, Any], today: date) -> int | None:
    verified_at = _parse_date(catalog.get("verified_at"))
    if verified_at is None:
        return None
    return (today - verified_at).days


def normalize_curated_catalogs(
    catalogs: Iterable[Mapping[str, Any]],
    *,
    rejection_policy: Mapping[str, Sequence[str]] | None = None,
    allowed_providers: Sequence[str] | None = None,
) -> list[SourceEvidence]:
    allowed = {normalize_provider_slug(value) for value in allowed_providers or ()}
    records: list[SourceEvidence] = []

    for catalog in catalogs:
        provider_slug = normalize_provider_slug(catalog.get("provider"))
        if provider_slug is None or (allowed and provider_slug not in allowed):
            continue
        catalog_is_vendor = catalog.get("kind") == "vendor"
        pricing_url = next(iter(_string_list(catalog.get("pricing_urls"))), "")
        source_url = _maybe_url(pricing_url)

        for model in catalog.get("models", []):
            model_id = model["id"]
            canonical_id = catalog_canonical_id(model)
            is_vendor = catalog_row_owns_canonical(provider_slug, model, canonical_id, catalog_is_vendor)
            hosted_third_party = catalog_is_vendor and not is_vendor
            fields = _catalog_fields(model, provider_slug, canonical_id, is_vendor=is_vendor)
            if pricing_url:
                fields.setdefault("source_url", pricing_url)

            source_ids = {f"{provider_slug}/{model_id}"}
            # ``provider/canonical`` is a clean alias record. A vendor catalog
            # row for another vendor's model must not emit it, or that alias
            # becomes the canonical description and hides other sources. The
            # resolver still admits the host id from its canonical hint when
            # no cleaner record describes the model.
            if canonical_id != model_id and not hosted_third_party:
                source_ids.add(f"{provider_slug}/{canonical_id}")
            if is_vendor:
                source_ids.add(canonical_id)
            # A host's price for another vendor's model is official for that
            # deployment, but it is not the vendor's canonical price. Keep it
            # below aggregator authority so an existing canonical record stays.
            source_name = "official" if is_vendor else provider_slug
            confidence = "official" if is_vendor else "low"
            for source_id in sorted(source_ids):
                records.append(
                    SourceEvidence(
                        source_name=source_name,
                        source_model_id=source_id,
                        provider_slug=provider_slug,
                        canonical_hint=canonical_id,
                        fields=fields,
                        confidence=confidence,
                        evidence_ref=pricing_url or f"catalogs/{provider_slug}.json",
                        rejected=is_rejected_model_id(model_id, rejection_policy),
                        source_url=source_url,
                        host_catalog=not is_vendor,
                    )
                )

    return records


def _catalog_fields(
    model: Mapping[str, Any],
    provider_slug: str,
    canonical_id: str,
    *,
    is_vendor: bool,
) -> dict[str, Any]:
    fields = extract_official_catalog_fields(
        model,
        provider_slug,
        canonical_model_id=canonical_id,
        owner_providers={provider_slug} if is_vendor else set(),
    )
    for field_name in PASSTHROUGH_FIELDS:
        value = model.get(field_name)
        if value is not None:
            fields[field_name] = value
    # Lets a key that is only a lookup alias point at the real API id.
    fields["provider_model_id"] = model["id"]

    tiers = (model.get("prices") or {}).get("tiers")
    if tiers and "pricing" in fields:
        fields["pricing"]["tiers"] = [
            {
                "up_to_tokens": tier["up_to_tokens"],
                "input_per_mtok": tier["input_mtok"],
                "output_per_mtok": tier["output_mtok"],
            }
            for tier in tiers
        ]

    modalities = _clean_modalities(model.get("modalities"))
    if modalities:
        fields["modalities"] = modalities

    capabilities = model.get("capabilities")
    if isinstance(capabilities, Mapping):
        enabled = {key: True for key, value in capabilities.items() if value is True}
        if enabled:
            fields["capabilities"] = enabled

    return fields


def _clean_modalities(value: Any) -> dict[str, list[str]] | None:
    if not isinstance(value, Mapping):
        return None
    allowed_by_dir = {"input": SUPPORTED_MODALITIES, "output": SUPPORTED_OUTPUT_MODALITIES}
    cleaned = {
        direction: [item for item in value.get(direction) or [] if item in allowed_by_dir[direction]]
        for direction in ("input", "output")
    }
    cleaned = {direction: items for direction, items in cleaned.items() if items}
    return cleaned or None


def _valid_tiers(value: Any) -> bool:
    if not isinstance(value, list) or not value:
        return False
    return all(
        isinstance(tier, Mapping)
        and set(tier) == {"up_to_tokens", "input_mtok", "output_mtok"}
        and all(isinstance(number, (int, float)) and not isinstance(number, bool) and number >= 0 for number in tier.values())
        for tier in value
    )


def _string_list(value: Any) -> list[str]:
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, str) and item]


def _parse_date(value: Any) -> date | None:
    if not isinstance(value, str):
        return None
    try:
        return date.fromisoformat(value)
    except ValueError:
        return None
