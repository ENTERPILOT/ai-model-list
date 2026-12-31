"""Resolve normalized evidence into canonical models, provider models, and quarantine."""

from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
import re
from typing import Any, Iterable

from pipeline.canonical import derive_canonical_key, plain_model_spelling
from pipeline.normalize import _strip_deployment_tier_suffix, infer_owned_by, split_provider_model_name
from pipeline.rules import CONFIDENCE_RANK, is_canonical_model_key, sort_candidates_by_authority
from pipeline.types import SourceEvidence

SEPARATOR_TOKEN_PATTERN = re.compile(r"[^a-z0-9]+")


MODEL_FIELD_NAMES = {
    "aliases",
    "display_name",
    "description",
    "owned_by",
    "family",
    "release_date",
    "deprecation_date",
    "source_url",
    "modes",
    "modalities",
    "capabilities",
    "context_window",
    "max_output_tokens",
    "max_images_per_request",
    "max_audio_length_seconds",
    "max_video_length_seconds",
    "max_pdf_size_mb",
    "max_videos_per_request",
    "max_audio_per_request",
    "output_vector_size",
    "pricing",
    "behavior",
    "rankings",
}

REQUIRED_MODEL_FIELDS = {"display_name", "modes"}
FALLBACK_MODEL_FIELD_NAMES = {
    "display_name",
    "description",
    "owned_by",
    "family",
    "release_date",
    "deprecation_date",
    "source_url",
    "modes",
    "modalities",
    "capabilities",
    "behavior",
    "output_vector_size",
}
DISPLAY_NAME_FALLBACK_SUPPORT_FIELDS = {
    "pricing",
    "context_window",
    "max_output_tokens",
    "output_vector_size",
    "modalities",
    "capabilities",
    "description",
    "source_url",
}

PROVIDER_MODEL_FIELD_NAMES = {
    "pricing",
    "context_window",
    "max_output_tokens",
    "capabilities",
    "behavior",
    "rate_limits",
    "endpoints",
    "regions",
}
DISPLAY_NAME_SPLIT_PATTERN = re.compile(r"[-_./:]+")
DISPLAY_NAME_ACRONYMS = {"ai", "api", "asr", "gpt", "json", "ocr", "oss", "pdf", "tts", "ui", "ux"}


def choose_field_value(field_name: str, candidates: list[SourceEvidence], policy: dict[str, Any]) -> Any:
    ranked = sort_candidates_by_authority(field_name, candidates, policy)
    if not ranked:
        return None
    if field_name == "pricing":
        return merge_pricing_values(ranked)
    if field_name == "modes":
        return merge_mode_values(ranked)
    if field_name == "capabilities":
        return merge_dict_values(ranked, "capabilities")
    if field_name == "behavior":
        return merge_dict_values(ranked, "behavior")
    return ranked[0].fields.get(field_name)


def merge_dict_values(candidates: list[SourceEvidence], field_name: str) -> dict[str, Any] | None:
    merged: dict[str, Any] = {}
    for candidate in candidates:
        mapping = candidate.fields.get(field_name)
        if not isinstance(mapping, dict):
            continue
        for key, value in mapping.items():
            if value is None or key in merged:
                continue
            merged[key] = deepcopy(value)
    return merged or None


def merge_pricing_values(candidates: list[SourceEvidence]) -> dict[str, Any] | None:
    merged: dict[str, Any] = {}
    provenance: dict[str, int] = {}
    for rank, candidate in enumerate(candidates):
        pricing = candidate.fields.get("pricing")
        if not isinstance(pricing, dict):
            continue
        for key, value in pricing.items():
            if value is None or key in merged:
                continue
            merged[key] = deepcopy(value)
            provenance[key] = rank

    if not merged:
        return None

    _drop_orphan_time_windows(merged, provenance)
    merged.setdefault("currency", "USD")
    return merged if len(merged) > 1 else None


def _drop_orphan_time_windows(merged: dict[str, Any], provenance: dict[str, int]) -> None:
    """Keep time windows only alongside the base prices they were published with.

    Window rates override specific base fields, so pairing them with a base
    price merged in from a different source would misstate the discount.
    """
    if "time_windows" not in merged:
        return

    window_rank = provenance.get("time_windows")
    overridden = {
        field
        for window in merged["time_windows"]
        if isinstance(window, dict) and isinstance(window.get("pricing"), dict)
        for field in window["pricing"]
    }
    if any(provenance.get(field) != window_rank for field in overridden):
        del merged["time_windows"]


def merge_mode_values(candidates: list[SourceEvidence]) -> list[str] | None:
    merged: list[str] = []
    seen: set[str] = set()
    for candidate in candidates:
        modes = candidate.fields.get("modes")
        if not isinstance(modes, list):
            continue
        normalized_modes = [mode for mode in modes if isinstance(mode, str)]
        if not normalized_modes:
            continue
        if not merged:
            for mode in normalized_modes:
                if mode in seen:
                    continue
                seen.add(mode)
                merged.append(mode)
            continue
        for mode in normalized_modes:
            if mode in seen or not _is_complementary_mode(mode, seen):
                continue
            seen.add(mode)
            merged.append(mode)
    return merged or None


def _is_complementary_mode(candidate_mode: str, existing_modes: set[str]) -> bool:
    complementary_groups = (
        {"chat", "responses", "realtime"},
        {"image_generation", "image_edit"},
        {"video_generation", "video_edit"},
    )
    for group in complementary_groups:
        if candidate_mode in group:
            return bool(existing_modes & group)
    return False


def resolve_registry(
    evidence: Iterable[SourceEvidence],
    curated: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    registry = {
        "providers": deepcopy(curated.get("providers", {})),
        "models": {},
        "provider_models": {},
    }
    report = {"quarantine": []}

    alias_map = curated.get("canonical_aliases", {})
    policy = curated.get("source_policies", {})

    evidence_clusters: dict[str, list[SourceEvidence]] = defaultdict(list)

    for record in evidence:
        if record.rejected:
            report["quarantine"].append(
                {
                    "source_model_id": record.source_model_id,
                    "reason": "rejected",
                    "evidence_ref": record.evidence_ref,
                }
            )
            continue

        canonical_key = resolve_canonical_key(record, alias_map)
        evidence_clusters[canonical_key].append(record)

    evidence_clusters = merge_separator_variant_clusters(evidence_clusters)
    evidence_clusters = merge_host_spelling_clusters(evidence_clusters)

    for canonical_key, records in evidence_clusters.items():
        canonical_records = select_canonical_records(canonical_key, records, alias_map)
        if not should_admit_canonical_model(canonical_key, canonical_records):
            quarantine_records(report["quarantine"], records)
            continue

        canonical_model = build_model_record(canonical_key, canonical_records, records, policy, alias_map)
        if not has_required_model_fields(canonical_model):
            quarantine_records(report["quarantine"], records)
            continue

        registry["models"][canonical_key] = canonical_model

        provider_clusters = build_provider_clusters(canonical_key, records, canonical_records, alias_map)
        for provider_model_key, provider_records in provider_clusters.items():
            registry["provider_models"][provider_model_key] = build_provider_model_record(
                provider_model_key,
                canonical_key,
                provider_records,
                policy,
            )

    return registry, report


def _separator_token(model_id: str) -> str:
    return SEPARATOR_TOKEN_PATTERN.sub("", model_id.lower())


def _record_confidence_rank(record: SourceEvidence) -> int:
    return CONFIDENCE_RANK.get(record.confidence, len(CONFIDENCE_RANK))


def _choose_representative_key(keys: list[str], evidence_clusters: dict[str, list[SourceEvidence]]) -> str:
    """Pick the spelling backed by the most authoritative evidence, deterministically.

    Lower confidence rank wins (official < high < medium < low); ties break to the
    spelling with more evidence, then lexically so the build stays reproducible.
    """
    def key_rank(key: str) -> tuple[int, int, str]:
        records = evidence_clusters[key]
        best_confidence = min((_record_confidence_rank(record) for record in records), default=len(CONFIDENCE_RANK))
        return (best_confidence, -len(records), key)

    return min(keys, key=key_rank)


def merge_separator_variant_clusters(
    evidence_clusters: dict[str, list[SourceEvidence]],
) -> dict[str, list[SourceEvidence]]:
    """Fold pure separator-variant canonical keys into one authoritative spelling.

    When the same model surfaces under spellings that differ only by punctuation
    (e.g. ``claude-opus-4-8`` vs ``claude-opus-4.8``), both are admitted as
    distinct canonical models and trip the duplicate-like check. Collapse them to
    the spelling backed by the most authoritative evidence — but only when every
    variant is a clean canonical key for the *same* inferred owner. That guard
    keeps genuinely distinct models apart and leaves provider/family-specific
    spellings (xAI's ``grok-4.20``) intact; anything it can't safely merge is left
    untouched for the non-fatal duplicate-like warning to surface.
    """
    keys_by_token: dict[str, list[str]] = defaultdict(list)
    for canonical_key in evidence_clusters:
        keys_by_token[_separator_token(canonical_key)].append(canonical_key)

    merged: dict[str, list[SourceEvidence]] = defaultdict(list)
    for keys in keys_by_token.values():
        if len(keys) > 1 and _is_safe_separator_variant_group(keys):
            representative = _choose_representative_key(keys, evidence_clusters)
        else:
            representative = None
        for key in keys:
            target = representative if representative is not None else key
            merged[target].extend(evidence_clusters[key])

    return merged


def merge_host_spelling_clusters(
    evidence_clusters: dict[str, list[SourceEvidence]],
) -> dict[str, list[SourceEvidence]]:
    """Fold a host's respelling of a model into the model's plain key.

    ``glm-5p3`` (Fireworks), ``fw-glm-5.3`` (Azure) and ``zai-glm-5-3``
    (Mistral) are all ``glm-5.3``. A respelled key is folded only when the
    plain key already has evidence of its own, so a name that merely looks
    like a respelling stays a model. The host's spelling remains an alias and
    a provider_models key.
    """
    key_by_token = {_separator_token(key): key for key in evidence_clusters}
    merged: dict[str, list[SourceEvidence]] = defaultdict(list)
    for key, records in evidence_clusters.items():
        target = key
        plain = plain_model_spelling(key)
        if plain != key.lower() and is_canonical_model_key(key):
            target = key_by_token.get(_separator_token(plain), key)
        merged[target].extend(records)
    return merged


def _is_safe_separator_variant_group(keys: list[str]) -> bool:
    if not all(is_canonical_model_key(key) for key in keys):
        return False
    owners = {infer_owned_by(key, None) for key in keys}
    return len(owners) == 1 and None not in owners


def build_model_record(
    canonical_key: str,
    canonical_records: list[SourceEvidence],
    support_records: list[SourceEvidence],
    policy: dict[str, Any],
    alias_map: dict[str, Any] | None = None,
) -> dict[str, Any]:
    model: dict[str, Any] = {}
    for field_name in sorted((_collect_field_names(canonical_records) & MODEL_FIELD_NAMES) - {"aliases"}):
        candidates = canonical_records
        if field_name == "pricing":
            candidates = _base_pricing_records(canonical_records)
        value = choose_field_value(field_name, candidates, policy)
        if value is not None:
            model[field_name] = value

    context_window = model.get("context_window")
    max_output_tokens = model.get("max_output_tokens")
    if (
        isinstance(context_window, int)
        and isinstance(max_output_tokens, int)
        and max_output_tokens > context_window
    ):
        cw_winner = sort_candidates_by_authority("context_window", canonical_records, policy)[0]
        mo_winner = sort_candidates_by_authority("max_output_tokens", canonical_records, policy)[0]
        if (cw_winner.provider_slug, cw_winner.source_name) != (mo_winner.provider_slug, mo_winner.source_name):
            del model["max_output_tokens"]

    missing_fallback_fields = FALLBACK_MODEL_FIELD_NAMES - model.keys()
    # Host catalog rows may fill a missing canonical field only when they are
    # the records that describe the model. Otherwise a reseller's source URL
    # or partial capability list would leak onto a model other sources own.
    fallback_records = support_records
    if canonical_records and all(not record.host_catalog for record in canonical_records):
        fallback_records = [record for record in support_records if not record.host_catalog]
    for field_name in sorted((_collect_field_names(fallback_records) & missing_fallback_fields) - {"aliases"}):
        value = choose_field_value(field_name, fallback_records, policy)
        if value is not None:
            model[field_name] = value

    aliases = collect_model_aliases(canonical_key, support_records, alias_map)
    if aliases:
        model["aliases"] = aliases

    if not model.get("display_name") and can_fallback_display_name(canonical_records, support_records):
        model["display_name"] = _display_name_from_model_id(canonical_key)
    return model


def _base_pricing_records(records: list[SourceEvidence]) -> list[SourceEvidence]:
    """Price the model from its base offerings when it has any.

    A deployment-tier id (":free", ":tee") has its own price schedule, so
    merging its fields into the base price would publish a mix no offering has.
    """
    base_records = [
        record for record in records if _strip_deployment_tier_suffix(record.source_model_id) is None
    ]
    if merge_pricing_values(base_records) is not None:
        return base_records
    return records


def build_provider_model_record(
    provider_model_key: str,
    canonical_key: str,
    records: list[SourceEvidence],
    policy: dict[str, Any],
) -> dict[str, Any]:
    provider_model = {
        "model_ref": canonical_key,
        "enabled": True,
    }
    retained_provider_model_id = choose_provider_model_id(provider_model_key, canonical_key, records)
    if retained_provider_model_id is None:
        retained_provider_model_id = stated_provider_model_id(provider_model_key, records)
    if retained_provider_model_id is not None:
        provider_model["provider_model_id"] = retained_provider_model_id

    for field_name in sorted(_collect_field_names(records) & PROVIDER_MODEL_FIELD_NAMES):
        value = choose_field_value(field_name, records, policy)
        if value is not None:
            provider_model[field_name] = value

    if "pricing" in provider_model:
        pricing_source_url = _choose_pricing_source_url(records, policy)
        if pricing_source_url is not None:
            provider_model["pricing_source_url"] = pricing_source_url

    source_urls = sorted({
        record.source_url
        for record in records
        if isinstance(record.source_url, str) and record.source_url
    })
    if source_urls:
        provider_model["source_urls"] = source_urls

    return provider_model


def _choose_pricing_source_url(
    records: list[SourceEvidence],
    policy: dict[str, Any],
) -> str | None:
    ranked = sort_candidates_by_authority("pricing", records, policy)
    for candidate in ranked:
        pricing = candidate.fields.get("pricing")
        if not isinstance(pricing, dict) or not pricing:
            continue
        if isinstance(candidate.source_url, str) and candidate.source_url:
            return candidate.source_url
    return None


def should_admit_canonical_model(canonical_key: str, records: list[SourceEvidence]) -> bool:
    return bool(records) and is_canonical_model_key(canonical_key)


def has_required_model_fields(model: dict[str, Any]) -> bool:
    display_name = model.get("display_name")
    modes = model.get("modes")
    return bool(display_name) and isinstance(modes, list) and bool(modes)


def select_canonical_records(
    canonical_key: str,
    records: list[SourceEvidence],
    alias_map: dict[str, Any],
) -> list[SourceEvidence]:
    # A reseller or hosted-vendor catalog can emit a clean ``provider/model``
    # alias. That alias must not become the canonical description while another
    # source already describes the model, or the host's partial fields replace
    # capabilities, modalities, and limits those sources publish.
    describing_records = [record for record in records if not record.host_catalog]
    selected = _select_canonical_records(canonical_key, describing_records, alias_map)
    if selected:
        return selected
    return _select_canonical_records(canonical_key, records, alias_map)


def _select_canonical_records(
    canonical_key: str,
    records: list[SourceEvidence],
    alias_map: dict[str, Any],
) -> list[SourceEvidence]:
    exact_records = [record for record in records if is_exact_canonical_record(record, canonical_key)]
    if exact_records:
        return exact_records
    provider_alias_records = [record for record in records if is_clean_provider_alias_record(record, canonical_key)]
    if provider_alias_records:
        return provider_alias_records
    alias_records = [record for record in records if is_clean_alias_record(record, canonical_key, alias_map)]
    if alias_records:
        return alias_records
    # Last resort: the model is only known through providers' own spellings.
    derived_records = [record for record in records if derived_canonical_key(record, alias_map) == canonical_key]
    if derived_records:
        return derived_records
    # A host id can still name the model when it differs from the stated
    # canonical key only by punctuation. A different spelling stays quarantined.
    return [record for record in records if _host_spelling_matches_canonical_hint(record, canonical_key)]


def build_provider_clusters(
    canonical_key: str,
    records: list[SourceEvidence],
    canonical_records: list[SourceEvidence],
    alias_map: dict[str, Any] | None = None,
) -> dict[str, list[SourceEvidence]]:
    provider_clusters: dict[str, list[SourceEvidence]] = defaultdict(list)
    aggregate_provider_slugs = {record.provider_slug for record in canonical_records if record.provider_slug is not None}
    tier_records_by_provider: dict[str, list[SourceEvidence]] = defaultdict(list)
    scoped_records_by_provider: dict[str, list[SourceEvidence]] = defaultdict(list)
    alias_map = alias_map or {}

    for record in records:
        provider_model_key = build_provider_model_key(record)
        if provider_model_key is not None:
            provider_clusters[provider_model_key].append(record)

        # A host's respelled offering ("FW-GLM-5.3" on Azure) is priced on its
        # own; it must not blend into the provider's entry for the plain name.
        respelled_elsewhere = (
            _is_host_respelling(record.canonical_hint) and record.canonical_hint.lower() != canonical_key
        )
        # A deployment-tier id (":free", ":tee") keeps its own provider entry.
        # Folding it into the short alias would drop provider_model_id and mix
        # the tier's price into the base offering.
        is_tier_record = _strip_deployment_tier_suffix(record.source_model_id) is not None
        is_scoped_alias = (
            provider_model_key != f"{record.provider_slug}/{canonical_key}"
            and provider_scoped_alias(record, alias_map) is not None
        )
        if is_scoped_alias and record.provider_slug in aggregate_provider_slugs:
            scoped_records_by_provider[record.provider_slug].append(record)
        elif (
            record.provider_slug in aggregate_provider_slugs
            and not respelled_elsewhere
            and not is_tier_record
        ):
            aggregate_key = f"{record.provider_slug}/{canonical_key}"
            if aggregate_key != provider_model_key:
                provider_clusters[aggregate_key].append(record)
        elif record.provider_slug in aggregate_provider_slugs and not respelled_elsewhere and is_tier_record:
            tier_records_by_provider[record.provider_slug].append(record)

        # Canonical keys are lower-case and plainly spelled; keep the
        # provider's own name addressable too ("azure/MAI-DS-R1" next to
        # "azure/mai-ds-r1", "azure/FW-GLM-5.3" for glm-5.3).
        hint = record.canonical_hint
        if isinstance(hint, str) and hint != canonical_key and is_canonical_model_key(hint):
            respelled = _is_host_respelling(hint) and _separator_token(
                plain_model_spelling(hint)
            ) == _separator_token(canonical_key)
            recased = record.provider_slug in aggregate_provider_slugs and hint.lower() == canonical_key
            own_key = f"{record.provider_slug}/{hint}"
            if record.provider_slug is not None and (respelled or recased) and own_key != provider_model_key:
                provider_clusters[own_key].append(record)

    for provider_slug in aggregate_provider_slugs:
        aggregate_key = f"{provider_slug}/{canonical_key}"
        provider_clusters.setdefault(aggregate_key, [])
        # A provider-scoped alias only shares the model's metadata. It names
        # the short alias only when the provider has no entry of that name.
        if not provider_clusters[aggregate_key]:
            provider_clusters[aggregate_key].extend(scoped_records_by_provider.get(provider_slug, []))
        # A model offered only as a tier id has no base record to name the
        # short alias. Keep that alias pointed at the sole tier offering.
        if provider_clusters[aggregate_key]:
            continue
        tier_records = tier_records_by_provider.get(provider_slug, [])
        tier_ids = {
            _strip_provider_prefix(record.source_model_id, provider_slug)
            for record in tier_records
        }
        if len(tier_ids) == 1:
            provider_clusters[aggregate_key].extend(tier_records)

    return provider_clusters


def _is_host_respelling(model_id: Any) -> bool:
    return isinstance(model_id, str) and plain_model_spelling(model_id) != model_id.lower()


def _host_spelling_matches_canonical_hint(record: SourceEvidence, canonical_key: str) -> bool:
    """Whether a provider-qualified id is the canonical key with other punctuation."""
    if record.provider_slug is None or is_canonical_model_key(record.source_model_id):
        return False
    hint = record.canonical_hint
    if not isinstance(hint, str) or not is_canonical_model_key(hint) or hint.lower() != canonical_key:
        return False
    spelling = _strip_provider_prefix(record.source_model_id, record.provider_slug)
    spellings = {spelling, spelling.rsplit("/", 1)[-1]}
    return any(_separator_token(candidate) == _separator_token(canonical_key) for candidate in spellings)


def is_exact_canonical_record(
    record: SourceEvidence,
    canonical_key: str,
) -> bool:
    return (
        record.source_model_id.lower() == canonical_key
        and is_canonical_model_key(record.source_model_id)
        and not has_unapproved_clean_alias_hint(record)
    )


def is_clean_alias_record(
    record: SourceEvidence,
    canonical_key: str,
    alias_map: dict[str, Any],
) -> bool:
    scoped_alias = provider_scoped_alias(record, alias_map)
    if scoped_alias is not None:
        return scoped_alias.lower() == canonical_key
    approved_alias = lookup_alias(record.source_model_id, alias_map)
    return (
        record.source_model_id.lower() != canonical_key
        and is_canonical_model_key(record.source_model_id)
        and isinstance(approved_alias, str)
        and approved_alias.lower() == canonical_key
    )


def is_clean_provider_alias_record(record: SourceEvidence, canonical_key: str) -> bool:
    if is_canonical_model_key(record.source_model_id):
        return False
    stripped_provider_hint = split_provider_model_name(record.source_model_id)[1]
    normalized_provider_hint = _strip_deployment_tier_suffix(stripped_provider_hint) or stripped_provider_hint
    return (
        isinstance(record.canonical_hint, str)
        and record.canonical_hint.lower() == canonical_key
        and isinstance(normalized_provider_hint, str)
        and normalized_provider_hint.lower() == canonical_key
    )


def has_unapproved_clean_alias_hint(record: SourceEvidence) -> bool:
    return (
        is_canonical_model_key(record.source_model_id)
        and isinstance(record.canonical_hint, str)
        and is_canonical_model_key(record.canonical_hint)
        and record.canonical_hint != record.source_model_id
    )

def build_provider_model_key(
    record: SourceEvidence,
) -> str | None:
    if record.provider_slug is None:
        return None
    if record.source_model_id.startswith(f"{record.provider_slug}/"):
        return record.source_model_id
    return f"{record.provider_slug}/{record.source_model_id}"


def choose_provider_model_id(
    provider_model_key: str,
    canonical_key: str,
    records: list[SourceEvidence],
) -> str | None:
    provider_slug, _, _ = provider_model_key.partition("/")

    source_ids = {
        _strip_provider_prefix(record.source_model_id, provider_slug)
        for record in records
        if record.source_model_id != canonical_key and record.source_model_id != provider_model_key
    }
    if len(source_ids) == 1:
        provider_model_id = next(iter(source_ids))
        key_suffix = provider_model_key.split("/", 1)[1]
        if provider_model_id == key_suffix:
            return None
        return provider_model_id
    return None


def stated_provider_model_id(provider_model_key: str, records: list[SourceEvidence]) -> str | None:
    """The API id a source names outright, for a key that is only a lookup alias."""
    stated = {
        record.fields["provider_model_id"]
        for record in records
        if isinstance(record.fields.get("provider_model_id"), str)
    }
    if len(stated) != 1:
        return None
    provider_model_id = next(iter(stated))
    return None if provider_model_id == provider_model_key.split("/", 1)[1] else provider_model_id


def _strip_provider_prefix(source_model_id: str, provider_slug: str) -> str:
    prefix = f"{provider_slug}/"
    if source_model_id.startswith(prefix):
        return source_model_id[len(prefix):]
    return source_model_id


def resolve_canonical_key(record: SourceEvidence, alias_map: dict[str, Any]) -> str:
    """Pick the canonical key a record belongs to.

    Keys are lower-cased so one model never ends up under two spellings that
    differ only by case (``Cohere-Embed-V5-Pro`` / ``cohere-embed-v5-pro``);
    the original spelling stays reachable as an alias and a provider_models key.
    """
    return _lowercase_key(_resolve_canonical_key(record, alias_map))


def _resolve_canonical_key(record: SourceEvidence, alias_map: dict[str, Any]) -> str:
    scoped_alias = provider_scoped_alias(record, alias_map)
    if scoped_alias is not None:
        return scoped_alias

    approved_source_alias = canonicalize_model_id(record.source_model_id, alias_map)
    if is_canonical_model_key(record.source_model_id):
        return approved_source_alias or record.source_model_id

    for candidate in (record.canonical_hint, record.source_model_id):
        if not candidate:
            continue
        resolved = canonicalize_model_id(candidate, alias_map)
        if is_canonical_model_key(resolved):
            return resolved

    derived = derived_canonical_key(record, alias_map)
    if derived is not None:
        return derived

    for candidate in (record.canonical_hint, record.source_model_id):
        if candidate:
            return canonicalize_model_id(candidate, alias_map)
    return record.source_model_id


def provider_scoped_alias(record: SourceEvidence, alias_map: dict[str, Any]) -> str | None:
    """The canonical key a curator assigned to one provider's callable id.

    An alias keyed ``provider/model`` overrides the aggregator's hint for that
    provider only, e.g. ``mistral/codestral-latest`` hinted as ``codestral``.
    """
    provider_model_key = build_provider_model_key(record)
    if provider_model_key is None:
        return None
    resolved = lookup_alias(provider_model_key, alias_map)
    if isinstance(resolved, str) and is_canonical_model_key(resolved):
        return resolved
    return None


def derived_canonical_key(record: SourceEvidence, alias_map: dict[str, Any]) -> str | None:
    """The canonical key behind a provider-specific id, e.g. Bedrock's or a host's."""
    derived = derive_canonical_key(record.source_model_id, record.provider_slug)
    if derived is None:
        return None
    resolved = canonicalize_model_id(derived, alias_map)
    return resolved if is_canonical_model_key(resolved) else None


def _lowercase_key(key: str) -> str:
    return key.lower() if is_canonical_model_key(key) else key


def canonicalize_model_id(model_id: str, alias_map: dict[str, Any]) -> str:
    return lookup_alias(model_id, alias_map) or model_id


def lookup_alias(model_id: str, alias_map: dict[str, Any]) -> str | None:
    resolved = alias_map.get(model_id)
    if isinstance(resolved, str):
        return resolved
    if isinstance(resolved, dict):
        for key in ("canonical", "canonical_key", "model"):
            value = resolved.get(key)
            if isinstance(value, str) and value:
                return value
    return None


def quarantine_records(quarantine: list[dict[str, Any]], records: list[SourceEvidence]) -> None:
    for record in records:
        quarantine.append(
            {
                "source_model_id": record.source_model_id,
                "reason": "unapproved_alias_or_low_confidence_only",
                "evidence_ref": record.evidence_ref,
            }
        )


def _collect_field_names(records: list[SourceEvidence]) -> set[str]:
    field_names: set[str] = set()
    for record in records:
        field_names.update(record.fields)
    return field_names


def collect_model_aliases(
    canonical_key: str,
    records: list[SourceEvidence],
    alias_map: dict[str, Any] | None = None,
) -> list[str]:
    aliases: set[str] = set()
    for record in records:
        # A provider-scoped alias supersedes the source's hint, which may name
        # a different canonical model.
        include_hint = provider_scoped_alias(record, alias_map or {}) is None
        for candidate in _alias_candidates(record, include_hint=include_hint):
            if candidate and candidate != canonical_key:
                aliases.add(candidate)
    return sorted(aliases, key=lambda value: (value.count("/"), len(value), value))


def _alias_candidates(record: SourceEvidence, *, include_hint: bool = True) -> set[str]:
    source_aliases = {record.source_model_id}
    field_aliases = record.fields.get("aliases")
    if isinstance(field_aliases, list):
        source_aliases.update(alias for alias in field_aliases if isinstance(alias, str) and alias)

    candidates = set(source_aliases)
    if record.provider_slug is not None:
        for alias in source_aliases:
            if not alias.startswith(f"{record.provider_slug}/"):
                candidates.add(f"{record.provider_slug}/{alias}")
            stripped = _strip_provider_prefix(alias, record.provider_slug)
            candidates.add(stripped)
    if include_hint and record.canonical_hint:
        candidates.add(record.canonical_hint)
    return {candidate for candidate in candidates if candidate}


def _display_name_from_model_id(model_id: str) -> str:
    tokens = [token for token in DISPLAY_NAME_SPLIT_PATTERN.split(model_id) if token]
    display_tokens: list[str] = []

    for token in tokens:
        lowered = token.lower()
        if lowered in DISPLAY_NAME_ACRONYMS:
            display_tokens.append(lowered.upper())
        elif lowered.startswith("grok"):
            display_tokens.append(token.replace("grok", "Grok", 1))
        elif lowered.startswith("gpt"):
            display_tokens.append(token.replace("gpt", "GPT", 1))
        elif token.replace(".", "", 1).isdigit():
            display_tokens.append(token)
        else:
            display_tokens.append(token.title())

    return " ".join(display_tokens) if display_tokens else model_id


def can_fallback_display_name(
    canonical_records: list[SourceEvidence],
    support_records: list[SourceEvidence],
) -> bool:
    candidate_records = canonical_records or support_records
    return any(DISPLAY_NAME_FALLBACK_SUPPORT_FIELDS & set(record.fields) for record in candidate_records)
