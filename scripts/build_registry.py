#!/usr/bin/env python3
"""Build the registry artifacts.

DEPRECATION NOTICE: Automatic scheduled updates via GitHub Actions have been disabled.
This script can still be run manually for building the registry on demand.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import re
import sys
from pathlib import Path
from typing import Any, Iterable

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pipeline.behavior import apply_family_and_behavior_rules, reconcile_behavior_after_overrides
from pipeline.consistency import apply_consistency_rules
from pipeline.curated_catalogs import normalize_curated_catalogs
from pipeline.loaders import load_curated_config, load_snapshot_payloads
from pipeline.normalize import NORMALIZER_BY_SOURCE, PYDANTIC_GENAI_SOURCE_URL
from pipeline.overrides import apply_overrides
from pipeline.rankings import apply_snapshot_rankings, seed_existing_rankings
from pipeline.render import render_registry, render_runtime_registry
from pipeline.report import build_markdown_report, build_report
from pipeline.resolve import resolve_registry
from pipeline.sanitize import sanitize_evidence, sanitize_registry
from scripts.fetch_sources import SOURCE_DESCRIPTORS, fetch_sources_to, snapshot_path_for_run

DUPLICATE_TOKEN_PATTERN = re.compile(r"[^a-z0-9]+")


def build_registry(
    snapshot_dir: Path,
    curated_dir: Path,
    existing_registry: dict[str, Any] | None = None,
) -> dict:
    registry, _, _ = build_registry_artifacts(
        snapshot_dir=snapshot_dir,
        curated_dir=curated_dir,
        existing_registry=existing_registry,
    )
    return registry


def _write_json(path: Path, payload: dict, *, compact: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if compact:
        text = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    else:
        text = json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True)
    path.write_text(f"{text}\n", encoding="utf-8")


def _default_snapshot_dir() -> Path:
    return snapshot_path_for_run(Path.cwd() / "tmp", "latest")


def _load_existing_registry(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    with path.open(encoding="utf-8") as handle:
        payload = json.load(handle)
    return payload if isinstance(payload, dict) else None


def _normalize_snapshot_payloads(payloads: dict[str, Any], curated: dict[str, Any]) -> list[Any]:
    evidence = []
    rejection_policy = curated.get("rejections", {})
    official_providers = curated.get("source_policies", {}).get("official_sources", [])
    admitted_providers = list(curated.get("providers", {}))
    custom_official_sources = {
        "deepseek_official": ["deepseek"],
        "runway_official": ["runway"],
        "google_speech_official": ["vertex_ai"],
        "xiaomi_official": ["xiaomi"],
        "meta_official": ["meta"],
    }
    for source_name, payload in payloads.items():
        normalizer = NORMALIZER_BY_SOURCE.get(source_name)
        if normalizer is None:
            continue
        kwargs: dict[str, Any] = {"rejection_policy": rejection_policy}
        if source_name == "pydantic_genai":
            kwargs["allowed_providers"] = admitted_providers
            kwargs["owner_providers"] = official_providers
            # A third-party aggregator, unlike the *_official payloads that share
            # this normalizer, so it must not claim the "official" authority
            # label. "high" still outranks the price aggregators for canonical
            # spelling tiebreaks; pricing precedence comes from
            # source_policies.json.
            kwargs["source_name"] = "pydantic_genai"
            kwargs["confidence"] = "high"
            # Attribute its prices to the dataset we fetch, not to the provider
            # pages it cites -- we never read those, and it can lag them.
            kwargs["provenance_url"] = PYDANTIC_GENAI_SOURCE_URL
            skip_providers = ["openrouter"]
            if "xai_models_official" in payloads:
                skip_providers.append("xai")
            if "deepseek_official" in payloads:
                skip_providers.append("deepseek")
            kwargs["skip_providers"] = skip_providers
        elif source_name in custom_official_sources:
            provider_slugs = custom_official_sources[source_name]
            kwargs["allowed_providers"] = admitted_providers
            kwargs["owner_providers"] = [*official_providers, *provider_slugs]
        evidence.extend(normalizer(payload, **kwargs))

    evidence.extend(
        normalize_curated_catalogs(
            curated.get("catalogs", []),
            rejection_policy=rejection_policy,
            allowed_providers=admitted_providers,
        )
    )

    if "google_speech_official" in payloads:
        evidence = [
            record
            for record in evidence
            if not (
                record.provider_slug == "vertex_ai"
                and record.confidence != "official"
                and (
                    record.canonical_hint == "chirp"
                    or record.source_model_id == "chirp"
                    or record.source_model_id.endswith("/chirp")
                )
            )
        ]

    return evidence


def _prune_orphan_models(registry: dict[str, Any], quarantine: list[dict[str, Any]]) -> None:
    """Move canonical models that no provider_model references into quarantine.

    Every consumer reads provider/model pairs, so a canonical model with zero
    serving provider_models is dead weight — and it trips the orphan-record
    quality check. Dropping it here keeps the emitted registry self-consistent
    instead of relying on a hand-fix each time upstreams drop a provider.
    """
    referenced = {
        provider_model.get("model_ref")
        for provider_model in registry.get("provider_models", {}).values()
        if provider_model.get("model_ref")
    }
    orphan_keys = [model_key for model_key in registry.get("models", {}) if model_key not in referenced]
    for model_key in orphan_keys:
        del registry["models"][model_key]
        quarantine.append(
            {
                "source_model_id": model_key,
                "reason": "orphan-model-no-provider",
                "evidence_ref": None,
            }
        )


def _duplicate_like_clusters(model_keys: Iterable[str]) -> list[list[str]]:
    clusters_by_token: dict[str, list[str]] = {}
    for model_key in model_keys:
        token = DUPLICATE_TOKEN_PATTERN.sub("", model_key.lower())
        if not token:
            continue
        clusters_by_token.setdefault(token, []).append(model_key)

    return [
        sorted(cluster)
        for cluster in sorted(clusters_by_token.values(), key=lambda cluster: (-len(cluster), cluster[0]))
        if len(cluster) > 1
    ]


def _resolve_updated_at(snapshot_payloads: dict[str, Any]) -> str:
    if not snapshot_payloads:
        return "1970-01-01T00:00:00Z"

    fetch_metadata = snapshot_payloads.get("fetch_metadata", {})
    fetched_at = fetch_metadata.get("fetched_at") if isinstance(fetch_metadata, dict) else None
    if isinstance(fetched_at, str) and fetched_at:
        return fetched_at

    llm_prices_metadata = snapshot_payloads.get("llm_prices_metadata", {})
    llm_prices_updated_at = llm_prices_metadata.get("updated_at") if isinstance(llm_prices_metadata, dict) else None
    if isinstance(llm_prices_updated_at, str) and llm_prices_updated_at:
        return llm_prices_updated_at

    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _source_freshness(snapshot_payloads: dict[str, Any]) -> dict[str, Any]:
    def iter_source_names(sources: Any, prefix: str = "") -> Iterable[str]:
        if not isinstance(sources, dict):
            return []
        names: list[str] = []
        for source_name, value in sources.items():
            qualified_name = f"{prefix}{source_name}" if prefix else source_name
            if isinstance(value, dict):
                names.extend(iter_source_names(value, prefix=f"{qualified_name}/"))
            else:
                names.append(qualified_name)
        return names

    freshness: dict[str, Any] = {}
    fetch_metadata = snapshot_payloads.get("fetch_metadata", {})
    fetched_at = fetch_metadata.get("fetched_at") if isinstance(fetch_metadata, dict) else None
    sources = fetch_metadata.get("sources", {}) if isinstance(fetch_metadata, dict) else {}

    if isinstance(fetched_at, str):
        for source_name in sorted(iter_source_names(sources)):
            freshness[source_name] = fetched_at

    llm_prices_metadata = snapshot_payloads.get("llm_prices_metadata", {})
    llm_prices_updated_at = llm_prices_metadata.get("updated_at") if isinstance(llm_prices_metadata, dict) else None
    if isinstance(llm_prices_updated_at, str):
        freshness.setdefault("llm_prices", llm_prices_updated_at)

    arena_metadata = snapshot_payloads.get("arena_catalog_metadata", {})
    arena_fetched_at = arena_metadata.get("fetched_at") if isinstance(arena_metadata, dict) else None
    arena_sources = arena_metadata.get("sources", {}) if isinstance(arena_metadata, dict) else {}
    if isinstance(arena_fetched_at, str):
        for source_name in sorted(iter_source_names(arena_sources)):
            freshness[f"arena_catalog/{source_name}"] = arena_fetched_at

    artificial_analysis_metadata = snapshot_payloads.get("artificial_analysis_metadata", {})
    artificial_analysis_fetched_at = (
        artificial_analysis_metadata.get("fetched_at")
        if isinstance(artificial_analysis_metadata, dict)
        else None
    )
    artificial_analysis_sources = (
        artificial_analysis_metadata.get("sources", {})
        if isinstance(artificial_analysis_metadata, dict)
        else {}
    )
    if isinstance(artificial_analysis_fetched_at, str):
        for source_name in sorted(iter_source_names(artificial_analysis_sources)):
            freshness[f"artificial_analysis/{source_name}"] = artificial_analysis_fetched_at

    livebench_metadata = snapshot_payloads.get("livebench_metadata", {})
    livebench_fetched_at = livebench_metadata.get("fetched_at") if isinstance(livebench_metadata, dict) else None
    livebench_sources = livebench_metadata.get("sources", {}) if isinstance(livebench_metadata, dict) else {}
    if isinstance(livebench_fetched_at, str):
        for source_name in sorted(iter_source_names(livebench_sources)):
            freshness[f"livebench/{source_name}"] = livebench_fetched_at

    return freshness


def build_registry_artifacts(
    snapshot_dir: Path,
    curated_dir: Path,
    existing_registry: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    curated = load_curated_config(curated_dir)
    snapshot_payloads = load_snapshot_payloads(snapshot_dir)
    evidence = _normalize_snapshot_payloads(snapshot_payloads, curated)
    allowed_providers = set(curated.get("providers", {}))
    evidence = [
        record
        for record in evidence
        if (
            record.provider_slug in allowed_providers
            or (
                record.provider_slug is None
                and (
                    record.source_name == "official"
                    or record.fields.get("owned_by") in allowed_providers
                )
            )
        )
    ]
    evidence, dropped_prices = sanitize_evidence(evidence)
    resolved_registry, resolve_report = resolve_registry(evidence, curated)
    allowed_providers = set(resolved_registry["providers"])
    resolved_registry["provider_models"] = {
        provider_model_key: provider_model
        for provider_model_key, provider_model in resolved_registry["provider_models"].items()
        if provider_model_key.split("/", 1)[0] in allowed_providers
    }
    _prune_orphan_models(resolved_registry, resolve_report["quarantine"])
    dropped_prices.extend(sanitize_registry(resolved_registry))
    consistency_changes = apply_consistency_rules(resolved_registry)
    apply_family_and_behavior_rules(resolved_registry)
    override_results = apply_overrides(resolved_registry, curated.get("overrides", []))
    reconcile_behavior_after_overrides(resolved_registry, curated.get("overrides", []))
    seed_existing_rankings(resolved_registry, existing_registry)
    apply_snapshot_rankings(resolved_registry, snapshot_payloads)
    updated_at = _resolve_updated_at(snapshot_payloads)
    registry = render_registry(resolved_registry, updated_at=updated_at)
    quarantine = list(resolve_report.get("quarantine", []))
    source_freshness = _source_freshness(snapshot_payloads)
    report = build_report(
        duplicate_clusters=_duplicate_like_clusters(registry["models"]),
        quarantine=quarantine,
        source_freshness=source_freshness or None,
        dropped_prices=dropped_prices,
        override_results=override_results,
        consistency_changes=consistency_changes,
    )
    return registry, report, quarantine


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build models.json and related artifacts")
    parser.add_argument("--report-md", type=Path, help="Path to write the Markdown report")
    parser.add_argument(
        "--no-fetch",
        action="store_true",
        help="Rebuild from the snapshots of the last run instead of fetching the sources again",
    )
    args = parser.parse_args(argv)

    curated_dir = Path("registry/curated")
    snapshot_dir = _default_snapshot_dir()
    if not args.no_fetch:
        fetch_sources_to(snapshot_dir)
    else:
        # An interrupted fetch leaves a partial directory; building from it
        # would publish a registry with whole sources missing.
        missing = [
            descriptor.filename
            for descriptor in SOURCE_DESCRIPTORS
            if not (snapshot_dir / descriptor.filename).is_file()
        ]
        if missing:
            parser.error(
                f"--no-fetch needs the snapshots of a complete earlier run in {snapshot_dir}; "
                f"missing: {', '.join(missing)}"
            )
    existing_registry = _load_existing_registry(Path("models.json"))

    build_kwargs: dict[str, Any] = {
        "snapshot_dir": snapshot_dir,
        "curated_dir": curated_dir,
    }
    if existing_registry is not None:
        build_kwargs["existing_registry"] = existing_registry

    registry, report, quarantine = build_registry_artifacts(
        **build_kwargs,
    )

    _write_json(Path("models.json"), registry)
    _write_json(Path("models.min.json"), render_runtime_registry(registry), compact=True)

    if args.report_md is not None:
        report_json_path = args.report_md.with_suffix(".json")
        quarantine_json_path = args.report_md.with_name("quarantine.json")
        _write_json(report_json_path, report)
        _write_json(quarantine_json_path, {"quarantine": quarantine})
        args.report_md.parent.mkdir(parents=True, exist_ok=True)
        args.report_md.write_text(build_markdown_report(report) + "\n", encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
