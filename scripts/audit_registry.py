#!/usr/bin/env python3
"""Audit the built registry for the things a curator should look at.

The build already drops prices that cannot be real. This report covers what
needs a human or an agent to judge: prices that look off, providers with thin
data, and curated files that are due for another check against the provider's
own page.

    python scripts/audit_registry.py                # print the report
    python scripts/audit_registry.py --strict       # exit 1 for stale data or empty providers
"""

from __future__ import annotations

import argparse
from collections import Counter
from datetime import date
import json
from pathlib import Path
import sys
from typing import Any

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pipeline.curated_catalogs import catalog_age_days
from pipeline.loaders import load_curated_config

TEXT_MODES = frozenset({"chat", "responses", "completion"})
DEFAULT_MAX_AGE_DAYS = 14


def price_anomalies(registry: dict[str, Any]) -> list[str]:
    """Prices that are possible but unusual enough to check by hand."""
    models = registry["models"]
    findings: list[str] = []
    for key, provider_model in sorted(registry["provider_models"].items()):
        model = models[provider_model["model_ref"]]
        pricing = provider_model.get("pricing") or model.get("pricing") or {}
        base, output, cached = (
            pricing.get(field) for field in ("input_per_mtok", "output_per_mtok", "cached_input_per_mtok")
        )
        is_text = bool(TEXT_MODES & set(model.get("modes", [])))
        if is_text and base and output is not None and output < base:
            findings.append(f"{key}: output {output} is cheaper than input {base}")
        if base is not None and cached is not None and cached > base:
            findings.append(f"{key}: cached input {cached} is dearer than input {base}")
        if any(isinstance(value, (int, float)) and value < 0 for value in pricing.values()):
            findings.append(f"{key}: negative price")
    return findings


def coverage(registry: dict[str, Any]) -> dict[str, Counter]:
    """Per provider: text models served, and how many lack a price or a context window."""
    models = registry["models"]
    table: dict[str, Counter] = {provider: Counter() for provider in registry["providers"]}
    for key, provider_model in registry["provider_models"].items():
        provider = key.split("/", 1)[0]
        model = models[provider_model["model_ref"]]
        row = table.setdefault(provider, Counter())
        row["models"] += 1
        if not TEXT_MODES & set(model.get("modes", [])):
            continue
        row["text"] += 1
        pricing = provider_model.get("pricing") or model.get("pricing") or {}
        if pricing.get("input_per_mtok") is None:
            row["text_without_price"] += 1
        if not (provider_model.get("context_window") or model.get("context_window")):
            row["text_without_context"] += 1
    return table


def stale_curation(curated: dict[str, Any], today: date, max_age_days: int) -> list[str]:
    findings: list[str] = []
    for catalog in curated.get("catalogs", []):
        age = catalog_age_days(catalog, today)
        if age is not None and age > max_age_days:
            url = next(iter(catalog.get("pricing_urls", [])), "")
            findings.append(f"catalogs/{catalog['provider']}.json: verified {age} days ago, re-check {url}")
    ages = Counter()
    for entry in curated.get("overrides", []):
        age = (today - date.fromisoformat(entry["verified_at"])).days
        if age > max_age_days:
            ages[entry["key"].split("/", 1)[0]] += 1
    for provider, count in sorted(ages.items()):
        findings.append(f"overrides.json: {count} {provider} override(s) older than {max_age_days} days")
    return findings


def build_audit(registry: dict[str, Any], curated: dict[str, Any], today: date, max_age_days: int) -> dict[str, Any]:
    return {
        "price_anomalies": price_anomalies(registry),
        "empty_providers": sorted(
            provider for provider, row in coverage(registry).items() if not row["models"]
        ),
        "stale_curation": stale_curation(curated, today, max_age_days),
        "coverage": {provider: dict(row) for provider, row in sorted(coverage(registry).items())},
    }


def render_markdown(audit: dict[str, Any]) -> str:
    lines = ["# Registry Curation Audit", ""]
    for key, title in (
        ("stale_curation", "Curated Data Due For Re-verification"),
        ("empty_providers", "Providers Without Models"),
        ("price_anomalies", "Prices To Check By Hand"),
    ):
        lines.append(f"## {title}")
        lines.extend(f"- {item}" for item in audit[key]) if audit[key] else lines.append("- none")
        lines.append("")

    lines.extend(
        [
            "## Coverage",
            "",
            "| Provider | Models | Text models | Without price | Without context window |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for provider, row in audit["coverage"].items():
        lines.append(
            f"| {provider} | {row.get('models', 0)} | {row.get('text', 0)} "
            f"| {row.get('text_without_price', 0)} | {row.get('text_without_context', 0)} |"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit models.json for curation work")
    parser.add_argument("--models", type=Path, default=Path("models.json"))
    parser.add_argument("--curated-dir", type=Path, default=Path("registry/curated"))
    parser.add_argument("--max-age-days", type=int, default=DEFAULT_MAX_AGE_DAYS)
    parser.add_argument("--strict", action="store_true", help="Exit 1 when stale data or empty providers are found")
    args = parser.parse_args(argv)

    with args.models.open(encoding="utf-8") as handle:
        registry = json.load(handle)
    audit = build_audit(registry, load_curated_config(args.curated_dir), date.today(), args.max_age_days)
    print(render_markdown(audit))
    if args.strict and (audit["stale_curation"] or audit["empty_providers"]):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
