"""Build machine-readable and Markdown audit reports."""

from __future__ import annotations

from typing import Any, Iterable

MAX_MARKDOWN_SECTION_ITEMS = 10


def build_report(
    duplicate_clusters: Iterable[Iterable[str]] = (),
    quarantine: Iterable[dict[str, Any]] = (),
    new_models: Iterable[str] = (),
    resolved_duplicates: Iterable[Iterable[str]] | None = None,
    source_freshness: dict[str, Any] | None = None,
    dropped_prices: Iterable[dict[str, Any]] = (),
    override_results: Iterable[dict[str, Any]] = (),
    consistency_changes: Iterable[dict[str, Any]] = (),
) -> dict[str, Any]:
    duplicate_clusters_list = [list(cluster) for cluster in duplicate_clusters]
    resolved_duplicates_list = [list(cluster) for cluster in resolved_duplicates] if resolved_duplicates is not None else []
    quarantine_list = [dict(entry) for entry in quarantine]
    new_models_list = list(new_models)
    dropped_prices_list = [dict(entry) for entry in dropped_prices]
    override_results_list = [dict(entry) for entry in override_results]
    consistency_changes_list = [dict(entry) for entry in consistency_changes]
    overrides_by_status: dict[str, list[str]] = {}
    for entry in override_results_list:
        overrides_by_status.setdefault(entry.get("status", ""), []).append(entry.get("key", ""))

    report: dict[str, Any] = {
        "summary": {
            "duplicate_clusters": len(duplicate_clusters_list),
            "quarantine_count": len(quarantine_list),
            "dropped_prices": len(dropped_prices_list),
            "consistency_changes": len(consistency_changes_list),
            "overrides": {status: len(keys) for status, keys in sorted(overrides_by_status.items())},
        },
        "duplicate_clusters": duplicate_clusters_list,
        "resolved_duplicates": resolved_duplicates_list,
        "quarantine": quarantine_list,
        "new_models": new_models_list,
        "dropped_prices": dropped_prices_list,
        "consistency_changes": consistency_changes_list,
        "overrides": {status: sorted(keys) for status, keys in sorted(overrides_by_status.items())},
    }
    if source_freshness is not None:
        report["source_freshness"] = dict(source_freshness)
    return report


def build_markdown_report(report: dict[str, Any]) -> str:
    lines = [
        "# Registry Audit Report",
        "",
        f"- Duplicate clusters: {report['summary']['duplicate_clusters']}",
        f"- Quarantine count: {report['summary']['quarantine_count']}",
        f"- Implausible prices dropped: {report['summary'].get('dropped_prices', 0)}",
        f"- Records made self-consistent: {report['summary'].get('consistency_changes', 0)}",
    ]
    for status, count in report["summary"].get("overrides", {}).items():
        lines.append(f"- Overrides {status.replace('_', ' ')}: {count}")

    # Both lists are work for the curator: a redundant override can be deleted,
    # and one with no target points at a model the sources no longer carry.
    for status, title in (("redundant", "Redundant Overrides"), ("missing_target", "Overrides Without A Target")):
        keys = report.get("overrides", {}).get(status, [])
        if keys:
            lines.extend(["", f"## {title}"])
            lines.extend(f"- {key}" for key in keys)

    new_models = report.get("new_models", [])
    if new_models:
        lines.extend(["", "## New Models"])
        for model_name in new_models[:MAX_MARKDOWN_SECTION_ITEMS]:
            lines.append(f"- {model_name}")
        if len(new_models) > MAX_MARKDOWN_SECTION_ITEMS:
            lines.append(f"- ... and {len(new_models) - MAX_MARKDOWN_SECTION_ITEMS} more new models")

    duplicate_clusters = report.get("resolved_duplicates") or report.get("duplicate_clusters", [])
    if duplicate_clusters:
        lines.extend(["", "## Duplicate Clusters"])
        for cluster in duplicate_clusters[:MAX_MARKDOWN_SECTION_ITEMS]:
            lines.append(f"- {', '.join(cluster)}")
        if len(duplicate_clusters) > MAX_MARKDOWN_SECTION_ITEMS:
            remaining = len(duplicate_clusters) - MAX_MARKDOWN_SECTION_ITEMS
            lines.append(f"- ... and {remaining} more duplicate clusters")

    quarantine = report.get("quarantine", [])
    if quarantine:
        lines.extend(["", "## Quarantine"])
        for entry in quarantine[:MAX_MARKDOWN_SECTION_ITEMS]:
            source_model_id = entry.get("source_model_id", "")
            reason = entry.get("reason", "")
            if reason:
                lines.append(f"- {source_model_id}: {reason}")
            else:
                lines.append(f"- {source_model_id}")
        if len(quarantine) > MAX_MARKDOWN_SECTION_ITEMS:
            remaining = len(quarantine) - MAX_MARKDOWN_SECTION_ITEMS
            lines.append(f"- ... and {remaining} more quarantine entries")

    dropped_prices = report.get("dropped_prices", [])
    if dropped_prices:
        lines.extend(["", "## Implausible Prices Dropped"])
        for entry in dropped_prices[:MAX_MARKDOWN_SECTION_ITEMS]:
            issues = ", ".join(entry.get("issues", []))
            lines.append(f"- {entry.get('source', '')} {entry.get('source_model_id', '')}: {issues}")
        if len(dropped_prices) > MAX_MARKDOWN_SECTION_ITEMS:
            lines.append(f"- ... and {len(dropped_prices) - MAX_MARKDOWN_SECTION_ITEMS} more")

    source_freshness = report.get("source_freshness")
    if source_freshness:
        lines.extend(["", "## Source Freshness"])
        for source_name in sorted(source_freshness):
            lines.append(f"- {source_name}: {source_freshness[source_name]}")

    return "\n".join(lines)
