from pipeline.render import render_registry
from pipeline.report import build_markdown_report, build_report


def test_render_registry_outputs_sparse_sorted_sections_and_strips_nulls() -> None:
    resolved = {
        "providers": {
            "zeta": {"display_name": "Zeta", "description": None},
            "alpha": {"display_name": "Alpha"},
        },
        "models": {
            "grok-4": {
                "display_name": "Grok 4",
                "description": None,
                "max_audio_length_seconds": 30240.0,
                "metadata": {"source": "official", "notes": None},
                "aliases": [None, "grok-four"],
            },
            "claude-4": {"display_name": "Claude 4"},
        },
        "provider_models": {
            "zeta/grok-4": {"model_ref": "grok-4", "enabled": True, "max_output_tokens": 2000000.0, "notes": None},
            "alpha/claude-4": {"model_ref": "claude-4", "enabled": True},
        },
    }

    rendered = render_registry(resolved, updated_at="2026-03-23T00:00:00Z")

    assert rendered["version"] == 1
    assert rendered["updated_at"] == "2026-03-23T00:00:00Z"
    assert list(rendered["providers"]) == ["alpha", "zeta"]
    assert list(rendered["models"]) == ["claude-4", "grok-4"]
    assert list(rendered["provider_models"]) == ["alpha/claude-4", "zeta/grok-4"]
    assert rendered["providers"]["zeta"] == {"display_name": "Zeta"}
    assert rendered["models"]["grok-4"] == {
        "aliases": ["grok-four"],
        "display_name": "Grok 4",
        "max_audio_length_seconds": 30240,
        "metadata": {"source": "official"},
    }
    assert rendered["provider_models"]["zeta/grok-4"] == {
        "enabled": True,
        "max_output_tokens": 2000000,
        "model_ref": "grok-4",
    }


def test_build_report_counts_duplicate_clusters_and_quarantine_entries() -> None:
    report = build_report(
        duplicate_clusters=[["claude-opus-41", "claude-opus-4.1"], ["grok-4", "grok-four"]],
        quarantine=[
            {"source_model_id": "sample_spec", "reason": "rejected"},
            {"source_model_id": "claude-opus-41", "reason": "unapproved_alias_or_low_confidence_only"},
        ],
    )

    assert report["summary"] == {
        "duplicate_clusters": 2,
        "quarantine_count": 2,
        "dropped_prices": 0,
        "consistency_changes": 0,
        "overrides": {},
    }
    assert report["duplicate_clusters"] == [
        ["claude-opus-41", "claude-opus-4.1"],
        ["grok-4", "grok-four"],
    ]
    assert report["quarantine"][0]["source_model_id"] == "sample_spec"


def test_build_report_preserves_duplicate_and_resolved_clusters_separately() -> None:
    report = build_report(
        duplicate_clusters=[["raw-a", "raw-b"]],
        resolved_duplicates=[["resolved-a"]],
        quarantine=[],
    )

    assert report["summary"]["duplicate_clusters"] == 1
    assert report["duplicate_clusters"] == [["raw-a", "raw-b"]]
    assert report["resolved_duplicates"] == [["resolved-a"]]


def test_build_report_counts_raw_duplicate_clusters_when_resolved_duplicates_empty() -> None:
    report = build_report(
        duplicate_clusters=[["raw-a", "raw-b"]],
        resolved_duplicates=[],
        quarantine=[],
    )

    assert report["summary"]["duplicate_clusters"] == 1
    assert report["duplicate_clusters"] == [["raw-a", "raw-b"]]
    assert report["resolved_duplicates"] == []


def test_render_registry_drops_empty_containers_created_by_null_cleanup() -> None:
    resolved = {
        "providers": {
            "alpha": {
                "display_name": "Alpha",
                "metadata": {"notes": None},
                "aliases": [None],
            }
        },
        "models": {
            "grok-4": {
                "display_name": "Grok 4",
                "metadata": {"notes": None},
                "aliases": [None],
            }
        },
        "provider_models": {
            "xai/grok-4": {
                "model_ref": "grok-4",
                "enabled": True,
                "pricing": {"currency": None},
                "regions": [None],
            }
        },
    }

    rendered = render_registry(resolved, updated_at="2026-03-23T00:00:00Z")

    assert rendered["providers"]["alpha"] == {"display_name": "Alpha"}
    assert rendered["models"]["grok-4"] == {"display_name": "Grok 4"}
    assert rendered["provider_models"]["xai/grok-4"] == {
        "enabled": True,
        "model_ref": "grok-4",
    }


def test_build_markdown_report_lists_duplicate_clusters_and_quarantine_entries() -> None:
    markdown = build_markdown_report(
        build_report(
            duplicate_clusters=[["claude-opus-41", "claude-opus-4.1"]],
            quarantine=[{"source_model_id": "sample_spec", "reason": "rejected"}],
        )
    )

    assert "# Registry Audit Report" in markdown
    assert "Duplicate clusters: 1" in markdown
    assert "Quarantine count: 1" in markdown
    assert "claude-opus-41" in markdown
    assert "sample_spec" in markdown


def test_build_markdown_report_lists_new_models() -> None:
    markdown = build_markdown_report(
        build_report(
            duplicate_clusters=[],
            quarantine=[],
            new_models=["gpt-5", "o3"],
        )
    )

    assert "## New Models" in markdown
    assert "gpt-5" in markdown
    assert "o3" in markdown


def test_build_markdown_report_truncates_large_quarantine_section() -> None:
    markdown = build_markdown_report(
        build_report(
            duplicate_clusters=[],
            quarantine=[
                {"source_model_id": f"model-{index}", "reason": "rejected"}
                for index in range(12)
            ],
        )
    )

    assert "model-0" in markdown
    assert "model-9" in markdown
    assert "model-10" not in markdown
    assert "model-11" not in markdown
    assert "... and 2 more quarantine entries" in markdown


def test_build_report_lists_overrides_that_need_curator_attention() -> None:
    report = build_report(
        dropped_prices=[{"source": "portkey", "source_model_id": "rerank-v3.5", "issues": ["implausible input_per_mtok"]}],
        override_results=[
            {"key": "openai/gpt-realtime", "status": "applied"},
            {"key": "openai/o3", "status": "redundant"},
            {"key": "openai/gone", "status": "missing_target"},
        ],
    )

    assert report["summary"]["dropped_prices"] == 1
    assert report["summary"]["overrides"] == {"applied": 1, "missing_target": 1, "redundant": 1}

    markdown = build_markdown_report(report)
    assert "## Redundant Overrides\n- openai/o3" in markdown
    assert "## Overrides Without A Target\n- openai/gone" in markdown
    assert "- portkey rerank-v3.5: implausible input_per_mtok" in markdown
