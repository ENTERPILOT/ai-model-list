from datetime import date
from pathlib import Path

import pytest

from pipeline.curated_catalogs import (
    catalog_age_days,
    catalog_canonical_id,
    catalog_errors,
    catalog_row_owns_canonical,
    load_curated_catalogs,
    normalize_curated_catalogs,
)
from pipeline.loaders import load_curated_config
from pipeline.resolve import resolve_registry
from pipeline.types import SourceEvidence

CURATED_DIR = Path(__file__).resolve().parents[1] / "registry" / "curated"


def _catalog(**overrides):
    catalog = {
        "provider": "coreweave",
        "kind": "reseller",
        "pricing_urls": ["https://example.com/pricing"],
        "verified_at": "2026-12-01",
        "models": [
            {
                "id": "openai/gpt-oss-120b",
                "name": "GPT OSS 120B",
                "mode": "chat",
                "context_window": 131000,
                "capabilities": {"reasoning": True, "vision": False},
                "modalities": {"input": ["text", "smell"], "output": ["text"]},
                "prices": {"input_mtok": 0.03, "output_mtok": 0.17, "cache_read_mtok": 0.03},
            }
        ],
    }
    catalog.update(overrides)
    return catalog


def _resolve(catalogs, extra_evidence=()):
    evidence = [*extra_evidence, *normalize_curated_catalogs(catalogs)]
    registry, _ = resolve_registry(evidence, {"providers": {}, "canonical_aliases": {}, "source_policies": {}})
    return registry


def test_canonical_id_defaults_to_the_lowercased_last_path_segment() -> None:
    assert catalog_canonical_id({"id": "zai-org/GLM-5.3"}) == "glm-5.3"
    assert catalog_canonical_id({"id": "k3", "canonical": "kimi-k3"}) == "kimi-k3"


def test_reseller_catalog_prices_the_provider_model_under_its_api_id() -> None:
    registry = _resolve([_catalog()])

    provider_model = registry["provider_models"]["coreweave/openai/gpt-oss-120b"]
    assert provider_model["model_ref"] == "gpt-oss-120b"
    assert provider_model["context_window"] == 131000
    assert provider_model["pricing"] == {
        "currency": "USD",
        "input_per_mtok": 0.03,
        "output_per_mtok": 0.17,
        "cached_input_per_mtok": 0.03,
    }


def test_reseller_catalog_does_not_replace_another_sources_canonical_fields() -> None:
    reseller = _catalog(
        models=[
            {
                "id": "Qwen/Qwen4-35B-A3B",
                "name": "Qwen4 35B A3B",
                "mode": "chat",
                "context_window": 1049000,
                "capabilities": {"vision": True, "reasoning": True},
                "modalities": {"input": ["text", "image"], "output": ["text"]},
                "prices": {"input_mtok": 0.06, "output_mtok": 0.36},
            }
        ]
    )
    openrouter = SourceEvidence(
        source_name="openrouter",
        source_model_id="openrouter/qwen/qwen4-35b-a3b",
        provider_slug="openrouter",
        canonical_hint="qwen4-35b-a3b",
        fields={
            "display_name": "Qwen: Qwen4 35B A3B",
            "modes": ["chat"],
            "context_window": 500000,
            "capabilities": {
                "function_calling": True,
                "reasoning": True,
                "structured_output": True,
                "tool_choice": True,
                "video_input": True,
                "vision": True,
            },
            "modalities": {"input": ["text", "image", "video"], "output": ["text"]},
        },
        confidence="low",
        evidence_ref="openrouter_models.json",
    )

    registry = _resolve([reseller], extra_evidence=[openrouter])

    model = registry["models"]["qwen4-35b-a3b"]
    assert model["context_window"] == 500000
    assert model["capabilities"]["function_calling"] is True
    assert model["capabilities"]["video_input"] is True
    assert model["modalities"]["input"] == ["text", "image", "video"]
    assert registry["provider_models"]["coreweave/Qwen/Qwen4-35B-A3B"]["pricing"]["input_per_mtok"] == 0.06
    assert registry["provider_models"]["coreweave/qwen4-35b-a3b"]["context_window"] == 1049000
    assert model.get("source_url") != "https://example.com/pricing"


def test_reseller_catalog_describes_the_model_when_nothing_else_does() -> None:
    registry = _resolve([_catalog()])

    model = registry["models"]["gpt-oss-120b"]
    assert model["context_window"] == 131000
    assert model["capabilities"] == {"reasoning": True}
    assert registry["provider_models"]["coreweave/gpt-oss-120b"]["provider_model_id"] == "openai/gpt-oss-120b"


def test_reseller_catalog_does_not_replace_the_vendors_canonical_price() -> None:
    vendor = normalize_curated_catalogs(
        [
            _catalog(
                provider="openai",
                kind="vendor",
                models=[{"id": "gpt-oss-120b", "mode": "chat", "prices": {"input_mtok": 0.15, "output_mtok": 0.6}}],
            )
        ]
    )

    registry = _resolve([_catalog()], extra_evidence=vendor)

    assert registry["models"]["gpt-oss-120b"]["pricing"]["input_per_mtok"] == 0.15
    assert registry["provider_models"]["coreweave/openai/gpt-oss-120b"]["pricing"]["input_per_mtok"] == 0.03


def test_vendor_catalog_row_for_another_vendors_model_is_not_canonical() -> None:
    assert catalog_row_owns_canonical(
        "mistral",
        {"id": "deepseek-v4-1-flash-1214", "name": "DeepSeek V4.1 Flash 1214"},
        "deepseek-v4.1-flash-1214",
        True,
    ) is False
    assert catalog_row_owns_canonical(
        "mistral",
        {"id": "voxtral-mini-transcribe-3-1", "name": "Voxtral Mini Transcribe 3.1"},
        "voxtral-mini-transcribe-3-1",
        True,
    ) is True


def test_vendor_catalog_does_not_replace_another_vendors_canonical_price() -> None:
    host = _catalog(
        provider="mistral",
        kind="vendor",
        models=[
            {
                "id": "deepseek-v4-1-flash-1214",
                "canonical": "deepseek-v4.1-flash-1214",
                "name": "DeepSeek V4.1 Flash 1214",
                "mode": "chat",
                "prices": {"input_mtok": 0.3, "output_mtok": 1.2},
            }
        ],
    )
    vendor = normalize_curated_catalogs(
        [
            _catalog(
                provider="deepseek",
                kind="vendor",
                models=[
                    {
                        "id": "deepseek-v4.1-flash-1214",
                        "mode": "chat",
                        "capabilities": {"tool_choice": True, "response_schema": True},
                        "prices": {"input_mtok": 0.14, "output_mtok": 0.28},
                    }
                ],
            )
        ]
    )
    openrouter = normalize_curated_catalogs(
        [
            _catalog(
                provider="openrouter",
                kind="reseller",
                models=[
                    {
                        "id": "deepseek-v4.1-flash-1214",
                        "canonical": "deepseek-v4.1-flash-1214",
                        "mode": "chat",
                        "prices": {"input_mtok": 0.02, "output_mtok": 0.1},
                    }
                ],
            )
        ]
    )

    registry = _resolve([host], extra_evidence=[*vendor, *openrouter])

    model = registry["models"]["deepseek-v4.1-flash-1214"]
    assert model["pricing"]["input_per_mtok"] == 0.14
    assert model["capabilities"]["tool_choice"] is True
    assert registry["provider_models"]["mistral/deepseek-v4-1-flash-1214"]["pricing"]["input_per_mtok"] == 0.3
    assert "openrouter/deepseek-v4.1-flash-1214" in registry["provider_models"]

    hosted_records = normalize_curated_catalogs([host])
    assert {record.source_name for record in hosted_records} == {"mistral"}
    assert {record.confidence for record in hosted_records} == {"low"}
    assert {record.source_model_id for record in hosted_records} == {"mistral/deepseek-v4-1-flash-1214"}


def test_hosted_vendor_row_still_describes_the_model_when_nothing_else_does() -> None:
    host = _catalog(
        provider="mistral",
        kind="vendor",
        models=[
            {
                "id": "deepseek-v4-1-flash-1214",
                "canonical": "deepseek-v4.1-flash-1214",
                "name": "DeepSeek V4.1 Flash 1214",
                "mode": "chat",
                "prices": {"input_mtok": 0.3, "output_mtok": 1.2},
            }
        ],
    )

    registry = _resolve([host])

    model = registry["models"]["deepseek-v4.1-flash-1214"]
    assert model["pricing"]["input_per_mtok"] == 0.3
    assert model["owned_by"] == "deepseek"
    provider_model = registry["provider_models"]["mistral/deepseek-v4-1-flash-1214"]
    assert provider_model["model_ref"] == "deepseek-v4.1-flash-1214"
    assert provider_model["pricing"]["input_per_mtok"] == 0.3


def test_hosted_vendor_row_does_not_outrank_another_hosts_canonical_price() -> None:
    host = _catalog(
        provider="mistral",
        kind="vendor",
        models=[
            {
                "id": "deepseek-v4-1-flash-1214",
                "canonical": "deepseek-v4.1-flash-1214",
                "name": "DeepSeek V4.1 Flash 1214",
                "mode": "chat",
                "max_output_tokens": 131072,
                "prices": {"input_mtok": 0.3, "output_mtok": 1.2},
            }
        ],
    )
    openrouter = normalize_curated_catalogs(
        [
            _catalog(
                provider="openrouter",
                kind="reseller",
                models=[
                    {
                        "id": "deepseek-v4.1-flash-1214",
                        "canonical": "deepseek-v4.1-flash-1214",
                        "mode": "chat",
                        "max_output_tokens": 262144,
                        "prices": {"input_mtok": 0.02, "output_mtok": 0.1},
                    }
                ],
            )
        ]
    )

    registry = _resolve([host], extra_evidence=openrouter)

    model = registry["models"]["deepseek-v4.1-flash-1214"]
    assert model["pricing"]["input_per_mtok"] == 0.02
    assert model["max_output_tokens"] == 262144
    assert registry["provider_models"]["mistral/deepseek-v4-1-flash-1214"]["pricing"]["input_per_mtok"] == 0.3


def test_vendor_catalog_owns_the_canonical_model() -> None:
    catalog = _catalog(
        provider="zai",
        kind="vendor",
        models=[{"id": "glm-5.3", "name": "GLM-5.3", "mode": "chat", "max_output_tokens": 128000, "prices": {"input_mtok": 1.4, "output_mtok": 4.4}}],
    )

    registry = _resolve([catalog])

    model = registry["models"]["glm-5.3"]
    assert model["owned_by"] == "zai"
    assert model["max_output_tokens"] == 128000
    assert model["pricing"]["input_per_mtok"] == 1.4
    assert registry["provider_models"]["zai/glm-5.3"]["model_ref"] == "glm-5.3"


def test_catalog_keeps_only_stated_capabilities_and_known_modalities() -> None:
    record = normalize_curated_catalogs([_catalog()])[0]

    assert record.fields["capabilities"] == {"reasoning": True}
    assert record.fields["modalities"] == {"input": ["text"], "output": ["text"]}
    assert "owned_by" not in record.fields or record.fields["owned_by"] != "coreweave"


def test_catalog_without_prices_still_describes_the_model() -> None:
    catalog = _catalog(models=[{"id": "kimi-for-coding", "mode": "chat", "context_window": 262144}])

    registry = _resolve([catalog])

    assert "pricing" not in registry["provider_models"]["coreweave/kimi-for-coding"]
    assert registry["provider_models"]["coreweave/kimi-for-coding"]["context_window"] == 262144


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        ({"kind": "aggregator"}, "kind must be"),
        ({"pricing_urls": []}, "pricing_urls"),
        ({"verified_at": "yesterday"}, "verified_at"),
        ({"models": []}, "non-empty"),
        ({"models": [{"id": "a", "mode": "chat"}, {"id": "a", "mode": "chat"}]}, "duplicate id"),
        ({"models": [{"id": "a", "mode": "chat", "prices": {"input_mtok": -1}}]}, "non-negative"),
        ({"models": [{"id": "a b", "mode": "chat"}]}, "canonical"),
        ({"models": [{"id": "a"}]}, "missing mode"),
        ({"models": [{"id": "a", "mode": "image"}]}, "unknown mode"),
        ({"pricing_urls": ["docs/pricing"]}, "pricing_urls"),
        ({"models": [{"id": "a", "mode": "chat", "prices": {"tiers": [{"up_to_tokens": 1}]}}]}, "prices.tiers"),
    ],
)
def test_catalog_errors_reports_bad_catalogs(change, expected) -> None:
    errors = catalog_errors(_catalog(**change), expected_provider="coreweave")

    assert any(expected in error for error in errors)


def test_catalog_errors_requires_the_file_name_to_match_the_provider() -> None:
    assert catalog_errors(_catalog(), expected_provider="coreweave") == []
    assert any("file name" in error for error in catalog_errors(_catalog(), expected_provider="zai"))


def test_catalog_age_counts_days_since_verification() -> None:
    assert catalog_age_days(_catalog(), date(2026, 12, 11)) == 10


def test_load_curated_catalogs_rejects_an_invalid_file(tmp_path: Path) -> None:
    catalogs_dir = tmp_path / "catalogs"
    catalogs_dir.mkdir()
    (catalogs_dir / "zai.json").write_text('{"provider": "zai"}', encoding="utf-8")

    with pytest.raises(ValueError, match="zai.json"):
        load_curated_catalogs(tmp_path)


def test_repository_curated_files_are_valid() -> None:
    curated = load_curated_config(CURATED_DIR)

    providers = set(curated["providers"])
    assert {catalog["provider"] for catalog in curated["catalogs"]} <= providers
    assert {entry["key"].split("/", 1)[0] for entry in curated["overrides"]} <= providers


def test_a_lookup_alias_points_at_the_real_api_id() -> None:
    vendor = normalize_curated_catalogs(
        [_catalog(provider="openai", kind="vendor", models=[{"id": "gpt-oss-120b", "mode": "chat"}])]
    )

    registry = _resolve([_catalog()], extra_evidence=vendor)

    assert registry["provider_models"]["coreweave/gpt-oss-120b"]["provider_model_id"] == "openai/gpt-oss-120b"
    assert "provider_model_id" not in registry["provider_models"]["coreweave/openai/gpt-oss-120b"]
    assert "provider_model_id" not in registry["models"]["gpt-oss-120b"]


def test_catalog_tiers_become_pricing_tiers() -> None:
    catalog = _catalog(
        provider="minimax",
        kind="vendor",
        models=[
            {
                "id": "MiniMax-M3",
                "mode": "chat",
                "prices": {
                    "input_mtok": 0.3,
                    "output_mtok": 1.2,
                    "tiers": [
                        {"up_to_tokens": 512000, "input_mtok": 0.3, "output_mtok": 1.2},
                        {"up_to_tokens": 1000000, "input_mtok": 0.6, "output_mtok": 2.4},
                    ],
                },
            }
        ],
    )

    registry = _resolve([catalog])

    assert registry["models"]["minimax-m3"]["pricing"]["tiers"][1] == {
        "up_to_tokens": 1000000,
        "input_per_mtok": 0.6,
        "output_per_mtok": 2.4,
    }
