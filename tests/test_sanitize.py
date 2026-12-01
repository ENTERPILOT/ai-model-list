import pytest

from pipeline.sanitize import sanitize_evidence, sanitize_pricing, sanitize_registry
from pipeline.types import SourceEvidence


def test_plausible_pricing_is_left_untouched() -> None:
    pricing = {
        "currency": "USD",
        "input_per_mtok": 150.0,
        "output_per_mtok": 600.0,
        "cached_input_per_mtok": 75.0,
        "cache_write_per_mtok": 187.5,
        "per_request": 0.002,
    }

    assert sanitize_pricing(pricing) == (pricing, [])


def test_a_negative_base_price_drops_the_whole_price() -> None:
    cleaned, issues = sanitize_pricing({"currency": "USD", "input_per_mtok": -1000000.0, "output_per_mtok": -1000000.0})

    assert cleaned is None
    assert issues == ["negative base price"]


def test_a_unit_price_filed_as_a_token_price_is_dropped() -> None:
    cleaned, issues = sanitize_pricing({"currency": "USD", "input_per_mtok": 2000.0, "per_request": 0.002})

    assert cleaned == {"currency": "USD", "per_request": 0.002}
    assert issues == ["implausible input_per_mtok"]


@pytest.mark.parametrize(
    ("modes", "kept"),
    [(["ocr"], False), (["rerank"], False), (["chat"], True), (["chat", "ocr"], True), (None, True)],
)
def test_the_ceiling_is_lower_for_models_never_billed_per_token(modes, kept) -> None:
    cleaned, _ = sanitize_pricing({"currency": "USD", "input_per_mtok": 500.0, "per_page": 0.001}, modes=modes)

    assert ("input_per_mtok" in cleaned) is kept


def test_cache_fields_are_dropped_when_a_cache_hit_costs_more_than_input() -> None:
    cleaned, issues = sanitize_pricing(
        {"currency": "USD", "input_per_mtok": 3.0, "output_per_mtok": 15.0, "cached_input_per_mtok": 3.75, "cache_write_per_mtok": 0.3}
    )

    assert cleaned == {"currency": "USD", "input_per_mtok": 3.0, "output_per_mtok": 15.0}
    assert issues == ["cached input dearer than input"]


def test_a_cache_hit_at_the_input_price_is_a_real_price() -> None:
    pricing = {"currency": "USD", "input_per_mtok": 0.71, "cached_input_per_mtok": 0.71}

    assert sanitize_pricing(pricing) == (pricing, [])


def test_sanitize_evidence_cleans_shared_fields_once_and_reports_them() -> None:
    fields = {"pricing": {"currency": "USD", "input_per_mtok": -1.0, "output_per_mtok": -1.0}}
    records = [
        SourceEvidence("openrouter", "openrouter/auto", "openrouter", "auto", fields, "low", "ref"),
        SourceEvidence("openrouter", "auto", "openrouter", "auto", fields, "low", "ref"),
    ]

    cleaned, dropped = sanitize_evidence(records)

    assert all("pricing" not in record.fields for record in cleaned)
    assert dropped == [{"source": "openrouter", "source_model_id": "openrouter/auto", "issues": ["negative base price"]}]


def test_sanitize_registry_uses_the_resolved_modes() -> None:
    registry = {
        "models": {"mistral-ocr-2505": {"modes": ["ocr"], "pricing": {"currency": "USD", "input_per_mtok": 500.0}}},
        "provider_models": {
            "vertex_ai/mistral-ocr-2505": {
                "model_ref": "mistral-ocr-2505",
                "pricing": {"currency": "USD", "input_per_mtok": 500.0},
                "pricing_source_url": "https://example.com",
            }
        },
    }

    dropped = sanitize_registry(registry)

    assert registry["models"]["mistral-ocr-2505"] == {"modes": ["ocr"]}
    assert registry["provider_models"]["vertex_ai/mistral-ocr-2505"] == {"model_ref": "mistral-ocr-2505"}
    assert len(dropped) == 2


def test_a_tier_table_with_an_impossible_rate_is_dropped() -> None:
    cleaned, issues = sanitize_pricing(
        {
            "currency": "USD",
            "input_per_mtok": 2.0,
            "tiers": [{"up_to_tokens": 200000, "input_per_mtok": 2.0, "output_per_mtok": -1.0}],
            "time_windows": [{"label": "off_peak", "utc_ranges": [], "pricing": {"input_per_mtok": 1.0}}],
        }
    )

    assert "tiers" not in cleaned
    assert "time_windows" in cleaned
    assert issues == ["implausible tiers"]


def test_a_price_with_nothing_but_a_currency_is_reported() -> None:
    assert sanitize_pricing({"currency": "USD"}) == (None, ["no prices"])
