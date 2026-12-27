from pipeline.resolve import (
    canonicalize_model_id,
    merge_separator_variant_clusters,
    resolve_canonical_key,
    resolve_registry,
)
from pipeline.types import SourceEvidence


def test_canonicalize_model_id_maps_claude_opus_41_aliases() -> None:
    aliases = {
        "claude-opus-41": "claude-opus-4-1",
        "claude-opus-4.1": "claude-opus-4-1",
    }

    assert canonicalize_model_id("claude-opus-41", aliases) == "claude-opus-4-1"
    assert canonicalize_model_id("claude-opus-4.1", aliases) == "claude-opus-4-1"
    assert canonicalize_model_id("claude-opus-4-1", aliases) == "claude-opus-4-1"


def test_resolve_routes_provider_specific_ids_to_provider_models() -> None:
    evidence = [
        SourceEvidence(
            source_name="official",
            source_model_id="grok-4",
            provider_slug="xai",
            canonical_hint="grok-4",
            fields={"display_name": "Grok 4", "owned_by": "xai", "modes": ["chat"]},
            confidence="official",
            evidence_ref="https://docs.x.ai/docs/models",
        ),
        SourceEvidence(
            source_name="litellm",
            source_model_id="xai/grok-4",
            provider_slug="xai",
            canonical_hint="grok-4",
            fields={
                "pricing": {
                    "currency": "USD",
                    "input_per_mtok": 3.0,
                    "output_per_mtok": 15.0,
                }
            },
            confidence="low",
            evidence_ref="litellm_model_prices.json",
        ),
    ]

    registry, report = resolve_registry(evidence, curated={})

    assert "grok-4" in registry["models"]
    assert "xai/grok-4" in registry["provider_models"]
    assert "pricing" not in registry["models"]["grok-4"]
    assert registry["provider_models"]["xai/grok-4"]["pricing"] == {
        "currency": "USD",
        "input_per_mtok": 3.0,
        "output_per_mtok": 15.0,
    }
    assert "provider_model_id" not in registry["provider_models"]["xai/grok-4"]
    assert not report["quarantine"]


def test_resolve_quarantines_unapproved_alias_cluster() -> None:
    evidence = [
        SourceEvidence(
            source_name="litellm",
            source_model_id="claude-opus-41",
            provider_slug="anthropic",
            canonical_hint="claude-opus-41",
            fields={"modes": ["chat"]},
            confidence="low",
            evidence_ref="litellm_model_prices.json",
        )
    ]

    registry, report = resolve_registry(evidence, curated={})

    assert "claude-opus-41" not in registry["models"]
    assert report["quarantine"]


def test_resolve_does_not_admit_a_provider_id_whose_hint_is_a_different_spelling() -> None:
    evidence = [
        SourceEvidence(
            source_name="openrouter",
            source_model_id="qwen/qwen3-235b-a22b-2507",
            provider_slug="openrouter",
            canonical_hint="qwen3-235b-a22b-07-25",
            fields={"display_name": "Qwen3 235B", "modes": ["chat"]},
            confidence="low",
            evidence_ref="openrouter",
        )
    ]

    registry, report = resolve_registry(evidence, curated={})

    assert "qwen3-235b-a22b-07-25" not in registry["models"]
    assert report["quarantine"]


def test_resolve_admits_provider_qualified_id_from_its_canonical_hint() -> None:
    evidence = [
        SourceEvidence(
            source_name="mistral",
            source_model_id="mistral/deepseek-v4-1-flash-1214",
            provider_slug="mistral",
            canonical_hint="deepseek-v4.1-flash-1214",
            fields={
                "display_name": "DeepSeek V4.1 Flash 1214",
                "owned_by": "deepseek",
                "modes": ["chat"],
                "pricing": {"currency": "USD", "input_per_mtok": 0.3, "output_per_mtok": 1.2},
            },
            confidence="low",
            evidence_ref="https://docs.mistral.ai/inference/pricing",
        )
    ]

    registry, report = resolve_registry(evidence, curated={})

    assert registry["models"]["deepseek-v4.1-flash-1214"]["pricing"]["input_per_mtok"] == 0.3
    assert registry["provider_models"]["mistral/deepseek-v4-1-flash-1214"]["model_ref"] == "deepseek-v4.1-flash-1214"
    assert not report["quarantine"]


def test_resolve_does_not_promote_clean_alias_from_canonical_hint_without_curated_alias() -> None:
    evidence = [
        SourceEvidence(
            source_name="official",
            source_model_id="grok-four",
            provider_slug="xai",
            canonical_hint="grok-4",
            fields={"display_name": "Grok 4", "owned_by": "xai", "modes": ["chat"]},
            confidence="official",
            evidence_ref="https://docs.x.ai/docs/models",
        )
    ]

    registry, report = resolve_registry(evidence, curated={})

    assert "grok-4" not in registry["models"]
    assert "grok-four" not in registry["models"]
    assert report["quarantine"]


def test_resolve_admits_clean_alias_records_via_curated_aliases() -> None:
    evidence = [
        SourceEvidence(
            source_name="official",
            source_model_id="grok-four",
            provider_slug="xai",
            canonical_hint="grok-four",
            fields={"display_name": "Grok 4", "owned_by": "xai", "modes": ["chat"]},
            confidence="official",
            evidence_ref="https://docs.x.ai/docs/models",
        )
    ]

    registry, report = resolve_registry(
        evidence,
        curated={"canonical_aliases": {"grok-four": "grok-4"}},
    )

    assert "grok-4" in registry["models"]
    assert registry["models"]["grok-4"]["display_name"] == "Grok 4"
    assert registry["models"]["grok-4"]["aliases"] == ["grok-four", "xai/grok-four"]
    assert registry["provider_models"]["xai/grok-4"] == {
        "enabled": True,
        "model_ref": "grok-4",
        "provider_model_id": "grok-four",
    }
    assert registry["provider_models"]["xai/grok-four"] == {
        "enabled": True,
        "model_ref": "grok-4",
    }
    assert not report["quarantine"]


def _codestral_evidence(source_model_id: str, hint: str, provider: str = "mistral", **fields) -> SourceEvidence:
    return SourceEvidence(
        source_name="pydantic_genai",
        source_model_id=source_model_id,
        provider_slug=provider,
        canonical_hint=hint,
        fields={"display_name": hint, "owned_by": "mistral", "modes": ["chat"], **fields},
        confidence="high",
        evidence_ref="https://mistral.ai/pricing/api",
    )


def test_resolve_provider_scoped_alias_overrides_stale_hint() -> None:
    evidence = [
        _codestral_evidence("codestral", "codestral", context_window=256000),
        _codestral_evidence("codestral-2508", "codestral-2508", context_window=128000),
        _codestral_evidence("mistral/codestral-latest", "codestral", context_window=256000),
        _codestral_evidence("codestral-latest", "codestral-latest"),
        _codestral_evidence("other/codestral-latest", "codestral", provider="other"),
    ]

    registry, report = resolve_registry(
        evidence,
        curated={"canonical_aliases": {"mistral/codestral-latest": "codestral-2508"}},
    )

    provider_models = registry["provider_models"]
    assert provider_models["mistral/codestral-latest"]["model_ref"] == "codestral-2508"
    assert provider_models["mistral/codestral-latest"]["context_window"] == 256000
    assert provider_models["mistral/codestral-2508"] == {
        "enabled": True,
        "model_ref": "codestral-2508",
        "context_window": 128000,
    }
    assert provider_models["other/codestral-latest"]["model_ref"] == "codestral"
    assert registry["models"]["codestral-2508"]["context_window"] == 128000
    assert registry["models"]["codestral-2508"]["aliases"] == [
        "codestral-latest",
        "mistral/codestral-2508",
        "mistral/codestral-latest",
    ]
    assert not report["quarantine"]


def test_resolve_admits_provider_scoped_alias_without_exact_record() -> None:
    evidence = [
        _codestral_evidence("codestral", "codestral"),
        _codestral_evidence("mistral/codestral-latest", "codestral"),
    ]

    registry, report = resolve_registry(
        evidence,
        curated={"canonical_aliases": {"mistral/codestral-latest": "codestral-2508"}},
    )

    assert registry["provider_models"]["mistral/codestral-latest"]["model_ref"] == "codestral-2508"
    assert registry["provider_models"]["mistral/codestral-2508"]["provider_model_id"] == "codestral-latest"
    assert "codestral" not in registry["models"]["codestral-2508"]["aliases"]
    assert not report["quarantine"]


def test_resolve_ignores_non_canonical_provider_scoped_alias() -> None:
    evidence = [_codestral_evidence("mistral/codestral-latest", "codestral")]

    assert resolve_canonical_key(evidence[0], {"mistral/codestral-latest": "mistral/codestral-2508"}) == "codestral"


def test_resolve_admits_exact_canonical_record_even_with_different_hint() -> None:
    evidence = [
        SourceEvidence(
            source_name="official",
            source_model_id="grok-4",
            provider_slug="xai",
            canonical_hint="xai/grok-4",
            fields={"display_name": "Grok 4", "owned_by": "xai", "modes": ["chat"]},
            confidence="official",
            evidence_ref="https://docs.x.ai/docs/models",
        )
    ]

    registry, report = resolve_registry(evidence, curated={})

    assert "grok-4" in registry["models"]
    assert registry["models"]["grok-4"]["display_name"] == "Grok 4"
    assert not report["quarantine"]


def test_resolve_admits_exact_canonical_record_without_official_confidence() -> None:
    evidence = [
        SourceEvidence(
            source_name="openrouter",
            source_model_id="grok-4",
            provider_slug="xai",
            canonical_hint="grok-4",
            fields={"display_name": "Grok 4", "modes": ["chat"]},
            confidence="low",
            evidence_ref="openrouter_models.json",
        )
    ]

    registry, report = resolve_registry(evidence, curated={})

    assert "grok-4" in registry["models"]
    assert registry["models"]["grok-4"]["display_name"] == "Grok 4"
    assert not report["quarantine"]


def test_resolve_adds_provider_model_for_exact_canonical_record() -> None:
    evidence = [
        SourceEvidence(
            source_name="litellm",
            source_model_id="chatgpt-4o-latest",
            provider_slug="openai",
            canonical_hint="chatgpt-4o-latest",
            fields={"display_name": "ChatGPT 4o Latest", "modes": ["chat"]},
            confidence="low",
            evidence_ref="litellm_model_prices.json",
        )
    ]

    registry, report = resolve_registry(evidence, curated={})

    assert "chatgpt-4o-latest" in registry["models"]
    assert registry["provider_models"]["openai/chatgpt-4o-latest"] == {
        "enabled": True,
        "model_ref": "chatgpt-4o-latest",
    }
    assert not report["quarantine"]


def test_resolve_quarantines_alias_only_cluster_missing_required_model_fields() -> None:
    evidence = [
        SourceEvidence(
            source_name="official",
            source_model_id="grok-four",
            provider_slug="xai",
            canonical_hint="grok-four",
            fields={"pricing": {"currency": "USD", "input_per_mtok": 4.0, "output_per_mtok": 20.0}},
            confidence="official",
            evidence_ref="https://docs.x.ai/docs/models",
        )
    ]

    registry, report = resolve_registry(
        evidence,
        curated={"canonical_aliases": {"grok-four": "grok-4"}},
    )

    assert "grok-4" not in registry["models"]
    assert report["quarantine"]


def test_resolve_routes_clean_alias_overrides_only_to_provider_models_when_exact_canonical_exists() -> None:
    evidence = [
        SourceEvidence(
            source_name="official",
            source_model_id="grok-4",
            provider_slug="xai",
            canonical_hint="grok-4",
            fields={"display_name": "Grok 4", "owned_by": "xai", "modes": ["chat"]},
            confidence="official",
            evidence_ref="https://docs.x.ai/docs/models",
        ),
        SourceEvidence(
            source_name="official",
            source_model_id="grok-four-release",
            provider_slug="xai",
            canonical_hint="grok-four-release",
            fields={"pricing": {"currency": "USD", "input_per_mtok": 4.0, "output_per_mtok": 20.0}},
            confidence="official",
            evidence_ref="https://docs.x.ai/docs/models",
        ),
    ]

    registry, report = resolve_registry(
        evidence,
        curated={"canonical_aliases": {"grok-four-release": "grok-4"}},
    )

    assert "xai/grok-4" in registry["provider_models"]
    assert "xai/grok-four-release" in registry["provider_models"]
    assert "pricing" not in registry["models"]["grok-4"]
    assert registry["provider_models"]["xai/grok-4"]["pricing"] == {
        "currency": "USD",
        "input_per_mtok": 4.0,
        "output_per_mtok": 20.0,
    }
    assert registry["provider_models"]["xai/grok-4"]["provider_model_id"] == "grok-four-release"
    assert not report["quarantine"]


def test_resolve_routes_deployment_style_aliases_without_separator_to_provider_models() -> None:
    evidence = [
        SourceEvidence(
            source_name="official",
            source_model_id="grok-4",
            provider_slug="xai",
            canonical_hint="grok-4",
            fields={"display_name": "Grok 4", "owned_by": "xai", "modes": ["chat"]},
            confidence="official",
            evidence_ref="https://docs.x.ai/docs/models",
        ),
        SourceEvidence(
            source_name="official",
            source_model_id="grok-4-us-east",
            provider_slug="xai",
            canonical_hint="grok-4-us-east",
            fields={"pricing": {"currency": "USD", "input_per_mtok": 5.0, "output_per_mtok": 25.0}},
            confidence="official",
            evidence_ref="https://docs.x.ai/docs/models",
        ),
    ]

    registry, report = resolve_registry(
        evidence,
        curated={"canonical_aliases": {"grok-4-us-east": "grok-4"}},
    )

    assert "xai/grok-4" in registry["provider_models"]
    assert "xai/grok-4-us-east" in registry["provider_models"]
    assert registry["provider_models"]["xai/grok-4"]["provider_model_id"] == "grok-4-us-east"
    assert registry["provider_models"]["xai/grok-4"]["pricing"] == {
        "currency": "USD",
        "input_per_mtok": 5.0,
        "output_per_mtok": 25.0,
    }
    assert "pricing" not in registry["models"]["grok-4"]
    assert not report["quarantine"]


def test_resolve_omits_provider_model_id_for_multi_alias_provider_cluster() -> None:
    evidence = [
        SourceEvidence(
            source_name="official",
            source_model_id="grok-4",
            provider_slug="xai",
            canonical_hint="grok-4",
            fields={"display_name": "Grok 4", "owned_by": "xai", "modes": ["chat"]},
            confidence="official",
            evidence_ref="https://docs.x.ai/docs/models",
        ),
        SourceEvidence(
            source_name="official",
            source_model_id="grok-four-release",
            provider_slug="xai",
            canonical_hint="grok-four-release",
            fields={"pricing": {"currency": "USD", "input_per_mtok": 4.0, "output_per_mtok": 20.0}},
            confidence="official",
            evidence_ref="https://docs.x.ai/docs/models",
        ),
        SourceEvidence(
            source_name="official",
            source_model_id="grok-four-preview",
            provider_slug="xai",
            canonical_hint="grok-four-preview",
            fields={"context_window": 256000},
            confidence="official",
            evidence_ref="https://docs.x.ai/docs/models",
        ),
    ]

    registry, report = resolve_registry(
        evidence,
        curated={
            "canonical_aliases": {
                "grok-four-release": "grok-4",
                "grok-four-preview": "grok-4",
            }
        },
    )

    assert "xai/grok-4" in registry["provider_models"]
    assert "provider_model_id" not in registry["provider_models"]["xai/grok-4"]
    assert not report["quarantine"]


def test_resolve_collects_aliases_and_exact_provider_keys_without_merging_variants() -> None:
    evidence = [
        SourceEvidence(
            source_name="official",
            source_model_id="gpt-oss-120b",
            provider_slug="fireworks",
            canonical_hint="gpt-oss-120b",
            fields={"display_name": "GPT-OSS 120B", "modes": ["chat"]},
            confidence="official",
            evidence_ref="https://fireworks.ai/pricing",
        ),
        SourceEvidence(
            source_name="openrouter",
            source_model_id="openai/gpt-oss-120b",
            provider_slug="openai",
            canonical_hint="gpt-oss-120b",
            fields={"description": "OpenAI open-weight model"},
            confidence="low",
            evidence_ref="openrouter_models.json",
        ),
        SourceEvidence(
            source_name="litellm",
            source_model_id="groq/openai/gpt-oss-120b",
            provider_slug="groq",
            canonical_hint="gpt-oss-120b",
            fields={"pricing": {"currency": "USD", "input_per_mtok": 0.15, "output_per_mtok": 0.6}},
            confidence="low",
            evidence_ref="litellm_model_prices.json",
        ),
    ]

    registry, report = resolve_registry(evidence, curated={})

    assert registry["models"]["gpt-oss-120b"]["aliases"] == [
        "openai/gpt-oss-120b",
        "fireworks/gpt-oss-120b",
        "groq/openai/gpt-oss-120b",
    ]
    assert "fireworks/gpt-oss-120b" in registry["provider_models"]
    assert registry["provider_models"]["openai/gpt-oss-120b"] == {
        "enabled": True,
        "model_ref": "gpt-oss-120b",
    }
    assert registry["provider_models"]["groq/openai/gpt-oss-120b"] == {
        "enabled": True,
        "model_ref": "gpt-oss-120b",
        "pricing": {"currency": "USD", "input_per_mtok": 0.15, "output_per_mtok": 0.6},
    }
    assert not report["quarantine"]


def test_resolve_admits_clean_provider_prefixed_record_without_curated_alias() -> None:
    evidence = [
        SourceEvidence(
            source_name="openrouter",
            source_model_id="qwen/qwen3-vl-32b-instruct",
            provider_slug="openrouter",
            canonical_hint="qwen3-vl-32b-instruct",
            fields={
                "display_name": "Qwen: Qwen3 VL 32B Instruct",
                "modes": ["chat"],
                "pricing": {"currency": "USD", "input_per_mtok": 0.104, "output_per_mtok": 0.416},
            },
            confidence="low",
            evidence_ref="openrouter_models.json",
        )
    ]

    registry, report = resolve_registry(evidence, curated={})

    assert registry["models"]["qwen3-vl-32b-instruct"]["aliases"] == [
        "qwen/qwen3-vl-32b-instruct",
        "openrouter/qwen/qwen3-vl-32b-instruct",
    ]
    assert registry["provider_models"]["openrouter/qwen/qwen3-vl-32b-instruct"] == {
        "enabled": True,
        "model_ref": "qwen3-vl-32b-instruct",
        "pricing": {"currency": "USD", "input_per_mtok": 0.104, "output_per_mtok": 0.416},
    }
    assert not report["quarantine"]


def test_resolve_admits_openrouter_record_with_stable_nested_id() -> None:
    evidence = [
        SourceEvidence(
            source_name="openrouter",
            source_model_id="qwen/qwen3.5-9b",
            provider_slug="openrouter",
            canonical_hint="qwen3.5-9b",
            fields={
                "display_name": "Qwen: Qwen3.5-9B",
                "modes": ["chat"],
                "modalities": {"input": ["text", "image", "video"], "output": ["text"]},
                "pricing": {"currency": "USD", "input_per_mtok": 0.05, "output_per_mtok": 0.15},
            },
            confidence="low",
            evidence_ref="openrouter_models.json",
        )
    ]

    registry, report = resolve_registry(evidence, curated={})

    assert registry["models"]["qwen3.5-9b"]["aliases"] == [
        "qwen/qwen3.5-9b",
        "openrouter/qwen/qwen3.5-9b",
    ]
    assert registry["provider_models"]["openrouter/qwen/qwen3.5-9b"] == {
        "enabled": True,
        "model_ref": "qwen3.5-9b",
        "pricing": {"currency": "USD", "input_per_mtok": 0.05, "output_per_mtok": 0.15},
    }
    assert not report["quarantine"]


def test_resolve_keeps_openrouter_dated_canonical_slug_as_alias() -> None:
    evidence = [
        SourceEvidence(
            source_name="openrouter",
            source_model_id="z-ai/glm-5.1",
            provider_slug="openrouter",
            canonical_hint="glm-5.1",
            fields={
                "aliases": ["z-ai/glm-5.1-20260406"],
                "display_name": "Z.ai: GLM 5.1",
                "modes": ["chat"],
                "pricing": {
                    "currency": "USD",
                    "input_per_mtok": 1.05,
                    "output_per_mtok": 3.5,
                    "cached_input_per_mtok": 0.525,
                },
            },
            confidence="low",
            evidence_ref="openrouter_models.json",
        )
    ]

    registry, report = resolve_registry(evidence, curated={})

    assert registry["models"]["glm-5.1"]["aliases"] == [
        "z-ai/glm-5.1",
        "z-ai/glm-5.1-20260406",
        "openrouter/z-ai/glm-5.1",
        "openrouter/z-ai/glm-5.1-20260406",
    ]
    assert registry["provider_models"]["openrouter/z-ai/glm-5.1"] == {
        "enabled": True,
        "model_ref": "glm-5.1",
        "pricing": {
            "currency": "USD",
            "input_per_mtok": 1.05,
            "output_per_mtok": 3.5,
            "cached_input_per_mtok": 0.525,
        },
    }
    assert not report["quarantine"]


def test_resolve_admits_openrouter_record_with_free_tier_suffix() -> None:
    evidence = [
        SourceEvidence(
            source_name="openrouter",
            source_model_id="qwen/qwen3-4b:free",
            provider_slug="openrouter",
            canonical_hint="qwen3-4b",
            fields={
                "display_name": "Qwen: Qwen3 4B (free)",
                "modes": ["chat"],
                "modalities": {"input": ["text"], "output": ["text"]},
                "pricing": {"currency": "USD", "input_per_mtok": 0.0, "output_per_mtok": 0.0},
            },
            confidence="low",
            evidence_ref="openrouter_models.json",
        )
    ]

    registry, report = resolve_registry(evidence, curated={})

    assert registry["models"]["qwen3-4b"]["aliases"] == [
        "qwen/qwen3-4b:free",
        "openrouter/qwen/qwen3-4b:free",
    ]
    assert registry["provider_models"]["openrouter/qwen/qwen3-4b:free"] == {
        "enabled": True,
        "model_ref": "qwen3-4b",
        "pricing": {"currency": "USD", "input_per_mtok": 0.0, "output_per_mtok": 0.0},
    }
    assert not report["quarantine"]


def test_resolve_keeps_short_openrouter_alias_id_when_tier_variant_exists() -> None:
    evidence = [
        SourceEvidence(
            source_name="openrouter",
            source_model_id="~moonshotai/kimi-latest",
            provider_slug="openrouter",
            canonical_hint="kimi-latest",
            fields={
                "display_name": "MoonshotAI: Kimi Latest",
                "modes": ["chat"],
                "pricing": {"currency": "USD", "input_per_mtok": 0.192, "output_per_mtok": 15.9},
            },
            confidence="low",
            evidence_ref="openrouter_models.json",
        ),
        SourceEvidence(
            source_name="openrouter",
            source_model_id="~moonshotai/kimi-latest:tee",
            provider_slug="openrouter",
            canonical_hint="kimi-latest",
            fields={
                "display_name": "MoonshotAI: Kimi Latest (TEE)",
                "modes": ["chat"],
                "pricing": {"currency": "USD", "input_per_mtok": 1.85, "output_per_mtok": 9.5},
            },
            confidence="low",
            evidence_ref="openrouter_models.json",
        ),
        SourceEvidence(
            source_name="openrouter",
            source_model_id="prime-intellect/intellect-4",
            provider_slug="openrouter",
            canonical_hint="intellect-4",
            fields={
                "display_name": "Prime Intellect: INTELLECT-4",
                "modes": ["chat"],
                "pricing": {"currency": "USD", "input_per_mtok": 0.1, "output_per_mtok": 0.4},
            },
            confidence="low",
            evidence_ref="openrouter_models.json",
        ),
        SourceEvidence(
            source_name="openrouter",
            source_model_id="prime-intellect/intellect-4:free",
            provider_slug="openrouter",
            canonical_hint="intellect-4",
            fields={
                "display_name": "Prime Intellect: INTELLECT-4 (free)",
                "modes": ["chat"],
                "pricing": {"currency": "USD", "input_per_mtok": 0.0, "output_per_mtok": 0.0},
            },
            confidence="low",
            evidence_ref="openrouter_models.json",
        ),
    ]

    registry, report = resolve_registry(evidence, curated={})

    assert registry["provider_models"]["openrouter/kimi-latest"]["provider_model_id"] == "~moonshotai/kimi-latest"
    assert registry["provider_models"]["openrouter/kimi-latest"]["pricing"]["input_per_mtok"] == 0.192
    assert "provider_model_id" not in registry["provider_models"]["openrouter/~moonshotai/kimi-latest:tee"]
    assert registry["provider_models"]["openrouter/intellect-4"]["provider_model_id"] == "prime-intellect/intellect-4"
    assert registry["provider_models"]["openrouter/intellect-4"]["pricing"]["input_per_mtok"] == 0.1
    assert registry["provider_models"]["openrouter/prime-intellect/intellect-4:free"]["pricing"]["input_per_mtok"] == 0.0
    assert not report["quarantine"]


def test_resolve_keeps_tier_pricing_off_the_canonical_model() -> None:
    def offering(source_model_id: str, pricing: dict) -> SourceEvidence:
        return SourceEvidence(
            source_name="openrouter",
            source_model_id=source_model_id,
            provider_slug="openrouter",
            canonical_hint="qwen3-vl-30b-a3b-instruct",
            fields={"display_name": "Qwen3 VL 30B", "modes": ["chat"], "pricing": {"currency": "USD", **pricing}},
            confidence="low",
            evidence_ref="openrouter_models.json",
        )

    base = {"input_per_mtok": 0.15, "output_per_mtok": 0.6}
    tier = {"input_per_mtok": 0.17, "output_per_mtok": 0.65, "cached_input_per_mtok": 0.085}
    registry, _ = resolve_registry(
        [
            offering("qwen/qwen3-vl-30b-a3b-instruct", base),
            offering("qwen/qwen3-vl-30b-a3b-instruct:tee", tier),
        ],
        curated={},
    )

    assert registry["models"]["qwen3-vl-30b-a3b-instruct"]["pricing"] == {"currency": "USD", **base}
    tier_entry = registry["provider_models"]["openrouter/qwen/qwen3-vl-30b-a3b-instruct:tee"]
    assert tier_entry["pricing"] == {"currency": "USD", **tier}

    tier_only, _ = resolve_registry([offering("qwen/qwen3-vl-30b-a3b-instruct:tee", tier)], curated={})
    assert tier_only["models"]["qwen3-vl-30b-a3b-instruct"]["pricing"] == {"currency": "USD", **tier}


def test_resolve_points_short_alias_at_tier_only_openrouter_offering() -> None:
    evidence = [
        SourceEvidence(
            source_name="openrouter",
            source_model_id="scaledown/toolcall:free",
            provider_slug="openrouter",
            canonical_hint="toolcall",
            fields={
                "display_name": "ScaleDown: ToolCall (free)",
                "modes": ["chat"],
                "pricing": {"currency": "USD", "input_per_mtok": 0.0, "output_per_mtok": 0.0},
            },
            confidence="low",
            evidence_ref="openrouter_models.json",
        )
    ]

    registry, report = resolve_registry(evidence, curated={})

    assert registry["provider_models"]["openrouter/toolcall"]["provider_model_id"] == "scaledown/toolcall:free"
    assert registry["provider_models"]["openrouter/toolcall"]["pricing"]["input_per_mtok"] == 0.0
    assert "provider_model_id" not in registry["provider_models"]["openrouter/scaledown/toolcall:free"]
    assert not report["quarantine"]


def test_resolve_merges_pricing_components_across_authorities() -> None:
    evidence = [
        SourceEvidence(
            source_name="portkey",
            source_model_id="gpt-image-1",
            provider_slug="openai",
            canonical_hint="gpt-image-1",
            fields={
                "display_name": "GPT Image 1",
                "modes": ["image_generation"],
                "pricing": {
                    "currency": "USD",
                    "input_image_per_mtok": 10.0,
                    "output_image_per_mtok": 40.0,
                    "image_generation_prices": [
                        {"quality": "high", "size": "1024x1024", "price": 0.167}
                    ],
                },
            },
            confidence="low",
            evidence_ref="portkey/openai.json",
        ),
        SourceEvidence(
            source_name="litellm",
            source_model_id="gpt-image-1",
            provider_slug="openai",
            canonical_hint="gpt-image-1",
            fields={
                "pricing": {
                    "currency": "USD",
                    "input_per_mtok": 5.0,
                    "output_per_mtok": 10.0,
                }
            },
            confidence="low",
            evidence_ref="litellm_model_prices.json",
        ),
    ]

    registry, _ = resolve_registry(evidence, curated={})

    assert registry["models"]["gpt-image-1"]["pricing"] == {
        "currency": "USD",
        "input_image_per_mtok": 10.0,
        "output_image_per_mtok": 40.0,
        "image_generation_prices": [
            {"quality": "high", "size": "1024x1024", "price": 0.167}
        ],
        "input_per_mtok": 5.0,
        "output_per_mtok": 10.0,
    }


def test_resolve_merges_modes_across_authorities() -> None:
    evidence = [
        SourceEvidence(
            source_name="official",
            source_model_id="gpt-4.1",
            provider_slug="openai",
            canonical_hint="gpt-4.1",
            fields={"display_name": "GPT 4.1", "owned_by": "openai", "modes": ["chat"]},
            confidence="official",
            evidence_ref="https://platform.openai.com/docs/models/gpt-4.1",
        ),
        SourceEvidence(
            source_name="litellm",
            source_model_id="gpt-4.1",
            provider_slug="openai",
            canonical_hint="gpt-4.1",
            fields={"modes": ["chat", "responses"]},
            confidence="low",
            evidence_ref="litellm_model_prices.json",
        ),
    ]

    registry, _ = resolve_registry(evidence, curated={})

    assert registry["models"]["gpt-4.1"]["modes"] == ["chat", "responses"]


def test_resolve_does_not_merge_conflicting_modes_from_lower_authority_sources() -> None:
    evidence = [
        SourceEvidence(
            source_name="official",
            source_model_id="chirp",
            provider_slug="vertex_ai",
            canonical_hint="chirp",
            fields={"display_name": "Chirp", "owned_by": "vertex_ai", "modes": ["audio_transcription"]},
            confidence="official",
            evidence_ref="https://cloud.google.com/speech-to-text/pricing",
        ),
        SourceEvidence(
            source_name="litellm",
            source_model_id="vertex_ai/chirp",
            provider_slug="vertex_ai",
            canonical_hint="chirp",
            fields={"modes": ["audio_speech"]},
            confidence="low",
            evidence_ref="litellm_model_prices.json",
        ),
    ]

    registry, _ = resolve_registry(evidence, curated={})

    assert registry["models"]["chirp"]["modes"] == ["audio_transcription"]


def test_resolve_collapses_separator_variant_to_authoritative_spelling() -> None:
    evidence = [
        SourceEvidence(
            source_name="official",
            source_model_id="claude-opus-4-8",
            provider_slug="anthropic",
            canonical_hint="claude-opus-4-8",
            fields={"display_name": "Claude Opus 4.8", "owned_by": "anthropic", "modes": ["chat"]},
            confidence="official",
            evidence_ref="https://docs.anthropic.com/models",
        ),
        SourceEvidence(
            source_name="litellm",
            source_model_id="claude-opus-4.8",
            provider_slug="anthropic",
            canonical_hint="claude-opus-4.8",
            fields={"modes": ["chat"]},
            confidence="low",
            evidence_ref="litellm_model_prices.json",
        ),
    ]

    registry, report = resolve_registry(evidence, curated={})

    # One canonical model in the official dash spelling; the dotted aggregator
    # spelling is folded in as an alias + provider_model, not a second model.
    assert "claude-opus-4-8" in registry["models"]
    assert "claude-opus-4.8" not in registry["models"]
    assert "claude-opus-4.8" in registry["models"]["claude-opus-4-8"]["aliases"]
    assert registry["provider_models"]["anthropic/claude-opus-4.8"]["model_ref"] == "claude-opus-4-8"
    assert not report["quarantine"]


def test_merge_separator_variants_declines_when_owner_is_not_inferable() -> None:
    # Two punctuation variants of an unknown family must NOT be merged — only the
    # duplicate-like warning should flag them, never an automatic (mis)merge.
    clusters = {
        "mysterynet-1-0": ["a"],
        "mysterynet-1.0": ["b"],
    }

    merged = merge_separator_variant_clusters(clusters)

    assert set(merged) == {"mysterynet-1-0", "mysterynet-1.0"}


OFF_PEAK_WINDOW = {
    "label": "off_peak",
    "utc_ranges": [{"start": "10:00", "end": "01:00"}],
    "pricing": {"input_per_mtok": 0.22, "output_per_mtok": 0.66},
}


def _deepseek_evidence(official_pricing: dict, aggregator_pricing: dict) -> list[SourceEvidence]:
    return [
        SourceEvidence(
            source_name="official",
            source_model_id="deepseek-v4-flash",
            provider_slug="deepseek",
            canonical_hint="deepseek-v4-flash",
            fields={
                "display_name": "DeepSeek V4 Flash",
                "owned_by": "deepseek",
                "modes": ["chat"],
                "pricing": official_pricing,
            },
            confidence="official",
            evidence_ref="https://api-docs.deepseek.com/quick_start/pricing",
        ),
        SourceEvidence(
            source_name="litellm",
            source_model_id="deepseek/deepseek-v4-flash",
            provider_slug="deepseek",
            canonical_hint="deepseek-v4-flash",
            fields={"pricing": aggregator_pricing},
            confidence="low",
            evidence_ref="litellm_model_prices.json",
        ),
    ]


def test_resolve_keeps_time_windows_alongside_their_own_base_prices() -> None:
    evidence = _deepseek_evidence(
        {
            "currency": "USD",
            "input_per_mtok": 0.44,
            "output_per_mtok": 1.32,
            "time_windows": [OFF_PEAK_WINDOW],
        },
        {"currency": "USD", "cache_write_per_mtok": 0.0},
    )

    registry, _ = resolve_registry(evidence, curated={})

    pricing = registry["provider_models"]["deepseek/deepseek-v4-flash"]["pricing"]
    assert pricing["input_per_mtok"] == 0.44
    assert pricing["cache_write_per_mtok"] == 0.0
    assert pricing["time_windows"] == [OFF_PEAK_WINDOW]


def test_resolve_drops_time_windows_when_base_prices_come_from_another_source() -> None:
    # The official record carries the windows but no base rates, so the merged
    # input/output prices come from the aggregator and the discount would not
    # apply to them.
    evidence = _deepseek_evidence(
        {"currency": "USD", "time_windows": [OFF_PEAK_WINDOW]},
        {"currency": "USD", "input_per_mtok": 0.14, "output_per_mtok": 0.28},
    )

    registry, _ = resolve_registry(evidence, curated={})

    pricing = registry["provider_models"]["deepseek/deepseek-v4-flash"]["pricing"]
    assert pricing["input_per_mtok"] == 0.14
    assert "time_windows" not in pricing


def test_resolve_drops_cross_source_max_output_tokens_exceeding_context_window() -> None:
    evidence = [
        SourceEvidence(
            source_name="official",
            source_model_id="qwen3.8-27b",
            provider_slug="coreweave",
            canonical_hint="qwen3.8-27b",
            fields={"display_name": "Qwen3.8 27B", "modes": ["chat"], "context_window": 262000},
            confidence="official",
            evidence_ref="https://www.coreweave.com/forge-pricing/inference-agents",
        ),
        SourceEvidence(
            source_name="openrouter",
            source_model_id="qwen/qwen3.8-27b",
            provider_slug="openrouter",
            canonical_hint="qwen3.8-27b",
            fields={
                "display_name": "Qwen3.8 27B",
                "modes": ["chat"],
                "context_window": 1000000,
                "max_output_tokens": 900000,
            },
            confidence="high",
            evidence_ref="https://openrouter.ai/qwen/qwen3.8-27b",
        ),
    ]

    registry, _ = resolve_registry(evidence, curated={})

    assert registry["models"]["qwen3.8-27b"]["context_window"] == 262000
    assert "max_output_tokens" not in registry["models"]["qwen3.8-27b"]
    assert registry["provider_models"]["openrouter/qwen/qwen3.8-27b"]["max_output_tokens"] == 900000


def test_resolve_keeps_same_source_max_output_tokens_exceeding_context_window() -> None:
    evidence = [
        SourceEvidence(
            source_name="official",
            source_model_id="gemini-2.5-flash-preview-tts",
            provider_slug="gemini",
            canonical_hint="gemini-2.5-flash-preview-tts",
            fields={
                "display_name": "Gemini 2.5 Flash Preview TTS",
                "modes": ["audio_speech"],
                "context_window": 8192,
                "max_output_tokens": 16384,
            },
            confidence="official",
            evidence_ref="https://ai.google.dev/gemini-api/docs/models",
        ),
    ]

    registry, _ = resolve_registry(evidence, curated={})

    assert registry["models"]["gemini-2.5-flash-preview-tts"]["max_output_tokens"] == 16384
