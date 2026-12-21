import json
from pathlib import Path

from pipeline.normalize import (
    KNOWN_MODES,
    PYDANTIC_GENAI_SOURCE_URL,
    NORMALIZER_BY_SOURCE,
    normalize_litellm_entry,
    normalize_llm_prices_rows,
    normalize_openrouter_rows,
    normalize_portkey_files,
    normalize_pydantic_genai_rows,
    normalize_third_party_provider_rows,
    normalize_xai_models_official_rows,
)


def test_normalize_litellm_entry_extracts_provider_and_canonical_hint() -> None:
    entry = {
        "model_name": "xai/grok-4",
        "litellm_provider": "xai",
        "mode": "chat",
        "input_cost_per_token": 0.000003,
        "output_cost_per_token": 0.000015,
    }

    record = normalize_litellm_entry(entry, rejection_policy={})

    assert record.provider_slug == "xai"
    assert record.canonical_hint == "grok-4"
    assert record.source_name == "litellm"


def test_bedrock_display_names_drop_routing_scope_and_vendor() -> None:
    litellm_record = normalize_litellm_entry(
        {
            "model_name": "global.openai.gpt-daybreak-blue-6-sol",
            "litellm_provider": "bedrock_converse",
            "mode": "chat",
        },
        rejection_policy={},
    )
    portkey_records = normalize_portkey_files(
        {"bedrock.json": {"eu.twelvelabs.pegasus-1-2-v1:0": {"pricing_config": {}}}}
    )

    assert litellm_record.fields["display_name"] == "GPT Daybreak Blue 6 Sol"
    assert [record.fields.get("display_name") for record in portkey_records] == ["Twelvelabs Pegasus 1 2 v1"]


def test_bedrock_catalog_display_names_drop_routing_suffix() -> None:
    records = normalize_pydantic_genai_rows(
        [
            {
                "id": "aws",
                "pricing_urls": ["https://example.com/bedrock-pricing"],
                "models": [
                    {
                        "id": "regional.openai.gpt-6.2-sol",
                        "name": "GPT-6.2 Sol (regional)",
                        "mode": "chat",
                        "match": {"or": [{"equals": "gpt-6.2-sol"}]},
                        "prices": {"input_mtok": 2.0, "output_mtok": 10.0},
                    },
                    {
                        "id": "global.openai.gpt-6.2-astra",
                        "name": "GPT-6.2 Astra (global)",
                        "mode": "chat",
                        "prices": {"input_mtok": 8.0, "output_mtok": 40.0},
                    },
                ],
            }
        ],
        allowed_providers=["bedrock"],
        owner_providers=["openai"],
        source_name="pydantic_genai",
        confidence="high",
    )
    names = {record.fields.get("display_name") for record in records}

    assert "GPT-6.2 Sol" in names
    assert "GPT-6.2 Astra" in names
    assert not any(
        isinstance(name, str) and ("(regional)" in name.lower() or "(global)" in name.lower())
        for name in names
    )


def test_normalize_litellm_entry_marks_sample_spec_as_rejected() -> None:
    entry = {
        "model_name": "sample_spec",
        "litellm_provider": "openai",
        "mode": "chat",
    }

    record = normalize_litellm_entry(
        entry,
        rejection_policy={
            "exact_model_ids": ["sample_spec"],
            "prefixes": ["1024-x-1024/"],
        },
    )

    assert record.rejected is True


def test_normalize_litellm_rows_supports_dict_shaped_sources() -> None:
    rows = {
        "xai/grok-4": {
            "litellm_provider": "xai",
            "mode": "chat",
            "input_cost_per_token": 0.000003,
            "output_cost_per_token": 0.000015,
        }
    }

    record = NORMALIZER_BY_SOURCE["litellm"](rows, rejection_policy={})[0]

    assert record.source_model_id == "xai/grok-4"
    assert record.provider_slug == "xai"
    assert record.canonical_hint == "grok-4"
    assert record.fields["modes"] == ["chat"]


def test_normalize_litellm_entry_drops_unknown_source_modes() -> None:
    entry = {
        "model_name": "bedrock/guardrails",
        "litellm_provider": "bedrock",
        "mode": "guardrail",
        "source": "https://aws.amazon.com/bedrock/pricing/",
        "guardrail_cost_per_unit": {
            "contentPolicyUnits": 0.00015,
        },
    }

    record = normalize_litellm_entry(entry, rejection_policy={})

    assert record.source_model_id == "bedrock/guardrails"
    assert "guardrail" not in record.fields.get("modes", [])
    assert "modes" not in record.fields


def test_normalize_litellm_entry_keeps_schema_source_modes() -> None:
    for mode in ("completion", "search", "moderation"):
        record = normalize_litellm_entry(
            {
                "model_name": f"openai/{mode}-model",
                "litellm_provider": "openai",
                "mode": mode,
            },
            rejection_policy={},
        )
        assert record.fields["modes"] == [mode]


def test_known_modes_match_schema_enum() -> None:
    schema = json.loads((Path(__file__).resolve().parents[1] / "schema.json").read_text(encoding="utf-8"))
    assert KNOWN_MODES == set(schema["$defs"]["mode_enum"]["enum"])


def test_normalize_litellm_entry_extracts_richer_fields_and_nested_provider_hints() -> None:
    entry = {
        "model_name": "groq/openai/gpt-oss-120b",
        "litellm_provider": "groq",
        "mode": "chat",
        "max_input_tokens": 131_072,
        "max_output_tokens": 32_766,
        "supported_modalities": ["text", "image", "audio"],
        "supported_output_modalities": ["text"],
        "supports_function_calling": True,
        "supports_reasoning": True,
        "supports_web_search": True,
        "supported_endpoints": ["/v1/chat/completions"],
        "rpm": 1_000,
        "input_cost_per_token": 0.00000015,
        "cache_read_input_token_cost": 0.000000075,
        "output_cost_per_token": 0.0000006,
        "output_cost_per_reasoning_token": 0.0000025,
    }

    record = normalize_litellm_entry(entry, rejection_policy={})

    assert record.provider_slug == "groq"
    assert record.canonical_hint == "gpt-oss-120b"
    assert record.fields["display_name"] == "GPT OSS 120b"
    assert record.fields["context_window"] == 131_072
    assert record.fields["max_output_tokens"] == 32_766
    assert record.fields["modalities"] == {
        "input": ["text", "image", "audio"],
        "output": ["text"],
    }
    assert record.fields["capabilities"] == {
        "function_calling": True,
        "reasoning": True,
        "web_search": True,
    }
    assert record.fields["endpoints"] == ["/v1/chat/completions"]
    assert record.fields["rate_limits"] == {"rpm": 1_000}
    assert record.fields["pricing"] == {
        "currency": "USD",
        "input_per_mtok": 0.15,
        "cached_input_per_mtok": 0.075,
        "output_per_mtok": 0.6,
        "reasoning_output_per_mtok": 2.5,
    }


def test_normalize_litellm_entry_extracts_cache_write_ttl_pricing() -> None:
    entry = {
        "model_name": "claude-opus-5-5",
        "litellm_provider": "anthropic",
        "mode": "chat",
        "input_cost_per_token": 0.000004,
        "output_cost_per_token": 0.00002,
        "cache_creation_input_token_cost": 0.000005,
        "cache_creation_input_token_cost_above_1hr": 0.000008,
    }

    record = normalize_litellm_entry(entry, rejection_policy={})

    assert record.fields["pricing"]["cache_write_per_mtok"] == 5.0
    assert record.fields["pricing"]["cache_write_1h_per_mtok"] == 8.0


def test_normalize_official_partner_model_infers_real_owner_from_model_family() -> None:
    rows = [
        {
            "id": "gemini",
            "pricing_urls": ["https://ai.google.dev/gemini-api/docs/pricing"],
            "models": [
                {
                    "id": "claude-3-5-haiku",
                    "name": "Claude 3.5 Haiku",
                    "match": {"equals": "claude-3-5-haiku"},
                    "prices": {"input_mtok": 0.8, "output_mtok": 4.0},
                }
            ],
        }
    ]

    record = normalize_pydantic_genai_rows(
        rows,
        allowed_providers=["gemini"],
        owner_providers=["gemini"],
        rejection_policy={},
    )[0]

    assert record.fields["owned_by"] == "anthropic"


def test_normalize_litellm_entry_converts_audio_hours_to_integer_seconds() -> None:
    entry = {
        "model_name": "gemini/gemini-flash-latest",
        "litellm_provider": "gemini",
        "mode": "chat",
        "max_audio_length_hours": 8.4,
    }

    record = normalize_litellm_entry(entry, rejection_policy={})

    assert record.fields["max_audio_length_seconds"] == 30240
    assert isinstance(record.fields["max_audio_length_seconds"], int)


def test_normalize_openrouter_rows_normalizes_pricing_and_metadata() -> None:
    rows = [
        {
            "id": "anthropic/claude-sonnet-4.6",
            "canonical_slug": "anthropic/claude-4.6-sonnet-20260217",
            "name": "Anthropic: Claude Sonnet 4.6",
            "pricing": {"prompt": "0.000003", "completion": "0.000015"},
            "top_provider": {
                "context_length": 1_000_000,
                "max_completion_tokens": 128_000,
            },
        }
    ]

    record = normalize_openrouter_rows(
        rows,
        evidence_ref="sources/openrouter/2026-03-23.json",
        rejection_policy={},
    )[0]

    assert record.provider_slug == "openrouter"
    assert record.canonical_hint == "claude-sonnet-4.6"
    assert record.evidence_ref == "sources/openrouter/2026-03-23.json"
    assert record.fields["display_name"] == "Anthropic: Claude Sonnet 4.6"
    assert record.fields["pricing"] == {
        "currency": "USD",
        "input_per_mtok": 3.0,
        "output_per_mtok": 15.0,
    }
    assert record.fields["context_window"] == 1_000_000
    assert record.fields["max_output_tokens"] == 128_000


def test_normalize_openrouter_rows_prefers_stable_raw_id_over_dated_canonical_slug() -> None:
    rows = [
        {
            "id": "qwen/qwen3.5-9b",
            "canonical_slug": "qwen/qwen3.5-9b-20260310",
            "name": "Qwen: Qwen3.5-9B",
            "pricing": {"prompt": "0.00000005", "completion": "0.00000015"},
            "top_provider": {
                "context_length": 256_000,
                "max_completion_tokens": 65_536,
            },
            "architecture": {
                "modality": "text+image+video->text",
                "input_modalities": ["text", "image", "video"],
                "output_modalities": ["text"],
            },
        }
    ]

    record = normalize_openrouter_rows(rows, rejection_policy={})[0]

    assert record.provider_slug == "openrouter"
    assert record.canonical_hint == "qwen3.5-9b"
    assert record.fields["pricing"] == {
        "currency": "USD",
        "input_per_mtok": 0.05,
        "output_per_mtok": 0.15,
    }
    assert record.fields["modalities"] == {
        "input": ["text", "image", "video"],
        "output": ["text"],
    }
    assert record.fields["aliases"] == ["qwen/qwen3.5-9b-20260310"]


def test_normalize_openrouter_rows_keeps_dated_canonical_slug_alias() -> None:
    rows = [
        {
            "id": "z-ai/glm-5.1",
            "canonical_slug": "z-ai/glm-5.1-20260406",
            "name": "Z.ai: GLM 5.1",
            "pricing": {
                "prompt": "0.00000105",
                "completion": "0.0000035",
                "input_cache_read": "0.000000525",
            },
            "top_provider": {
                "context_length": 202_752,
                "max_completion_tokens": 65_535,
            },
        }
    ]

    record = normalize_openrouter_rows(rows, rejection_policy={})[0]

    assert record.canonical_hint == "glm-5.1"
    assert record.fields["aliases"] == ["z-ai/glm-5.1-20260406"]
    assert record.fields["pricing"] == {
        "currency": "USD",
        "input_per_mtok": 1.05,
        "output_per_mtok": 3.5,
        "cached_input_per_mtok": 0.525,
    }


def test_normalize_openrouter_rows_strips_free_tier_suffix_from_canonical_hint() -> None:
    rows = [
        {
            "id": "qwen/qwen3-4b:free",
            "canonical_slug": "qwen/qwen3-4b-04-28",
            "name": "Qwen: Qwen3 4B (free)",
            "pricing": {"prompt": "0", "completion": "0"},
            "top_provider": {
                "context_length": 131_072,
            },
            "architecture": {
                "modality": "text->text",
                "input_modalities": ["text"],
                "output_modalities": ["text"],
            },
        }
    ]

    record = normalize_openrouter_rows(rows, rejection_policy={})[0]

    assert record.canonical_hint == "qwen3-4b"
    assert record.fields["pricing"] == {
        "currency": "USD",
        "input_per_mtok": 0.0,
        "output_per_mtok": 0.0,
    }
    assert "aliases" not in record.fields


def test_normalize_openrouter_rows_strips_tee_tier_suffix_from_canonical_hint() -> None:
    rows = [
        {
            "id": "~moonshotai/kimi-latest:tee",
            "canonical_slug": "~moonshotai/kimi-latest",
            "name": "MoonshotAI: Kimi Latest (TEE)",
            "pricing": {"prompt": "0.00000185", "completion": "0.0000095"},
            "top_provider": {
                "context_length": 1_048_576,
                "max_completion_tokens": 65_535,
            },
            "architecture": {
                "modality": "text->text",
                "input_modalities": ["text"],
                "output_modalities": ["text"],
            },
        }
    ]

    record = normalize_openrouter_rows(rows, rejection_policy={})[0]

    assert record.canonical_hint == "kimi-latest"
    assert "aliases" not in record.fields


def test_normalize_litellm_entry_drops_tier_above_the_input_limit() -> None:
    entry = {
        "model_name": "gpt-5.6-cyber",
        "litellm_provider": "openai",
        "mode": "chat",
        "max_input_tokens": 272_000,
        "input_cost_per_token": 0.0000125,
        "output_cost_per_token": 0.000075,
        "input_cost_per_token_above_272k_tokens": 0.000025,
        "output_cost_per_token_above_272k_tokens": 0.0001125,
    }

    record = normalize_litellm_entry(entry, rejection_policy={})

    assert record.fields["pricing"] == {
        "currency": "USD",
        "input_per_mtok": 12.5,
        "output_per_mtok": 75.0,
    }


def test_normalize_litellm_entry_extracts_image_token_pricing_and_tiers() -> None:
    entry = {
        "model_name": "gemini/gemini-2.5-computer-use-preview-10-2025",
        "litellm_provider": "gemini",
        "mode": "chat",
        "max_input_tokens": 400_000,
        "input_cost_per_token": 0.00000125,
        "output_cost_per_token": 0.00001,
        "input_cost_per_token_above_200k_tokens": 0.0000025,
        "output_cost_per_token_above_200k_tokens": 0.000015,
    }

    record = normalize_litellm_entry(entry, rejection_policy={})

    assert record.fields["pricing"] == {
        "currency": "USD",
        "input_per_mtok": 1.25,
        "output_per_mtok": 10.0,
        "tiers": [
            {
                "up_to_tokens": 200_000,
                "input_per_mtok": 1.25,
                "output_per_mtok": 10.0,
            },
            {
                "up_to_tokens": 400_000,
                "input_per_mtok": 2.5,
                "output_per_mtok": 15.0,
            },
        ],
    }


def test_normalize_pydantic_rows_support_custom_pricing_shapes() -> None:
    rows = [
        {
            "id": "runway",
            "pricing_urls": ["https://docs.dev.runwayml.com/guides/pricing/"],
            "models": [
                {
                    "id": "gen4_image",
                    "name": "Gen-4 Image",
                    "mode": "image_generation",
                    "match": {"equals": "gen4_image"},
                    "prices": {
                        "per_image": 0.05,
                        "image_generation_prices": [
                            {"resolution": "720p", "price": 0.05},
                            {"resolution": "1080p", "price": 0.08},
                        ],
                    },
                }
            ],
        }
    ]

    record = normalize_pydantic_genai_rows(
        rows,
        allowed_providers=["runway"],
        owner_providers=["runway"],
        rejection_policy={},
    )[0]

    assert record.fields["pricing"] == {
        "currency": "USD",
        "per_image": 0.05,
        "image_generation_prices": [
            {"resolution": "720p", "price": 0.05},
            {"resolution": "1080p", "price": 0.08},
        ],
    }


def test_normalize_pydantic_rows_map_genai_prices_v2_units() -> None:
    rows = [
        {
            "id": "openai",
            "pricing_urls": ["https://platform.openai.com/docs/pricing"],
            "models": [
                {
                    "id": "gpt-image-1",
                    "match": {"equals": "gpt-image-1"},
                    "prices": {
                        "input_mtok": 5,
                        "output_mtok": 40,
                        "cache_write_1h_mtok": 10,
                        "input_image_mtok": 10,
                        "output_image_mtok": 40,
                        "cache_image_read_mtok": 2.5,
                        "output_reasoning_mtok": 12,
                    },
                }
            ],
        },
        {
            "id": "mistral",
            "pricing_urls": ["https://mistral.ai/pricing"],
            "models": [
                {
                    "id": "voxtral-mini-2602",
                    "match": {"equals": "voxtral-mini-2602"},
                    "prices": {"audio_hours": 0.18, "input_audio_hours": 0.18},
                }
            ],
        },
    ]

    records = normalize_pydantic_genai_rows(
        rows,
        allowed_providers=["openai", "mistral"],
        owner_providers=["openai", "mistral"],
        rejection_policy={},
    )
    pricing_by_model = {record.source_model_id: record.fields["pricing"] for record in records}

    assert pricing_by_model["gpt-image-1"] == {
        "currency": "USD",
        "input_per_mtok": 5.0,
        "output_per_mtok": 40.0,
        "cache_write_1h_per_mtok": 10.0,
        "input_image_per_mtok": 10.0,
        "output_image_per_mtok": 40.0,
        "cached_input_image_per_mtok": 2.5,
        "reasoning_output_per_mtok": 12.0,
    }
    assert pricing_by_model["voxtral-mini-2602"] == {"currency": "USD", "per_second_input": 0.00005}


def test_normalize_portkey_files_extracts_rich_image_pricing() -> None:
    files = {
        "openai.json": {
            "gpt-image-1": {
                "pricing_config": {
                    "pay_as_you_go": {
                        "request_text_token": {"price": 0.0005},
                        "request_image_token": {"price": 0.001},
                        "response_image_token": {"price": 0.004},
                        "cache_read_text_input_token": {"price": 0.000125},
                        "cache_read_image_input_token": {"price": 0.00025},
                        "image": {
                            "low": {
                                "1024x1024": {"price": 1.1},
                            },
                            "high": {
                                "1024x1024": {"price": 16.7},
                            },
                        },
                    }
                }
            }
        }
    }

    record = normalize_portkey_files(files, rejection_policy={})[0]

    assert record.provider_slug == "openai"
    assert record.fields["pricing"] == {
        "currency": "USD",
        "input_per_mtok": 5.0,
        "cached_input_per_mtok": 1.25,
        "input_image_per_mtok": 10.0,
        "output_image_per_mtok": 40.0,
        "cached_input_image_per_mtok": 2.5,
        "image_generation_prices": [
            {"quality": "low", "size": "1024x1024", "price": 0.011},
            {"quality": "high", "size": "1024x1024", "price": 0.167},
        ],
    }


def test_normalize_portkey_files_extracts_batch_token_pricing() -> None:
    files = {
        "openai.json": {
            "gpt-5": {
                "pricing_config": {
                    "pay_as_you_go": {
                        "request_token": {"price": 0.000125},
                        "response_token": {"price": 0.001},
                    },
                    "batch_config": {
                        "request_token": {"price": 0.0000625},
                        "response_token": {"price": 0.0005},
                        "cache_read_input_token": {"price": 0.00000625},
                    },
                }
            }
        }
    }

    record = normalize_portkey_files(files, rejection_policy={})[0]

    assert record.fields["pricing"] == {
        "currency": "USD",
        "input_per_mtok": 1.25,
        "output_per_mtok": 10.0,
        "batch_input_per_mtok": 0.625,
        "batch_output_per_mtok": 5.0,
    }


def test_normalize_portkey_files_skips_zero_placeholder_fields_when_positive_prices_exist() -> None:
    files = {
        "openai.json": {
            "gpt-5": {
                "pricing_config": {
                    "pay_as_you_go": {
                        "request_token": {"price": 0.000125},
                        "response_token": {"price": 0.001},
                        "cache_write_input_token": {"price": 0},
                    },
                    "batch_config": {
                        "request_token": {"price": 0.0000625},
                        "response_token": {"price": 0},
                    },
                }
            }
        }
    }

    record = normalize_portkey_files(files, rejection_policy={})[0]

    assert record.fields["pricing"] == {
        "currency": "USD",
        "input_per_mtok": 1.25,
        "output_per_mtok": 10.0,
        "batch_input_per_mtok": 0.625,
    }


def test_normalize_portkey_files_skips_zero_token_prices_for_per_image_models() -> None:
    files = {
        "google.json": {
            "imagen-4.0-fast-generate-001": {
                "pricing_config": {
                    "pay_as_you_go": {
                        "request_token": {"price": 0},
                        "response_token": {"price": 0},
                        "image": {
                            "default": {
                                "default": {"price": 2.0},
                            }
                        },
                    }
                }
            }
        }
    }

    record = normalize_portkey_files(files, rejection_policy={})[0]

    assert record.fields["pricing"] == {
        "currency": "USD",
        "per_image": 0.02,
        "image_generation_prices": [
            {"price": 0.02},
        ],
    }


def test_normalize_portkey_files_drops_all_zero_pricing_objects() -> None:
    files = {
        "deepinfra.json": {
            "black-forest-labs/FLUX-1.1-pro": {
                "pricing_config": {
                    "pay_as_you_go": {
                        "request_token": {"price": 0},
                        "response_token": {"price": 0},
                    }
                }
            }
        }
    }

    record = normalize_portkey_files(files, rejection_policy={})[0]

    assert "pricing" not in record.fields


def test_normalize_portkey_files_rejects_an_id_for_one_provider_only() -> None:
    files = {
        "deepinfra.json": {"meta-llama/Meta-Llama-3.3-70B-Instruct": {"pricing_config": {}}},
        "together-ai.json": {"meta-llama/Meta-Llama-3.3-70B-Instruct": {"pricing_config": {}}},
    }

    records = normalize_portkey_files(
        files, rejection_policy={"exact_model_ids": ["deepinfra/meta-llama/Meta-Llama-3.3-70B-Instruct"]}
    )

    assert {record.provider_slug: record.rejected for record in records} == {"deepinfra": True, "together": False}


def test_normalize_portkey_files_maps_vertex_ai_filename_to_curated_provider_slug() -> None:
    files = {
        "vertex-ai.json": {
            "gemini-2.5-pro": {
                "pricing_config": {
                    "pay_as_you_go": {
                        "request_token": {"price": 0.000125},
                    }
                }
            }
        }
    }

    record = normalize_portkey_files(files, rejection_policy={})[0]

    assert record.provider_slug == "vertex_ai"


def test_normalize_litellm_entry_extracts_per_second_and_per_character_pricing() -> None:
    entry = {
        "model_name": "groq/playai-tts",
        "litellm_provider": "groq",
        "mode": "audio_speech",
        "input_cost_per_character": 0.00005,
        "input_cost_per_second": 0.00003,
        "output_cost_per_second": 0.0,
    }

    record = normalize_litellm_entry(entry, rejection_policy={})

    assert record.fields["pricing"] == {
        "currency": "USD",
        "per_character_input": 0.00005,
        "per_second_input": 0.00003,
        "per_second_output": 0.0,
    }


def test_normalize_llm_prices_rows_normalizes_vendor_rows() -> None:
    rows = [
        {
            "id": "claude-3.7-sonnet",
            "vendor": "anthropic",
            "name": "Claude 3.7 Sonnet",
            "input": 3,
            "output": 15,
        }
    ]

    record = normalize_llm_prices_rows(
        rows,
        rejection_policy={},
        evidence_ref="sources/llm-prices/2026-03-23.json",
    )[0]

    assert record.provider_slug == "anthropic"
    assert record.canonical_hint == "claude-3.7-sonnet"
    assert record.evidence_ref == "sources/llm-prices/2026-03-23.json"
    assert record.fields["display_name"] == "Claude 3.7 Sonnet"
    assert record.fields["pricing"] == {
        "currency": "USD",
        "input_per_mtok": 3.0,
        "output_per_mtok": 15.0,
    }


def test_normalize_llm_prices_rows_maps_image_generation_rows_to_image_token_fields() -> None:
    rows = [
        {
            "id": "gpt-image-1",
            "vendor": "openai",
            "name": "gpt-image-1 (image gen)",
            "input": 10,
            "output": 40,
            "input_cached": 1.25,
        }
    ]

    record = normalize_llm_prices_rows(rows, rejection_policy={})[0]

    assert record.fields["pricing"] == {
        "currency": "USD",
        "input_image_per_mtok": 10.0,
        "output_image_per_mtok": 40.0,
        "cached_input_per_mtok": 1.25,
    }


def test_normalize_portkey_files_skips_default_and_converts_cents() -> None:
    files = {
        "anthropic.json": {
            "default": {
                "pricing_config": {
                    "pay_as_you_go": {
                        "request_token": {"price": 0},
                        "response_token": {"price": 0},
                    }
                }
            },
            "claude-2.1": {
                "pricing_config": {
                    "pay_as_you_go": {
                        "request_token": {"price": 0.0008},
                        "response_token": {"price": 0.0024},
                    }
                }
            },
        }
    }

    records = normalize_portkey_files(files, rejection_policy={})

    assert len(records) == 1
    assert records[0].provider_slug == "anthropic"
    assert records[0].canonical_hint == "claude-2.1"
    assert records[0].evidence_ref == "portkey/anthropic.json"
    assert records[0].fields["pricing"] == {
        "currency": "USD",
        "input_per_mtok": 8.0,
        "output_per_mtok": 24.0,
    }


def test_normalize_pydantic_genai_rows_promotes_xai_model_to_exact_canonical_record() -> None:
    rows = [
        {
            "id": "x-ai",
            "pricing_urls": ["https://docs.x.ai/docs/models"],
            "models": [
                {
                    "id": "grok-4-0709",
                    "name": "Grok 4",
                    "description": "Flagship model.",
                    "context_window": 256_000,
                    "match": {
                        "or": [
                            {"equals": "grok-4-0709"},
                            {"equals": "grok-4"},
                            {"equals": "grok-4-latest"},
                        ]
                    },
                    "prices": {
                        "input_mtok": 3,
                        "cache_read_mtok": 0.75,
                        "output_mtok": 15,
                    },
                }
            ],
        }
    ]

    records = normalize_pydantic_genai_rows(
        rows,
        rejection_policy={},
        allowed_providers=["xai"],
    )

    assert [record.source_model_id for record in records] == ["grok-4", "xai/grok-4-0709", "xai/grok-4-latest"]
    assert records[0].source_name == "official"
    assert records[0].provider_slug == "xai"
    assert records[0].canonical_hint == "grok-4"
    assert records[0].evidence_ref == "https://docs.x.ai/docs/models"
    assert records[0].fields == {
        "context_window": 256_000,
        "description": "Flagship model.",
        "display_name": "Grok 4",
        "modes": ["chat"],
        "owned_by": "xai",
        "pricing": {
            "currency": "USD",
            "input_per_mtok": 3.0,
            "cached_input_per_mtok": 0.75,
            "output_per_mtok": 15.0,
        },
        "source_url": "https://docs.x.ai/docs/models",
    }
    assert records[1].canonical_hint == "grok-4"
    assert records[2].canonical_hint == "grok-4"


def test_normalize_pydantic_genai_rows_supports_google_official_models() -> None:
    rows = [
        {
            "id": "google",
            "pricing_urls": ["https://ai.google.dev/pricing"],
            "models": [
                {
                    "id": "gemini-embedding-001",
                    "match": {"equals": "gemini-embedding-001"},
                    "prices": {"input_mtok": 0.15},
                },
                {
                    "id": "gemini-2.5-flash",
                    "name": "Gemini 2.5 Flash",
                    "match": {
                        "or": [
                            {"equals": "gemini-2.5-flash"},
                            {"equals": "gemini-2.5-flash-latest"},
                        ]
                    },
                    "prices": {"input_mtok": 0.3, "output_mtok": 2.5},
                },
            ],
        }
    ]

    records = normalize_pydantic_genai_rows(
        rows,
        rejection_policy={},
        allowed_providers=["gemini"],
        owner_providers=["gemini"],
    )

    by_id = {record.source_model_id: record for record in records}
    assert by_id["gemini-embedding-001"].fields == {
        "display_name": "Gemini Embedding 001",
        "modes": ["embedding"],
        "owned_by": "gemini",
        "pricing": {
            "currency": "USD",
            "input_per_mtok": 0.15,
        },
        "source_url": "https://ai.google.dev/pricing",
    }
    assert by_id["gemini-2.5-flash"].fields["display_name"] == "Gemini 2.5 Flash"
    assert by_id["gemini/gemini-2.5-flash-latest"].canonical_hint == "gemini-2.5-flash"


def test_normalize_pydantic_genai_keeps_distinct_version_ids_out_of_parent_rows() -> None:
    rows = [
        {
            "id": "openai",
            "pricing_urls": ["https://developers.openai.com/api/docs/pricing"],
            "models": [
                {
                    "id": "gpt-realtime-2",
                    "name": "GPT-Realtime-2",
                    "description": "Parent realtime model",
                    "context_window": 128000,
                    "match": {
                        "or": [
                            {"equals": "gpt-realtime-2"},
                            {"equals": "gpt-realtime-2.1"},
                            {"equals": "gpt-realtime-2-2026-01-01"},
                        ]
                    },
                    "prices": {"input_mtok": 4, "output_mtok": 24},
                },
                {
                    "id": "gpt-realtime-mini",
                    "match": {
                        "or": [
                            {"equals": "gpt-realtime-mini"},
                            {"equals": "gpt-realtime-2.1-mini"},
                            {"equals": "gpt-realtime-mini-2025-12-15"},
                        ]
                    },
                    "prices": {"input_mtok": 0.6, "output_mtok": 2.4},
                },
            ],
        }
    ]

    records = normalize_pydantic_genai_rows(
        rows,
        rejection_policy={},
        allowed_providers=["openai"],
        owner_providers=["openai"],
    )
    by_id = {record.source_model_id: record for record in records}

    assert by_id["openai/gpt-realtime-2.1"].canonical_hint == "gpt-realtime-2.1"
    assert "display_name" not in by_id["openai/gpt-realtime-2.1"].fields
    assert "description" not in by_id["openai/gpt-realtime-2.1"].fields
    assert "context_window" not in by_id["openai/gpt-realtime-2.1"].fields
    assert by_id["openai/gpt-realtime-2.1"].fields["pricing"]["input_per_mtok"] == 4
    assert by_id["openai/gpt-realtime-2-2026-01-01"].fields["display_name"] == "GPT-Realtime-2"
    assert by_id["openai/gpt-realtime-2-2026-01-01"].fields["context_window"] == 128000
    assert by_id["openai/gpt-realtime-2-2026-01-01"].canonical_hint == "gpt-realtime-2"
    assert by_id["openai/gpt-realtime-2.1-mini"].canonical_hint == "gpt-realtime-2.1-mini"
    assert by_id["openai/gpt-realtime-mini-2025-12-15"].canonical_hint == "gpt-realtime-mini"

    folded = [
        {
            "id": "openai",
            "models": [
                {
                    "id": "o4-mini",
                    "name": "o4-mini",
                    "context_window": 200000,
                    "match": {"or": [{"equals": "o4-mini"}, {"equals": "o4-mini-high"}]},
                    "prices": {"input_mtok": 1.1, "output_mtok": 4.4},
                },
                {
                    "id": "command-r",
                    "name": "Command R",
                    "description": "Command R parent",
                    "context_window": 128000,
                    "match": {"or": [{"equals": "command-r"}, {"equals": "command-r-03-2024"}]},
                    "prices": {"input_mtok": 0.15, "output_mtok": 0.6},
                },
                {
                    "id": "claude-opus-4-0",
                    "name": "Claude Opus 4",
                    "match": {"or": [{"equals": "claude-opus-4"}, {"equals": "claude-opus-4-0"}]},
                    "prices": {"input_mtok": 15, "output_mtok": 75},
                },
            ],
        }
    ]
    folded_records = normalize_pydantic_genai_rows(
        folded,
        rejection_policy={},
        allowed_providers=["openai"],
        owner_providers=["openai"],
    )
    folded_by_id = {record.source_model_id: record for record in folded_records}
    assert folded_by_id["openai/o4-mini-high"].canonical_hint == "o4-mini"
    assert folded_by_id["openai/command-r-03-2024"].canonical_hint == "command-r"
    assert folded_by_id["openai/command-r-03-2024"].fields["display_name"] == "Command R"
    assert folded_by_id["openai/command-r-03-2024"].fields["context_window"] == 128000
    assert folded_by_id["openai/claude-opus-4-0"].canonical_hint == "claude-opus-4"


def test_normalize_pydantic_genai_rows_files_partner_models_in_a_google_block_under_vertex() -> None:
    rows = [
        {
            "id": "google",
            "pricing_urls": [
                "https://ai.google.dev/gemini-api/docs/pricing",
                "https://cloud.google.com/vertex-ai/generative-ai/pricing",
            ],
            "models": [
                {"id": "gemini-4-neon", "match": {"equals": "gemini-4-neon"}, "prices": {"input_mtok": 1.0}},
                {"id": "genie-4", "match": {"equals": "genie-4"}, "prices": {"input_mtok": 1.0}},
                {
                    "id": "xai/grok-4.20-reasoning",
                    "match": {"or": [{"equals": "grok-4.20-reasoning"}, {"equals": "xai/grok-4.20-reasoning"}]},
                    "prices": {"input_mtok": 2.0, "output_mtok": 6.0},
                },
                {"id": "claude-opus-5", "match": {"equals": "claude-opus-5"}, "prices": {"input_mtok": 5.0}},
                {"id": "genius-1", "match": {"equals": "genius-1"}, "prices": {"input_mtok": 1.0}},
            ],
        }
    ]

    records = normalize_pydantic_genai_rows(
        rows, rejection_policy={}, allowed_providers=["gemini", "vertex_ai"], owner_providers=["gemini"]
    )

    providers = {record.source_model_id: record.provider_slug for record in records}
    assert providers["gemini-4-neon"] == "gemini"
    assert providers["genie-4"] == "gemini"
    assert providers["claude-opus-5"] == "vertex_ai"
    assert providers["genius-1"] == "vertex_ai"
    assert providers["vertex_ai/xai/grok-4.20-reasoning"] == "vertex_ai"
    by_id = {record.source_model_id: record for record in records}
    assert by_id["claude-opus-5"].fields["source_url"] == "https://cloud.google.com/vertex-ai/generative-ai/pricing"
    assert by_id["claude-opus-5"].fields["owned_by"] == "anthropic"

    gemini_only = normalize_pydantic_genai_rows(rows, rejection_policy={}, allowed_providers=["gemini"])
    assert {record.provider_slug for record in gemini_only} == {"gemini"}

    scoped = normalize_pydantic_genai_rows(
        rows, rejection_policy={"exact_model_ids": ["vertex_ai/claude-opus-5", "vertex_ai/grok-4.20-reasoning"]}
    )
    assert sorted(record.source_model_id for record in scoped if record.rejected) == [
        "claude-opus-5",
        "grok-4.20-reasoning",
    ]

    rows[0]["pricing_urls"] = ["https://ai.google.dev/gemini-api/docs/pricing"]
    without_vertex_page = normalize_pydantic_genai_rows(rows, rejection_policy={}, evidence_ref="snapshot.json")
    partner = next(record for record in without_vertex_page if record.source_model_id == "claude-opus-5")
    assert partner.evidence_ref == "snapshot.json"


def test_normalize_pydantic_genai_rows_does_not_name_a_row_after_a_rejected_id() -> None:
    rows = [
        {
            "id": "azure",
            "models": [
                {
                    "id": "ada",
                    "match": {"or": [{"equals": "ada"}, {"equals": "text-embedding-ada-002"}]},
                    "prices": {"input_mtok": 0.1},
                }
            ],
        }
    ]

    records = normalize_pydantic_genai_rows(rows, rejection_policy={"exact_model_ids": ["azure/ada"]})

    assert {record.source_model_id: (record.canonical_hint, record.rejected) for record in records} == {
        "text-embedding-ada-002": ("text-embedding-ada-002", False),
        "azure/ada": ("text-embedding-ada-002", True),
    }


def test_normalize_pydantic_genai_rows_enriches_openai_gpt_models_with_responses_mode() -> None:
    rows = [
        {
            "id": "openai",
            "pricing_urls": ["https://platform.openai.com/docs/models/gpt-4o"],
            "models": [
                {
                    "id": "gpt-4o",
                    "name": "gpt 4o",
                    "match": {"equals": "gpt-4o"},
                    "prices": {"input_mtok": 2.5, "output_mtok": 10},
                }
            ],
        }
    ]

    records = normalize_pydantic_genai_rows(
        rows,
        rejection_policy={},
        allowed_providers=["openai"],
        owner_providers=["openai"],
    )

    assert records[0].source_model_id == "gpt-4o"
    assert records[0].fields["modes"] == ["chat", "responses"]


def test_normalize_xai_models_official_rows_adds_new_xai_models_and_modalities() -> None:
    payload = {
        "source_url": "https://docs.x.ai/developers/models?cluster=us-east-1",
        "language_models": [
            {
                "name": "grok-4.20-0309-reasoning",
                "aliases": ["grok-4.20", "grok-4.20-beta"],
                "maxPromptLength": 2_000_000,
                "promptTextTokenPrice": "$n20000",
                "cachedPromptTokenPrice": "$n2000",
                "completionTextTokenPrice": "$n60000",
                "longContextThreshold": "$n200000",
                "promptTextTokenPriceLongContext": "$n40000",
                "completionTokenPriceLongContext": "$n120000",
            }
        ],
        "image_generation_models": [
            {
                "name": "grok-imagine-image",
                "aliases": ["grok-imagine-image-2026-03-02"],
                "imagePrice": "$n200000000",
                "pricePerInputImage": "$n20000000",
            }
        ],
        "video_generation_models": [
            {
                "name": "grok-imagine-video",
                "aliases": [],
                "resolutionPricing": [
                    {"pricePerSecond": "$n500000000"},
                    {"pricePerSecond": "$n700000000"},
                ],
                "pricePerInputImage": "$n20000000",
                "pricePerInputVideoSecond": "$n100000000",
            }
        ],
    }

    records = normalize_xai_models_official_rows(payload, rejection_policy={})

    by_id = {record.source_model_id: record for record in records}
    assert by_id["grok-4.20"].fields == {
        "context_window": 2_000_000,
        "display_name": "Grok 4.20",
        "modes": ["chat"],
        "owned_by": "xai",
        "pricing": {
            "cached_input_per_mtok": 0.2,
            "currency": "USD",
            "input_per_mtok": 2.0,
            "output_per_mtok": 6.0,
            "tiers": [
                {
                    "up_to_tokens": 200000,
                    "input_per_mtok": 2.0,
                    "output_per_mtok": 6.0,
                },
                {
                    "up_to_tokens": 2000000,
                    "input_per_mtok": 4.0,
                    "output_per_mtok": 12.0,
                },
            ],
        },
        "source_url": "https://docs.x.ai/developers/models?cluster=us-east-1",
    }
    assert by_id["xai/grok-4.20-0309-reasoning"].canonical_hint == "grok-4.20"
    assert by_id["grok-imagine-image"].fields["modes"] == ["image_generation"]
    assert by_id["grok-imagine-image"].fields["modalities"] == {
        "input": ["text", "image"],
        "output": ["image"],
    }
    # xAI ticks are $1e-10: imagePrice 200000000 is the published $0.02/image.
    assert by_id["grok-imagine-image"].fields["pricing"] == {
        "currency": "USD",
        "input_per_image": 0.002,
        "per_image": 0.02,
    }
    assert by_id["grok-imagine-video"].fields["modes"] == ["video_generation"]
    assert by_id["grok-imagine-video"].fields["modalities"] == {
        "input": ["text", "image", "video"],
        "output": ["video"],
    }
    assert by_id["grok-imagine-video"].fields["pricing"] == {
        "currency": "USD",
        "input_per_image": 0.002,
        "per_second_input": 0.01,
        "per_second_output": 0.05,
    }


def test_normalizer_registry_covers_current_source_set() -> None:
    assert set(NORMALIZER_BY_SOURCE) == {
        "litellm",
        "xai_models_official",
        "deepseek_official",
        "runway_official",
        "google_speech_official",
        "xiaomi_official",
        "meta_official",
        "opencode_zen_official",
        "ollama_cloud_official",
        "pydantic_genai",
        "openrouter",
        "llm_prices",
        "portkey",
    }


def test_normalize_third_party_provider_rows_emits_only_provider_prefixed_records() -> None:
    rows = [
        {
            "id": "opencode_zen",
            "pricing_urls": ["https://opencode.ai/docs/zen"],
            "models": [
                {
                    "id": "claude-opus-4-7",
                    "name": "Claude Opus 4.7",
                    "mode": "chat",
                    "prices": {
                        "input_mtok": 5.0,
                        "output_mtok": 25.0,
                        "cache_read_mtok": 0.5,
                        "cache_write_mtok": 6.25,
                    },
                },
            ],
        }
    ]

    records = normalize_third_party_provider_rows(rows, rejection_policy={})

    assert len(records) == 1
    record = records[0]
    assert record.provider_slug == "opencode_zen"
    assert record.source_model_id == "opencode_zen/claude-opus-4-7"
    assert record.canonical_hint == "claude-opus-4-7"
    assert record.source_name == "official"
    assert record.confidence == "official"
    assert record.source_url == "https://opencode.ai/docs/zen"
    assert record.fields["pricing"]["input_per_mtok"] == 5.0
    assert record.fields["pricing"]["output_per_mtok"] == 25.0


def test_normalize_third_party_provider_rows_handles_models_without_prices() -> None:
    rows = [
        {
            "id": "ollama_cloud",
            "pricing_urls": ["https://ollama.com/pricing"],
            "models": [
                {"id": "kimi-k2.6", "name": "Kimi K2.6", "mode": "chat"},
            ],
        }
    ]

    records = normalize_third_party_provider_rows(rows, rejection_policy={})

    assert len(records) == 1
    record = records[0]
    assert record.provider_slug == "ollama_cloud"
    assert record.source_model_id == "ollama_cloud/kimi-k2.6"
    assert record.canonical_hint == "kimi-k2.6"
    assert "pricing" not in record.fields


def test_normalize_official_rows_maps_pricing_time_windows() -> None:
    rows = [
        {
            "id": "deepseek",
            "pricing_urls": ["https://api-docs.deepseek.com/quick_start/pricing"],
            "models": [
                {
                    "id": "deepseek-v4-flash",
                    "name": "DeepSeek V4 Flash",
                    "match": {"equals": "deepseek-v4-flash"},
                    "prices": {
                        "input_mtok": 0.44,
                        "cache_read_mtok": 0.014,
                        "output_mtok": 1.32,
                        "time_windows": [
                            {
                                "label": "off_peak",
                                "utc_ranges": [
                                    {"start": "04:00", "end": "06:00"},
                                    {"start": "10:00", "end": "01:00"},
                                ],
                                "prices": {
                                    "input_mtok": 0.22,
                                    "cache_read_mtok": 0.007,
                                    "output_mtok": 0.66,
                                },
                            }
                        ],
                    },
                }
            ],
        }
    ]

    record = normalize_pydantic_genai_rows(
        rows,
        allowed_providers=["deepseek"],
        owner_providers=["deepseek"],
        rejection_policy={},
    )[0]

    assert record.fields["pricing"]["input_per_mtok"] == 0.44
    assert record.fields["pricing"]["time_windows"] == [
        {
            "label": "off_peak",
            "utc_ranges": [
                {"start": "04:00", "end": "06:00"},
                {"start": "10:00", "end": "01:00"},
            ],
            "pricing": {
                "input_per_mtok": 0.22,
                "output_per_mtok": 0.66,
                "cached_input_per_mtok": 0.007,
            },
        }
    ]


def _normalized_time_window_ranges(utc_ranges: list[dict[str, object]]) -> list[dict[str, object]] | None:
    rows = [
        {
            "id": "deepseek",
            "pricing_urls": ["https://api-docs.deepseek.com/quick_start/pricing"],
            "models": [
                {
                    "id": "deepseek-v4-flash",
                    "name": "DeepSeek V4 Flash",
                    "match": {"equals": "deepseek-v4-flash"},
                    "prices": {
                        "input_mtok": 0.44,
                        "output_mtok": 1.32,
                        "time_windows": [
                            {
                                "label": "off_peak",
                                "utc_ranges": utc_ranges,
                                "prices": {"input_mtok": 0.22, "output_mtok": 0.66},
                            }
                        ],
                    },
                }
            ],
        }
    ]
    record = normalize_pydantic_genai_rows(
        rows,
        allowed_providers=["deepseek"],
        owner_providers=["deepseek"],
        rejection_policy={},
    )[0]
    windows = record.fields["pricing"].get("time_windows")
    return windows[0]["utc_ranges"] if windows else None


def test_normalize_official_rows_keeps_time_window_range_days() -> None:
    utc_ranges = [
        {"days": ["mon", "tue", "wed", "thu", "fri"], "start": "10:00", "end": "24:00"},
        {"days": ["sat", "sun"], "start": "00:00", "end": "24:00"},
    ]

    assert _normalized_time_window_ranges(utc_ranges) == utc_ranges


def test_normalize_official_rows_drops_time_window_range_with_unusable_days() -> None:
    # Publishing the range without its day restriction would apply the
    # discount every day, so it is dropped instead.
    assert _normalized_time_window_ranges(
        [
            {"days": [], "start": "00:00", "end": "24:00"},
            {"days": "sat", "start": "00:00", "end": "24:00"},
            {"start": "04:00", "end": "06:00"},
        ]
    ) == [{"start": "04:00", "end": "06:00"}]


def test_normalize_official_rows_drops_time_window_without_usable_rates() -> None:
    rows = [
        {
            "id": "deepseek",
            "pricing_urls": ["https://api-docs.deepseek.com/quick_start/pricing"],
            "models": [
                {
                    "id": "deepseek-v4-flash",
                    "name": "DeepSeek V4 Flash",
                    "match": {"equals": "deepseek-v4-flash"},
                    "prices": {
                        "input_mtok": 0.44,
                        "output_mtok": 1.32,
                        "time_windows": [
                            {"label": "off_peak", "utc_ranges": [], "prices": {}},
                        ],
                    },
                }
            ],
        }
    ]

    record = normalize_pydantic_genai_rows(
        rows,
        allowed_providers=["deepseek"],
        owner_providers=["deepseek"],
        rejection_policy={},
    )[0]

    assert "time_windows" not in record.fields["pricing"]


def test_normalize_pydantic_genai_rows_can_carry_an_aggregator_label() -> None:
    """The catalog normalizer is shared, so the source label must be caller-set.

    The ``*_official`` scrapers keep the default ``"official"`` authority; the
    third-party ``pydantic_genai`` payload must be able to say it is not
    provider-published, or a stale row in it outranks every other source.
    """
    rows = [
        {
            "id": "openai",
            "pricing_urls": ["https://developers.openai.com/api/docs/pricing"],
            "models": [
                {
                    "id": "gpt-5.6-luna",
                    "name": "GPT-5.6 Luna",
                    "match": {"or": [{"equals": "gpt-5.6-luna"}]},
                    "prices": {"input_mtok": 1, "output_mtok": 6},
                }
            ],
        }
    ]

    default_record = normalize_pydantic_genai_rows(
        rows,
        rejection_policy={},
        allowed_providers=["openai"],
    )[0]
    assert (default_record.source_name, default_record.confidence) == ("official", "official")

    aggregator_record = normalize_pydantic_genai_rows(
        rows,
        rejection_policy={},
        allowed_providers=["openai"],
        source_name="pydantic_genai",
        confidence="high",
    )[0]
    assert (aggregator_record.source_name, aggregator_record.confidence) == ("pydantic_genai", "high")
    # Still the same pricing payload -- only its authority changed.
    assert aggregator_record.fields["pricing"]["input_per_mtok"] == 1.0

    # Without a provenance_url the record claims the provider page the payload
    # cites, which is what mis-attributed prices to docs we never fetch.
    assert aggregator_record.source_url == "https://developers.openai.com/api/docs/pricing"

    attributed_record = normalize_pydantic_genai_rows(
        rows,
        rejection_policy={},
        allowed_providers=["openai"],
        source_name="pydantic_genai",
        confidence="high",
        provenance_url=PYDANTIC_GENAI_SOURCE_URL,
    )[0]
    assert attributed_record.source_url == PYDANTIC_GENAI_SOURCE_URL
