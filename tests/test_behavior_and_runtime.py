import json
from pathlib import Path

from pipeline.behavior import (
    apply_family_and_behavior_rules,
    infer_family,
    infer_model_behavior,
    reconcile_behavior_after_overrides,
)
from pipeline.consistency import apply_consistency_rules
from pipeline.curated_catalogs import _clean_modalities
from pipeline.normalize import infer_owned_by
from pipeline.overrides import apply_overrides
from pipeline.render import render_runtime_registry
from scripts.validate import validate


def test_infer_family_separates_distinct_lines_under_same_vendor() -> None:
    assert infer_family("claude-opus-5-5") == "claude"
    assert infer_family("gpt-5.6-luna") == "gpt"
    assert infer_family("o4-mini") == "o-series"
    assert infer_family("gpt-oss-120b") == "gpt-oss"
    assert infer_family("gemini-4-hydrogen") == "gemini"
    assert infer_family("gemma-4-27b") == "gemma"
    assert infer_family("qwen3.8-27b") == "qwen"
    assert infer_family("deepseek-r1-distill-qwen-32b") == "qwen"
    assert infer_family("kimi-code-k3.1-pro") == "kimi"
    assert infer_family("glm-5.3-flash") == "glm"


def test_infer_model_behavior_distinguishes_thinking_modes_and_efforts() -> None:
    # On-demand Claude 4.6: rejects xhigh, exclusive temp/top_p
    c46 = infer_model_behavior("claude-opus-4-6", {"modes": ["chat"]})
    assert c46 is not None
    assert c46["thinking_mode"] == "on_demand"
    assert c46["thinking_style"] == "adaptive"
    assert c46["reasoning_efforts"] == ["low", "medium", "high", "max"]
    assert c46["sampling"] == "exclusive_temp_top_p"
    assert c46["prompt_cache_min_tokens"] == 4096

    # Default-on Claude 5.0 vs always-on Claude 5.5
    c50 = infer_model_behavior("claude-opus-5", {"modes": ["chat"]})
    assert c50 is not None
    assert c50["thinking_mode"] == "default_on"
    assert c50["sampling"] == "none"

    c55 = infer_model_behavior("claude-opus-5-5", {"modes": ["chat"]})
    assert c55 is not None
    assert c55["thinking_mode"] == "always_on"
    assert c55["forced_tool_choice"] is False

    # Gemini 2.5 Pro is always_on (min budget 128), while 2.5 Flash is default_on
    g25p = infer_model_behavior("gemini-2.5-pro", {"modes": ["chat"]})
    g25f = infer_model_behavior("gemini-2.5-flash", {"modes": ["chat"]})
    g20f = infer_model_behavior("gemini-2.0-flash", {"modes": ["chat"]})
    assert g25p is not None and g25p["thinking_mode"] == "always_on" and g25p["min_thinking_budget"] == 128
    assert g25f is not None and g25f["thinking_mode"] == "default_on"
    assert g20f is not None and g20f["thinking_mode"] == "unsupported"

    # OpenAI GPT-5.6 (both dotted and hyphenated canonical keys) vs dated GPT-5.0 vs GPT-6.1 vs GPT-4o
    g56 = infer_model_behavior("gpt-5.6-luna", {"modes": ["chat", "responses"]})
    g56_hyphen = infer_model_behavior("gpt-5-6", {"modes": ["chat", "responses"]})
    g50_dated = infer_model_behavior("gpt-5-2025-08-07", {"modes": ["chat", "responses"]})
    g61 = infer_model_behavior("gpt-6.1-sol", {"modes": ["chat", "responses"]})
    g4o = infer_model_behavior("gpt-4o", {"modes": ["chat", "responses"]})
    assert g56 is not None and g56["thinking_mode"] == "default_on" and g56["explicit_prompt_cache"] is True
    assert g56["chat_tools_require_no_reasoning"] is True
    assert g56_hyphen == g56
    assert g50_dated is not None and g50_dated["thinking_mode"] == "always_on"
    assert g61 is not None and g61["thinking_mode"] == "always_on" and "none" not in g61["reasoning_efforts"]
    assert g4o is not None and g4o["thinking_mode"] == "unsupported"

    # Floating Claude -latest aliases resolve to current adaptive models, not legacy budget
    cfable = infer_model_behavior("claude-fable-latest", {"modes": ["chat"], "capabilities": {"reasoning": True}})
    copus = infer_model_behavior("claude-opus-latest", {"modes": ["chat"], "capabilities": {"reasoning": True}})
    cunknown = infer_model_behavior("claude-mystery-latest", {"modes": ["chat"], "capabilities": {"reasoning": True}})
    assert cfable is not None and cfable["thinking_style"] == "adaptive" and cfable["thinking_mode"] == "always_on"
    assert copus is not None and copus["thinking_style"] == "adaptive" and copus["sampling"] == "none"
    assert cunknown is not None and "thinking_style" not in cunknown

    # Host version spelling glm-5p3, Qwen non-thinking & accepted efforts, R1-distill, and positive reasoning
    glm5p3 = infer_model_behavior("glm-5p3-fast", {"modes": ["chat"], "capabilities": {"reasoning": True}})
    assert glm5p3 is not None and glm5p3["thinking_mode"] == "always_on" and glm5p3["reasoning_efforts"] == ["low", "high", "max"]

    q32 = infer_model_behavior("qwen3-32b", {"modes": ["chat"]})
    assert q32 is not None and q32["reasoning_efforts"] == ["none", "default"] and "default_reasoning_effort" not in q32
    qcoder = infer_model_behavior("qwen3-coder", {"modes": ["chat"]})
    assert qcoder is not None and qcoder["thinking_mode"] == "unsupported"
    r1q = infer_model_behavior("deepseek-r1-distill-qwen-32b", {"modes": ["chat"]})
    assert r1q is not None and r1q["thinking_mode"] == "default_on"
    gemma_reas = infer_model_behavior("gemma-4-31b-it", {"modes": ["chat"], "capabilities": {"reasoning": True}})
    assert gemma_reas is not None and "thinking_mode" not in gemma_reas

    # Google text-embedding-004/005 are not assigned OpenAI ownership
    assert infer_owned_by("text-embedding-3-small", None) == "openai"
    assert infer_owned_by("text-embedding-004", None) is None


def test_apply_family_and_behavior_adds_provider_overrides_and_validates(tmp_path: Path) -> None:
    registry = {
        "version": 1,
        "updated_at": "2026-12-31T00:00:00Z",
        "providers": {
            "anthropic": {"display_name": "Anthropic"},
            "bedrock": {"display_name": "AWS Bedrock"},
            "groq": {"display_name": "Groq"},
        },
        "models": {
            "claude-sonnet-4-5": {
                "display_name": "Claude Sonnet 4.5",
                "modes": ["chat"],
                "context_window": 200000,
                "pricing": {"currency": "USD", "input_per_mtok": 3.0, "output_per_mtok": 15.0},
                "source_url": "https://docs.anthropic.com/models",
                "aliases": ["anthropic/claude-sonnet-4-5", "claude-sonnet-4-5-latest"],
            },
            "qwen3.8-27b": {
                "display_name": "Qwen 3.8 27B",
                "modes": ["chat"],
            },
        },
        "provider_models": {
            "anthropic/claude-sonnet-4-5": {
                "model_ref": "claude-sonnet-4-5",
                "enabled": True,
                "context_window": 200000,
                "pricing": {"currency": "USD", "input_per_mtok": 3.0, "output_per_mtok": 15.0},
                "pricing_source_url": "https://docs.anthropic.com/models",
                "source_urls": ["https://docs.anthropic.com/models"],
            },
            "bedrock/anthropic.claude-sonnet-4-5-v1:0": {
                "model_ref": "claude-sonnet-4-5",
                "enabled": True,
                "context_window": 200000,
            },
            "groq/qwen/qwen3.8-27b": {
                "model_ref": "qwen3.8-27b",
                "enabled": True,
            },
        },
    }

    apply_family_and_behavior_rules(registry)

    assert registry["models"]["claude-sonnet-4-5"]["family"] == "claude"
    assert registry["models"]["claude-sonnet-4-5"]["owned_by"] == "anthropic"
    assert registry["models"]["claude-sonnet-4-5"]["behavior"]["prompt_cache_min_tokens"] == 1024
    assert registry["provider_models"]["bedrock/anthropic.claude-sonnet-4-5-v1:0"]["behavior"] == {
        "prompt_cache_min_tokens": 4096
    }
    assert registry["provider_models"]["groq/qwen/qwen3.8-27b"]["behavior"] == {
        "max_stop_sequences": 4,
        "reasoning_format_parsed": True,
    }
    # Add an identical behavior block and a partial override to verify per-key slim diffing
    registry["provider_models"]["anthropic/claude-sonnet-4-5"]["behavior"] = dict(
        registry["models"]["claude-sonnet-4-5"]["behavior"]
    )
    registry["provider_models"]["bedrock/anthropic.claude-sonnet-4-5-v1:0"]["behavior"][
        "sampling"
    ] = "exclusive_temp_top_p"

    slim = render_runtime_registry(registry)
    assert "source_url" not in slim["models"]["claude-sonnet-4-5"]
    assert slim["models"]["claude-sonnet-4-5"]["aliases"] == ["claude-sonnet-4-5-latest"]
    assert slim["provider_models"]["anthropic/claude-sonnet-4-5"] == {
        "model_ref": "claude-sonnet-4-5",
        "enabled": True,
    }
    assert slim["provider_models"]["bedrock/anthropic.claude-sonnet-4-5-v1:0"]["behavior"] == {
        "prompt_cache_min_tokens": 4096
    }
    assert slim["provider_models"]["groq/qwen/qwen3.8-27b"]["behavior"] == {
        "max_stop_sequences": 4,
        "reasoning_format_parsed": True,
    }

    schema_path = Path(__file__).resolve().parent.parent / "schema.json"
    full_path = tmp_path / "models.json"
    slim_path = tmp_path / "models.min.json"
    full_path.write_text(json.dumps(registry), encoding="utf-8")
    slim_path.write_text(json.dumps(slim), encoding="utf-8")

    assert validate(full_path, schema_path) == []
    assert validate(slim_path, schema_path) == []


def test_consistency_and_dotted_overrides_preserve_provider_capabilities_and_behavior() -> None:
    registry = {
        "providers": {"azure": {"display_name": "Azure"}},
        "models": {
            "gpt-4o-audio": {
                "display_name": "GPT-4o Audio",
                "modes": ["chat"],
                "modalities": {"input": ["text", "audio", "pdf"], "output": ["text"]},
                "capabilities": {"tool_choice": True, "vision": False},
                "behavior": {"thinking_mode": "unsupported", "max_stop_sequences": 4},
            }
        },
        "provider_models": {
            "azure/gpt-4o-audio": {
                "model_ref": "gpt-4o-audio",
                "enabled": True,
                "capabilities": {"tool_choice": True, "pdf_input": False},
            }
        },
    }
    apply_consistency_rules(registry)
    assert registry["models"]["gpt-4o-audio"]["capabilities"]["function_calling"] is True
    assert registry["models"]["gpt-4o-audio"]["capabilities"]["audio_input"] is True
    assert registry["models"]["gpt-4o-audio"]["capabilities"]["pdf_input"] is True
    assert registry["models"]["gpt-4o-audio"]["capabilities"]["vision"] is False

    pm_caps = registry["provider_models"]["azure/gpt-4o-audio"]["capabilities"]
    assert pm_caps["function_calling"] is True
    assert pm_caps["audio_input"] is True
    assert pm_caps["pdf_input"] is False  # explicit false preserved

    apply_overrides(
        registry,
        [
            {
                "key": "azure/gpt-4o-audio",
                "scope": "provider",
                "set": {"capabilities.reasoning": True, "behavior.max_stop_sequences": 5},
                "source_url": "https://learn.microsoft.com/azure",
                "verified_at": "2026-12-31",
            }
        ],
    )
    assert registry["provider_models"]["azure/gpt-4o-audio"]["capabilities"]["audio_input"] is True
    assert registry["provider_models"]["azure/gpt-4o-audio"]["capabilities"]["reasoning"] is True
    assert registry["provider_models"]["azure/gpt-4o-audio"]["behavior"] == {"max_stop_sequences": 5}


def test_round3_review_edge_cases() -> None:
    # 1. Third-party GPT-JT / GPT-Neo models are not assigned to OpenAI or family 'gpt'.
    assert infer_owned_by("gpt-jt-moderation-6b", "GPT-JT Moderation 6B") is None
    assert infer_family("gpt-jt-moderation-6b") is None

    # 2. Gemini 2.5 Flash-Lite has thinking disabled by default (on_demand).
    fl = infer_model_behavior("gemini-2.5-flash-lite", {"modes": ["chat"]})
    assert fl is not None and fl["thinking_mode"] == "on_demand" and "default_reasoning_effort" not in fl

    # 3. Missing reasoning capability on unlisted MiniMax models does not stamp unsupported.
    assert infer_model_behavior("minimax-m1", {"modes": ["chat"]}) is None

    # 4. Curated catalog cleaner strips PDF from output modalities.
    assert _clean_modalities({"input": ["text", "pdf"], "output": ["text", "pdf"]}) == {
        "input": ["text", "pdf"],
        "output": ["text"],
    }

    # 5. Override unset on inferred behavior key stays removed after reconciliation.
    reg = {
        "providers": {"openai": {"display_name": "OpenAI"}},
        "models": {"gpt-5.5": {"display_name": "GPT-5.5", "modes": ["chat"]}},
        "provider_models": {"openai/gpt-5.5": {"model_ref": "gpt-5.5", "enabled": True}},
    }
    overrides = [
        {
            "key": "openai/gpt-5.5",
            "scope": "model",
            "unset": ["behavior.sampling"],
            "source_url": "https://developers.openai.com",
            "verified_at": "2026-12-31",
        }
    ]
    apply_family_and_behavior_rules(reg)
    res = apply_overrides(reg, overrides)
    reconcile_behavior_after_overrides(reg, overrides)
    assert res == [{"key": "openai/gpt-5.5", "status": "applied"}]
    assert "sampling" not in reg["models"]["gpt-5.5"]["behavior"]
