import json
from pathlib import Path

from pipeline.behavior import apply_family_and_behavior_rules, infer_family, infer_model_behavior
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

    # OpenAI GPT-5.6 vs GPT-6.1 vs GPT-4o
    g56 = infer_model_behavior("gpt-5.6-luna", {"modes": ["chat", "responses"]})
    g61 = infer_model_behavior("gpt-6.1-sol", {"modes": ["chat", "responses"]})
    g4o = infer_model_behavior("gpt-4o", {"modes": ["chat", "responses"]})
    assert g56 is not None and g56["thinking_mode"] == "default_on" and g56["explicit_prompt_cache"] is True
    assert g56["chat_tools_require_no_reasoning"] is True
    assert g61 is not None and g61["thinking_mode"] == "always_on" and "none" not in g61["reasoning_efforts"]
    assert g4o is not None and g4o["thinking_mode"] == "unsupported"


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

    assert registry["models"]["claude-sonnet-4-5"]["owned_by"] == "anthropic"
    assert registry["models"]["claude-sonnet-4-5"]["behavior"]["prompt_cache_min_tokens"] == 1024
    assert registry["provider_models"]["bedrock/anthropic.claude-sonnet-4-5-v1:0"]["behavior"] == {
        "prompt_cache_min_tokens": 4096
    }
    assert registry["provider_models"]["groq/qwen/qwen3.8-27b"]["behavior"] == {
        "max_stop_sequences": 4,
        "reasoning_format_parsed": True,
    }

    slim = render_runtime_registry(registry)
    assert "source_url" not in slim["models"]["claude-sonnet-4-5"]
    assert slim["models"]["claude-sonnet-4-5"]["aliases"] == ["claude-sonnet-4-5-latest"]
    assert slim["provider_models"]["anthropic/claude-sonnet-4-5"] == {
        "model_ref": "claude-sonnet-4-5",
        "enabled": True,
    }

    schema_path = Path(__file__).resolve().parent.parent / "schema.json"
    full_path = tmp_path / "models.json"
    slim_path = tmp_path / "models.min.json"
    full_path.write_text(json.dumps(registry), encoding="utf-8")
    slim_path.write_text(json.dumps(slim), encoding="utf-8")

    assert validate(full_path, schema_path) == []
    assert validate(slim_path, schema_path) == []
