from pipeline.opencode_zen_docs import build_opencode_zen_models_snapshot


SOURCE_URL = "https://opencode.ai/docs/zen"

SAMPLE_HTML = """
<html><body>
<table><thead><tr><th>Model</th><th>Model ID</th><th>Endpoint</th><th>AI SDK Package</th></tr></thead><tbody>
<tr><td>GPT 5.5</td><td>gpt-5.5</td><td><code dir="auto">https://opencode.ai/zen/v1/responses</code></td><td><code dir="auto">@ai-sdk/openai</code></td></tr>
<tr><td>Claude Opus 4.7</td><td>claude-opus-4-7</td><td><code dir="auto">https://opencode.ai/zen/v1/messages</code></td><td><code dir="auto">@ai-sdk/anthropic</code></td></tr>
<tr><td>Kimi K2.6</td><td>kimi-k2.6</td><td><code dir="auto">https://opencode.ai/zen/v1/chat/completions</code></td><td><code dir="auto">@ai-sdk/openai-compatible</code></td></tr>
<tr><td>Big Pickle</td><td>big-pickle</td><td><code dir="auto">https://opencode.ai/zen/v1/chat/completions</code></td><td><code dir="auto">@ai-sdk/openai-compatible</code></td></tr>
<tr><td>Ling 2.6 Flash</td><td>ling-2.6-flash</td><td><code dir="auto">https://opencode.ai/zen/v1/chat/completions</code></td><td><code dir="auto">@ai-sdk/openai-compatible</code></td></tr>
</tbody></table>

<table><thead><tr><th>Model</th><th>Input</th><th>Output</th><th>Cached Read</th><th>Cached Write</th></tr></thead><tbody>
<tr><td>Big Pickle</td><td>Free</td><td>Free</td><td>Free</td><td>-</td></tr>
<tr><td>Kimi K2.6</td><td>$0.95</td><td>$4.00</td><td>$0.16</td><td>-</td></tr>
<tr><td>Claude Opus 4.7</td><td>$5.00</td><td>$25.00</td><td>$0.50</td><td>$6.25</td></tr>
<tr><td>GPT 5.5 (≤ 272K tokens)</td><td>$5.00</td><td>$30.00</td><td>$0.50</td><td>-</td></tr>
<tr><td>GPT 5.5 (> 272K tokens)</td><td>$10.00</td><td>$45.00</td><td>$1.00</td><td>-</td></tr>
</tbody></table>
</body></html>
"""


def test_build_opencode_zen_models_snapshot_joins_pricing_by_display_name() -> None:
    payload = build_opencode_zen_models_snapshot(SAMPLE_HTML, SOURCE_URL)

    assert payload[0]["id"] == "opencode_zen"
    assert payload[0]["pricing_urls"] == [SOURCE_URL]

    models = {model["id"]: model for model in payload[0]["models"]}
    assert set(models) == {"gpt-5.5", "claude-opus-4-7", "kimi-k2.6", "big-pickle", "ling-2.6-flash"}
    assert models["claude-opus-4-7"]["prices"] == {
        "input_mtok": 5.0,
        "output_mtok": 25.0,
        "cache_read_mtok": 0.5,
        "cache_write_mtok": 6.25,
    }
    assert models["kimi-k2.6"]["prices"] == {
        "input_mtok": 0.95,
        "output_mtok": 4.0,
        "cache_read_mtok": 0.16,
    }
    assert models["big-pickle"]["prices"] == {
        "input_mtok": 0.0,
        "output_mtok": 0.0,
        "cache_read_mtok": 0.0,
    }
    assert "prices" not in models["ling-2.6-flash"]


def test_build_opencode_zen_models_snapshot_uses_lowest_tier_for_threshold_pricing() -> None:
    payload = build_opencode_zen_models_snapshot(SAMPLE_HTML, SOURCE_URL)
    models = {model["id"]: model for model in payload[0]["models"]}
    assert models["gpt-5.5"]["prices"] == {
        "input_mtok": 5.0,
        "output_mtok": 30.0,
        "cache_read_mtok": 0.5,
    }


def test_build_opencode_zen_models_snapshot_assigns_chat_mode() -> None:
    payload = build_opencode_zen_models_snapshot(SAMPLE_HTML, SOURCE_URL)
    for model in payload[0]["models"]:
        assert model["mode"] == "chat"


MULTIMODAL_HTML = """
<html><body>
<table><thead><tr><th>Model</th><th>Model ID</th><th>Endpoint</th><th>AI SDK Package</th></tr></thead><tbody>
<tr><td>GPT Image 2.5 Sunburst</td><td>gpt-image-2.5-sunburst</td><td><code>https://opencode.ai/inference/openai/v1/images/generations</code></td><td><code>@ai-sdk/openai</code></td></tr>
<tr><td>Nano Banana 3</td><td>gemini-nano-banana-3</td><td><code>https://opencode.ai/inference/google/v1beta/models/gemini-nano-banana-3:generateContent</code></td><td><code>@ai-sdk/google</code></td></tr>
<tr><td>Grok Imagine Image 2.0</td><td>grok-imagine-image-2.0</td><td><code>https://opencode.ai/inference/xai/v1/images/generations</code></td><td><code>@ai-sdk/xai</code></td></tr>
<tr><td>Seedream 5.5</td><td>seedream-5.5</td><td><code>https://opencode.ai/inference/openrouter/api/v1/images</code></td><td><code>@openrouter/ai-sdk-provider</code></td></tr>
<tr><td>Grok Imagine Video 1.5</td><td>grok-imagine-video-1.5</td><td><code>https://opencode.ai/inference/xai/v1/videos/generations</code></td><td>-</td></tr>
<tr><td>voyage-4</td><td>voyage-4</td><td><code>https://opencode.ai/inference/openai/v1/embeddings</code></td><td><code>@ai-sdk/openai-compatible</code></td></tr>
</tbody></table>

<table><thead><tr><th>Model</th><th>Price</th><th>Notes</th></tr></thead><tbody>
<tr><td>GPT Image 2.5 Sunburst</td><td>$1.00 / image</td><td>Plus $8 / $30 per 1M input / output tokens, and $2 per 1M cached input tokens.</td></tr>
<tr><td>Nano Banana 3</td><td>$1.50 / $7.50 / $30.00 per 1M tokens</td><td>Input / text output / image output.</td></tr>
<tr><td>Grok Imagine Image 2.0</td><td>$0.04 / image</td><td>$0.01 per input image; quality and resolution can raise the output price to $0.05–$0.08.</td></tr>
<tr><td>Seedream 5.5</td><td>$0.020–$0.035 / image</td><td>$0.008 per input image.</td></tr>
</tbody></table>

<table><thead><tr><th>Model</th><th>480p</th><th>720p</th><th>1080p</th><th>Input image</th></tr></thead><tbody>
<tr><td>Grok Imagine Video 1.5</td><td>$0.08 / second</td><td>$0.14 / second</td><td>$0.25 / second</td><td>$0.01 / image</td></tr>
</tbody></table>

<table><thead><tr><th>Model</th><th>Input</th></tr></thead><tbody>
<tr><td>voyage-4</td><td>$0.06</td></tr>
</tbody></table>
</body></html>
"""


def test_build_opencode_zen_models_snapshot_parses_image_video_and_embedding_tables() -> None:
    payload = build_opencode_zen_models_snapshot(MULTIMODAL_HTML, SOURCE_URL)
    models = {model["id"]: model for model in payload[0]["models"]}

    assert models["gpt-image-2.5-sunburst"]["mode"] == "image_generation"
    assert models["gpt-image-2.5-sunburst"]["prices"] == {
        "per_image": 1.0,
        "input_mtok": 8.0,
        "output_mtok": 30.0,
        "cache_read_mtok": 2.0,
    }

    assert models["gemini-nano-banana-3"]["mode"] == "image_generation"
    assert models["gemini-nano-banana-3"]["prices"] == {
        "input_mtok": 1.5,
        "output_mtok": 7.5,
        "output_image_mtok": 30.0,
    }

    assert models["grok-imagine-image-2.0"]["mode"] == "image_generation"
    assert models["grok-imagine-image-2.0"]["prices"] == {
        "per_image": 0.04,
        "input_per_image": 0.01,
    }

    assert models["seedream-5.5"]["mode"] == "image_generation"
    assert models["seedream-5.5"]["prices"] == {
        "per_image": 0.02,
        "input_per_image": 0.008,
    }

    assert models["grok-imagine-video-1.5"]["mode"] == "video_generation"
    assert models["grok-imagine-video-1.5"]["prices"] == {
        "per_second_output": 0.08,
        "input_per_image": 0.01,
    }

    assert models["voyage-4"]["mode"] == "embedding"
    assert models["voyage-4"]["prices"] == {"input_mtok": 0.06}


def test_build_opencode_zen_models_snapshot_reads_h3_image_and_video_labels() -> None:
    html = """
<html><body>
<table><thead><tr><th>Model</th><th>Model ID</th><th>Endpoint</th><th>AI SDK Package</th></tr></thead><tbody>
<tr><td>MiniMax H3 Image</td><td>minimax-h3-image</td><td><code>https://opencode.ai/inference/minimax/v1/images/generations</code></td><td>-</td></tr>
<tr><td>MiniMax H3 Video</td><td>minimax-h3-video</td><td><code>https://opencode.ai/inference/minimax/v2/video_generation</code></td><td>-</td></tr>
</tbody></table>

<table><thead><tr><th>Model</th><th>Price</th><th>Notes</th></tr></thead><tbody>
<tr><td>MiniMax H3 Image</td><td>$2.30 / $1.50 / $3.80 per 1M tokens</td><td>Text input / image input / image output. Reference images bill at the image input rate.</td></tr>
</tbody></table>

<table><thead><tr><th>Model</th><th>Output video</th><th>Input video</th><th>Input image</th></tr></thead><tbody>
<tr><td>MiniMax H3 Video (768P)</td><td>$0.08 / second</td><td>$0.08 / second</td><td>$0.04 / image</td></tr>
<tr><td>MiniMax H3 Video (2K)</td><td>$0.13 / second</td><td>$0.13 / second</td><td>$0.04 / image</td></tr>
</tbody></table>
</body></html>
"""
    payload = build_opencode_zen_models_snapshot(html, SOURCE_URL)
    models = {model["id"]: model for model in payload[0]["models"]}

    assert models["minimax-h3-image"]["mode"] == "image_generation"
    assert models["minimax-h3-image"]["prices"] == {
        "input_mtok": 2.3,
        "input_image_mtok": 1.5,
        "output_image_mtok": 3.8,
    }
    assert models["minimax-h3-video"]["mode"] == "video_generation"
    assert models["minimax-h3-video"]["prices"] == {
        "per_second_output": 0.08,
        "per_second_input": 0.08,
    }


def test_build_opencode_zen_models_snapshot_records_only_768p_video_rates() -> None:
    html = """
<html><body>
<table><thead><tr><th>Model</th><th>Model ID</th><th>Endpoint</th><th>AI SDK Package</th></tr></thead><tbody>
<tr><td>MiniMax H3 Highspeed</td><td>minimax-h3-highspeed</td><td><code>https://opencode.ai/inference/minimax/v2/video_generation</code></td><td>-</td></tr>
<tr><td>MiniMax H3 Lite</td><td>minimax-h3-lite</td><td><code>https://opencode.ai/inference/minimax/v2/video_generation</code></td><td>-</td></tr>
</tbody></table>

<table><thead><tr><th>Model</th><th>Output video</th><th>Input video</th><th>Input image</th></tr></thead><tbody>
<tr><td>MiniMax H3 Highspeed (480P)</td><td>$0.04 / second</td><td>$0.04 / second</td><td>$0.03 / image</td></tr>
<tr><td>MiniMax H3 Lite (480P)</td><td>$0.025 / second</td><td>$0.025 / second</td><td>$0.02 / image</td></tr>
<tr><td>MiniMax H3 Lite (768P)</td><td>$0.04 / second</td><td>$0.04 / second</td><td>$0.02 / image</td></tr>
</tbody></table>
</body></html>
"""
    payload = build_opencode_zen_models_snapshot(html, SOURCE_URL)
    models = {model["id"]: model for model in payload[0]["models"]}

    assert models["minimax-h3-highspeed"]["mode"] == "video_generation"
    assert "prices" not in models["minimax-h3-highspeed"]
    assert models["minimax-h3-lite"]["mode"] == "video_generation"
    assert models["minimax-h3-lite"]["prices"] == {
        "per_second_output": 0.04,
        "per_second_input": 0.04,
    }


def test_build_opencode_zen_models_snapshot_assigns_audio_modes() -> None:
    html = """
<html><body>
<table><thead><tr><th>Model</th><th>Model ID</th><th>Endpoint</th><th>AI SDK Package</th></tr></thead><tbody>
<tr><td>Gemini Transcribe 1</td><td>gemini-transcribe-1</td><td><code>https://opencode.ai/inference/openai/v1/audio/transcriptions</code></td><td><code>@ai-sdk/openai</code></td></tr>
<tr><td>Grok Voice TTS 1.0</td><td>grok-voice-tts-1.0</td><td><code>https://opencode.ai/inference/openai/v1/audio/speech</code></td><td><code>@ai-sdk/openai</code></td></tr>
</tbody></table>
</body></html>
"""
    payload = build_opencode_zen_models_snapshot(html, SOURCE_URL)
    models = {model["id"]: model for model in payload[0]["models"]}
    assert models["gemini-transcribe-1"]["mode"] == "audio_transcription"
    assert models["grok-voice-tts-1.0"]["mode"] == "audio_speech"
