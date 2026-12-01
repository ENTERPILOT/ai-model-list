import pytest

from pipeline.google_speech_docs import build_google_speech_models_snapshot
from pipeline.runway_docs import build_runway_models_snapshot

RUNWAY_MARKDOWN = """
# Video Generation Pricing

| Model | Pricing |
| --- | --- |
| `kling3.0_pro (audio)` | 17 credits per second |
| `gen4.5`                  | 12 credits per second                                  |
| `gen4_turbo`              | 5 credits per second                                   |

## Professional and HDR output formats

# Image Generation Pricing

| Model | Pricing |
| --- | --- |
| `gen4_image`              | 5 credits per 720p image, or 8 credits per 1080p image |
| `gen4_image_turbo`        | 2 credits per image, any resolution                    |
| `gemini_2.5_flash`        | 5 credits per image, any resolution                    |
"""

GOOGLE_SPEECH_HTML = """
<table><tr><td>Recognition (sku:3099)</td><td>Standard</td>
<td>0 minute to 500,000 minute</td><td>$0.016 / 1 minute, per 1 month / account</td>
<td>500,000 minute to 1,000,000 minute</td><td>$0.01 / 1 minute, per 1 month / account</td></tr></table>
<p>Dynamic Batch Recognition Standard&sup1; $0.003 / 1 minute</p>
<p>Standard models include: default, video, chirp&nbsp;(Speech-to-Text V2 only)</p>
"""


def test_runway_snapshot_reads_runways_own_models_from_markdown() -> None:
    snapshot = build_runway_models_snapshot(RUNWAY_MARKDOWN, "https://docs.dev.runwayml.com/guides/pricing.md")

    models = {model["id"]: model for model in snapshot[0]["models"]}
    assert list(models) == ["gen4.5", "gen4_turbo", "gen4_image", "gen4_image_turbo"]
    assert models["gen4.5"]["mode"] == "video_generation"
    assert models["gen4.5"]["prices"] == {"per_second_output": 0.12}
    assert models["gen4_image"]["prices"]["per_image"] == 0.05
    assert models["gen4_image_turbo"]["prices"] == {"per_image": 0.02}


def test_runway_snapshot_fails_loudly_when_the_page_has_no_rows() -> None:
    with pytest.raises(ValueError, match="Runway"):
        build_runway_models_snapshot("# Video Generation Pricing\n\nComing soon.", "https://example.com")


def test_google_speech_snapshot_uses_the_first_standard_recognition_tier() -> None:
    snapshot = build_google_speech_models_snapshot(GOOGLE_SPEECH_HTML, "https://cloud.google.com/speech-to-text/pricing")

    chirp = snapshot[0]["models"][0]
    assert chirp["id"] == "chirp"
    assert chirp["prices"]["per_second_input"] == pytest.approx(0.016 / 60)


def test_google_speech_snapshot_fails_loudly_when_the_layout_changes() -> None:
    with pytest.raises(ValueError, match="Chirp"):
        build_google_speech_models_snapshot("<p>chirp (Speech-to-Text V2 only)</p>", "https://example.com")
