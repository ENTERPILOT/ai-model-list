import pytest

from pipeline.canonical import derive_canonical_key
from pipeline.resolve import resolve_registry
from pipeline.types import SourceEvidence


@pytest.mark.parametrize(
    ("model_id", "provider", "expected"),
    [
        ("amazon.nova-pro-v1:0", "bedrock", "nova-pro-v1"),
        ("us.amazon.nova-pro-v1:0", "bedrock", "nova-pro-v1"),
        ("bedrock/global.openai.gpt-6.2-sol", "bedrock", "gpt-6.2-sol"),
        ("amazon.titan-embed-text-v2:0", "bedrock", "titan-embed-text-v2"),
        ("us.anthropic.claude-sonnet-4-5-20250929-v1:0", "bedrock", "claude-sonnet-4-5-20250929"),
        ("meta.llama3-1-70b-instruct-v1:0", "bedrock", "llama-3.1-70b-instruct"),
        ("meta.llama3-70b-instruct-v1:0", "bedrock", "llama-3-70b-instruct"),
        ("anthropic.claude-v2", "bedrock", "claude-v2"),
        ("anthropic.claude-v2:1", "bedrock", "claude-v2.1"),
        ("anthropic.claude-instant-v1", "bedrock", "claude-instant-v1"),
        ("us-gov.openai.gpt-5.4", "bedrock", "gpt-5.4"),
        ("accounts/fireworks/models/glm-5p3", "fireworks", "glm-5p3"),
        ("accounts/fireworks/routers/kimi-k3p1-pro-us", "fireworks", "kimi-k3p1-pro-us"),
        ("claude-haiku-4-5@20251001", "vertex_ai", "claude-haiku-4-5-20251001"),
        ("mistral-large@latest", "vertex_ai", "mistral-large"),
        ("moonshotai/Kimi-K2.5", "deepinfra", "kimi-k2.5"),
        ("groq/qwen/qwen3.8-27b", "groq", "qwen3.8-27b"),
        ("accounts/fireworks/models/acme/GLM-5", "fireworks", "glm-5"),
    ],
)
def test_derives_the_canonical_key_from_a_provider_id(model_id, provider, expected) -> None:
    assert derive_canonical_key(model_id, provider) == expected


@pytest.mark.parametrize(
    ("model_id", "provider"),
    [
        ("bedrock/us-east-1/amazon.nova-pro-v1:0", "bedrock"),
        ("nova-pro", "bedrock"),
        ("eu/gpt-4o", "azure"),
        ("a/b/c", "deepinfra"),
        ("glm-5", "fireworks"),
        ("gpt-4o", "openai"),
        ("moonshotai/Kimi-K2.5", None),
    ],
)
def test_leaves_ids_it_cannot_place_alone(model_id, provider) -> None:
    assert derive_canonical_key(model_id, provider) is None


def _evidence(source_model_id: str, provider_slug: str, **fields) -> SourceEvidence:
    return SourceEvidence(
        source_name="litellm",
        source_model_id=source_model_id,
        provider_slug=provider_slug,
        canonical_hint=source_model_id.split("/", 1)[-1],
        fields={"display_name": "Model", "modes": ["chat"], **fields},
        confidence="low",
        evidence_ref="test",
    )


def _resolve(evidence):
    registry, report = resolve_registry(evidence, {"providers": {}, "canonical_aliases": {}, "source_policies": {}})
    return registry, report


def test_a_host_only_model_is_admitted_under_its_derived_key() -> None:
    registry, report = _resolve(
        [
            _evidence("deepinfra/moonshotai/Kimi-K2.5", "deepinfra", pricing={"currency": "USD", "input_per_mtok": 0.45}),
            _evidence("together/moonshotai/Kimi-K2.5", "together", pricing={"currency": "USD", "input_per_mtok": 0.5}),
        ]
    )

    assert report["quarantine"] == []
    assert "kimi-k2.5" in registry["models"]
    assert registry["provider_models"]["deepinfra/moonshotai/Kimi-K2.5"]["pricing"]["input_per_mtok"] == 0.45
    assert registry["provider_models"]["together/moonshotai/Kimi-K2.5"]["model_ref"] == "kimi-k2.5"


def test_a_scoped_bedrock_id_joins_the_model_instead_of_becoming_one() -> None:
    registry, _ = _resolve(
        [
            _evidence("gpt-6.2-sol", "openai", pricing={"currency": "USD", "input_per_mtok": 2.0}),
            _evidence("global.openai.gpt-6.2-sol", "bedrock", pricing={"currency": "USD", "input_per_mtok": 2.2}),
        ]
    )

    assert list(registry["models"]) == ["gpt-6.2-sol"]
    assert registry["models"]["gpt-6.2-sol"]["pricing"]["input_per_mtok"] == 2.0
    assert registry["provider_models"]["bedrock/global.openai.gpt-6.2-sol"]["pricing"]["input_per_mtok"] == 2.2


def test_canonical_keys_are_lowercase_and_keep_the_providers_casing_reachable() -> None:
    registry, _ = _resolve(
        [
            _evidence("MAI-DS-R1", "azure"),
            _evidence("azure_ai/MAI-DS-R1", "azure"),
            _evidence("mai-ds-r1", "openrouter"),
        ]
    )

    assert list(registry["models"]) == ["mai-ds-r1"]
    assert "MAI-DS-R1" in registry["models"]["mai-ds-r1"]["aliases"]
    assert {"azure/MAI-DS-R1", "azure/mai-ds-r1", "openrouter/mai-ds-r1"} <= set(registry["provider_models"])


def test_a_scoped_govcloud_id_is_not_a_canonical_model() -> None:
    registry, _ = _resolve(
        [
            _evidence("gpt-5.4", "openai"),
            _evidence("us-gov.openai.gpt-5.4", "bedrock"),
        ]
    )

    assert list(registry["models"]) == ["gpt-5.4"]
    assert registry["provider_models"]["bedrock/us-gov.openai.gpt-5.4"]["model_ref"] == "gpt-5.4"


def test_a_hosts_respelling_folds_into_the_plain_model() -> None:
    registry, _ = _resolve(
        [
            _evidence("glm-5.3", "openrouter", pricing={"currency": "USD", "input_per_mtok": 1.4}),
            _evidence("glm-5.3", "azure", pricing={"currency": "USD", "input_per_mtok": 1.5}),
            _evidence("glm-5p3", "fireworks", pricing={"currency": "USD", "input_per_mtok": 1.3}),
            _evidence("azure_ai/FW-GLM-5.3", "azure", pricing={"currency": "USD", "input_per_mtok": 1.75}),
            _evidence("zai-glm-5-3", "mistral"),
        ]
    )

    assert list(registry["models"]) == ["glm-5.3"]
    provider_models = registry["provider_models"]
    assert provider_models["fireworks/glm-5p3"]["pricing"]["input_per_mtok"] == 1.3
    assert provider_models["azure/FW-GLM-5.3"]["pricing"]["input_per_mtok"] == 1.75
    # The Fireworks-hosted offering does not change Azure's own entry.
    assert provider_models["azure/glm-5.3"]["pricing"]["input_per_mtok"] == 1.5
    assert provider_models["mistral/zai-glm-5-3"]["model_ref"] == "glm-5.3"


def test_a_name_that_only_looks_respelled_stays_a_model() -> None:
    registry, _ = _resolve([_evidence("cohere-transcribe-03-2026", "azure"), _evidence("glm-9p9", "fireworks")])

    assert sorted(registry["models"]) == ["cohere-transcribe-03-2026", "glm-9p9"]
