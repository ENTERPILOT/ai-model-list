from pipeline.consistency import apply_consistency_rules


def _registry(**model):
    return {
        "models": {"m": {"modes": ["chat"], **model}},
        "provider_models": {"p/m": {"model_ref": "m", "pricing": {"currency": "USD", "input_per_mtok": 1.0, "output_per_mtok": 0.0}}},
    }


def test_input_modalities_imply_their_capabilities() -> None:
    registry = _registry(modalities={"input": ["text", "image", "video"], "output": ["text"]}, capabilities={"reasoning": True})

    changes = apply_consistency_rules(registry)

    assert registry["models"]["m"]["capabilities"] == {"reasoning": True, "vision": True, "video_input": True}
    assert changes == [{"model": "m", "change": "capabilities + vision, video_input"}]


def test_an_explicit_capability_is_never_contradicted() -> None:
    registry = _registry(modalities={"input": ["image"]}, capabilities={"vision": False})

    assert apply_consistency_rules(registry) == []
    assert registry["models"]["m"]["capabilities"] == {"vision": False}


def test_image_input_of_an_image_model_is_not_a_chat_capability() -> None:
    registry = _registry(modes=["image_edit"], modalities={"input": ["text", "image"], "output": ["image"]})

    assert apply_consistency_rules(registry) == []


def test_a_name_that_states_the_purpose_corrects_a_default_chat_mode() -> None:
    registry = {
        "models": {
            "qwen3-embedding-8b": {"modes": ["chat"], "pricing": {"currency": "USD", "input_per_mtok": 0.01, "output_per_mtok": 0.01}},
            "gemini-2.5-pro-preview-tts": {"modes": ["chat"]},
            "gpt-5-image": {"modes": ["chat", "responses"]},
            "text-embedding-3-small": {"modes": ["embedding"]},
        },
        "provider_models": {},
    }

    apply_consistency_rules(registry)

    models = registry["models"]
    assert models["qwen3-embedding-8b"]["modes"] == ["embedding"]
    assert models["qwen3-embedding-8b"]["pricing"] == {"currency": "USD", "input_per_mtok": 0.01}
    assert models["gemini-2.5-pro-preview-tts"]["modes"] == ["audio_speech"]
    assert models["gemini-2.5-pro-preview-tts"]["modalities"] == {"input": ["text"], "output": ["audio"]}
    assert models["gpt-5-image"]["modes"] == ["chat", "responses"]


def test_an_embedding_provider_entry_loses_its_output_price() -> None:
    registry = _registry(modes=["embedding"])

    apply_consistency_rules(registry)

    assert registry["provider_models"]["p/m"]["pricing"] == {"currency": "USD", "input_per_mtok": 1.0}
