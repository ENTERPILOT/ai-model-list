from pipeline.overrides import apply_overrides, override_errors


def _registry():
    return {
        "models": {
            "gpt-realtime": {
                "owned_by": "openai",
                "modes": ["chat", "realtime"],
                "pricing": {"currency": "USD", "input_per_mtok": 4.0, "cached_input_per_mtok": 16.0},
            },
            "llama-4-scout": {"modes": ["chat"], "pricing": {"currency": "USD", "input_per_mtok": 0.1}},
        },
        "provider_models": {
            "openai/gpt-realtime": {
                "model_ref": "gpt-realtime",
                "enabled": True,
                "pricing": {"currency": "USD", "input_per_mtok": 4.0, "cached_input_per_mtok": 16.0},
            },
            "azure/gpt-realtime": {"model_ref": "gpt-realtime", "enabled": True},
            "groq/llama-4-scout": {"model_ref": "llama-4-scout", "enabled": True},
            "together/llama-4-scout": {"model_ref": "llama-4-scout", "enabled": True},
        },
    }


def _override(**fields):
    return {"source_url": "https://example.com/pricing", "verified_at": "2026-12-01", **fields}


def test_override_patches_the_owner_provider_model_and_its_canonical_model() -> None:
    registry = _registry()

    results = apply_overrides(
        registry,
        [_override(key="openai/gpt-realtime", set={"pricing.cached_input_per_mtok": 0.4, "modes": ["realtime"]})],
    )

    assert results == [{"key": "openai/gpt-realtime", "status": "applied"}]
    assert registry["provider_models"]["openai/gpt-realtime"]["pricing"]["cached_input_per_mtok"] == 0.4
    assert registry["provider_models"]["openai/gpt-realtime"]["pricing_source_url"] == "https://example.com/pricing"
    assert registry["models"]["gpt-realtime"]["pricing"]["cached_input_per_mtok"] == 0.4
    assert registry["models"]["gpt-realtime"]["modes"] == ["realtime"]
    assert "modes" not in registry["provider_models"]["openai/gpt-realtime"]


def test_override_can_set_the_callable_provider_model_id() -> None:
    registry = _registry()

    results = apply_overrides(
        registry,
        [_override(key="groq/llama-4-scout", scope="provider", set={"provider_model_id": "llama-4-scout-instruct"})],
    )

    assert results == [{"key": "groq/llama-4-scout", "status": "applied"}]
    assert registry["provider_models"]["groq/llama-4-scout"]["provider_model_id"] == "llama-4-scout-instruct"
    assert "provider_model_id" not in registry["models"]["llama-4-scout"]


def test_override_from_a_host_leaves_a_shared_canonical_model_alone() -> None:
    registry = _registry()

    apply_overrides(
        registry,
        [_override(key="groq/llama-4-scout", set={"pricing.input_per_mtok": 0.2, "deprecation_date": "2026-08-16"})],
    )

    assert registry["models"]["llama-4-scout"] == {"modes": ["chat"], "pricing": {"currency": "USD", "input_per_mtok": 0.1}}
    # The host inherited the model's price, so its own price starts from it.
    assert registry["provider_models"]["groq/llama-4-scout"]["pricing"] == {"currency": "USD", "input_per_mtok": 0.2}
    assert "pricing" not in registry["provider_models"]["together/llama-4-scout"]


def test_unset_removes_a_field_and_an_emptied_price() -> None:
    registry = _registry()
    registry["provider_models"]["openai/gpt-realtime"]["pricing"] = {"currency": "USD", "input_per_mtok": 4.0}

    apply_overrides(registry, [_override(key="openai/gpt-realtime", unset=["pricing.input_per_mtok"], scope="provider")])

    assert "pricing" not in registry["provider_models"]["openai/gpt-realtime"]
    assert registry["models"]["gpt-realtime"]["pricing"]["input_per_mtok"] == 4.0


def test_override_that_changes_nothing_is_reported_redundant() -> None:
    registry = _registry()

    results = apply_overrides(
        registry,
        [
            _override(key="openai/gpt-realtime", set={"pricing.input_per_mtok": 4.0}, unset=["pricing.cache_write_per_mtok"]),
            _override(key="openai/gone", set={"context_window": 1}),
        ],
    )

    assert [result["status"] for result in results] == ["redundant", "missing_target"]
    assert registry == _registry()


def test_override_errors_reports_bad_entries() -> None:
    errors = override_errors(
        [
            {"key": "no-provider", "set": {"context_window": 1}},
            _override(key="openai/a"),
            _override(key="openai/b", set={"context_window": None}),
            _override(key="openai/c", set={"context_window": 1}, unset=["context_window"]),
            _override(key="openai/d", set={"context_window": 1}, scope="everything"),
            {"key": "openai/e", "set": {"context_window": 1}, "source_url": "docs", "verified_at": "soon"},
            _override(key="openai/a", set={"context_window": 1}),
        ]
    )

    for expected in (
        "provider/model key",
        "nothing to set",
        "use unset",
        "both set and unset",
        "scope must be",
        "source_url",
        "verified_at",
        "duplicate key",
    ):
        assert any(expected in error for error in errors), expected


def test_override_errors_accepts_a_valid_file() -> None:
    assert override_errors([_override(key="openai/a", set={"context_window": 1})]) == []


def test_a_dated_id_does_not_speak_for_the_model_it_shares() -> None:
    registry = _registry()
    registry["provider_models"]["openai/gpt-realtime-2025-08-28"] = {"model_ref": "gpt-realtime", "enabled": True}

    results = apply_overrides(
        registry,
        [
            _override(key="openai/gpt-realtime", set={"deprecation_date": "2027-01-20"}),
            _override(key="openai/gpt-realtime-2025-08-28", set={"deprecation_date": "2026-03-01", "context_window": 16000}),
        ],
    )

    assert [result["status"] for result in results] == ["applied", "applied"]
    assert registry["models"]["gpt-realtime"]["deprecation_date"] == "2027-01-20"
    assert "context_window" not in registry["models"]["gpt-realtime"]
    assert registry["provider_models"]["openai/gpt-realtime-2025-08-28"]["context_window"] == 16000


def test_provider_override_can_add_a_price_where_none_exists() -> None:
    registry = _registry()
    del registry["models"]["llama-4-scout"]["pricing"]

    results = apply_overrides(registry, [_override(key="groq/llama-4-scout", set={"pricing.input_per_mtok": 0.2})])

    assert results[0]["status"] == "applied"
    assert registry["provider_models"]["groq/llama-4-scout"]["pricing"] == {"currency": "USD", "input_per_mtok": 0.2}
    assert "pricing" not in registry["models"]["llama-4-scout"]


def test_redundant_override_on_an_inherited_price_leaves_no_copy() -> None:
    registry = _registry()

    results = apply_overrides(registry, [_override(key="groq/llama-4-scout", set={"pricing.input_per_mtok": 0.1})])

    assert results[0]["status"] == "redundant"
    assert registry == _registry()


def test_provider_only_fields_never_reach_the_model() -> None:
    registry = _registry()

    apply_overrides(registry, [_override(key="openai/gpt-realtime", set={"endpoints": ["/v1/realtime"]})])

    assert registry["provider_models"]["openai/gpt-realtime"]["endpoints"] == ["/v1/realtime"]
    assert "endpoints" not in registry["models"]["gpt-realtime"]
