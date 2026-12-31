import json
from pathlib import Path
from urllib.error import HTTPError

import pytest

from pipeline.loaders import load_curated_config
from pipeline.normalize import PYDANTIC_GENAI_SOURCE_URL
from scripts import build_registry as build_registry_module
from scripts import fetch_sources as fetch_sources_module
from scripts.build_registry import build_registry
from scripts.fetch_sources import GITHUB_SNAPSHOT_BASE_URL, SOURCE_DESCRIPTORS, snapshot_path_for_run
from scripts.validate import check_registry_quality, validate


def _write_minimal_curated_config(curated_dir: Path) -> None:
    curated_dir.mkdir(parents=True, exist_ok=True)
    for name, payload in {
        "providers.json": {},
        "source_policies.json": {},
        "canonical_aliases.json": {},
        "rejections.json": {},
    }.items():
        (curated_dir / name).write_text(json.dumps(payload), encoding="utf-8")


def test_snapshot_path_for_run_nests_under_source_snapshots(tmp_path: Path) -> None:
    assert snapshot_path_for_run(tmp_path, "2026-03-23T06-15-00Z") == tmp_path / "source_snapshots" / "2026-03-23T06-15-00Z"


def test_fetch_sources_declares_expected_aggregator_sources() -> None:
    assert {descriptor.slug for descriptor in SOURCE_DESCRIPTORS} >= {"litellm", "openrouter", "llm_prices"}
    assert {descriptor.filename for descriptor in SOURCE_DESCRIPTORS} >= {
        "fetch_metadata.json",
        "litellm_model_prices.json",
        "openrouter_models.json",
        "llm_prices_current.json",
        "portkey/openai.json",
        "portkey/deepinfra.json",
        "portkey/vertex-ai.json",
        "portkey/x-ai.json",
    }

    portkey_descriptors = [descriptor for descriptor in SOURCE_DESCRIPTORS if descriptor.slug.startswith("portkey-")]
    github_descriptors = [descriptor for descriptor in SOURCE_DESCRIPTORS if not descriptor.slug.startswith("portkey-")]

    assert portkey_descriptors
    assert all(descriptor.url.startswith("https://configs.portkey.ai/pricing/") for descriptor in portkey_descriptors)
    assert all(descriptor.url.endswith(descriptor.filename.removeprefix("portkey/")) for descriptor in portkey_descriptors)
    assert all(descriptor.url.startswith(GITHUB_SNAPSHOT_BASE_URL) for descriptor in github_descriptors)


def test_build_registry_returns_top_level_sections(tmp_path: Path) -> None:
    _write_minimal_curated_config(tmp_path)
    result = build_registry(snapshot_dir=tmp_path, curated_dir=tmp_path)
    assert set(result.keys()) == {"version", "updated_at", "providers", "models", "provider_models"}


def test_build_registry_cli_writes_deterministic_outputs(tmp_path: Path, monkeypatch) -> None:
    _write_minimal_curated_config(tmp_path / "registry" / "curated")

    def fake_fetch_sources(snapshot_dir: Path) -> Path:
        return snapshot_dir

    def fake_build_registry_artifacts(snapshot_dir: Path, curated_dir: Path) -> tuple[dict, dict, list[dict]]:
        return (
            {
                "version": 1,
                "updated_at": "1970-01-01T00:00:00Z",
                "providers": {},
                "models": {},
                "provider_models": {},
            },
            {
                "summary": {"duplicate_clusters": 0, "quarantine_count": 0},
                "duplicate_clusters": [],
                "resolved_duplicates": [],
                "quarantine": [],
                "new_models": [],
            },
            [],
        )

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(build_registry_module, "fetch_sources_to", fake_fetch_sources)
    monkeypatch.setattr(build_registry_module, "build_registry_artifacts", fake_build_registry_artifacts)

    exit_code = build_registry_module.main(
        [
            "--report-md",
            str(tmp_path / "tmp" / "build" / "report.md"),
        ]
    )

    assert exit_code == 0

    models_path = tmp_path / "models.json"
    models_min_path = tmp_path / "models.min.json"
    report_json_path = tmp_path / "tmp" / "build" / "report.json"
    report_md_path = tmp_path / "tmp" / "build" / "report.md"

    expected_registry = {
        "version": 1,
        "updated_at": "1970-01-01T00:00:00Z",
        "providers": {},
        "models": {},
        "provider_models": {},
    }
    expected_report = {
        "summary": {"duplicate_clusters": 0, "quarantine_count": 0},
        "duplicate_clusters": [],
        "resolved_duplicates": [],
        "quarantine": [],
        "new_models": [],
    }

    assert json.loads(models_path.read_text(encoding="utf-8")) == expected_registry
    assert models_min_path.read_text(encoding="utf-8").strip() == json.dumps(expected_registry, ensure_ascii=False, separators=(",", ":"))
    assert json.loads(report_json_path.read_text(encoding="utf-8")) == expected_report
    assert report_md_path.read_text(encoding="utf-8").startswith("# Registry Audit Report")


def test_build_registry_cli_always_fetches_latest_snapshot_dir(tmp_path: Path, monkeypatch) -> None:
    _write_minimal_curated_config(tmp_path / "registry" / "curated")

    captured: dict[str, Path] = {}

    def fake_fetch_sources(snapshot_dir: Path) -> Path:
        captured["fetched_snapshot_dir"] = snapshot_dir
        return snapshot_dir

    def fake_build_registry_artifacts(snapshot_dir: Path, curated_dir: Path) -> tuple[dict, dict, list[dict]]:
        captured["build_snapshot_dir"] = snapshot_dir
        return (
            {
                "version": 1,
                "updated_at": "1970-01-01T00:00:00Z",
                "providers": {},
                "models": {},
                "provider_models": {},
            },
            {
                "summary": {"duplicate_clusters": 0, "quarantine_count": 0},
                "duplicate_clusters": [],
                "resolved_duplicates": [],
                "quarantine": [],
                "new_models": [],
            },
            [],
        )

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(build_registry_module, "fetch_sources_to", fake_fetch_sources)
    monkeypatch.setattr(build_registry_module, "build_registry_artifacts", fake_build_registry_artifacts)

    expected_snapshot_dir = tmp_path / "tmp" / "source_snapshots" / "latest"
    exit_code = build_registry_module.main([])

    assert exit_code == 0
    assert captured["fetched_snapshot_dir"] == expected_snapshot_dir
    assert captured["build_snapshot_dir"] == expected_snapshot_dir


def test_fetch_bytes_retries_with_timeout(monkeypatch) -> None:
    attempts: list[float] = []

    class FakeResponse:
        def __enter__(self) -> "FakeResponse":
            return self

        def __exit__(self, exc_type, exc, tb) -> bool:
            return False

        def read(self) -> bytes:
            return b"payload"

    def flaky_urlopen(request, timeout: float):
        attempts.append(timeout)
        if len(attempts) < 3:
            raise TimeoutError("slow upstream")
        return FakeResponse()

    monkeypatch.setattr(fetch_sources_module, "urlopen", flaky_urlopen)
    monkeypatch.setattr(fetch_sources_module.time, "sleep", lambda _delay: None)

    payload = fetch_sources_module._fetch_bytes(
        "https://example.com/models.json",
        timeout=12.5,
        retries=3,
        retry_delay=0.01,
    )

    assert payload == b"payload"
    assert attempts == [12.5, 12.5, 12.5]


def test_write_scraped_snapshot_retries_parse_failures(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(fetch_sources_module.time, "sleep", lambda _delay: None)
    attempts: list[int] = []

    def build_payload() -> list[dict[str, str]]:
        attempts.append(1)
        if len(attempts) < 2:
            raise ValueError("unable to locate pricing table")
        return [{"id": "provider"}]

    written = fetch_sources_module._write_scraped_snapshot(
        tmp_path, "provider_official.json", build_payload, attempts=3
    )

    assert written is True
    assert len(attempts) == 2
    assert json.loads((tmp_path / "provider_official.json").read_text()) == [{"id": "provider"}]


def test_write_scraped_snapshot_skips_on_persistent_parse_failure(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    monkeypatch.setattr(fetch_sources_module.time, "sleep", lambda _delay: None)

    def build_payload() -> list[dict[str, str]]:
        raise ValueError("unable to locate pricing table")

    written = fetch_sources_module._write_scraped_snapshot(
        tmp_path, "provider_official.json", build_payload, attempts=3
    )

    assert written is False
    assert not (tmp_path / "provider_official.json").exists()
    assert "skipping provider_official.json" in capsys.readouterr().err


def test_write_scraped_snapshot_skips_when_the_page_is_gone(tmp_path: Path, monkeypatch, capsys) -> None:
    delays: list[float] = []
    monkeypatch.setattr(fetch_sources_module.time, "sleep", delays.append)
    calls: list[int] = []

    def build_payload() -> list[dict[str, str]]:
        calls.append(1)
        raise HTTPError("https://example.com/docs/models.md", 404, "Not Found", None, None)

    written = fetch_sources_module._write_scraped_snapshot(
        tmp_path, "provider_official.json", build_payload, attempts=3
    )

    assert written is False
    assert not (tmp_path / "provider_official.json").exists()
    assert "skipping provider_official.json" in capsys.readouterr().err
    # The fetch layer already retried, so a fetch failure is not retried again.
    assert len(calls) == 1
    assert delays == []


@pytest.mark.parametrize(("status", "expected_requests"), [(404, 1), (403, 1), (429, 3), (503, 3)])
def test_fetch_bytes_retries_only_transient_http_errors(monkeypatch, status: int, expected_requests: int) -> None:
    monkeypatch.setattr(fetch_sources_module.time, "sleep", lambda _delay: None)
    requests: list[int] = []

    def failing_urlopen(request, timeout: float):
        requests.append(1)
        raise HTTPError(request.full_url, status, "error", None, None)

    monkeypatch.setattr(fetch_sources_module, "urlopen", failing_urlopen)

    with pytest.raises(HTTPError):
        fetch_sources_module._fetch_bytes("https://example.com/models.md", retries=3)

    assert len(requests) == expected_requests


def test_write_optional_artificial_analysis_snapshot_skips_without_api_key(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("ARTIFICIAL_ANALYSIS_API_KEY", raising=False)

    written = fetch_sources_module._write_optional_artificial_analysis_snapshot(tmp_path)

    assert written is False
    assert not (tmp_path / "artificial_analysis").exists()


def test_write_optional_artificial_analysis_snapshot_writes_payload_and_metadata(tmp_path: Path, monkeypatch) -> None:
    captured: dict[str, object] = {}

    def fake_fetch_bytes(url: str, **kwargs) -> bytes:
        captured["url"] = url
        captured["headers"] = kwargs.get("headers")
        return b'{"status": 200, "data": []}'

    monkeypatch.setenv("ARTIFICIAL_ANALYSIS_API_KEY", "test-key")
    monkeypatch.setattr(fetch_sources_module, "_fetch_bytes", fake_fetch_bytes)

    written = fetch_sources_module._write_optional_artificial_analysis_snapshot(tmp_path)

    assert written is True
    assert captured["url"] == "https://artificialanalysis.ai/api/v2/data/llms/models"
    assert captured["headers"] == {"x-api-key": "test-key"}
    assert (tmp_path / "artificial_analysis" / "llms_models.json").read_text(encoding="utf-8") == '{"status": 200, "data": []}'
    assert '"llms_models": "https://artificialanalysis.ai/api/v2/data/llms/models"' in (
        tmp_path / "artificial_analysis" / "fetch_metadata.json"
    ).read_text(encoding="utf-8")


def test_write_livebench_snapshot_writes_payload_and_metadata(tmp_path: Path, monkeypatch) -> None:
    def fake_fetch_bytes(url: str, **kwargs) -> bytes:
        if url.endswith("table_2026_06_25.csv"):
            return b"model,code_generation\no3-pro,84.0\n"
        if url.endswith("categories_2026_06_25.json"):
            return b'{"Coding": ["code_generation"]}'
        raise AssertionError(f"unexpected url: {url}")

    monkeypatch.setattr(fetch_sources_module, "_fetch_bytes", fake_fetch_bytes)

    written = fetch_sources_module._write_livebench_snapshot(tmp_path)

    assert written is True
    assert json.loads((tmp_path / "livebench" / "table.json").read_text(encoding="utf-8")) == [
        {"model": "o3-pro", "code_generation": "84.0"}
    ]
    categories = json.loads((tmp_path / "livebench" / "categories.json").read_text(encoding="utf-8"))
    assert categories["Coding"] == ["code_generation"]
    metadata_text = (tmp_path / "livebench" / "fetch_metadata.json").read_text(encoding="utf-8")
    assert '"release": "2026-06-25"' in metadata_text
    assert '"table": "https://livebench.ai/v1/table_2026_06_25.csv"' in metadata_text
    assert '"categories": "https://livebench.ai/v1/categories_2026_06_25.json"' in metadata_text


def test_prune_orphan_models_moves_unreferenced_models_to_quarantine() -> None:
    registry = {
        "models": {
            "gpt-4o": {"display_name": "GPT-4o", "modes": ["chat"]},
            "stale-model": {"display_name": "Stale", "modes": ["chat"]},
        },
        "provider_models": {
            "openai/gpt-4o": {"model_ref": "gpt-4o", "enabled": True},
        },
    }
    quarantine: list[dict] = []

    build_registry_module._prune_orphan_models(registry, quarantine)

    assert set(registry["models"]) == {"gpt-4o"}
    assert quarantine == [
        {"source_model_id": "stale-model", "reason": "orphan-model-no-provider", "evidence_ref": None}
    ]


def test_check_registry_quality_rejects_provider_specific_model_ids() -> None:
    data = {
        "version": 1,
        "updated_at": "2026-03-23T00:00:00Z",
        "providers": {"bedrock": {"display_name": "AWS Bedrock"}},
        "models": {
            "anthropic.claude-opus-4-6-v1:0": {
                "display_name": "Bad",
                "modes": ["chat"],
            }
        },
        "provider_models": {},
    }

    errors = check_registry_quality(data)

    assert any("provider-specific model key" in error for error in errors)


def test_check_registry_quality_rejects_unknown_owned_by() -> None:
    data = {
        "version": 1,
        "updated_at": "2026-03-23T00:00:00Z",
        "providers": {"openai": {"display_name": "OpenAI"}},
        "models": {
            "gpt-4o": {
                "display_name": "GPT-4o",
                "modes": ["chat"],
                "owned_by": "unknown",
            }
        },
        "provider_models": {},
    }

    errors = check_registry_quality(data)

    assert any("owned_by" in error for error in errors)


def test_check_registry_quality_rejects_family_owned_by_mismatch() -> None:
    data = {
        "version": 1,
        "updated_at": "2026-03-23T00:00:00Z",
        "providers": {
            "anthropic": {"display_name": "Anthropic"},
            "gemini": {"display_name": "Gemini"},
        },
        "models": {
            "claude-3-5-haiku": {
                "display_name": "Claude 3.5 Haiku",
                "modes": ["chat"],
                "owned_by": "gemini",
            }
        },
        "provider_models": {
            "anthropic/claude-3-5-haiku": {"model_ref": "claude-3-5-haiku", "enabled": True}
        },
    }

    errors = check_registry_quality(data)

    assert any("inferred family owner 'anthropic'" in error for error in errors)


def test_check_registry_quality_rejects_provider_without_provider_models() -> None:
    data = {
        "version": 1,
        "updated_at": "2026-03-23T00:00:00Z",
        "providers": {
            "openai": {"display_name": "OpenAI"},
            "runway": {"display_name": "Runway"},
        },
        "models": {
            "gpt-4o": {
                "display_name": "GPT-4o",
                "modes": ["chat"],
                "owned_by": "openai",
            }
        },
        "provider_models": {
            "openai/gpt-4o": {"model_ref": "gpt-4o", "enabled": True}
        },
    }

    errors = check_registry_quality(data)

    assert any("runway: provider has zero provider_models" in error for error in errors)


def test_validate_accepts_provider_model_keys_with_openrouter_tilde_vendor_prefix(tmp_path: Path) -> None:
    data = {
        "version": 1,
        "updated_at": "2026-04-22T00:00:00Z",
        "providers": {
            "openrouter": {"display_name": "OpenRouter"},
        },
        "models": {
            "claude-opus-latest": {
                "display_name": "Claude Opus Latest",
                "modes": ["chat"],
            }
        },
        "provider_models": {
            "openrouter/~anthropic/claude-opus-latest": {
                "model_ref": "claude-opus-latest",
                "enabled": True,
            }
        },
    }
    models_path = tmp_path / "models.json"
    models_path.write_text(json.dumps(data), encoding="utf-8")

    schema_path = Path(__file__).resolve().parent.parent / "schema.json"

    errors = validate(models_path, schema_path)

    assert errors == []


def test_load_curated_config_reads_authority_files(tmp_path: Path) -> None:
    expected = {
        "providers": {"openai": {"display_name": "OpenAI"}},
        "source_policies": {
            "official_sources": ["openai", "anthropic", "gemini", "xai", "mistral", "cohere", "deepseek"],
            "aggregator_sources": ["litellm", "openrouter", "portkey", "llm_prices"],
            "field_authority": {
                "owned_by": ["official"],
                "display_name": ["official"],
                "pricing": ["official", "portkey", "llm_prices", "openrouter", "litellm"],
            },
        },
        "canonical_aliases": {"gpt-4o-mini": "gpt-4o-mini"},
        "rejections": {
            "exact_model_ids": ["sample_spec", "search_api", "model_router"],
            "prefixes": ["1024-x-1024/", "512-x-512/", "256-x-256/"],
        },
    }

    for name, payload in expected.items():
        (tmp_path / f"{name}.json").write_text(json.dumps(payload), encoding="utf-8")

    config = load_curated_config(tmp_path)
    assert config == {**expected, "catalogs": [], "overrides": []}


def test_build_registry_artifacts_promotes_grok_from_pydantic_catalog(tmp_path: Path) -> None:
    snapshot_dir = tmp_path / "snapshot"
    curated_dir = tmp_path / "curated"
    snapshot_dir.mkdir()
    curated_dir.mkdir()

    (curated_dir / "providers.json").write_text(
        json.dumps({"xai": {"display_name": "xAI"}}),
        encoding="utf-8",
    )
    (curated_dir / "source_policies.json").write_text(
        json.dumps(
            {
                "official_sources": ["xai"],
                "aggregator_sources": ["llm_prices", "pydantic_genai"],
                "field_authority": {
                    "owned_by": ["official", "pydantic_genai"],
                    "display_name": ["official", "pydantic_genai"],
                    "pricing": ["official", "pydantic_genai", "llm_prices"],
                },
            }
        ),
        encoding="utf-8",
    )
    (curated_dir / "canonical_aliases.json").write_text(json.dumps({}), encoding="utf-8")
    (curated_dir / "rejections.json").write_text(json.dumps({}), encoding="utf-8")

    (snapshot_dir / "fetch_metadata.json").write_text(
        json.dumps({"fetched_at": "2026-03-23T19:00:35Z", "sources": {}}),
        encoding="utf-8",
    )
    (snapshot_dir / "llm_prices_current.json").write_text(
        json.dumps(
            {
                "updated_at": "2026-03-23T19:00:35Z",
                "prices": [
                    {
                        "id": "grok-4",
                        "vendor": "xai",
                        "name": "Grok 4 ≤128k",
                        "input": 3,
                        "output": 15,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (snapshot_dir / "pydantic_genai_prices_v2.json").write_text(
        json.dumps(
            [
                {
                    "id": "x-ai",
                    "pricing_urls": ["https://docs.x.ai/docs/models"],
                    "models": [
                        {
                            "id": "grok-4-0709",
                            "name": "Grok 4",
                            "description": "Flagship model.",
                            "context_window": 256000,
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
        ),
        encoding="utf-8",
    )

    registry, report, quarantine = build_registry_module.build_registry_artifacts(
        snapshot_dir=snapshot_dir,
        curated_dir=curated_dir,
    )

    assert registry["updated_at"] == "2026-03-23T19:00:35Z"
    assert registry["models"]["grok-4"] == {
        "aliases": [
            "grok-4-0709",
            "grok-4-latest",
            "xai/grok-4",
            "xai/grok-4-0709",
            "xai/grok-4-latest",
        ],
        "behavior": {
            "default_reasoning_effort": "high",
            "reasoning_efforts": ["none", "minimal", "low", "medium", "high"],
            "thinking_mode": "default_on",
            "thinking_style": "effort",
        },
        "context_window": 256000,
        "description": "Flagship model.",
        "display_name": "Grok 4",
        "family": "grok",
        "modes": ["chat"],
        "owned_by": "xai",
        "pricing": {
            "cached_input_per_mtok": 0.75,
            "currency": "USD",
            "input_per_mtok": 3.0,
            "output_per_mtok": 15.0,
        },
        "source_url": "https://docs.x.ai/docs/models",
    }
    assert registry["provider_models"]["xai/grok-4"] == {
        "context_window": 256000,
        "enabled": True,
        "model_ref": "grok-4",
        "pricing": {
            "cached_input_per_mtok": 0.75,
            "currency": "USD",
            "input_per_mtok": 3.0,
            "output_per_mtok": 15.0,
        },
        # The catalog payload cites docs.x.ai, but we fetched the aggregator, so
        # the price is attributed there. The provider page stays on the
        # canonical model's source_url (asserted above).
        "pricing_source_url": PYDANTIC_GENAI_SOURCE_URL,
        "source_urls": ["https://llmprices.dev/", PYDANTIC_GENAI_SOURCE_URL],
    }
    assert registry["provider_models"]["xai/grok-4-0709"]["model_ref"] == "grok-4"
    assert registry["provider_models"]["xai/grok-4-latest"]["model_ref"] == "grok-4"
    assert not quarantine
    assert report["summary"]["quarantine_count"] == 0


def test_build_registry_artifacts_prefers_live_xai_docs_over_stale_pydantic_subset(tmp_path: Path) -> None:
    snapshot_dir = tmp_path / "snapshot"
    curated_dir = tmp_path / "curated"
    snapshot_dir.mkdir()
    curated_dir.mkdir()

    (curated_dir / "providers.json").write_text(
        json.dumps({"xai": {"display_name": "xAI"}}),
        encoding="utf-8",
    )
    (curated_dir / "source_policies.json").write_text(
        json.dumps(
            {
                "official_sources": ["xai"],
                "aggregator_sources": [],
                "field_authority": {
                    "owned_by": ["official"],
                    "display_name": ["official"],
                    "pricing": ["official"],
                },
            }
        ),
        encoding="utf-8",
    )
    (curated_dir / "canonical_aliases.json").write_text(json.dumps({}), encoding="utf-8")
    (curated_dir / "rejections.json").write_text(json.dumps({}), encoding="utf-8")

    (snapshot_dir / "fetch_metadata.json").write_text(
        json.dumps({"fetched_at": "2026-03-24T09:00:00Z", "sources": {}}),
        encoding="utf-8",
    )
    (snapshot_dir / "pydantic_genai_prices_v2.json").write_text(
        json.dumps(
            [
                {
                    "id": "x-ai",
                    "pricing_urls": ["https://docs.x.ai/docs/models"],
                    "models": [
                        {
                            "id": "grok-3",
                            "name": "Grok 3",
                            "match": {"or": [{"equals": "grok-3"}, {"equals": "grok-3-fast"}]},
                            "prices": {"input_mtok": 3, "output_mtok": 15},
                        },
                        {
                            "id": "grok-3-fast",
                            "name": "Grok 3 Fast",
                            "match": {"equals": "grok-3-fast"},
                            "prices": {"input_mtok": 5, "output_mtok": 25},
                        },
                    ],
                }
            ]
        ),
        encoding="utf-8",
    )
    (snapshot_dir / "xai_models_official.json").write_text(
        json.dumps(
            {
                "source_url": "https://docs.x.ai/developers/models?cluster=us-east-1",
                "language_models": [
                    {
                        "name": "grok-3",
                        "aliases": ["grok-3-fast"],
                        "maxPromptLength": 131072,
                        "promptTextTokenPrice": "$n30000",
                        "completionTextTokenPrice": "$n150000",
                    },
                    {
                        "name": "grok-4.20-0309-reasoning",
                        "aliases": ["grok-4.20"],
                        "maxPromptLength": 2000000,
                        "promptTextTokenPrice": "$n20000",
                        "completionTextTokenPrice": "$n60000",
                    },
                ],
                "image_generation_models": [
                    {
                        "name": "grok-imagine-image",
                        "aliases": [],
                        "imagePrice": "$n200000000",
                        "pricePerInputImage": "$n20000000",
                    }
                ],
                "video_generation_models": [
                    {
                        "name": "grok-imagine-video",
                        "aliases": [],
                        "resolutionPricing": [{"pricePerSecond": "$n500000000"}],
                        "pricePerInputImage": "$n20000000",
                        "pricePerInputVideoSecond": "$n100000000",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    registry, report, quarantine = build_registry_module.build_registry_artifacts(
        snapshot_dir=snapshot_dir,
        curated_dir=curated_dir,
    )

    assert "grok-3" in registry["models"]
    assert "grok-3-fast" not in registry["models"]
    assert "grok-4.20" in registry["models"]
    assert registry["models"]["grok-imagine-image"]["modes"] == ["image_generation"]
    assert registry["models"]["grok-imagine-video"]["modes"] == ["video_generation"]
    assert not quarantine
    assert report["summary"]["quarantine_count"] == 0


def test_curated_xai_grok_code_fast_aliases_route_stale_aggregator_records(tmp_path: Path) -> None:
    snapshot_dir = tmp_path / "snapshot"
    curated_dir = tmp_path / "curated"
    snapshot_dir.mkdir()
    curated_dir.mkdir()

    repo_curated_dir = Path(__file__).resolve().parent.parent / "registry" / "curated"
    canonical_aliases = load_curated_config(repo_curated_dir)["canonical_aliases"]

    (curated_dir / "providers.json").write_text(
        json.dumps({"xai": {"display_name": "xAI"}}),
        encoding="utf-8",
    )
    (curated_dir / "source_policies.json").write_text(
        json.dumps(
            {
                "official_sources": ["xai"],
                "aggregator_sources": ["litellm", "llm_prices", "portkey"],
                "field_authority": {
                    "owned_by": ["official"],
                    "display_name": ["official"],
                    "pricing": ["official", "portkey", "llm_prices", "litellm"],
                },
            }
        ),
        encoding="utf-8",
    )
    (curated_dir / "canonical_aliases.json").write_text(json.dumps(canonical_aliases), encoding="utf-8")
    (curated_dir / "rejections.json").write_text(json.dumps({}), encoding="utf-8")

    (snapshot_dir / "fetch_metadata.json").write_text(
        json.dumps({"fetched_at": "2026-05-25T15:15:22Z", "sources": {}}),
        encoding="utf-8",
    )
    (snapshot_dir / "xai_models_official.json").write_text(
        json.dumps(
            {
                "source_url": "https://docs.x.ai/developers/models/grok-build-0.1",
                "language_models": [
                    {
                        "name": "grok-build-0.1",
                        "aliases": ["grok-code-fast-1", "grok-code-fast", "grok-code-fast-1-0825"],
                        "maxPromptLength": 256000,
                        "promptTextTokenPrice": "$n10000",
                        "cachedPromptTokenPrice": "$n2000",
                        "completionTextTokenPrice": "$n20000",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (snapshot_dir / "litellm_model_prices.json").write_text(
        json.dumps(
            {
                "xai/grok-code-fast": {
                    "litellm_provider": "xai",
                    "mode": "chat",
                    "input_cost_per_token": 2e-7,
                    "output_cost_per_token": 1.5e-6,
                    "source": "https://docs.x.ai/docs/models",
                },
                "xai/grok-code-fast-1": {
                    "litellm_provider": "xai",
                    "mode": "chat",
                    "input_cost_per_token": 2e-7,
                    "output_cost_per_token": 1.5e-6,
                    "source": "https://docs.x.ai/docs/models",
                },
                "xai/grok-code-fast-1-0825": {
                    "litellm_provider": "xai",
                    "mode": "chat",
                    "input_cost_per_token": 2e-7,
                    "output_cost_per_token": 1.5e-6,
                    "source": "https://docs.x.ai/docs/models",
                },
            }
        ),
        encoding="utf-8",
    )

    registry, _, quarantine = build_registry_module.build_registry_artifacts(
        snapshot_dir=snapshot_dir,
        curated_dir=curated_dir,
    )

    assert "grok-build-0.1" in registry["models"]
    assert "grok-code-fast" not in registry["models"]
    assert "grok-code-fast-1" not in registry["models"]
    assert "grok-code-fast-1-0825" not in registry["models"]
    assert registry["models"]["grok-build-0.1"]["aliases"] == [
        "grok-code-fast",
        "grok-code-fast-1",
        "grok-code-fast-1-0825",
        "xai/grok-build-0.1",
        "xai/grok-code-fast",
        "xai/grok-code-fast-1",
        "xai/grok-code-fast-1-0825",
    ]
    assert registry["provider_models"]["xai/grok-build-0.1"]["model_ref"] == "grok-build-0.1"
    assert registry["provider_models"]["xai/grok-code-fast"]["model_ref"] == "grok-build-0.1"
    assert registry["provider_models"]["xai/grok-code-fast-1"]["model_ref"] == "grok-build-0.1"
    assert registry["provider_models"]["xai/grok-code-fast-1-0825"]["model_ref"] == "grok-build-0.1"
    assert check_registry_quality(registry) == []
    assert not quarantine


def _registry_with_pricing(pricing: dict) -> dict:
    return {
        "version": 1,
        "updated_at": "2026-08-16T00:00:00Z",
        "providers": {"deepseek": {"display_name": "DeepSeek"}},
        "models": {
            "deepseek-v4-flash": {
                "display_name": "DeepSeek V4 Flash",
                "modes": ["chat"],
            }
        },
        "provider_models": {
            "deepseek/deepseek-v4-flash": {
                "model_ref": "deepseek-v4-flash",
                "enabled": True,
                "pricing": pricing,
            }
        },
    }


def test_validate_accepts_pricing_time_windows(tmp_path: Path) -> None:
    data = _registry_with_pricing(
        {
            "currency": "USD",
            "input_per_mtok": 0.44,
            "output_per_mtok": 1.32,
            "time_windows": [
                {
                    "label": "off_peak",
                    "utc_ranges": [
                        {"start": "04:00", "end": "06:00"},
                        {"start": "10:00", "end": "01:00"},
                    ],
                    "pricing": {"input_per_mtok": 0.22, "output_per_mtok": 0.66},
                }
            ],
        }
    )
    models_path = tmp_path / "models.json"
    models_path.write_text(json.dumps(data), encoding="utf-8")

    schema_path = Path(__file__).resolve().parent.parent / "schema.json"

    assert validate(models_path, schema_path) == []


def _validate_utc_ranges(tmp_path: Path, utc_ranges: list[dict[str, object]]) -> list[str]:
    data = _registry_with_pricing(
        {
            "currency": "USD",
            "input_per_mtok": 0.44,
            "time_windows": [
                {"label": "off_peak", "utc_ranges": utc_ranges, "pricing": {"input_per_mtok": 0.22}}
            ],
        }
    )
    models_path = tmp_path / "models.json"
    models_path.write_text(json.dumps(data), encoding="utf-8")
    schema_path = Path(__file__).resolve().parent.parent / "schema.json"
    return validate(models_path, schema_path)


def test_validate_accepts_day_limited_pricing_time_window_ranges(tmp_path: Path) -> None:
    assert (
        _validate_utc_ranges(
            tmp_path,
            [
                {"days": ["mon", "tue", "wed", "thu", "fri"], "start": "10:00", "end": "24:00"},
                {"days": ["sat", "sun"], "start": "00:00", "end": "24:00"},
            ],
        )
        == []
    )


@pytest.mark.parametrize(
    "utc_range",
    [
        {"days": ["saturday"], "start": "00:00", "end": "24:00"},
        {"days": [], "start": "00:00", "end": "24:00"},
        {"days": ["sat", "sat"], "start": "00:00", "end": "24:00"},
        {"start": "24:00", "end": "01:00"},
        {"start": "00:00", "end": "24:30"},
    ],
)
def test_validate_rejects_malformed_pricing_time_window_range(
    tmp_path: Path, utc_range: dict[str, object]
) -> None:
    assert _validate_utc_ranges(tmp_path, [utc_range]) != []


def test_validate_rejects_malformed_pricing_time_windows(tmp_path: Path) -> None:
    data = _registry_with_pricing(
        {
            "currency": "USD",
            "input_per_mtok": 0.44,
            "time_windows": [
                {
                    "label": "off_peak",
                    "utc_ranges": [{"start": "25:00", "end": "01:00"}],
                    "pricing": {"input_per_mtok": 0.22},
                }
            ],
        }
    )
    models_path = tmp_path / "models.json"
    models_path.write_text(json.dumps(data), encoding="utf-8")

    schema_path = Path(__file__).resolve().parent.parent / "schema.json"

    assert validate(models_path, schema_path) != []


def test_build_registry_artifacts_prefers_provider_pricing_over_pydantic_aggregator(tmp_path: Path) -> None:
    """Regression guard for GoModel#892.

    ``pydantic_genai_prices_v2.json`` is a third-party aggregator that shares the
    catalog normalizer with the ``*_official`` scrapers. While it was labelled
    ``"official"`` it took rank 0 in ``field_authority`` and a stale row
    published an OpenAI base price 5x high, even though portkey reported the
    real one -- and ``pricing_source_url`` still credited the OpenAI docs page
    that nothing had read.
    """
    snapshot_dir = tmp_path / "snapshot"
    curated_dir = tmp_path / "curated"
    snapshot_dir.mkdir()
    (snapshot_dir / "portkey").mkdir(parents=True)
    curated_dir.mkdir()

    (curated_dir / "providers.json").write_text(
        json.dumps({"openai": {"display_name": "OpenAI"}}),
        encoding="utf-8",
    )
    (curated_dir / "source_policies.json").write_text(
        json.dumps(
            {
                "official_sources": ["openai"],
                "aggregator_sources": ["portkey", "pydantic_genai"],
                "field_authority": {
                    "owned_by": ["official", "pydantic_genai"],
                    "display_name": ["official", "pydantic_genai"],
                    "pricing": ["official", "portkey", "pydantic_genai"],
                },
            }
        ),
        encoding="utf-8",
    )
    (curated_dir / "canonical_aliases.json").write_text(json.dumps({}), encoding="utf-8")
    (curated_dir / "rejections.json").write_text(json.dumps({}), encoding="utf-8")

    (snapshot_dir / "fetch_metadata.json").write_text(
        json.dumps({"fetched_at": "2026-09-12T09:00:00Z", "sources": {}}),
        encoding="utf-8",
    )
    (snapshot_dir / "pydantic_genai_prices_v2.json").write_text(
        json.dumps(
            [
                {
                    "id": "openai",
                    "pricing_urls": ["https://developers.openai.com/api/docs/pricing"],
                    "models": [
                        {
                            "id": "gpt-5.6-luna",
                            "name": "GPT-5.6 Luna",
                            "context_window": 1_050_000,
                            "match": {"or": [{"equals": "gpt-5.6-luna"}]},
                            "prices": {"input_mtok": 1, "output_mtok": 6},
                        }
                    ],
                }
            ]
        ),
        encoding="utf-8",
    )
    (snapshot_dir / "portkey" / "openai.json").write_text(
        json.dumps(
            {
                "gpt-5.6-luna": {
                    "pricing_config": {
                        "pay_as_you_go": {
                            "request_token": {"price": 2e-05},
                            "response_token": {"price": 0.00012},
                        },
                        "batch_config": {
                            "request_token": {"price": 1e-05},
                            "response_token": {"price": 6e-05},
                        },
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    registry = build_registry(snapshot_dir=snapshot_dir, curated_dir=curated_dir)

    pricing = registry["provider_models"]["openai/gpt-5.6-luna"]["pricing"]
    assert pricing["input_per_mtok"] == 0.2
    assert pricing["output_per_mtok"] == 1.2
    # Batch stays a plausible fraction of the base price instead of the 10%
    # that pairing portkey's batch rate with the aggregator's base produced.
    assert pricing["batch_input_per_mtok"] == 0.1
    assert pricing["batch_output_per_mtok"] == 0.6
    # Provenance names the source the price actually came from.
    assert registry["provider_models"]["openai/gpt-5.6-luna"]["pricing_source_url"] == (
        "https://configs.portkey.ai/pricing/openai.json"
    )
