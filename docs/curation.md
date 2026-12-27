# Curating the Registry

The aggregated sources are a starting point, not the truth. They lag provider
price changes, file prices under the wrong unit, and do not cover every
provider. Curation closes that gap with three things the build applies on top
of the aggregated data, and one report that says where to look next.

## Daily Routine

```bash
python scripts/build_registry.py --report-md tmp/build/report.md
python scripts/validate.py
python scripts/audit_registry.py
python -m pytest -q
```

Then act on what the two reports say:

| Report line | What to do |
|---|---|
| `Redundant Overrides` (build report) | The sources caught up. Delete the entry from `overrides.json`. |
| `Overrides Without A Target` (build report) | The model left the sources. Delete the entry, or fix its key. |
| `Curated Data Due For Re-verification` (audit) | Open the listed pricing page, compare, update the file and its `verified_at`. |
| `Providers Without Models` (audit) | A scraper or catalog broke. Fix it before publishing. |
| `Prices To Check By Hand` (audit) | Compare with the provider's page. Add an override if the registry is wrong. |
| `Implausible Prices Dropped` (build report) | Nothing, unless a real price was dropped. Then raise the limit in `pipeline/sanitize.py`. |

Use `--no-fetch` to rebuild from the last snapshots while editing curated files.

When a provider announces a price change, a new model or a retirement, do not
wait for the aggregators: add an override or update the catalog the same day.

## Curated Catalogs

`registry/curated/catalogs/<provider>.json` is a hand-verified copy of what a
provider publishes about its models. Use one for a provider no aggregator
tracks, or to add models the aggregators miss.

```json
{
  "provider": "coreweave",
  "kind": "reseller",
  "pricing_urls": ["https://www.coreweave.com/forge-pricing/inference-agents"],
  "model_urls": ["https://docs.coreweave.com/inference/models"],
  "verified_at": "2026-12-01",
  "models": [
    {
      "id": "openai/gpt-oss-120b",
      "name": "OpenAI GPT OSS 120B",
      "mode": "chat",
      "context_window": 131000,
      "modalities": { "input": ["text"], "output": ["text"] },
      "capabilities": { "reasoning": true },
      "prices": { "input_mtok": 0.03, "output_mtok": 0.17, "cache_read_mtok": 0.03 }
    }
  ]
}
```

- `kind` is `vendor` when the provider builds the models (its rows describe
  the canonical model too) and `reseller` when it hosts other vendors' models
  (its rows feed `provider_models`, and describe the canonical model only
  when no other source does). A reseller's clean `provider/model` alias is
  kept for lookup, but it does not replace capabilities, modalities, or
  limits that another source already publishes. A vendor catalog row whose
  id belongs to another vendor is treated as a reseller row. If that host id differs from
  the canonical key only by punctuation, the build still admits the model
  from the catalog when no other source describes it. Give a subscription product
  its own `canonical` keys, so its entries do not inherit another API's
  per-token prices.
- `id` is the exact string the provider's API accepts. The canonical key
  defaults to the last path segment, lower-cased; set `canonical` when that is
  not the registry's spelling (`"id": "k3"`, `"canonical": "kimi-k3"`).
- `prices` are USD. Token prices are per million tokens: `input_mtok`,
  `output_mtok`, `cache_read_mtok`, `cache_write_mtok`, `input_image_mtok`,
  `output_image_mtok`, and `tiers` for prices that depend on prompt size
  (`[{"up_to_tokens": 512000, "input_mtok": 0.3, "output_mtok": 1.2}, ...]`).
  Unit prices: `per_image`, `per_request`, `per_page`,
  `per_second_input`, `per_second_output`, `per_character_input`.
- Record only what the provider's page states. Leave a field out rather than
  guess, and put anything that does not fit a field in `notes`.
- Add the provider to `providers.json`, and to `official_sources` in
  `source_policies.json` when it is a vendor.

## Overrides

`registry/curated/overrides.json` corrects single values the sources get
wrong, for providers that are otherwise covered.

```json
{
  "key": "openai/gpt-realtime",
  "set": { "pricing.cached_input_per_mtok": 0.4 },
  "unset": ["pricing.cache_write_per_mtok"],
  "source_url": "https://developers.openai.com/api/docs/pricing",
  "verified_at": "2026-12-01"
}
```

- `key` is a `provider_models` key. The entry patches that record. It also
  patches the canonical model when the key names that model (`openai/gpt-4o`,
  not a dated or preview id that shares it) and the provider owns the model or
  is the only one serving it. Force either side with `"scope": "provider"` or
  `"model"`.
- `set` uses dotted paths; `unset` removes a value the provider does not
  publish. `deprecation_date` is the day the model stops working.
- `source_url` must be the provider's own page, read on `verified_at`.

## What the Build Fixes by Itself

- Negative prices, per-token prices of $1000 or more per million tokens, and
  cache-hit prices above the input price are dropped (`pipeline/sanitize.py`).
- Provider-specific ids are mapped to canonical models: Bedrock's
  `us.amazon.nova-pro-v1:0`, a host's `moonshotai/Kimi-K2.5`, Vertex's
  `claude-haiku-4-5@20251001` (`pipeline/canonical.py`).
- A host's respelling of a model that already has a plain name is folded into
  it: `glm-5p3` (Fireworks), `FW-GLM-5.3` (Azure) and `zai-glm-5-3` (Mistral)
  are all `glm-5.3` (`merge_host_spelling_clusters` in `pipeline/resolve.py`).
- Canonical keys are lower-case; the provider's own spelling stays available
  as an alias and as a `provider_models` key.
- Records are made to agree with themselves: image, audio or video input
  implies the matching capability, a name such as `*-embedding-*` or `*-tts`
  corrects a default `chat` mode, and embedding models carry no output price
  (`pipeline/consistency.py`).

- A deployment-tier offering (`:free`, `:tee`) keeps its own price and does not
  feed the canonical model's price when a base offering is priced.

`-latest` aliases and dated snapshots stay separate models on purpose: an
alias can point at a newer snapshot with a different price.

`registry/curated/canonical_aliases.json` maps an id to a canonical key. Key an
entry `provider/model` (`"mistral/codestral-latest": "codestral-2508"`) to
override an aggregator's hint for that one provider's id. Such an id shares the
canonical model's metadata and keeps its own `provider_models` entry.

## Verifying a Provider

Read the provider's pricing page and model list, not a search result or a
reseller. For each model compare input, output, cached input and cache write
prices, the context window, the maximum output, the modes and the retirement
date. Check prices in their published unit: rerank is often per search, OCR
per page, transcription per minute. Note promotional and scheduled prices in
the entry so the next check knows when to expect a change.
