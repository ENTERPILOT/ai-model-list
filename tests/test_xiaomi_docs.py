from pipeline.xiaomi_docs import build_xiaomi_models_snapshot


SOURCE_URL = "https://mimo.mi.com/docs/en-US/price/pay-as-you-go.md"
MODEL_SOURCE_URL = "https://mimo.mi.com/docs/en-US/quick-start/summary/model.md"

PRICING_MARKDOWN = """
# API Pricing

### Domestic Pricing of the Model

<table>
<tr><th></th><th>**Input (Cache Hit)**</th><th>**Input (Cache Miss)**</th><th>**Output**</th></tr>
<tr><td>`mimo-v2.5`</td><td>¥0.02</td><td>¥1.00</td><td>¥2.00</td></tr>
</table>

### Overseas Pricing of the Model

**MiMo-V2.5 Series**

<table>
<thead>
<tr>
<th></th>
<th>**Input (Cache Hit)**</th>
<th>**Input (Cache Miss)**</th>
<th>**Output**</th>
</tr>
</thead>
<tbody>
<tr>
<td>`mimo-v2.5-pro`</td>
<td><p>$0.0036</p></td>
<td><p>$0.435</p></td>
<td><p>$0.87</p></td>
</tr>
<tr>
<td>`mimo-v2.5`</td>
<td><p>$0.0028</p></td>
<td><p>$0.14</p></td>
<td><p>$0.28</p></td>
</tr>
</tbody>
</table>
"""

PRICING_MARKDOWN_V26 = """
# API Pricing

### Overseas Pricing of the Model

**Language Models**

<table>
<thead>
<tr>
<th>**Inference Type**</th>
<th>**Model Name**</th>
<th>**Input (Cache Hit)**</th>
<th>**Input (Cache Miss)**</th>
<th>**Output**</th>
</tr>
</thead>
<tbody>
<tr>
<td rowspan="3">**Real-time API**</td>
<td>`mimo-v2.6-pro`</td>
<td>$0.0036</td>
<td>$0.435</td>
<td>$0.87</td>
</tr>
<tr>
<td>`mimo-v2.6-flash`</td>
<td>$0.0028</td>
<td>$0.14</td>
<td>$0.28</td>
</tr>
<tr>
<td>`mimo-v2.6-pro-ultraspeed`</td>
<td>$0.036</td>
<td>$4.35</td>
<td>$8.7</td>
</tr>
<tr>
<td rowspan="3">**Batch API**</td>
<td>`mimo-v2.6-pro`</td>
<td>$0.0018</td>
<td>$0.2175</td>
<td>$0.435</td>
</tr>
<tr>
<td>`mimo-v2.6-flash`</td>
<td>$0.0014</td>
<td>$0.07</td>
<td>$0.14</td>
</tr>
<tr>
<td>`mimo-v2.6-batch-only`</td>
<td>$0.001</td>
<td>$0.05</td>
<td>$0.10</td>
</tr>
</tbody>
</table>
"""

PRICING_MARKDOWN_BATCH_FIRST = """
# API Pricing

### Overseas Pricing of the Model

<table>
<thead>
<tr>
<th>**Inference Type**</th>
<th>**Model Name**</th>
<th>**Input (Cache Hit)**</th>
<th>**Input (Cache Miss)**</th>
<th>**Output**</th>
</tr>
</thead>
<tbody>
<tr>
<td rowspan="2">**Batch API**</td>
<td>`mimo-v2.6-pro`</td>
<td>$0.0018</td>
<td>$0.2175</td>
<td>$0.435</td>
</tr>
<tr>
<td>`mimo-v2.6-batch-only`</td>
<td>$0.001</td>
<td>$0.05</td>
<td>$0.10</td>
</tr>
<tr>
<td>**Real-time API**</td>
<td>`mimo-v2.6-pro`</td>
<td>$0.0036</td>
<td>$0.435</td>
<td>$0.87</td>
</tr>
</tbody>
</table>
"""


def test_build_xiaomi_models_snapshot_parses_overseas_mimo_v25_prices() -> None:
    payload = build_xiaomi_models_snapshot(
        PRICING_MARKDOWN,
        SOURCE_URL,
        model_source_url=MODEL_SOURCE_URL,
    )

    assert payload[0]["id"] == "xiaomi"
    assert payload[0]["pricing_urls"] == [SOURCE_URL]
    assert payload[0]["model_urls"] == [MODEL_SOURCE_URL]

    models = {model["id"]: model for model in payload[0]["models"]}
    assert models["mimo-v2.5"] == {
        "id": "mimo-v2.5",
        "name": "Xiaomi MiMo V2.5",
        "mode": "chat",
        "context_window": 1_000_000,
        "max_output_tokens": 128_000,
        "deprecation_date": "2026-10-21",
        "prices": {
            "input_mtok": 0.14,
            "cache_read_mtok": 0.0028,
            "output_mtok": 0.28,
        },
    }
    assert models["mimo-v2.5-pro"]["prices"] == {
        "input_mtok": 0.435,
        "cache_read_mtok": 0.0036,
        "output_mtok": 0.87,
    }


def test_build_xiaomi_models_snapshot_parses_overseas_mimo_v26_realtime_rows_only() -> None:
    payload = build_xiaomi_models_snapshot(
        PRICING_MARKDOWN_V26,
        SOURCE_URL,
        model_source_url=MODEL_SOURCE_URL,
    )

    raw_models = payload[0]["models"]
    assert [model["id"] for model in raw_models] == [
        "mimo-v2.6-pro",
        "mimo-v2.6-flash",
        "mimo-v2.6-pro-ultraspeed",
    ]
    models = {model["id"]: model for model in raw_models}
    assert models["mimo-v2.6-pro"] == {
        "id": "mimo-v2.6-pro",
        "name": "Xiaomi MiMo V2.6 Pro",
        "mode": "chat",
        "context_window": 1_000_000,
        "max_output_tokens": 128_000,
        "prices": {
            "input_mtok": 0.435,
            "cache_read_mtok": 0.0036,
            "output_mtok": 0.87,
        },
    }
    assert models["mimo-v2.6-flash"]["prices"] == {
        "input_mtok": 0.14,
        "cache_read_mtok": 0.0028,
        "output_mtok": 0.28,
    }
    assert models["mimo-v2.6-pro-ultraspeed"]["prices"] == {
        "input_mtok": 4.35,
        "cache_read_mtok": 0.036,
        "output_mtok": 8.7,
    }


def test_build_xiaomi_models_snapshot_skips_batch_rows_even_when_listed_before_realtime() -> None:
    payload = build_xiaomi_models_snapshot(
        PRICING_MARKDOWN_BATCH_FIRST,
        SOURCE_URL,
        model_source_url=MODEL_SOURCE_URL,
    )

    assert payload[0]["models"] == [
        {
            "id": "mimo-v2.6-pro",
            "name": "Xiaomi MiMo V2.6 Pro",
            "mode": "chat",
            "context_window": 1_000_000,
            "max_output_tokens": 128_000,
            "prices": {
                "input_mtok": 0.435,
                "cache_read_mtok": 0.0036,
                "output_mtok": 0.87,
            },
        }
    ]
