"""Infer model family, missing owned_by slugs, and sparse runtime behavior traits.

GoModel reads ``family``, ``owned_by``, and ``behavior`` to adapt requests
without hardcoding per-model prefix tables in Go. This stage runs after
consistency normalization and curated ``overrides.json`` (so overridden modes
are honored) while preserving any explicit override keys already present.
"""

from __future__ import annotations

import re
from typing import Any

from pipeline.consistency import TEXT_MODES
from pipeline.normalize import infer_owned_by

FAMILY_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"^claude(?:[-.]|$)"), "claude"),
    (re.compile(r"^gpt-oss(?:[-.]|$)"), "gpt-oss"),
    (re.compile(r"^gpt-image(?:[-.]|$)"), "gpt-image"),
    (re.compile(r"^dall-e(?:[-.]|$)"), "dall-e"),
    (re.compile(r"^whisper(?:[-.]|$)"), "whisper"),
    (re.compile(r"^o[134](?:[-.]|$)"), "o-series"),
    (re.compile(r"^(?:chatgpt|gpt(?!(?:[-.\s](?:j(?:t)?(?:[-.\s]|$)|neo))))(?:[-.]|$)"), "gpt"),
    (re.compile(r"^gemini(?:[-.]|$)"), "gemini"),
    (re.compile(r"^gemma(?:[-.\d]|$)"), "gemma"),
    (re.compile(r"^imagen(?:[-.]|$)"), "imagen"),
    (re.compile(r"^veo(?:[-.]|$)"), "veo"),
    (re.compile(r"^deepseek-r1-distill-qwen"), "qwen"),
    (re.compile(r"^deepseek-r1-distill-llama"), "llama"),
    (re.compile(r"^(?:qwen|qwq)(?:[-.\d]|$)"), "qwen"),
    (re.compile(r"^kimi(?:[-.]|$)"), "kimi"),
    (re.compile(r"^(?:deepseek|mai-ds)(?:[-.]|$)"), "deepseek"),
    (re.compile(r"^glm(?:[-.\d]|$)"), "glm"),
    (re.compile(r"^(?:minimax|hailuo)(?:[-.]|$)"), "minimax"),
    (re.compile(r"^(?:llama|meta-llama)(?:[-.\d]|$)"), "llama"),
    (
        re.compile(
            r"^(?:codestral|devstral|magistral|ministral|mistral|mixtral|open-mistral|pixtral)(?:[-.]|$)"
        ),
        "mistral",
    ),
    (re.compile(r"^grok(?:[-.]|$)"), "grok"),
    (re.compile(r"^command(?:[-.]|$)"), "command"),
    (re.compile(r"^mimo(?:[-.]|$)"), "mimo"),
    (re.compile(r"^(?:amazon[-.])?nova(?:[-.]|$)"), "nova"),
)

_CLAUDE_ADAPTIVE_PREFIXES = (
    "claude-fable-5",
    "claude-mythos-5",
    "claude-opus-5",
    "claude-sonnet-5",
    "claude-haiku-5-5",
    "claude-opus-4-8",
    "claude-opus-4-7",
    "claude-opus-4-6",
    "claude-sonnet-4-6",
)
_CLAUDE_SAMPLING_REJECTED_PREFIXES = (
    "claude-fable-5",
    "claude-mythos-5",
    "claude-opus-5",
    "claude-sonnet-5",
    "claude-haiku-5-5",
    "claude-opus-4-8",
    "claude-opus-4-7",
)
_CLAUDE_FORCED_TOOL_CHOICE_REJECTED_PREFIXES = (
    "claude-fable-5-1",
    "claude-fable-5-2",
    "claude-mythos-5-1",
    "claude-mythos-5-2",
    "claude-opus-5-5",
    "claude-sonnet-5-5",
)
_CLAUDE_DEFAULT_THINKING_PREFIXES = (
    "claude-opus-5",
    "claude-sonnet-5",
    "claude-haiku-5-5",
)
_CLAUDE_DISABLED_THINKING_REJECTED_PREFIXES = (
    "claude-opus-5-5",
    "claude-sonnet-5-5",
)
_CLAUDE_ALWAYS_THINKING_PREFIXES = (
    "claude-fable-5",
    "claude-mythos-5",
    "claude-opus-5-5",
)
_CLAUDE_XHIGH_REJECTED_PREFIXES = (
    "claude-opus-4-6",
    "claude-sonnet-4-6",
)
_CLAUDE_MID_TURN_SYSTEM_PREFIXES = (
    "claude-fable-5",
    "claude-mythos-5",
    "claude-opus-4-8",
    "claude-opus-5",
    "claude-sonnet-5",
    "claude-haiku-5-5",
)
_CLAUDE_FLOATING_LATEST_TARGETS = {
    "claude-fable-latest": "claude-fable-5-2",
    "claude-mythos-latest": "claude-mythos-5-2",
    "claude-opus-latest": "claude-opus-5-5",
    "claude-sonnet-latest": "claude-sonnet-5-5",
    "claude-haiku-latest": "claude-haiku-5-5",
}
_HOST_DECIMAL_P_RE = re.compile(r"(?<=\d)p(?=\d)")
_MINIMAX_REASONING_MODELS = frozenset(
    {
        "minimax-m2",
        "minimax-m2.5",
        "minimax-m2.5-highspeed",
        "minimax-m2.7",
        "minimax-m2.7-highspeed",
        "minimax-m3",
        "minimax-m4",
    }
)


def _matches_prefix(model_id: str, prefixes: tuple[str, ...]) -> bool:
    return any(model_id == prefix or model_id.startswith(f"{prefix}-") for prefix in prefixes)


def _fold_separators(model_id: str) -> str:
    return model_id.lower().replace(".", "-").replace("_", "-")


def _normalize_host_version(model_id: str) -> str:
    return _HOST_DECIMAL_P_RE.sub(".", model_id.lower())


def _gpt_version(model_id: str) -> tuple[int, int] | None:
    if not model_id.startswith("gpt-"):
        return None
    rest = model_id[4:]
    match = re.match(r"^(\d+)(?:[.-](\d{1,2})(?=-|$))?(?:$|-)", rest)
    if not match:
        return None
    return int(match.group(1)), int(match.group(2) or 0)


def _gemini_generation(model_id: str) -> tuple[int, int] | None:
    if not model_id.startswith("gemini-"):
        return None
    version = model_id[7:].split("-", 1)[0]
    match = re.match(r"^(\d+)(?:\.(\d+))?$", version)
    if not match:
        return None
    return int(match.group(1)), int(match.group(2) or 0)


def _qwen_minor(model_id: str) -> int:
    if "qwen3." not in model_id:
        return 0
    rest = model_id.split("qwen3.", 1)[1]
    match = re.match(r"^(\d+)", rest)
    return int(match.group(1)) if match else 0


def infer_family(model_key: str) -> str | None:
    normalized = model_key.strip().lower()
    for pattern, family in FAMILY_PATTERNS:
        if pattern.search(normalized):
            return family
    return None


def infer_model_behavior(model_key: str, model: dict[str, Any]) -> dict[str, Any] | None:
    modes = set(model.get("modes") or [])
    if not (TEXT_MODES & modes):
        return None

    m = model_key.strip().lower()
    vn = _normalize_host_version(m)
    folded = _fold_separators(vn)
    family = model.get("family") or infer_family(m)
    caps = model.get("capabilities") or {}
    has_reasoning = caps.get("reasoning") is True
    out: dict[str, Any] = {}

    if family == "claude":
        # Resolve floating unversioned -latest aliases to their current generation,
        # and normalize dotted spellings (e.g. claude-opus-4.6 -> claude-opus-4-6).
        cm = _fold_separators(_CLAUDE_FLOATING_LATEST_TARGETS.get(m, vn))
        is_unversioned_latest = cm.endswith("-latest") and not re.search(r"-\d", cm)
        if "fable-5" in cm or "mythos-5" in cm:
            out["prompt_cache_min_tokens"] = 512
        elif "mythos-preview" in cm or "opus-4-7" in cm:
            out["prompt_cache_min_tokens"] = 2048
        elif "haiku-4-5" in cm or "opus-4-5" in cm or "opus-4-6" in cm:
            out["prompt_cache_min_tokens"] = 4096
        elif "haiku" in cm:
            out["prompt_cache_min_tokens"] = 2048
        else:
            out["prompt_cache_min_tokens"] = 1024

        if not is_unversioned_latest:
            if _matches_prefix(cm, _CLAUDE_SAMPLING_REJECTED_PREFIXES):
                out["sampling"] = "none"
            else:
                out["sampling"] = "exclusive_temp_top_p"

        if _matches_prefix(cm, _CLAUDE_FORCED_TOOL_CHOICE_REJECTED_PREFIXES):
            out["forced_tool_choice"] = False

        if _matches_prefix(cm, _CLAUDE_MID_TURN_SYSTEM_PREFIXES):
            out["mid_turn_system_messages"] = True

        if _matches_prefix(cm, _CLAUDE_ADAPTIVE_PREFIXES):
            out["thinking_style"] = "adaptive"
            if _matches_prefix(cm, _CLAUDE_ALWAYS_THINKING_PREFIXES):
                out["thinking_mode"] = "always_on"
                out["default_reasoning_effort"] = "high"
            elif _matches_prefix(cm, _CLAUDE_DEFAULT_THINKING_PREFIXES) and not _matches_prefix(
                cm, _CLAUDE_DISABLED_THINKING_REJECTED_PREFIXES
            ):
                out["thinking_mode"] = "default_on"
                out["default_reasoning_effort"] = "high"
            else:
                out["thinking_mode"] = "on_demand"

            if _matches_prefix(cm, _CLAUDE_XHIGH_REJECTED_PREFIXES):
                out["reasoning_efforts"] = ["low", "medium", "high", "max"]
            else:
                out["reasoning_efforts"] = ["low", "medium", "high", "xhigh", "max"]
        elif not is_unversioned_latest and (
            has_reasoning or cm.startswith(("claude-3-7", "claude-sonnet-4", "claude-opus-4", "claude-haiku-4-5"))
        ):
            out["thinking_mode"] = "on_demand"
            out["thinking_style"] = "budget"
            out["min_thinking_budget"] = 1024
        elif not is_unversioned_latest and not has_reasoning:
            out["thinking_mode"] = "unsupported"

    elif family == "o-series":
        out["prompt_cache_min_tokens"] = 1024
        out["thinking_mode"] = "always_on"
        out["thinking_style"] = "effort"
        out["reasoning_efforts"] = ["low", "medium", "high"]
        out["default_reasoning_effort"] = "medium"
        out["sampling"] = "when_reasoning_off"
        out["stop_sequences"] = "emulated"
        out["uses_max_completion_tokens"] = True

    elif family == "gpt":
        out["prompt_cache_min_tokens"] = 1024
        if "gpt-5.6" in vn or "gpt-5-6" in folded:
            out["explicit_prompt_cache"] = True
        ver = _gpt_version(vn)
        if ver is not None and ver[0] >= 5:
            major, minor = ver
            out["thinking_style"] = "effort"
            out["sampling"] = "when_reasoning_off"
            out["stop_sequences"] = "emulated"
            out["uses_max_completion_tokens"] = True
            if major > 5 or (major == 5 and minor >= 6):
                out["chat_tools_require_no_reasoning"] = True
            rejects_no_reasoning = (major == 6 and minor == 1) or folded.startswith("gpt-6-astra")
            if major == 5 and minor == 0:
                out["thinking_mode"] = "always_on"
                out["reasoning_efforts"] = ["minimal", "low", "medium", "high"]
                out["default_reasoning_effort"] = "medium"
            elif major == 5 and minor == 1:
                out["thinking_mode"] = "default_on"
                out["reasoning_efforts"] = ["none", "low", "medium", "high"]
                out["default_reasoning_effort"] = "medium"
            elif rejects_no_reasoning:
                out["thinking_mode"] = "always_on"
                out["reasoning_efforts"] = ["low", "medium", "high", "xhigh"]
                out["default_reasoning_effort"] = "medium"
            else:
                out["thinking_mode"] = "default_on"
                out["reasoning_efforts"] = ["none", "low", "medium", "high", "xhigh"]
                out["default_reasoning_effort"] = "medium"
        elif vn.startswith(("gpt-3.5", "gpt-4", "chatgpt-")) and not has_reasoning:
            out["thinking_mode"] = "unsupported"
            out["max_stop_sequences"] = 4

    elif family == "gpt-oss":
        out["thinking_mode"] = "always_on"
        out["thinking_style"] = "effort"
        out["reasoning_efforts"] = ["low", "medium", "high"]
        out["default_reasoning_effort"] = "medium"

    elif family == "gemma":
        if not has_reasoning:
            out["thinking_mode"] = "unsupported"
        out["max_stop_sequences"] = 5

    elif family == "gemini":
        out["prompt_cache_min_tokens"] = 4096
        out["max_stop_sequences"] = 5
        gen = _gemini_generation(vn)
        if gen is not None and gen[0] >= 3:
            out["sampling"] = "none"
        is_image = "-image-" in vn or vn.endswith("-image") or "nano-banana" in vn
        if is_image or (gen is not None and (gen[0] < 2 or (gen[0] == 2 and gen[1] < 5))):
            if not has_reasoning:
                out["thinking_mode"] = "unsupported"
        elif "gemini-2.5" in vn:
            out["thinking_style"] = "budget"
            if vn == "gemini-2.5-flash-lite" or vn.startswith("gemini-2.5-flash-lite-"):
                out["thinking_mode"] = "on_demand"
            elif vn.startswith("gemini-2.5-pro"):
                out["thinking_mode"] = "always_on"
                out["default_reasoning_effort"] = "medium"
                out["min_thinking_budget"] = 128
            else:
                out["thinking_mode"] = "default_on"
                out["default_reasoning_effort"] = "medium"
        elif vn.endswith("-latest") or (gen is not None and gen[0] >= 3):
            out["thinking_mode"] = "always_on"
            out["thinking_style"] = "level"
            out["default_reasoning_effort"] = "high"
            no_minimal = (
                vn.endswith("-latest")
                or (gen is not None and gen[0] >= 4)
                or any(
                    vn == fam or vn.startswith(f"{fam}-")
                    for fam in ("gemini-3-pro", "gemini-3.1-pro", "gemini-3.7-flash", "gemini-3.8-flash")
                )
            )
            supports_xhigh = vn == "gemini-4-hydrogen" or vn.startswith("gemini-4-hydrogen-")
            efforts = [] if no_minimal else ["minimal"]
            efforts.extend(["low", "medium", "high"])
            if supports_xhigh:
                efforts.append("xhigh")
            efforts.append("max")
            out["reasoning_efforts"] = efforts

    elif family == "grok":
        if (
            "non-reasoning" in vn
            or vn.startswith("grok-build")
            or vn.startswith("grok-2")
            or (vn.startswith("grok-3") and "mini" not in vn)
        ):
            if not has_reasoning:
                out["thinking_mode"] = "unsupported"
        else:
            out["thinking_mode"] = "default_on"
            out["thinking_style"] = "effort"
            out["default_reasoning_effort"] = "high"
            supports_xhigh = "multi-agent" in vn
            if not supports_xhigh and vn.startswith("grok-4."):
                minor_match = re.match(r"^grok-4\.(\d+)", vn)
                if minor_match:
                    minor = int(minor_match.group(1))
                    supports_xhigh = minor >= 6 and minor != 20
            out["reasoning_efforts"] = (
                ["none", "minimal", "low", "medium", "high", "xhigh"]
                if supports_xhigh
                else ["none", "minimal", "low", "medium", "high"]
            )

    elif family == "glm":
        if vn == "glm-5.3" or vn.startswith("glm-5.3-"):
            out["thinking_mode"] = "always_on"
            out["thinking_style"] = "effort"
            out["reasoning_efforts"] = ["low", "high", "max"]
            out["default_reasoning_effort"] = "max"
        elif has_reasoning:
            out["thinking_mode"] = "default_on"
            out["thinking_style"] = "effort"
            out["reasoning_efforts"] = ["none", "low", "medium", "high", "max"]
            out["default_reasoning_effort"] = "max"

    elif family == "deepseek":
        if has_reasoning or "reasoner" in vn or "-r1" in vn or vn.startswith("deepseek-v4"):
            out["thinking_mode"] = "default_on"
            out["thinking_style"] = "effort"
            out["reasoning_efforts"] = ["none", "high", "max"]
            out["default_reasoning_effort"] = "high"

    elif family == "command":
        out["max_stop_sequences"] = 5
        if "command-a-reasoning" in vn or "command-a-plus" in vn or has_reasoning:
            out["thinking_mode"] = "default_on"
            out["thinking_style"] = "budget"
            out["default_reasoning_effort"] = "high"
        else:
            out["thinking_mode"] = "unsupported"

    elif family == "minimax":
        if vn in _MINIMAX_REASONING_MODELS:
            out["thinking_mode"] = "default_on"
            out["thinking_style"] = "split"

    elif family == "llama":
        if "r1-distill" in vn:
            out["thinking_mode"] = "default_on"

    elif family == "qwen":
        is_non_thinking_qwen3 = (
            vn.startswith("qwen3-coder")
            or ("-instruct" in vn and "thinking" not in vn)
            or "embedding" in vn
        ) and not has_reasoning
        if "r1-distill" in vn:
            out["thinking_mode"] = "default_on"
        elif (vn.startswith("qwen3") and not is_non_thinking_qwen3) or vn.startswith("qwq"):
            out["thinking_mode"] = "default_on"
            out["thinking_style"] = "effort"
            if _qwen_minor(vn) >= 8:
                out["default_reasoning_effort"] = "medium"
                out["reasoning_efforts"] = ["none", "low", "medium", "high", "default"]
            else:
                out["reasoning_efforts"] = ["none", "default"]
        elif not has_reasoning:
            out["thinking_mode"] = "unsupported"

    return out or None


def infer_provider_model_behavior(
    provider_model_key: str,
    model_key: str,
    model: dict[str, Any],
) -> dict[str, Any] | None:
    modes = set(model.get("modes") or [])
    if not (TEXT_MODES & modes):
        return None

    provider, _, raw_id = provider_model_key.partition("/")
    folded = _fold_separators(raw_id)
    family = model.get("family") or infer_family(model_key)
    base_behavior = model.get("behavior") or {}
    out: dict[str, Any] = {}

    if provider == "bedrock":
        if family == "nova" or "nova" in folded:
            out["prompt_cache_min_tokens"] = 1536
        elif family == "claude" or "claude" in folded:
            if any(tok in folded for tok in ("haiku-4-5", "sonnet-4-5", "opus-4-5", "opus-4-6")):
                wanted = 4096
            else:
                wanted = 1024
            if base_behavior.get("prompt_cache_min_tokens") != wanted:
                out["prompt_cache_min_tokens"] = wanted

    elif provider == "groq":
        if base_behavior.get("max_stop_sequences") != 4:
            out["max_stop_sequences"] = 4
        if family in {"gpt-oss", "qwen"} and ("gpt-oss" in folded or "qwen3" in folded):
            out["reasoning_format_parsed"] = True

    elif provider == "azure":
        if base_behavior.get("stop_sequences") != "emulated" and base_behavior.get("max_stop_sequences") != 4:
            out["max_stop_sequences"] = 4

    return out or None


def apply_family_and_behavior_rules(registry: dict[str, Any]) -> None:
    """Populate ``family``, backfill valid ``owned_by``, and attach sparse ``behavior``."""
    providers = set(registry.get("providers", {}))
    models = registry.get("models", {})

    for model_key, model in models.items():
        if not model.get("family"):
            family = infer_family(model_key)
            if family is not None:
                model["family"] = family

        if not model.get("owned_by"):
            owner = infer_owned_by(model_key, model.get("display_name"))
            if owner is not None and owner in providers:
                model["owned_by"] = owner

        inferred_behavior = infer_model_behavior(model_key, model)
        if inferred_behavior:
            existing = model.get("behavior")
            if isinstance(existing, dict):
                model["behavior"] = {**inferred_behavior, **existing}
            else:
                model["behavior"] = inferred_behavior

    for pm_key, pm in registry.get("provider_models", {}).items():
        model_key = pm.get("model_ref", "")
        model = models.get(model_key, {})
        pm_behavior = infer_provider_model_behavior(pm_key, model_key, model)
        if pm_behavior:
            existing = pm.get("behavior")
            if isinstance(existing, dict):
                pm["behavior"] = {**pm_behavior, **existing}
            else:
                pm["behavior"] = pm_behavior
        if pm_key == "opencode_zen/qwen3.7-max" and not pm.get("endpoints"):
            pm["endpoints"] = ["/v1/messages"]


def reconcile_behavior_after_overrides(
    registry: dict[str, Any],
    overrides: list[dict[str, Any]],
) -> None:
    """Re-sync behavior when overrides altered modes/capabilities while honoring unset behavior keys."""
    models = registry.get("models", {})
    provider_models = registry.get("provider_models", {})

    unset_model_behavior_keys: dict[str, set[str]] = {}
    unset_pm_behavior_keys: dict[str, set[str]] = {}
    touched_models: set[str] = set()

    for entry in overrides:
        pm_key = entry.get("key", "")
        scope = entry.get("scope", "auto")
        pm = provider_models.get(pm_key)
        if not isinstance(pm, dict):
            continue
        model_key = pm.get("model_ref", "")
        set_paths = set((entry.get("set") or {}).keys())
        unset_paths = set(entry.get("unset") or [])
        all_paths = set_paths | unset_paths
        if any(
            p in {"modes", "family", "capabilities"}
            or p.startswith("capabilities.")
            for p in all_paths
        ):
            touched_models.add(model_key)
        for p in unset_paths:
            if p == "behavior":
                if scope != "provider":
                    unset_model_behavior_keys.setdefault(model_key, set()).add("*")
                if scope != "model":
                    unset_pm_behavior_keys.setdefault(pm_key, set()).add("*")
            elif p.startswith("behavior."):
                subkey = p.split(".", 1)[1]
                if scope != "provider":
                    unset_model_behavior_keys.setdefault(model_key, set()).add(subkey)
                if scope != "model":
                    unset_pm_behavior_keys.setdefault(pm_key, set()).add(subkey)

    for model_key, model in models.items():
        modes = set(model.get("modes") or [])
        if not (TEXT_MODES & modes):
            model.pop("behavior", None)
            continue
        if model_key not in touched_models:
            continue
        if not model.get("family"):
            family = infer_family(model_key)
            if family is not None:
                model["family"] = family
        unset_keys = unset_model_behavior_keys.get(model_key, set())
        if "*" in unset_keys:
            continue
        inferred = infer_model_behavior(model_key, model) or {}
        for k in unset_keys:
            inferred.pop(k, None)
        if inferred:
            existing = model.get("behavior")
            if isinstance(existing, dict):
                model["behavior"] = {**inferred, **existing}
            else:
                model["behavior"] = inferred

    for pm_key, pm in provider_models.items():
        model_key = pm.get("model_ref", "")
        model = models.get(model_key, {})
        modes = set(model.get("modes") or [])
        if not (TEXT_MODES & modes):
            pm.pop("behavior", None)
            continue
        if model_key not in touched_models:
            continue
        unset_keys = unset_pm_behavior_keys.get(pm_key, set())
        if "*" in unset_keys:
            continue
        pm_inferred = infer_provider_model_behavior(pm_key, model_key, model) or {}
        for k in unset_keys:
            pm_inferred.pop(k, None)
        if pm_inferred:
            existing = pm.get("behavior")
            if isinstance(existing, dict):
                pm["behavior"] = {**pm_inferred, **existing}
            else:
                pm["behavior"] = pm_inferred
