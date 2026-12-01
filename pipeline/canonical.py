"""Derive a vendor-neutral canonical key from a provider's own model id.

Hosts name models their own way: Bedrock prefixes the vendor and a routing
scope (``us.amazon.nova-pro-v1:0``), inference hosts use the Hugging Face
``org/Name`` form (``moonshotai/Kimi-K2.5``), Fireworks nests the name under an
account path and Vertex pins a version with ``@``. None of these is a clean
canonical key, so without a derivation the evidence is quarantined and the
provider's models go missing from the registry.
"""

from __future__ import annotations

import re

from pipeline.rules import is_canonical_model_key, looks_like_region_scoped_deployment

# Providers whose ids are ``org/Name``; the org is dropped.
ORG_PREFIXED_ID_PROVIDERS = frozenset({"deepinfra", "fireworks", "groq", "together"})
FIREWORKS_ACCOUNT_PATH = re.compile(r"^accounts/[^/]+/(?:models|routers)/")
# Bedrock: optional routing scopes, then the vendor, then the model.
BEDROCK_SCOPED_VENDOR_PREFIX = re.compile(
    r"^(?:(?:global|regional|us|eu|apac|ap|au|ca|in|jp|sa|me|af|us-gov)\.)*[a-z0-9]+\."
)
BEDROCK_VENDOR = re.compile(r"(?P<vendor>[a-z0-9]+)\.$")
BEDROCK_REVISION_SUFFIX = re.compile(r":\d+$")
BEDROCK_VERSION_SUFFIX = re.compile(r"-v\d+$")
# Meta's Bedrock ids fuse the family and version: "llama3-1-70b" is Llama 3.1 70B.
BEDROCK_LLAMA_MINOR = re.compile(r"^llama(\d)-(\d)-")
BEDROCK_LLAMA_MAJOR = re.compile(r"^llama(\d)-")
VERTEX_VERSION = re.compile(r"^(?P<name>[^@]+)@(?P<version>[^@]+)$")
VERTEX_FLOATING_VERSIONS = frozenset({"default", "latest"})


def derive_canonical_key(model_id: str, provider_slug: str | None) -> str | None:
    """Return the canonical key ``model_id`` describes on ``provider_slug``, if any."""
    if not provider_slug or not model_id:
        return None

    name = model_id
    prefix = f"{provider_slug}/"
    if name.startswith(prefix):
        name = name[len(prefix):]
    if looks_like_region_scoped_deployment(name):
        # A regional price list entry, not a model of its own.
        return None

    if provider_slug == "bedrock":
        name = _derive_bedrock(name)
    elif provider_slug == "vertex_ai":
        name = _derive_vertex(name)
    elif provider_slug in ORG_PREFIXED_ID_PROVIDERS:
        name = _derive_org_prefixed(name)
    else:
        return None

    if name is None:
        return None
    name = name.lower()
    return name if is_canonical_model_key(name) else None


def _derive_bedrock(name: str) -> str | None:
    if "/" in name:
        return None
    match = BEDROCK_SCOPED_VENDOR_PREFIX.match(name)
    if match is None:
        return None
    vendor = BEDROCK_VENDOR.search(match.group(0)).group("vendor")
    model = BEDROCK_REVISION_SUFFIX.sub("", name[match.end():])
    if vendor in {"anthropic", "meta"}:
        # For these vendors "-v1" is Bedrock's packaging, not part of the
        # model's name. Elsewhere it is: Titan Embed v1 and v2 are two models.
        model = BEDROCK_VERSION_SUFFIX.sub("", model)
    if vendor == "meta":
        model = BEDROCK_LLAMA_MINOR.sub(r"llama-\1.\2-", model)
        model = BEDROCK_LLAMA_MAJOR.sub(r"llama-\1-", model)
    return model or None


def _derive_vertex(name: str) -> str | None:
    match = VERTEX_VERSION.match(name)
    if match is None or "/" in name:
        return None
    if match.group("version") in VERTEX_FLOATING_VERSIONS:
        return match.group("name")
    return f"{match.group('name')}-{match.group('version')}"


def _derive_org_prefixed(name: str) -> str | None:
    name = FIREWORKS_ACCOUNT_PATH.sub("", name)
    segments = name.split("/")
    if len(segments) != 2 or not all(segments):
        return None
    return segments[1]
