# This project is developed by Dr. Ferdin Joe John Joseph. Contact him through
# email: ferdinjoe@gmail.com for any enquiry.

"""References to cloud models taken from a provider's own catalogue.

A reference is ``@provider:model-id``. The app needs one because a key grants access to
whichever models that account holds, and that list changes without warning: hard-coding
vendor ids here would mean the registry claims models that may not exist. A reference lets
the UI offer exactly what ``GET /v1/providers/{name}/models`` reported a moment ago.

A reference never enters ``config/models.yaml``. Registry entries are hand-authored (and,
for local models, carry the RAM estimate the guard relies on); a reference is resolved
against the provider settings instead, so a stale one fails with the provider's own error.
"""

import re

from literesident.config import ProvidersSettings

REF_PREFIX = "@"

#: A model id is interpolated into a provider URL path, so it stays inside the character set
#: every vendor uses. ``?``, ``#``, ``%`` and ``\`` would smuggle a query, a fragment, or a
#: different path onto the provider's host.
MODEL_ID_PATTERN = re.compile(r"[A-Za-z0-9._:@/+-]{1,200}")
#: Some vendors namespace their ids with one path segment (``models/gemini-2.0-flash``), so a
#: slash is legal but a segment is not: ``..`` would walk out of the collection the id belongs
#: to and reach any other path on the provider's host.
MODEL_ID_SEGMENT_PATTERN = re.compile(r"[A-Za-z0-9._:@+-]{1,120}")
PROVIDER_PATTERN = re.compile(r"[a-z0-9_-]{1,64}")


def cloud_ref(provider: str, model_id: str) -> str:
    """The ``model`` parameter that selects a provider's catalogue entry."""
    return f"{REF_PREFIX}{provider}:{model_id}"


def parse_cloud_ref(name: str, providers: ProvidersSettings) -> tuple[str, str] | None:
    """Split a reference into ``(provider, model id)``, or None if it is not one.

    The provider must be configured; a bare model id stays a registry name so that an
    ordinary local model is never mistaken for a cloud request.
    """
    stripped = name.strip()
    if not stripped.startswith(REF_PREFIX):
        return None
    provider, _, model_id = stripped[len(REF_PREFIX):].partition(":")
    if PROVIDER_PATTERN.fullmatch(provider) is None:
        return None
    if MODEL_ID_PATTERN.fullmatch(model_id) is None:
        return None
    for part in model_id.split("/"):
        # A segment of only dots is ``.`` or ``..``, which the character class alone permits.
        if MODEL_ID_SEGMENT_PATTERN.fullmatch(part) is None or not part.strip("."):
            return None
    if providers.get(provider) is None:
        return None
    return provider, model_id
