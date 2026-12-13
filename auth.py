"""Tenant identity for the helpdesk.

The hosted Streamlit app uses Streamlit's native OIDC login (``st.login``).
When no OIDC provider is configured - local development, tests, the Docker demo -
the app falls back to a single shared ``demo`` tenant so the product still works
out of the box.

``resolve_owner`` holds the decision logic and is deliberately free of Streamlit
imports so it can be unit-tested.
"""

from __future__ import annotations

#: Tenant used when no identity provider is configured.
DEMO_OWNER = "demo"


def resolve_owner(email: str | None, *, configured: bool) -> str | None:
    """Return the tenant key for this request.

    Args:
        email: The signed-in user's email, or ``None`` when not signed in.
        configured: Whether an identity provider is configured.

    Returns:
        A normalised tenant key, or ``None`` when the provider is configured and
        the visitor still needs to sign in.
    """
    if not configured:
        return DEMO_OWNER
    normalised = (email or "").strip().lower()
    return normalised or None


def auth_configured(secrets: object) -> bool:
    """True when the Streamlit secrets contain an ``[auth]`` section.

    Streamlit exposes secrets as a mapping-like object; ``"auth" in secrets``
    works for both ``st.secrets`` and a plain dict of test values.
    """
    if secrets is None:
        return False
    try:
        section = secrets["auth"]  # type: ignore[index]
    except (KeyError, TypeError, FileNotFoundError):
        return False
    try:
        return bool(section.get("client_id") and section.get("client_secret"))
    except AttributeError:
        return False
