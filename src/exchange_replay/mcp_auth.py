"""Short-lived tokens that scope one MCP read run to one customer and one case.

The API mints a token when a run starts; the MCP server verifies it on every HTTP request. A token is
``<payload>.<signature>``: base64url JSON claims and an HMAC-SHA256 over them, so the server needs the
shared secret and the agent needs neither it nor a database credential.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import math
import time
from dataclasses import dataclass

DEFAULT_TTL_SECONDS = 300.0
MAX_TTL_SECONDS = 3600.0
MIN_SECRET_BYTES = 16


class TokenError(Exception):
    """A token that is missing, malformed, forged or expired; ``code`` is safe to show the caller."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


@dataclass(frozen=True)
class TokenScope:
    customer_id: str
    case_id: str
    expires_at: float


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def _unb64(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def _sign(secret: bytes, payload: str) -> str:
    return _b64(hmac.new(secret, payload.encode(), hashlib.sha256).digest())


def check_secret(secret: str | bytes) -> bytes:
    raw = secret.encode() if isinstance(secret, str) else secret
    if len(raw) < MIN_SECRET_BYTES:
        raise ValueError(f"The MCP signing secret must be at least {MIN_SECRET_BYTES} bytes")
    return raw


def mint_token(secret: str | bytes, *, customer_id: str, case_id: str, ttl: float = DEFAULT_TTL_SECONDS,
               now: float | None = None) -> str:
    key = check_secret(secret)
    if not (math.isfinite(ttl) and 0 < ttl <= MAX_TTL_SECONDS):
        raise ValueError(f"A token lifetime must be above 0 and at most {MAX_TTL_SECONDS:g} seconds")
    issued = time.time() if now is None else now
    claims = {"cid": customer_id, "case": case_id, "exp": issued + ttl}
    payload = _b64(json.dumps(claims, separators=(",", ":"), sort_keys=True).encode())
    return f"{payload}.{_sign(key, payload)}"


def verify_token(secret: str | bytes, token: str | None, *, now: float | None = None) -> TokenScope:
    key = check_secret(secret)
    if not token or token.count(".") != 1:
        raise TokenError("token_malformed")
    payload, signature = token.split(".")
    if not hmac.compare_digest(_sign(key, payload).encode(), signature.encode()):
        raise TokenError("token_invalid")
    try:
        claims = json.loads(_unb64(payload))
        scope = TokenScope(str(claims["cid"]), str(claims["case"]), float(claims["exp"]))
    except (ValueError, KeyError, TypeError):
        raise TokenError("token_malformed")
    if not math.isfinite(scope.expires_at):
        raise TokenError("token_malformed")  # NaN compares false with every time, so it would never expire
    if (time.time() if now is None else now) >= scope.expires_at:
        raise TokenError("token_expired")
    return scope
