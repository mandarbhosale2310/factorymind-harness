"""Human approval tokens for mutating actions.

A supervisor-side approval service issues a short-lived, HMAC-SHA256-signed token that binds
*who* approved *which action* on *which machine*. The MES server verifies signature, version,
expiry, action and machine binding; single-use is enforced by the MES store via the nonce.

Wire format: ``<base64url(claims JSON)>.<base64url(hmac)>``.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
from datetime import datetime, timedelta
from typing import Final, Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, SecretStr, ValidationError

APPROVAL_TOKEN_VERSION: Final = 1
MAX_APPROVAL_TTL: Final = timedelta(hours=1)
MIN_SECRET_LENGTH: Final = 32

ApprovalAction = Literal["workorder:create"]


class ApprovalTokenError(Exception):
    """Token is malformed, forged, expired, or bound to a different action/machine."""


class ApprovalClaims(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    v: Literal[1] = APPROVAL_TOKEN_VERSION
    action: ApprovalAction
    machine_id: str = Field(pattern=r"^CNC-\d{2}$")
    approver_id: str = Field(min_length=1, max_length=256)
    issued_at: AwareDatetime
    expires_at: AwareDatetime
    nonce: str = Field(pattern=r"^[0-9a-f]{32}$")


def _b64e(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64d(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def _check_secret(secret: SecretStr) -> bytes:
    raw = secret.get_secret_value().encode("utf-8")
    if len(raw) < MIN_SECRET_LENGTH:
        raise ValueError(f"approval secret must be at least {MIN_SECRET_LENGTH} bytes")
    return raw


def _sign(payload: bytes, key: bytes) -> bytes:
    return hmac.new(key, payload, hashlib.sha256).digest()


def issue_approval_token(claims: ApprovalClaims, secret: SecretStr) -> str:
    if claims.expires_at <= claims.issued_at:
        raise ValueError("expires_at must be after issued_at")
    if claims.expires_at - claims.issued_at > MAX_APPROVAL_TTL:
        raise ValueError(f"approval TTL exceeds {MAX_APPROVAL_TTL}")
    payload = claims.model_dump_json().encode("utf-8")
    return f"{_b64e(payload)}.{_b64e(_sign(payload, _check_secret(secret)))}"


def verify_approval_token(
    token: str,
    secret: SecretStr,
    *,
    now: datetime,
    action: ApprovalAction,
    machine_id: str,
) -> ApprovalClaims:
    """Return the verified claims or raise ``ApprovalTokenError``. Does not check replay."""
    key = _check_secret(secret)
    try:
        payload_b64, sig_b64 = token.split(".")
        payload, sig = _b64d(payload_b64), _b64d(sig_b64)
    except (ValueError, binascii.Error) as exc:
        raise ApprovalTokenError("malformed approval token") from exc
    if not hmac.compare_digest(sig, _sign(payload, key)):
        raise ApprovalTokenError("approval token signature invalid")
    try:
        claims = ApprovalClaims.model_validate_json(payload)
    except ValidationError as exc:
        raise ApprovalTokenError("approval token claims invalid") from exc
    if claims.expires_at - claims.issued_at > MAX_APPROVAL_TTL:
        raise ApprovalTokenError("approval token TTL too long")
    if not claims.issued_at <= now < claims.expires_at:
        raise ApprovalTokenError("approval token expired or not yet valid")
    if claims.action != action:
        raise ApprovalTokenError("approval token is for a different action")
    if claims.machine_id != machine_id:
        raise ApprovalTokenError("approval token is for a different machine")
    return claims
