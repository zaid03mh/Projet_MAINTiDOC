"""Jetons d'approbation humaine liés au contenu exact du ticket et à l'utilisateur (HMAC-SHA256).

Le jeton est émis par l'API uniquement quand l'utilisateur approuve explicitement un brouillon
(/approve). Le serveur MCP le vérifie : signature, expiration, utilisateur appelant, et
empreinte du contenu (equipment_id + title + description). Toute modification invalide le jeton.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import time

from maintidoc.config import get_settings


def content_hash(user_id: str, equipment_id: str, title: str, description: str) -> str:
    canonical = json.dumps({"u": user_id, "e": equipment_id.strip(), "t": title.strip(), "d": description.strip()}, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(canonical.encode()).hexdigest()


def _sign(payload: bytes) -> str:
    return hmac.new(get_settings().approval_secret.get_secret_value().encode(), payload, hashlib.sha256).hexdigest()


def issue_token(user_id: str, draft_id: str, chash: str, ttl_s: int | None = None) -> str:
    exp = int(time.time()) + (ttl_s or get_settings().approval_ttl_s)
    payload = json.dumps({"u": user_id, "d": draft_id, "h": chash, "exp": exp}, sort_keys=True).encode()
    return base64.urlsafe_b64encode(payload).decode() + "." + _sign(payload)


class ApprovalError(Exception):
    pass


def verify_token(token: str, *, user_id: str, equipment_id: str, title: str, description: str) -> dict:
    try:
        b64, sig = token.rsplit(".", 1)
        payload = base64.urlsafe_b64decode(b64.encode())
        claims = json.loads(payload)
    except Exception as exc:  # noqa: BLE001
        raise ApprovalError("jeton d'approbation mal formé") from exc
    if not hmac.compare_digest(_sign(payload), sig):
        raise ApprovalError("signature du jeton invalide")
    if claims["exp"] < time.time():
        raise ApprovalError("jeton d'approbation expiré")
    if claims["u"] != user_id:
        raise ApprovalError("le jeton a été émis pour un autre utilisateur")
    if claims["h"] != content_hash(user_id, equipment_id, title, description):
        raise ApprovalError("le contenu du ticket ne correspond pas au brouillon approuvé")
    return claims
