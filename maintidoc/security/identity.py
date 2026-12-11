"""Identités applicatives, authentification par clé d'API et association des comptes de messagerie.

Les clés d'API ne sont jamais stockées en clair : config/identities.yaml contient leur empreinte
SHA-256 (les clés elles-mêmes sont générées par scripts/bootstrap_secrets.py dans .env, hors Git).
"""

from __future__ import annotations

import hashlib
import hmac
from functools import lru_cache

import yaml

from maintidoc.config import ACCESS_LEVELS, get_settings
from maintidoc.schemas import Identity


def hash_key(api_key: str) -> str:
    return hashlib.sha256(api_key.encode()).hexdigest()


@lru_cache(maxsize=1)
def _load() -> tuple[dict[str, Identity], dict[str, str]]:
    raw = yaml.safe_load(get_settings().identities_file.read_text(encoding="utf-8"))
    users, keys = {}, {}
    for u in raw["users"]:
        key_hashes = u.pop("api_key_sha256", []) or []
        ident = Identity(**u)
        users[ident.user_id] = ident
        for h in key_hashes:
            keys[h] = ident.user_id
    return users, keys


def reload_identities() -> None:
    _load.cache_clear()


def get_user(user_id: str) -> Identity | None:
    return _load()[0].get(user_id)


def all_users() -> list[Identity]:
    return list(_load()[0].values())


def authenticate_api_key(api_key: str | None) -> Identity | None:
    if not api_key:
        return None
    digest = hash_key(api_key)
    for known, user_id in _load()[1].items():
        if hmac.compare_digest(known, digest):
            return get_user(user_id)
    return None


def user_from_telegram(telegram_id: int) -> Identity | None:
    return next((u for u in all_users() if telegram_id in u.telegram_ids), None)


def user_from_discord(discord_id: int) -> Identity | None:
    return next((u for u in all_users() if discord_id in u.discord_ids), None)


def allowed_levels(user: Identity) -> list[str]:
    return ACCESS_LEVELS[: ACCESS_LEVELS.index(user.max_access_level) + 1]


def can_read(user: Identity, family: str, access_level: str) -> bool:
    """Contrôle d'accès documentaire (appliqué avant la recherche ET à l'affichage)."""
    return family in user.families and access_level in allowed_levels(user)
