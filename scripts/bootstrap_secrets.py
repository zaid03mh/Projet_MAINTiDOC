"""Génère les secrets locaux (.env, hors Git) et les empreintes des clés d'API (config/identities.yaml).

Usage : uv run python scripts/bootstrap_secrets.py [--force]
Les clés en clair ne sont écrites QUE dans .env ; identities.yaml ne contient que leur SHA-256.
"""

from __future__ import annotations

import secrets
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from maintidoc.security.identity import hash_key  # noqa: E402

USERS = [
    {"user_id": "op.karim", "display_name": "Karim (opérateur)", "role": "operateur", "families": ["pompes", "compresseurs"],
     "max_access_level": "public", "can_create_tickets": False},
    {"user_id": "tech.salma", "display_name": "Salma (technicienne pompes)", "role": "technicien", "families": ["pompes"],
     "max_access_level": "technicien", "can_create_tickets": True},
    {"user_id": "tech.youssef", "display_name": "Youssef (technicien compresseurs)", "role": "technicien", "families": ["compresseurs"],
     "max_access_level": "technicien", "can_create_tickets": True},
    {"user_id": "sup.nadia", "display_name": "Nadia (superviseure maintenance)", "role": "superviseur", "families": ["pompes", "compresseurs"],
     "max_access_level": "expert", "can_create_tickets": True},
]


def main() -> None:
    env_path, ident_path = ROOT / ".env", ROOT / "config" / "identities.yaml"
    if env_path.exists() and "--force" not in sys.argv:
        print(".env existe déjà (utiliser --force pour régénérer).")
        return
    lines = [
        "# Généré par scripts/bootstrap_secrets.py - NE PAS COMMITER",
        f"MAINTIDOC_APPROVAL_SECRET={secrets.token_urlsafe(32)}",
        f"MAINTIDOC_MCP_SERVICE_TOKEN={secrets.token_urlsafe(32)}",
        f"MAINTIDOC_BOT_SERVICE_TOKEN={secrets.token_urlsafe(32)}",
        f"MAINTIDOC_MINIO_SECRET_KEY={secrets.token_urlsafe(24)}",
        f"POSTGRES_PASSWORD={secrets.token_urlsafe(18)}",
        f"GRAFANA_ADMIN_PASSWORD={secrets.token_urlsafe(12)}",
        "",
        "# Clés d'API des utilisateurs de démonstration (à transmettre individuellement)",
    ]
    users = []
    for u in USERS:
        key = "mdk_" + secrets.token_urlsafe(24)
        lines.append(f"DEMO_KEY_{u['user_id'].upper().replace('.', '_')}={key}")
        users.append({**u, "api_key_sha256": [hash_key(key)], "telegram_ids": [], "discord_ids": []})
    lines += ["", "# LLM / VLM (API compatible OpenAI : vLLM servant Qwen2.5-VL-7B-Instruct, Ollama, ...)",
              "# MAINTIDOC_LLM_BASE_URL=http://localhost:8001/v1", "# MAINTIDOC_LLM_API_KEY=", "# MAINTIDOC_VLM_BASE_URL=http://localhost:8001/v1",
              "# Bot Telegram", "# TELEGRAM_BOT_TOKEN="]
    env_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    ident_path.parent.mkdir(exist_ok=True)
    header = "# Identités applicatives. Les clés d'API ne figurent que sous forme d'empreinte SHA-256.\n" \
             "# Pour associer un compte Telegram/Discord : ajouter son identifiant numérique dans telegram_ids / discord_ids.\n"
    ident_path.write_text(header + yaml.safe_dump({"users": users}, allow_unicode=True, sort_keys=False), encoding="utf-8")
    print(f"Secrets écrits dans {env_path.name}, empreintes dans {ident_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
