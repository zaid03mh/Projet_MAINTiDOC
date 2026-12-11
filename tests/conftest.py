"""Environnement de test isolé : encodeurs « hash » (aucun téléchargement), Qdrant embarqué et SQLite
temporaires, identités de test, serveur MCP lancé dans un sous-processus sur un port libre."""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
KEYS = {"op.karim": "test-key-op", "tech.salma": "test-key-salma", "tech.youssef": "test-key-youssef", "sup.nadia": "test-key-nadia"}


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="session")
def env(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("maintidoc")
    from maintidoc.security.identity import hash_key

    users = yaml.safe_load((ROOT / "config" / "identities.yaml").read_text(encoding="utf-8"))["users"]
    for u in users:
        u["api_key_sha256"] = [hash_key(KEYS[u["user_id"]])]
        u["telegram_ids"] = [1000 + i for i, k in enumerate(KEYS) if k == u["user_id"]]
    (tmp / "identities.yaml").write_text(yaml.safe_dump({"users": users}, allow_unicode=True), encoding="utf-8")
    port = _free_port()
    values = {
        "MAINTIDOC_EMBEDDING_BACKEND": "hash",
        "MAINTIDOC_RERANKER_MODE": "none",
        "MAINTIDOC_QDRANT_PATH": str(tmp / "qdrant"),
        "MAINTIDOC_DATABASE_URL": f"sqlite:///{(tmp / 'test.db').as_posix()}",
        "MAINTIDOC_DATA_DIR": str(tmp / "data"),
        "MAINTIDOC_IDENTITIES_FILE": str(tmp / "identities.yaml"),
        "MAINTIDOC_MCP_PORT": str(port),
        "MAINTIDOC_MCP_URL": f"http://127.0.0.1:{port}/mcp",
        "MAINTIDOC_MCP_SERVICE_TOKEN": "test-mcp-token",
        "MAINTIDOC_APPROVAL_SECRET": "test-approval-secret",
        "MAINTIDOC_BOT_SERVICE_TOKEN": "test-bot-token",
        "MAINTIDOC_LLM_BASE_URL": "",
        "MAINTIDOC_VLM_BASE_URL": "",
        "MAINTIDOC_USER_QUOTA_PER_MINUTE": "1000",
        "PYTHONIOENCODING": "utf-8",
    }
    os.environ.update(values)
    from maintidoc.config import reset_settings
    from maintidoc.retrieval import encoders, store
    from maintidoc.security.identity import reload_identities
    from maintidoc.storage import db, files

    reset_settings(), reload_identities(), encoders.reset_encoders(), store.reset_client(), db.reset_db(), files.reset_store()
    return values


@pytest.fixture(scope="session")
def ingested(env):
    from maintidoc.ingestion.pipeline import ingest_corpus

    return ingest_corpus()


@pytest.fixture(scope="session")
def mcp_server(env, ingested):
    from maintidoc.mcp_server.server import seed_demo_data

    seed_demo_data()
    proc = subprocess.Popen([sys.executable, "-m", "maintidoc.mcp_server.server"], cwd=ROOT, env=os.environ.copy(),
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    port = int(env["MAINTIDOC_MCP_PORT"])
    for _ in range(120):
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=0.5):
                break
        except OSError:
            time.sleep(0.5)
    else:
        proc.kill()
        pytest.fail("le serveur MCP n'a pas démarré")
    yield env["MAINTIDOC_MCP_URL"]
    proc.terminate()
    proc.wait(10)


@pytest.fixture(scope="session")
def client(mcp_server):
    from fastapi.testclient import TestClient

    from maintidoc.api.main import create_app_for_tests

    with TestClient(create_app_for_tests()) as c:
        yield c


def H(user_id: str) -> dict:
    return {"X-API-Key": KEYS[user_id]}


@pytest.fixture
def users(env):
    from maintidoc.security.identity import get_user

    return {k: get_user(k) for k in KEYS}
