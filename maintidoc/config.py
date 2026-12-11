"""Configuration centralisée (variables d'environnement / fichier .env, jamais de secret dans Git)."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / ".env", env_prefix="MAINTIDOC_", extra="ignore")

    # --- Chemins
    data_dir: Path = ROOT / "data"
    corpus_dir: Path = ROOT / "data" / "corpus"
    photos_dir: Path = ROOT / "data" / "photos"
    identities_file: Path = ROOT / "config" / "identities.yaml"
    prompts_dir: Path = ROOT / "prompts"
    models_dir: Path = ROOT / "models"

    # --- Base vectorielle Qdrant : serveur (url) ou mode embarqué (path) pour le développement
    qdrant_url: str | None = None
    qdrant_path: Path = ROOT / "data" / "qdrant_local"
    text_collection: str = "maintidoc_text"
    image_collection: str = "maintidoc_images"

    # --- Métadonnées (PostgreSQL en production, SQLite en local) et fichiers (MinIO ou disque)
    database_url: str = f"sqlite:///{(ROOT / 'data' / 'maintidoc.db').as_posix()}"
    storage_backend: str = "local"  # local | minio
    minio_endpoint: str = "localhost:9000"
    minio_access_key: str = "maintidoc"
    minio_secret_key: SecretStr = SecretStr("")
    minio_bucket: str = "maintidoc"
    minio_secure: bool = False

    # --- Modèles d'embeddings ("hash" = encodeur déterministe léger, utilisé par les tests)
    embedding_backend: str = "sentence-transformers"  # sentence-transformers | hash
    text_embedding_model: str = "BAAI/bge-m3"
    clip_image_model: str = "clip-ViT-B-32"
    clip_text_model: str = "sentence-transformers/clip-ViT-B-32-multilingual-v1"
    reranker_mode: str = "adapted"  # none | base | adapted
    reranker_base_model: str = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
    reranker_adapted_path: Path = ROOT / "models" / "reranker-maintidoc"

    # --- LLM / VLM : API compatible OpenAI (vLLM, Ollama, OpenAI...). Vide = mode déterministe.
    llm_base_url: str | None = None
    llm_api_key: SecretStr = SecretStr("")
    llm_model: str = "Qwen/Qwen2.5-VL-7B-Instruct"
    vlm_base_url: str | None = None
    vlm_api_key: SecretStr = SecretStr("")
    vlm_model: str = "Qwen/Qwen2.5-VL-7B-Instruct"
    llm_timeout_s: float = 25.0
    # Sortie structurée : json_schema (vLLM, OpenAI) | function_calling (DeepSeek) | auto (déduit de l'URL)
    llm_structured_method: str = "auto"

    # --- MCP
    mcp_url: str = "http://localhost:23001/mcp"
    mcp_host: str = "127.0.0.1"
    mcp_port: int = 23001
    mcp_service_token: SecretStr = SecretStr("dev-mcp-service-token")

    # --- Sécurité
    approval_secret: SecretStr = SecretStr("dev-approval-secret-change-me")
    approval_ttl_s: int = 900
    bot_service_token: SecretStr = SecretStr("dev-bot-token")

    # --- Budgets du prototype (cahier des charges)
    max_mcp_calls: int = 3
    max_llm_calls: int = 6
    max_processing_s: float = 60.0
    max_graph_steps: int = 12
    user_quota_per_minute: int = 20      # requêtes assistant (/ask, /analyze, /tickets/draft) par utilisateur
    llm_max_tokens: int = 2000           # plafond de tokens générés (texte)
    vlm_max_tokens: int = 4000           # plafond VLM (inclut le raisonnement des modèles qui raisonnent)

    # --- Retrieval
    top_k: int = 5
    candidates_k: int = 20
    clarification_threshold: float = 0.03  # écart minimal entre les 2 meilleures figures (photo)

    api_url: str = "http://localhost:8000"

    @property
    def llm_enabled(self) -> bool:
        return bool(self.llm_base_url)

    @property
    def vlm_enabled(self) -> bool:
        return bool(self.vlm_base_url)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


def reset_settings() -> None:
    get_settings.cache_clear()


EQUIPMENT_FAMILIES = {"pompes": "Pompes centrifuges", "compresseurs": "Compresseurs d'air"}
ACCESS_LEVELS = ["public", "technicien", "expert"]  # ordre croissant de sensibilité
