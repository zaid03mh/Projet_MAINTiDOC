"""Reranker cross-encoder multilingue : aucun / modèle initial / modèle adapté (fine-tuné sur le corpus)."""

from __future__ import annotations

from functools import lru_cache

from maintidoc.config import get_settings


@lru_cache(maxsize=4)
def load_cross_encoder(name_or_path: str):
    from sentence_transformers import CrossEncoder

    return CrossEncoder(name_or_path, max_length=384)


def model_for_mode(mode: str):
    s = get_settings()
    if mode == "none" or s.embedding_backend == "hash":
        return None
    if mode == "adapted" and s.reranker_adapted_path.exists():
        return load_cross_encoder(str(s.reranker_adapted_path))
    return load_cross_encoder(s.reranker_base_model)


def rerank(query: str, hits: list[dict], mode: str | None = None, top_k: int | None = None) -> list[dict]:
    mode = mode or get_settings().reranker_mode
    model = model_for_mode(mode)
    if model is None or not hits:
        return hits[:top_k] if top_k else hits
    scores = model.predict([(query, h["text"]) for h in hits], batch_size=16, show_progress_bar=False)
    ranked = sorted((h | {"rerank_score": float(sc)} for h, sc in zip(hits, scores)), key=lambda h: -h["rerank_score"])
    return ranked[:top_k] if top_k else ranked
