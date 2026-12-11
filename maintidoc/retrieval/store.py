"""Index Qdrant : collection texte (dense BGE-M3 + creux BM25, recherche hybride fusionnée par RRF)
et collection images (CLIP). Le filtrage par permissions est appliqué DANS la requête Qdrant,
donc avant la récupération : un passage non autorisé n'est jamais renvoyé."""

from __future__ import annotations

import atexit
import uuid
from functools import lru_cache

from qdrant_client import QdrantClient, models

from maintidoc.config import get_settings
from maintidoc.retrieval.encoders import bm25_encoder, clip_encoder, text_encoder
from maintidoc.schemas import Identity
from maintidoc.security.identity import allowed_levels


@lru_cache(maxsize=1)
def client() -> QdrantClient:
    s = get_settings()
    if s.qdrant_url:
        return QdrantClient(url=s.qdrant_url, timeout=30)
    s.qdrant_path.mkdir(parents=True, exist_ok=True)
    c = QdrantClient(path=str(s.qdrant_path))
    atexit.register(_safe_close, c)
    return c


def _safe_close(c: QdrantClient) -> None:
    try:
        c.close()
    except Exception:  # noqa: BLE001
        pass


def reset_client() -> None:
    if client.cache_info().currsize:
        try:
            client().close()
        except Exception:  # noqa: BLE001
            pass
    client.cache_clear()


def point_id(key: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, key))


def recreate_collections() -> None:
    s, c = get_settings(), client()
    for name in (s.text_collection, s.image_collection):
        if c.collection_exists(name):
            c.delete_collection(name)
    c.create_collection(
        s.text_collection,
        vectors_config={"dense": models.VectorParams(size=text_encoder().dim, distance=models.Distance.COSINE)},
        sparse_vectors_config={"bm25": models.SparseVectorParams(modifier=models.Modifier.IDF)},
    )
    c.create_collection(s.image_collection, vectors_config={"clip": models.VectorParams(size=clip_encoder().dim, distance=models.Distance.COSINE)})
    if s.qdrant_url:  # index de payload (ignorés en mode embarqué)
        for coll in (s.text_collection, s.image_collection):
            for f in ("family", "access_level", "status", "doc_id", "model"):
                c.create_payload_index(coll, f, models.PayloadSchemaType.KEYWORD)


def permission_filter(user: Identity, *, include_obsolete: bool = False, model: str | None = None, doc_id: str | None = None) -> models.Filter:
    must = [
        models.FieldCondition(key="family", match=models.MatchAny(any=user.families)),
        models.FieldCondition(key="access_level", match=models.MatchAny(any=allowed_levels(user))),
    ]
    if not include_obsolete:
        must.append(models.FieldCondition(key="status", match=models.MatchValue(value="en_vigueur")))
    if model:
        # les documents de famille (procédures, bulletins) n'ont pas de modèle : on les garde
        must.append(models.Filter(should=[models.FieldCondition(key="model", match=models.MatchValue(value=model)),
                                          models.IsNullCondition(is_null=models.PayloadField(key="model"))]))
    if doc_id:
        must.append(models.FieldCondition(key="doc_id", match=models.MatchValue(value=doc_id)))
    return models.Filter(must=must)


def upsert_chunks(chunks: list, batch: int = 32) -> None:
    s, c = get_settings(), client()
    for i in range(0, len(chunks), batch):
        part = chunks[i:i + batch]
        dense = text_encoder().encode([ch.text for ch in part])
        points = []
        for ch, vec in zip(part, dense):
            idx, val = bm25_encoder().encode_document(ch.text)
            payload = ch.meta | {"chunk_id": ch.chunk_id, "text": ch.text, "page": ch.page, "section": ch.section}
            points.append(models.PointStruct(id=point_id(ch.chunk_id), vector={"dense": vec.tolist(), "bm25": models.SparseVector(indices=idx, values=val)}, payload=payload))
        c.upsert(s.text_collection, points)


def upsert_figures(figures: list, images: list, storage_keys: list[str]) -> None:
    s, c = get_settings(), client()
    if not figures:
        return
    vecs = clip_encoder().encode_images(images)
    points = [
        models.PointStruct(id=point_id(f.figure_id), vector={"clip": v.tolist()},
                           payload=f.meta | {"figure_id": f.figure_id, "page": f.page, "figure": f.label, "caption": f.caption, "storage_key": k})
        for f, v, k in zip(figures, vecs, storage_keys)
    ]
    c.upsert(s.image_collection, points)


def _hits(points) -> list[dict]:
    return [p.payload | {"score": float(p.score), "point_id": str(p.id)} for p in points]


def search_text_hybrid(query: str, user: Identity, limit: int, **filt) -> list[dict]:
    s = get_settings()
    flt = permission_filter(user, **filt)
    idx, val = bm25_encoder().encode_query(query)
    dense = text_encoder().encode([query])[0].tolist()
    prefetch = [models.Prefetch(query=dense, using="dense", limit=limit, filter=flt)]
    if idx:
        prefetch.append(models.Prefetch(query=models.SparseVector(indices=idx, values=val), using="bm25", limit=limit, filter=flt))
    res = client().query_points(s.text_collection, prefetch=prefetch, query=models.FusionQuery(fusion=models.Fusion.RRF), limit=limit, with_payload=True)
    return _hits(res.points)


def search_text_dense(query: str, user: Identity, limit: int, **filt) -> list[dict]:
    s = get_settings()
    res = client().query_points(s.text_collection, query=text_encoder().encode([query])[0].tolist(), using="dense",
                                query_filter=permission_filter(user, **filt), limit=limit, with_payload=True)
    return _hits(res.points)


def search_images_by_text(query: str, user: Identity, limit: int, **filt) -> list[dict]:
    s = get_settings()
    vec = clip_encoder().encode_texts([query])[0].tolist()
    res = client().query_points(s.image_collection, query=vec, using="clip", query_filter=permission_filter(user, **filt), limit=limit, with_payload=True)
    return _hits(res.points)


def search_images_by_image(image, user: Identity, limit: int, **filt) -> list[dict]:
    s = get_settings()
    vec = clip_encoder().encode_images([image])[0].tolist()
    res = client().query_points(s.image_collection, query=vec, using="clip", query_filter=permission_filter(user, **filt), limit=limit, with_payload=True)
    return _hits(res.points)


def rrf_fuse(rankings: list[list[dict]], key: str, k: int = 60) -> list[dict]:
    """Reciprocal Rank Fusion générique (utilisée pour fusionner les résultats texte et image)."""
    scores: dict[str, float] = {}
    items: dict[str, dict] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            kid = item[key]
            scores[kid] = scores.get(kid, 0.0) + 1.0 / (k + rank)
            items.setdefault(kid, item)
    return [items[kid] | {"rrf": round(sc, 5)} for kid, sc in sorted(scores.items(), key=lambda x: -x[1])]
