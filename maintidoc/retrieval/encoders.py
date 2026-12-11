"""Encodeurs : dense texte (BGE-M3), CLIP multilingue (texte <-> image), BM25 creux (lexical).

Le backend "hash" fournit des encodeurs déterministes très légers (aucun téléchargement) pour
les tests automatisés ; il n'est pas destiné à la production.
"""

from __future__ import annotations

import hashlib
import math
import re
import unicodedata
import zlib
from collections import Counter
from functools import lru_cache

import numpy as np
from PIL import Image

from maintidoc.config import get_settings

STOPWORDS = set(
    """a au aux avec ce ces cet cette d de des du dans en est et il ils je la le les leur lui ma mais me mes mon ne
    nous on ou par pas pour qu que quel quelle quels quelles qui sa se ses son sont sur ta te tes ton tu un une vos
    votre vous y l s n c j m t faut dois doit quoi comment combien faire the of to and is""".split()
)


def normalize_tokens(text: str) -> list[str]:
    text = unicodedata.normalize("NFKD", text.lower()).encode("ascii", "ignore").decode()
    return [t for t in re.findall(r"[a-z0-9]+(?:[-.][a-z0-9]+)*", text) if t not in STOPWORDS and len(t) > 1]


# --------------------------------------------------------------------------- BM25 creux
class BM25Encoder:
    """Vecteurs creux BM25 : le poids TF saturé est calculé ici, l'IDF est appliqué par Qdrant
    (modifier=IDF), ce qui reproduit le score BM25 complet côté base vectorielle."""

    def __init__(self, k1: float = 1.2, b: float = 0.75, avgdl: float = 90.0):
        self.k1, self.b, self.avgdl = k1, b, avgdl

    @staticmethod
    def token_id(tok: str) -> int:
        return zlib.crc32(tok.encode()) & 0x7FFFFFFF

    def encode_document(self, text: str) -> tuple[list[int], list[float]]:
        toks = normalize_tokens(text)
        tf, dl = Counter(toks), len(toks) or 1
        idx, val = [], []
        for tok, f in tf.items():
            idx.append(self.token_id(tok))
            val.append(f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / self.avgdl)))
        return idx, val

    def encode_query(self, text: str) -> tuple[list[int], list[float]]:
        toks = sorted(set(normalize_tokens(text)))
        return [self.token_id(t) for t in toks], [1.0] * len(toks)


# --------------------------------------------------------------------------- backend hash (tests)
def _hash_vec(features: list[str], dim: int) -> np.ndarray:
    v = np.zeros(dim, dtype=np.float32)
    for f in features:
        h = int(hashlib.md5(f.encode()).hexdigest(), 16)
        v[h % dim] += 1.0 if (h >> 64) & 1 else -1.0
    n = np.linalg.norm(v)
    return v / n if n else v


def _text_features(text: str) -> list[str]:
    toks = normalize_tokens(text)
    grams = [t[i:i + 4] for t in toks for i in range(max(1, len(t) - 3))]
    return toks + toks + grams


class HashTextEncoder:
    dim = 384

    def encode(self, texts: list[str]) -> np.ndarray:
        return np.stack([_hash_vec(_text_features(t), self.dim) for t in texts])


class HashClipEncoder:
    dim = 512

    def encode_texts(self, texts: list[str]) -> np.ndarray:
        return np.stack([_hash_vec(_text_features(t), self.dim) for t in texts])

    def encode_images(self, images: list[Image.Image]) -> np.ndarray:
        out = []
        for img in images:
            a = np.asarray(img.convert("RGB").resize((13, 13)), dtype=np.float32).reshape(-1)  # 507 valeurs
            a = np.pad(a - a.mean(), (0, self.dim - a.size))
            out.append(a / (np.linalg.norm(a) or 1.0))
        return np.stack(out)


# --------------------------------------------------------------------------- backend sentence-transformers
class STTextEncoder:
    def __init__(self, name: str):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(name)
        self.dim = self.model.get_sentence_embedding_dimension()

    def encode(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(texts, batch_size=16, normalize_embeddings=True, convert_to_numpy=True)


class STClipEncoder:
    """CLIP multilingue : encodeur d'images ViT-B/32 + encodeur de texte multilingue distillé dans le même espace."""

    dim = 512

    def __init__(self, image_model: str, text_model: str):
        from sentence_transformers import SentenceTransformer

        self.image_model = SentenceTransformer(image_model)
        self.text_model = SentenceTransformer(text_model)

    def encode_texts(self, texts: list[str]) -> np.ndarray:
        return self.text_model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)

    def encode_images(self, images: list[Image.Image]) -> np.ndarray:
        return self.image_model.encode([i.convert("RGB") for i in images], normalize_embeddings=True, convert_to_numpy=True)


@lru_cache(maxsize=1)
def text_encoder():
    s = get_settings()
    return HashTextEncoder() if s.embedding_backend == "hash" else STTextEncoder(s.text_embedding_model)


@lru_cache(maxsize=1)
def clip_encoder():
    s = get_settings()
    return HashClipEncoder() if s.embedding_backend == "hash" else STClipEncoder(s.clip_image_model, s.clip_text_model)


@lru_cache(maxsize=1)
def bm25_encoder() -> BM25Encoder:
    return BM25Encoder()


def reset_encoders() -> None:
    text_encoder.cache_clear()
    clip_encoder.cache_clear()


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / ((np.linalg.norm(a) * np.linalg.norm(b)) or math.inf))
