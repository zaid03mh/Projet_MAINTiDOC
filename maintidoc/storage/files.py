"""Stockage des fichiers (PDF sources, figures extraites, photos) : MinIO (S3) ou disque local."""

from __future__ import annotations

import io
from functools import lru_cache
from pathlib import Path

from maintidoc.config import get_settings


class LocalStore:
    def __init__(self, root: Path):
        self.root = root
        root.mkdir(parents=True, exist_ok=True)

    def put(self, key: str, data: bytes, content_type: str = "application/octet-stream") -> str:
        p = self.root / key
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data)
        return key

    def get(self, key: str) -> bytes:
        p = (self.root / key).resolve()
        if self.root.resolve() not in p.parents:
            raise PermissionError("chemin hors du stockage")
        return p.read_bytes()


class MinioStore:
    def __init__(self):
        from minio import Minio

        s = get_settings()
        self.bucket = s.minio_bucket
        self.client = Minio(s.minio_endpoint, access_key=s.minio_access_key, secret_key=s.minio_secret_key.get_secret_value(), secure=s.minio_secure)
        if not self.client.bucket_exists(self.bucket):
            self.client.make_bucket(self.bucket)

    def put(self, key: str, data: bytes, content_type: str = "application/octet-stream") -> str:
        self.client.put_object(self.bucket, key, io.BytesIO(data), len(data), content_type=content_type)
        return key

    def get(self, key: str) -> bytes:
        resp = self.client.get_object(self.bucket, key)
        try:
            return resp.read()
        finally:
            resp.close()
            resp.release_conn()


@lru_cache(maxsize=1)
def store():
    s = get_settings()
    return MinioStore() if s.storage_backend == "minio" else LocalStore(s.data_dir / "objects")


def reset_store() -> None:
    store.cache_clear()
