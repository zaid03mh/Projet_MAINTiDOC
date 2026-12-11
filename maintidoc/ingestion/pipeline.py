"""Pipeline d'ingestion (L1.2) : PDF -> texte/OCR + figures -> embeddings -> Qdrant ; fichiers -> MinIO ;
métadonnées -> PostgreSQL. Usage : uv run python -m maintidoc.ingestion.pipeline"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import time

from PIL import Image

from maintidoc.config import get_settings
from maintidoc.ingestion.extract import extract_document
from maintidoc.retrieval import store as qstore
from maintidoc.storage import db, files

log = logging.getLogger("maintidoc.ingestion")


def ingest_corpus(corpus_dir=None) -> dict:
    s = get_settings()
    corpus_dir = corpus_dir or s.corpus_dir
    manifest = json.loads((corpus_dir / "manifest.json").read_text(encoding="utf-8"))
    t0 = time.time()
    qstore.recreate_collections()
    report = {"documents": 0, "chunks": 0, "figures": 0, "ocr_pages": 0, "by_family": {}, "by_access_level": {}}
    with db.session() as sess:
        sess.query(db.Document).delete()
        for meta in manifest:
            path = corpus_dir / meta["file"]
            raw = path.read_bytes()
            doc_meta = {k: meta[k] for k in ("doc_id", "title", "family", "model", "doc_type", "version", "status", "access_level")}
            chunks, figures, stats = extract_document(path, doc_meta)
            key = files.store().put(f"documents/{meta['file']}", raw, "application/pdf")
            fig_keys, fig_imgs = [], []
            for f in figures:
                fig_keys.append(files.store().put(f"figures/{f.figure_id.replace(':', '_')}.{f.ext}", f.image_bytes, f"image/{f.ext}"))
                fig_imgs.append(Image.open(io.BytesIO(f.image_bytes)))
            qstore.upsert_chunks(chunks)
            qstore.upsert_figures(figures, fig_imgs, fig_keys)
            sess.add(db.Document(**doc_meta, storage_key=key, sha256=hashlib.sha256(raw).hexdigest(), pages=stats["pages"], ocr_pages=stats["ocr_pages"]))
            report["documents"] += 1
            report["chunks"] += stats["chunks"]
            report["figures"] += stats["figures"]
            report["ocr_pages"] += len(stats["ocr_pages"])
            report["by_family"][meta["family"]] = report["by_family"].get(meta["family"], 0) + 1
            report["by_access_level"][meta["access_level"]] = report["by_access_level"].get(meta["access_level"], 0) + 1
            log.info("%-18s %2d pages, %2d chunks, %d figures%s", meta["doc_id"], stats["pages"], stats["chunks"], stats["figures"],
                     f", OCR pages {stats['ocr_pages']}" if stats["ocr_pages"] else "")
        sess.commit()
    report["duration_s"] = round(time.time() - t0, 1)
    db.audit("system", "ingest_corpus", details=report)
    return report


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    print(json.dumps(ingest_corpus(), ensure_ascii=False, indent=1))
