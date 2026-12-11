"""L2.5 — Comparaison sans reranker / reranker initial / reranker adapté sur le split test (documents et
modèles jamais vus à l'entraînement) : nDCG@5, MRR@10, Recall@5 et qualité de la réponse finale
(réponse extractive construite sur le top-5 contenant le fait attendu, cf. maintidoc.rag.service.extractive_answer).

Candidats : top-20 de la recherche hybride Qdrant (dense BGE-M3 + BM25, RRF), sans filtre de modèle
(cas le plus difficile), utilisateur superviseur (accès à tous les documents).
Sorties : docs/rapports/L2.5_metriques_reranker.{json,md} + run MLflow.
Usage : uv run python scripts/evaluate_reranker.py
"""

from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

from maintidoc.config import get_settings  # noqa: E402
from maintidoc.rag.service import Evidence, detect_entities, extractive_answer  # noqa: E402
from maintidoc.retrieval import store  # noqa: E402
from maintidoc.retrieval.reranker import rerank  # noqa: E402
from maintidoc.security.identity import get_user  # noqa: E402

DATA = ROOT / "data" / "datasets" / "reranker"
REPORT = ROOT / "docs" / "rapports"


def ndcg_at(ranked: list[str], relevant: set[str], k: int) -> float:
    dcg = sum(1 / math.log2(i + 2) for i, c in enumerate(ranked[:k]) if c in relevant)
    idcg = sum(1 / math.log2(i + 2) for i in range(min(k, len(relevant))))
    return dcg / idcg if idcg else 0.0


def mrr_at(ranked: list[str], relevant: set[str], k: int) -> float:
    return next((1 / (i + 1) for i, c in enumerate(ranked[:k]) if c in relevant), 0.0)


def recall_at(ranked: list[str], relevant: set[str], k: int) -> float:
    return float(any(c in relevant for c in ranked[:k]))


def squash(t: str) -> str:
    import re

    return re.sub(r"\s+", "", t).lower()


def answer_ok(question: str, passages: list[dict], expected: str) -> float:
    """Qualité de la réponse finale : la réponse produite à partir du top-5 contient-elle le fait attendu ?"""
    ans = extractive_answer(question, Evidence(passages=passages[:5]), detect_entities(question))
    return float(ans.status == "answered" and squash(expected) in squash(ans.answer))


def main() -> None:
    s = get_settings()
    rows = [json.loads(l) for l in (DATA / "test.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    user = get_user("sup.nadia")
    configs = {"sans_reranker": "none", "reranker_initial": "base", "reranker_adapte": "adapted"}
    if not s.reranker_adapted_path.exists():
        configs.pop("reranker_adapte")
    metrics = ("ndcg@5", "mrr@10", "recall@5", "reponse_correcte", "latency_ms")
    results = {name: {k: [] for k in metrics} for name in ["dense_seul", *configs]}
    recall20 = []
    for r in rows:
        rel = set(r["relevant_chunk_ids"])
        cands = store.search_text_hybrid(r["question"], user, 20)
        recall20.append(float(any(c["chunk_id"] in rel for c in cands)))
        t0 = time.perf_counter()
        dense_hits = store.search_text_dense(r["question"], user, 10)
        runs = {"dense_seul": (dense_hits, (time.perf_counter() - t0) * 1000)}
        for name, mode in configs.items():
            t0 = time.perf_counter()
            hits = rerank(r["question"], list(cands), mode=mode) if mode != "none" else list(cands)
            runs[name] = (hits, (time.perf_counter() - t0) * 1000)
        for name, (hits, ms) in runs.items():
            ranked = [c["chunk_id"] for c in hits]
            m = results[name]
            m["latency_ms"].append(ms)
            m["ndcg@5"].append(ndcg_at(ranked, rel, 5))
            m["mrr@10"].append(mrr_at(ranked, rel, 10))
            m["recall@5"].append(recall_at(ranked, rel, 5))
            m["reponse_correcte"].append(answer_ok(r["question"], hits, r["expected_answer"]))
    summary = {name: {k: round(sum(v) / len(v), 4) for k, v in m.items()} for name, m in results.items()}
    summary["_meta"] = {"questions_test": len(rows), "documents_test": sorted({r.get("doc_id", "") for r in rows}),
                        "split": json.loads((DATA / "stats.json").read_text(encoding="utf-8")).get("split_strategy"), "recall@20_candidats_hybrides": round(sum(recall20) / len(recall20), 4),
                        "embedding": s.text_embedding_model, "reranker_base": s.reranker_base_model}
    version_file = s.reranker_adapted_path / "VERSION.json"
    if version_file.exists():
        summary["_meta"]["reranker_adapte_version"] = json.loads(version_file.read_text())["version"]

    REPORT.mkdir(parents=True, exist_ok=True)
    (REPORT / "L2.5_metriques_reranker.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    lines = ["| Configuration | nDCG@5 | MRR@10 | Recall@5 | Réponse finale correcte | Latence (ms/requête) |", "|---|---|---|---|---|---|"]
    label = {"dense_seul": "Dense BGE-M3 seul (référence)", "sans_reranker": "Hybride dense+BM25 (RRF), sans reranker",
             "reranker_initial": "Hybride + reranker initial (mMiniLM mMARCO)", "reranker_adapte": "Hybride + reranker adapté (fine-tuné)"}
    for name in ("dense_seul", "sans_reranker", "reranker_initial", "reranker_adapte"):
        if name in summary:
            m = summary[name]
            lines.append(f"| {label[name]} | {m['ndcg@5']:.3f} | {m['mrr@10']:.3f} | {m['recall@5']:.3f} | {m['reponse_correcte']:.3f} | {m['latency_ms']:.0f} |")
    (REPORT / "L2.5_tableau_metriques.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    try:
        import mlflow

        mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///" + (ROOT / "mlflow.db").as_posix()))
        mlflow.set_experiment("maintidoc-reranker-eval")
        with mlflow.start_run(run_name="comparaison-rerankers"):
            for name, m in summary.items():
                if not name.startswith("_"):
                    mlflow.log_metrics({f"{name}.ndcg5": m["ndcg@5"], f"{name}.mrr10": m["mrr@10"], f"{name}.recall5": m["recall@5"],
                                        f"{name}.reponse_correcte": m["reponse_correcte"]})
            mlflow.log_dict(summary, "metrics.json")
    except Exception as exc:  # noqa: BLE001
        print("MLflow indisponible :", exc)
    print("\n".join(lines))
    print(json.dumps(summary["_meta"], ensure_ascii=False))


if __name__ == "__main__":
    main()
