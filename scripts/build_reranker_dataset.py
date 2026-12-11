"""L2.3 — Jeu de données d'adaptation du reranker : (question, passage pertinent, négatifs difficiles).

Les questions sont générées à partir des faits structurés du corpus (maintidoc/demo/facts.py), et
chaque exemple est VÉRIFIÉ automatiquement :
  - le passage positif est un chunk réellement indexé qui contient la réponse attendue ;
  - chaque négatif ne contient PAS la réponse attendue ;
  - négatif « jumeau » : même question pour un autre modèle (lexicalement très proche) ;
  - négatif « miné » : meilleur chunk BM25 qui ne contient pas la réponse.
Le découpage train/val/test est fait par FAIT (les paraphrases d'un même fait restent ensemble).

Usage : uv run python scripts/build_reranker_dataset.py
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from maintidoc.config import get_settings  # noqa: E402
from maintidoc.demo.facts import EQUIPMENTS, LOTO_STEPS  # noqa: E402
from maintidoc.ingestion.extract import extract_document  # noqa: E402
from maintidoc.retrieval.encoders import BM25Encoder, normalize_tokens  # noqa: E402

OUT = ROOT / "data" / "datasets" / "reranker"
rnd = random.Random(42)


def squash(t: str) -> str:
    return re.sub(r"\s+", "", t).lower()


def facts() -> list[dict]:
    """Chaque fait : identifiant, document cible, réponse attendue (sous-chaîne vérifiable), questions paraphrasées."""
    out = []
    for e in EQUIPMENTS:
        m = e.model
        for f in e.faults:
            out.append({"fact_id": f"{m}:{f.code}:action", "doc": f"GD-{m}", "model": m, "answer": f"Action corrective : {f.action[:50]}", "twin": f.code,
                        "questions": [f"Que faire en cas de code {f.code} sur la {m} ?", f"La {m} affiche le défaut {f.code}, quelle est l'action corrective ?",
                                      f"Procédure de remise en service après l'alarme {f.code} sur {m}", f"{m} code {f.code} : comment intervenir ?",
                                      f"Quelle intervention réaliser quand le panneau de la {m} indique {f.code} ?"]})
            out.append({"fact_id": f"{m}:{f.code}:cause", "doc": f"GD-{m}", "model": m, "answer": f"Cause probable : {f.cause[:45]}", "twin": f.code,
                        "questions": [f"Quelle est la cause probable du code {f.code} sur la {m} ?", f"Pourquoi la {m} déclenche-t-elle le défaut {f.code} ?",
                                      f"Origine de l'alarme {f.code} ({m}) ?"]})
            out.append({"fact_id": f"{m}:{f.code}:symptome", "doc": f"MU-{m}-v3", "model": m, "answer": f"Pictogramme du code {f.code} : {f.symptom[:30]}", "twin": f.code,
                        "questions": [f"Sur la {m}, que signifie le {f.symptom} ?", f"Signification du pictogramme associé au code {f.code} sur le panneau de la {m}"]})
        for t in e.tasks:
            out.append({"fact_id": f"{m}:task:{t.name}", "doc": f"PM-{m}", "model": m, "answer": f"{t.name} : intervalle {t.interval_h} heures", "twin": t.name,
                        "questions": [f"Quel est l'intervalle pour l'opération « {t.name.lower()} » sur la {m} ?", f"Tous les combien d'heures faut-il réaliser : {t.name.lower()} ({m}) ?",
                                      f"Périodicité de maintenance préventive {m} : {t.name.lower()}", f"{t.name} sur {m} : à quelle fréquence ?"]})
        for piece, nm in e.torques.items():
            out.append({"fact_id": f"{m}:torque:{piece}", "doc": f"PM-{m}", "model": m, "answer": f"Couple de serrage {piece} sur {m} : {nm} N.m", "twin": piece,
                        "questions": [f"Quel est le couple de serrage {piece} de la {m} ?", f"À quel couple serrer {piece} sur {m} ?",
                                      f"{m} : valeur de serrage pour {piece}", f"Couple dynamométrique {piece} ({m})"]})
        for k, v in e.params.items():
            out.append({"fact_id": f"{m}:param:{k}", "doc": f"NR-{m}", "model": m, "answer": f"Paramètre {k} du {m} : {v}", "twin": k,
                        "questions": [f"Quelle est la valeur du paramètre « {k} » du {m} ?", f"Réglage usine {m} : {k} ?", f"{k} réglé(e) en usine sur la {m}"]})
        for i, part in enumerate(e.parts, start=1):
            out.append({"fact_id": f"{m}:part:{i}", "doc": f"SE-{m}", "model": m, "answer": f"Repère {i} : {part}", "twin": f"Repère {i}",
                        "questions": [f"Quel composant porte le repère {i} sur la vue éclatée de la {m} ?", f"Nomenclature {m} : à quoi correspond le repère {i} ?"]})
    for fam, steps in LOTO_STEPS.items():
        for i, step in enumerate(steps, start=1):
            out.append({"fact_id": f"{fam}:loto:{i}", "doc": f"PR-LOTO-{fam.upper()}", "model": None, "answer": f"Étape {i} : {step[:40]}", "twin": f"Étape {i}",
                        "questions": [f"Quelle est l'étape {i} de la consignation des {fam} ?", f"Consignation (LOTO) {fam} : que faire à l'étape {i} ?"]})
    return out


# Split PAR DOCUMENT (cahier des charges V2 §2.5) : aucun document n'est partagé entre train/val/test.
# Le test porte sur deux modèles entièrement tenus à l'écart (un par famille) ; la validation sur un
# sous-ensemble de documents des autres modèles (tirage déterministe par doc_id).
TEST_MODELS = {"PC-300", "CA-110"}


def split_for_doc(doc_id: str, model: str | None) -> str:
    if model in TEST_MODELS:
        return "test"
    if model is None:  # procédures de famille (LOTO)
        return "val" if doc_id.endswith("POMPES") else "train"
    return "val" if int(hashlib.md5(doc_id.encode()).hexdigest(), 16) % 5 == 0 else "train"


def load_chunks() -> list[dict]:
    s = get_settings()
    manifest = json.loads((s.corpus_dir / "manifest.json").read_text(encoding="utf-8"))
    chunks = []
    for meta in manifest:
        doc_meta = {k: meta[k] for k in ("doc_id", "title", "family", "model", "doc_type", "version", "status", "access_level")}
        cs, _, _ = extract_document(s.corpus_dir / meta["file"], doc_meta)
        chunks += [{"chunk_id": c.chunk_id, "doc_id": meta["doc_id"], "model": meta["model"], "status": meta["status"], "text": c.text} for c in cs]
    return chunks


def main() -> None:
    chunks = [c for c in load_chunks() if c["status"] == "en_vigueur"]
    bm25 = BM25Encoder()
    toks = [Counter(normalize_tokens(c["text"])) for c in chunks]
    df = Counter(t for tk in toks for t in tk)
    import math

    def bm25_rank(q: str) -> list[int]:
        qt = set(normalize_tokens(q))
        scores = []
        for i, tk in enumerate(toks):
            dl = sum(tk.values())
            sc = sum(math.log(1 + len(chunks) / (1 + df[t])) * tk[t] * (bm25.k1 + 1) / (tk[t] + bm25.k1 * (1 - bm25.b + bm25.b * dl / bm25.avgdl)) for t in qt if t in tk)
            scores.append(sc)
        return sorted(range(len(chunks)), key=lambda i: -scores[i])

    all_facts = facts()
    by_twin: dict[str, list[dict]] = {}
    for f in all_facts:
        by_twin.setdefault(f["fact_id"].split(":", 1)[1], []).append(f)

    rows, dropped = [], []
    for f in all_facts:
        rel = [c for c in chunks if c["doc_id"] == f["doc"] and squash(f["answer"]) in squash(c["text"])]
        if not rel:
            dropped.append(f["fact_id"])
            continue
        rel_ids = {c["chunk_id"] for c in rel}
        twins = [g for g in by_twin[f["fact_id"].split(":", 1)[1]] if g["fact_id"] != f["fact_id"]]
        twin_chunks = [c for g in twins for c in chunks if c["doc_id"] == g["doc"] and squash(g["answer"]) in squash(c["text"])]
        split = split_for_doc(f["doc"], f["model"])
        contra = [c for c in chunks if f["model"] and c["doc_id"] == f"FT-{f['model']}" and squash(f["answer"].split(" : ")[0]) in squash(c["text"])]
        for qi, q in enumerate(f["questions"]):
            negs = []
            for c in [c for c in contra if split_for_doc(c["doc_id"], c["model"]) == split]:  # source contradictoire en vigueur (fiche fournisseur) : négatif difficile
                if squash(f["answer"]) not in squash(c["text"]):
                    negs.append({"chunk_id": c["chunk_id"], "text": c["text"], "kind": "source_contradictoire"})
            same = lambda c: split_for_doc(c["doc_id"], c["model"]) == split  # noqa: E731 - négatifs pris dans le même split (aucune fuite)
            twin = next((c for c in rnd.sample(twin_chunks, len(twin_chunks)) if same(c) and c["chunk_id"] not in rel_ids and squash(f["answer"]) not in squash(c["text"])), None)
            if twin:
                negs.append({"chunk_id": twin["chunk_id"], "text": twin["text"], "kind": "jumeau_autre_modele"})
            for i in bm25_rank(q)[:10]:
                c = chunks[i]
                if same(c) and c["chunk_id"] not in rel_ids and squash(f["answer"]) not in squash(c["text"]) and all(n["chunk_id"] != c["chunk_id"] for n in negs):
                    negs.append({"chunk_id": c["chunk_id"], "text": c["text"], "kind": "bm25_mine"})
                    break
            # Vérification finale de chaque exemple
            pos = rel[0]
            assert squash(f["answer"]) in squash(pos["text"])
            assert all(squash(f["answer"]) not in squash(n["text"]) for n in negs)
            rows.append({"qid": f"{f['fact_id']}#{qi}", "fact_id": f["fact_id"], "doc_id": f["doc"], "split": split, "question": q, "model": f["model"],
                         "expected_answer": f["answer"], "positive": {"chunk_id": pos["chunk_id"], "text": pos["text"]},
                         "relevant_chunk_ids": sorted(rel_ids), "negatives": negs})

    OUT.mkdir(parents=True, exist_ok=True)
    stats = {}
    for split in ("train", "val", "test"):
        part = [r for r in rows if r["split"] == split]
        (OUT / f"{split}.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in part) + "\n", encoding="utf-8")
        stats[split] = {"questions": len(part), "triplets": sum(len(r["negatives"]) for r in part), "facts": len({r["fact_id"] for r in part}),
                        "documents": sorted({r["doc_id"] for r in part})}
    stats["total_triplets"] = sum(v["triplets"] for v in stats.values())
    docs = [set(stats[s]["documents"]) for s in ("train", "val", "test")]
    assert not (docs[0] & docs[1] or docs[0] & docs[2] or docs[1] & docs[2]), "fuite de document entre splits"
    stats["split_strategy"] = f"par document ; test = modèles tenus à l'écart {sorted(TEST_MODELS)}"
    stats["facts_dropped_unverifiable"] = dropped
    (OUT / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(stats, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
