"""L2.4 — Fine-tuning du reranker multilingue (cross-encoder mMiniLM) sur le jeu d'adaptation.

Suivi MLflow (paramètres, pertes, artefact) et version enregistrée dans models/reranker-maintidoc/VERSION.json.
Usage : uv run python scripts/train_reranker.py [--epochs 2]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

from maintidoc.config import get_settings  # noqa: E402

DATA = ROOT / "data" / "datasets" / "reranker"


def pairs(split: str) -> list[dict]:
    rows = [json.loads(l) for l in (DATA / f"{split}.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    out = []
    for r in rows:
        out.append({"query": r["question"], "passage": r["positive"]["text"], "label": 1.0})
        out += [{"query": r["question"], "passage": n["text"], "label": 0.0} for n in r["negatives"]]
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch", type=int, default=16)
    args = ap.parse_args()

    import mlflow
    from datasets import Dataset
    from sentence_transformers.cross_encoder import CrossEncoder, CrossEncoderTrainer, CrossEncoderTrainingArguments
    from sentence_transformers.cross_encoder.losses import BinaryCrossEntropyLoss

    s = get_settings()
    train, val = pairs("train"), pairs("val")
    data_hash = hashlib.sha256((DATA / "train.jsonl").read_bytes()).hexdigest()[:12]
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "sqlite:///" + (ROOT / "mlflow.db").as_posix()))
    mlflow.set_experiment("maintidoc-reranker")

    model = CrossEncoder(s.reranker_base_model, num_labels=1, max_length=256)
    out_dir = s.reranker_adapted_path
    targs = CrossEncoderTrainingArguments(
        output_dir=str(ROOT / "data" / "tmp_reranker"), num_train_epochs=args.epochs, per_device_train_batch_size=args.batch,
        learning_rate=args.lr, warmup_ratio=0.1, eval_strategy="epoch", save_strategy="no", logging_steps=10, report_to="none", seed=42,
        use_cpu=True, dataloader_num_workers=0,
    )
    with mlflow.start_run(run_name=f"mmarco-mMiniLM-ft-{data_hash}") as run:
        mlflow.log_params({"base_model": s.reranker_base_model, "epochs": args.epochs, "lr": args.lr, "batch": args.batch,
                           "train_pairs": len(train), "val_pairs": len(val), "dataset_sha": data_hash, "max_length": 256})
        t0 = time.time()
        trainer = CrossEncoderTrainer(model=model, args=targs, train_dataset=Dataset.from_list(train), eval_dataset=Dataset.from_list(val),
                                      loss=BinaryCrossEntropyLoss(model))
        trainer.train()
        for entry in trainer.state.log_history:
            step = entry.get("step", 0)
            for k in ("loss", "eval_loss"):
                if k in entry:
                    mlflow.log_metric(k, entry[k], step=step)
        out_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(str(out_dir))
        version = {"name": "reranker-maintidoc", "version": f"1.0.0+{data_hash}", "base_model": s.reranker_base_model, "dataset_sha": data_hash,
                   "epochs": args.epochs, "lr": args.lr, "train_pairs": len(train), "train_time_s": round(time.time() - t0, 1), "mlflow_run_id": run.info.run_id}
        (out_dir / "VERSION.json").write_text(json.dumps(version, indent=1), encoding="utf-8")
        mlflow.log_metric("train_time_s", version["train_time_s"])
        mlflow.log_dict(version, "VERSION.json")
    print(json.dumps(version, indent=1))


if __name__ == "__main__":
    main()
