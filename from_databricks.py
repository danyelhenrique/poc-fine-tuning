"""Gera data/train.jsonl e data/val.jsonl a partir de uma golden table (colunas text e label)."""
import json
import os
from pathlib import Path

import databricks
from dataset import LABELS, split

if __name__ == "__main__":
    rows = [r for r in databricks.query(os.getenv("GOLDEN_TABLE", "main.gold.chamados"), 10000) if r["label"] in LABELS]
    Path("data").mkdir(exist_ok=True)
    for name, part in zip(("train", "val"), split(rows)):
        Path(f"data/{name}.jsonl").write_text("\n".join(json.dumps({"text": r["text"], "label": r["label"]}, ensure_ascii=False) for r in part), encoding="utf-8")
    print(len(rows), "linhas")
