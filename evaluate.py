"""Compara regra, modelo leve e LLM no mesmo conjunto e grava RELATORIO.md."""
import time
from pathlib import Path

from sklearn.metrics import confusion_matrix, f1_score

from classifier import train_classifier
from dataset import LABELS, baseline, build, split
from evaluate_llm import classify
from llm import llm_on


def measure(rows, predict):
    truth = [r["label"] for r in rows]
    start = time.perf_counter()
    pred = [predict(r["text"]) for r in rows]
    ms = (time.perf_counter() - start) * 1000 / len(rows)
    acc = sum(a == b for a, b in zip(truth, pred)) / len(rows)
    return {"acc": acc, "f1": f1_score(truth, pred, average="macro"), "ms": ms,
            "matrix": confusion_matrix(truth, pred, labels=LABELS).tolist()}


def run():
    _, val = split(build())
    model = train_classifier()
    results = {"regra": measure(val, baseline), "tfidf": measure(val, lambda t: model.predict([t])[0])}
    if llm_on():
        results["llm"] = measure(val, classify)
    return results


def markdown(results) -> str:
    lines = ["# Relatório de avaliação", "", "| Abordagem | Acurácia | F1 macro | ms por item |", "|---|---|---|---|"]
    lines += [f"| {n} | {r['acc']:.3f} | {r['f1']:.3f} | {r['ms']:.2f} |" for n, r in results.items()]
    for n, r in results.items():
        lines += ["", f"## Matriz de confusão: {n}", "", "| real \\ previsto | " + " | ".join(LABELS) + " |", "|---" * 4 + "|"]
        lines += [f"| {label} | " + " | ".join(map(str, row)) + " |" for label, row in zip(LABELS, r["matrix"])]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    text = markdown(run())
    Path("RELATORIO.md").write_text(text, encoding="utf-8")
    print(text)
