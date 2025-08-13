"""Compara um LLM (zero-shot) com a linha de base, antes de decidir pelo fine-tuning."""
from dataset import LABELS, accuracy, baseline, build
from llm import llm, llm_on


def classify(text: str) -> str:
    answer = llm(f"Classifique o chamado. Responda só com uma palavra: {', '.join(LABELS)}.", text).lower()
    return next((label for label in LABELS if label in answer), "erro")


if __name__ == "__main__":
    rows = build()[240:]
    print("linha de base:", accuracy(rows, baseline))
    print("LLM:", accuracy(rows, classify) if llm_on() else "defina LLM_BASE_URL")
