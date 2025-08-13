"""Gera chamados sintéticos com ruído (erros de digitação e frases ambíguas) e a linha de base."""
import json
import random
from pathlib import Path

LABELS = ["cobranca", "acesso", "erro"]
PHRASES = {
    "cobranca": ["fui cobrado duas vezes", "o boleto veio errado", "quero o reembolso", "a mensalidade subiu sem aviso", "paguei e continua em aberto"],
    "acesso": ["esqueci minha senha", "não consigo entrar", "minha conta bloqueou", "o código de verificação não chega", "meu login sumiu"],
    "erro": ["a tela travou", "aparece uma falha estranha", "o aplicativo fecha sozinho", "o relatório sai em branco", "nada acontece quando clico"],
}
KEYWORDS = {"cobranca": ["cobrad", "boleto", "reembolso"], "acesso": ["senha", "entrar", "bloque"], "erro": ["travou", "erro", "fecha"]}
NOISE = ["", " desde ontem", " no celular", " e preciso disso hoje", " depois da atualização"]


def typo(text: str, rng: random.Random) -> str:
    i = rng.randrange(len(text) - 1)
    return text[:i] + text[i + 1] + text[i] + text[i + 2:]


def build(n: int = 600, seed: int = 7):
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        label = LABELS[i % len(LABELS)]  # classes balanceadas
        text = f"{rng.choice(['Oi', 'Olá', 'Bom dia', ''])} {rng.choice(PHRASES[label])}{rng.choice(NOISE)}".strip()
        if rng.random() < 0.3:
            text = typo(text, rng)
        rows.append({"text": text, "label": label})
    rng.shuffle(rows)
    return rows


def split(rows):
    cut = int(len(rows) * 0.8)
    return rows[:cut], rows[cut:]


def baseline(text: str) -> str:
    return next((label for label, ks in KEYWORDS.items() if any(k in text.lower() for k in ks)), "erro")


def accuracy(rows, predict) -> float:
    return sum(predict(r["text"]) == r["label"] for r in rows) / len(rows)


if __name__ == "__main__":
    Path("data").mkdir(exist_ok=True)
    for name, part in zip(("train", "val"), split(build())):
        Path(f"data/{name}.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in part), encoding="utf-8")
    print("dados em data/")
