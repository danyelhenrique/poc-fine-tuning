"""Modelo leve (TF-IDF de caracteres + regressão logística): treina em segundos, sem GPU."""
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from dataset import build, split


def train_classifier():
    rows, _ = split(build())
    model = make_pipeline(TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)), LogisticRegression(max_iter=1000))
    return model.fit([r["text"] for r in rows], [r["label"] for r in rows])
