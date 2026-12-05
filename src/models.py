"""Modelos: GRU (propuesto), variantes para ablacion y la linea base TF-IDF + regresion logistica."""
import torch
import torch.nn as nn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline


class GRUClassifier(nn.Module):
    """Embedding -> GRU (bi/uni) -> agregacion max+media sobre tokens validos -> lineal."""

    def __init__(self, vocab_size, emb_dim=64, hidden=64, bidirectional=True, dropout=0.3):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.gru = nn.GRU(emb_dim, hidden, batch_first=True, bidirectional=bidirectional)
        out_dim = hidden * (2 if bidirectional else 1)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(2 * out_dim, 1)

    def forward(self, x):
        mask = (x != 0).unsqueeze(-1).float()  # (B, T, 1)
        h, _ = self.gru(self.drop(self.emb(x)))  # (B, T, H)
        h_max = (h - 1e4 * (1 - mask)).max(dim=1).values
        h_mean = (h * mask).sum(1) / mask.sum(1).clamp(min=1)
        return self.fc(self.drop(torch.cat([h_max, h_mean], dim=1))).squeeze(-1)


class MeanEmbClassifier(nn.Module):
    """Ablacion sin recurrencia: promedio de embeddings (bolsa de palabras aprendida)."""

    def __init__(self, vocab_size, emb_dim=64, dropout=0.3, **_):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(emb_dim, 1)

    def forward(self, x):
        mask = (x != 0).unsqueeze(-1).float()
        e = (self.emb(x) * mask).sum(1) / mask.sum(1).clamp(min=1)
        return self.fc(self.drop(e)).squeeze(-1)


def build_nn(kind: str, vocab_size: int, **hp) -> nn.Module:
    if kind == "bigru":
        return GRUClassifier(vocab_size, bidirectional=True, **hp)
    if kind == "gru":
        return GRUClassifier(vocab_size, bidirectional=False, **hp)
    if kind == "meanemb":
        return MeanEmbClassifier(vocab_size, **hp)
    raise ValueError(kind)


def build_baseline(C: float = 10.0, seed: int = 0):
    """TF-IDF de palabras (1-2 gramas) + regresion logistica con pesos por clase.
    El vectorizador se ajusta dentro del pipeline, es decir, solo con entrenamiento."""
    return make_pipeline(
        TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=1, sublinear_tf=True),
        LogisticRegression(C=C, class_weight="balanced", max_iter=2000, random_state=seed),
    )


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
