"""Tokenizador y vocabulario. El vocabulario se construye SOLO con entrenamiento."""
import re
from collections import Counter

import numpy as np

PAD, UNK = 0, 1
_TOKEN_RE = re.compile(r"<url>|<num>|[a-z]+|[£$€!?]")


def normalize(text: str) -> str:
    t = text.lower()
    t = re.sub(r"(https?://\S+|www\.\S+)", " <url> ", t)
    t = re.sub(r"\d+", " <num> ", t)
    return t


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(normalize(text))


class Vocab:
    def __init__(self, texts, min_freq: int = 2, max_size: int = 20000):
        counts = Counter(tok for t in texts for tok in tokenize(t))
        words = [w for w, c in counts.most_common(max_size) if c >= min_freq]
        self.itos = ["<pad>", "<unk>"] + words
        self.stoi = {w: i for i, w in enumerate(self.itos)}

    def __len__(self):
        return len(self.itos)

    def encode(self, texts, max_len: int = 64) -> np.ndarray:
        out = np.zeros((len(texts), max_len), dtype=np.int64)
        for i, t in enumerate(texts):
            ids = [self.stoi.get(tok, UNK) for tok in tokenize(t)][:max_len]
            out[i, : len(ids)] = ids
        return out
