"""Entrenamiento, evaluacion y utilidades de reproducibilidad."""
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (average_precision_score, f1_score, precision_score,
                             recall_score, roc_auc_score)

from .models import build_baseline, build_nn, count_params
from .text import Vocab

torch.set_num_threads(max(1, os.cpu_count() or 1))


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def best_threshold(y, p):
    """Umbral que maximiza F1 macro en VALIDACION (nunca en prueba)."""
    grid = np.linspace(0.05, 0.95, 91)
    scores = [f1_score(y, p >= t, average="macro") for t in grid]
    return float(grid[int(np.argmax(scores))])


def metrics(y, p, thr):
    yhat = (p >= thr).astype(int)
    return {
        "pr_auc": average_precision_score(y, p),
        "roc_auc": roc_auc_score(y, p),
        "f1_macro": f1_score(y, yhat, average="macro"),
        "precision_spam": precision_score(y, yhat, zero_division=0),
        "recall_spam": recall_score(y, yhat),
    }


# ---------------------------------------------------------------- red neuronal
def predict_nn(model, X, batch=512):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            out.append(torch.sigmoid(model(torch.from_numpy(X[i:i + batch]))).numpy())
    return np.concatenate(out)


def fit_nn(train, val, kind="bigru", seed=0, emb_dim=64, hidden=64, dropout=0.3,
           lr=2e-3, weight_decay=1e-5, batch=64, epochs=20, patience=4, max_len=64,
           verbose=False):
    """Entrena con paro temprano por PR-AUC de validacion. Devuelve el mejor modelo."""
    set_seed(seed)
    vocab = Vocab(train["text"].tolist())  # solo entrenamiento
    Xtr, Xva = vocab.encode(train["text"].tolist(), max_len), vocab.encode(val["text"].tolist(), max_len)
    ytr, yva = train["y"].to_numpy().copy(), val["y"].to_numpy().copy()
    hp = dict(emb_dim=emb_dim, dropout=dropout)
    if kind != "meanemb":
        hp["hidden"] = hidden
    model = build_nn(kind, len(vocab), **hp)
    pos_weight = torch.tensor((ytr == 0).sum() / max(1, (ytr == 1).sum()), dtype=torch.float32)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)  # recibe logits: sin sigmoide previa
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    g = torch.Generator().manual_seed(seed)
    Xtr_t, ytr_t = torch.from_numpy(Xtr), torch.from_numpy(ytr).float()

    best, best_state, wait, history = -1.0, None, 0, []
    t0 = time.time()
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(len(Xtr_t), generator=g)
        tot = 0.0
        for i in range(0, len(perm), batch):
            idx = perm[i:i + batch]
            opt.zero_grad()
            loss = loss_fn(model(Xtr_t[idx]), ytr_t[idx])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += loss.item() * len(idx)
        pva = predict_nn(model, Xva)
        with torch.no_grad():
            vloss = loss_fn(torch.logit(torch.from_numpy(pva).clamp(1e-6, 1 - 1e-6)),
                            torch.from_numpy(yva).float()).item()
        ap = average_precision_score(yva, pva)
        history.append({"epoch": ep + 1, "train_loss": tot / len(perm), "val_loss": vloss, "val_pr_auc": ap})
        if verbose:
            print(history[-1])
        if ap > best + 1e-5:
            best, wait = ap, 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
            if wait >= patience:
                break
    train_time = time.time() - t0
    model.load_state_dict(best_state)
    pva = predict_nn(model, Xva)
    thr = best_threshold(yva, pva)
    return {"model": model, "vocab": vocab, "max_len": max_len, "thr": thr,
            "val_pred": pva, "history": history, "train_time": train_time,
            "n_params": count_params(model), "epochs_run": len(history)}


def nn_predict_texts(fit, texts):
    return predict_nn(fit["model"], fit["vocab"].encode(list(texts), fit["max_len"]))


# ------------------------------------------------------------------ linea base
def fit_baseline(train, val, C=10.0, seed=0):
    t0 = time.time()
    pipe = build_baseline(C=C, seed=seed).fit(train["text"], train["y"])
    train_time = time.time() - t0
    pva = pipe.predict_proba(val["text"])[:, 1]
    thr = best_threshold(val["y"].to_numpy(), pva)
    n_params = pipe[-1].coef_.size + pipe[-1].intercept_.size
    return {"model": pipe, "thr": thr, "val_pred": pva, "train_time": train_time, "n_params": int(n_params)}


def baseline_predict_texts(fit, texts):
    return fit["model"].predict_proba(list(texts))[:, 1]
