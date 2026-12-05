"""Demostracion interactiva: clasifica un SMS con la BiGRU y con la linea base.

    pip install gradio
    python app.py            # abre http://127.0.0.1:7860
    python app.py --cli "WINNER!! Claim your prize now, call 09061701461"
"""
import argparse
import pickle

import torch

from src.models import build_baseline  # noqa: F401  (necesario para deserializar el pipeline)
from src.models import build_nn
from src.text import tokenize

with open("models/bigru_seed0_meta.pkl", "rb") as fh:
    META = pickle.load(fh)
MODEL = build_nn("bigru", META["vocab_size"], emb_dim=64, hidden=META["cfg"]["hidden"],
                 dropout=META["cfg"]["dropout"])
MODEL.load_state_dict(torch.load("models/bigru_seed0.pt", map_location="cpu"))
MODEL.eval()
with open("models/tfidf_lr_seed0.pkl", "rb") as fh:
    BASE = pickle.load(fh)


def classify(text: str):
    x = torch.from_numpy(META["vocab"].encode([text], META["max_len"]))
    with torch.no_grad():
        p_gru = torch.sigmoid(MODEL(x)).item()
    p_lr = BASE["model"].predict_proba([text])[0, 1]
    toks = tokenize(text)
    unk = [t for t in toks if t not in META["vocab"].stoi]
    lab = lambda p, t: f"{'SPAM' if p >= t else 'ham'}  (p={p:.3f}, umbral={t:.2f})"
    return lab(p_gru, META["thr"]), lab(p_lr, BASE["thr"]), " ".join(toks), ", ".join(unk) or "—"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cli", type=str, default=None)
    a = ap.parse_args()
    if a.cli:
        g, l, toks, unk = classify(a.cli)
        print(f"BiGRU:        {g}\nTF-IDF + RL:  {l}\nTokens: {toks}\nFuera de vocabulario: {unk}")
    else:
        import gradio as gr
        gr.Interface(
            fn=classify,
            inputs=gr.Textbox(lines=3, label="Mensaje SMS (en inglés)"),
            outputs=[gr.Textbox(label="BiGRU (propuesto)"), gr.Textbox(label="TF-IDF + regresión logística"),
                     gr.Textbox(label="Tokens vistos por la red"), gr.Textbox(label="Palabras fuera de vocabulario")],
            examples=[["WINNER!! You have been selected to receive a £900 prize reward! Call 09061701461"],
                      ["Hey, are we still meeting at 6 for dinner?"],
                      ["Your account has been suspended, verify now at www.secure-login-update.com"]],
            title="Filtro de SMS no deseados — BiGRU vs. TF-IDF",
        ).launch()
