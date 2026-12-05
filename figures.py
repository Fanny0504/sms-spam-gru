"""Figuras (legibles en escala de grises), tablas LaTeX y analisis de errores.
Lee solo archivos de results/; no vuelve a evaluar en prueba."""
import json
from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_curve

from src.data import load_split

RES, FIG, TAB = Path("results"), Path("results/figures"), Path("results/tables")
NAMES = {"tfidf_lr": "TF-IDF + RL", "bigru": "BiGRU", "gru": "GRU unidir.", "meanemb": "Prom. embeddings"}
plt.rcParams.update({"font.size": 9, "figure.dpi": 200, "savefig.bbox": "tight"})


def pm(m, s, d=3):
    return f"{m:.{d}f} $\\pm$ {s:.{d}f}"


def fig_learning():
    h = pd.DataFrame(json.loads((RES / "bigru_history_seed0.json").read_text())["0"])
    fig, ax = plt.subplots(1, 2, figsize=(6.2, 2.3))
    ax[0].plot(h.epoch, h.train_loss, "k-o", ms=3, label="entrenamiento")
    ax[0].plot(h.epoch, h.val_loss, "k--s", ms=3, mfc="w", label="validación")
    ax[0].set(xlabel="época", ylabel="pérdida BCE ponderada"); ax[0].legend(frameon=False)
    ax[1].plot(h.epoch, h.val_pr_auc, "k-^", ms=3)
    best = h.val_pr_auc.idxmax()
    ax[1].axvline(h.epoch[best], color="0.5", ls=":", lw=1)
    ax[1].set(xlabel="época", ylabel="PR-AUC validación")
    fig.tight_layout(); fig.savefig(FIG / "curvas_aprendizaje.pdf"); fig.savefig(FIG / "curvas_aprendizaje.png")
    plt.close(fig)


def fig_pr_and_cm():
    z = np.load(RES / "test_preds.npz")
    y = z["y"]
    thr = json.loads((RES / "thresholds.json").read_text())["thresholds"]
    fig, ax = plt.subplots(figsize=(3.1, 2.6))
    for k, st in [("tfidf_lr", "k--"), ("bigru", "k-")]:
        p, r, _ = precision_recall_curve(y, z[f"{k}_0"])
        ax.plot(r, p, st, lw=1.3, label=NAMES[k])
    ax.set(xlabel="exhaustividad (spam)", ylabel="precisión (spam)", ylim=(0.5, 1.01))
    ax.legend(frameon=False, loc="lower left")
    fig.savefig(FIG / "curva_pr_prueba.pdf"); fig.savefig(FIG / "curva_pr_prueba.png"); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(5.6, 2.4))
    cms = {}
    for ax, k in zip(axes, ["tfidf_lr", "bigru"]):
        cm = confusion_matrix(y, z[f"{k}_0"] >= thr[f"{k}_0"])
        cms[k] = cm.tolist()
        ax.imshow(cm, cmap="Greys", vmin=0, vmax=cm.max() * 1.6)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=11)
        ax.set_xticks([0, 1], ["ham", "spam"]); ax.set_yticks([0, 1], ["ham", "spam"])
        ax.set(title=NAMES[k], xlabel="predicción", ylabel="real")
    fig.tight_layout(); fig.savefig(FIG / "matrices_confusion.pdf"); fig.savefig(FIG / "matrices_confusion.png")
    plt.close(fig)
    (RES / "confusion_seed0.json").write_text(json.dumps(cms))


def fig_size():
    df = pd.read_csv(RES / "ablation_size_val.csv")
    g = df.groupby(["model", "n_train"]).pr_auc.agg(["mean", "std"]).reset_index()
    fig, ax = plt.subplots(figsize=(3.1, 2.4))
    for k, st, mfc in [("tfidf_lr", "--s", "w"), ("bigru", "-o", "k")]:
        d = g[g.model == k]
        ax.errorbar(d.n_train, d["mean"], yerr=d["std"], fmt="k" + st, mfc=mfc, ms=4, capsize=3, lw=1.2,
                    label=NAMES[k])
    ax.set(xscale="log", xlabel="mensajes de entrenamiento", ylabel="PR-AUC validación")
    ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    ax.set_xticks(sorted(g.n_train.unique()), [str(v) for v in sorted(g.n_train.unique())])
    ax.legend(frameon=False, loc="lower right")
    fig.savefig(FIG / "tamano_datos.pdf"); fig.savefig(FIG / "tamano_datos.png"); plt.close(fig)


def tables():
    m = pd.read_csv(RES / "main_test_per_seed.csv")
    g = m.groupby("model")
    rows = []
    for k in ["tfidf_lr", "bigru"]:
        d = g.get_group(k)
        rows.append(f"{NAMES[k]} & {int(d.n_params.iloc[0]):,} & "
                    + " & ".join(pm(d[c].mean(), d[c].std(ddof=1)) for c in
                                 ["pr_auc", "roc_auc", "f1_macro", "precision_spam", "recall_spam"])
                    + f" & {d.train_time_s.mean():.1f} \\\\")
    (TAB / "principal.tex").write_text("\n".join(rows).replace(",", "\\,"))

    a = pd.read_csv(RES / "ablation_arch_val.csv").groupby("model")
    rows = []
    for k in ["bigru", "gru", "meanemb"]:
        d = a.get_group(k)
        rows.append(f"{NAMES[k]} & {int(d.n_params.iloc[0]):,} & {pm(d.pr_auc.mean(), d.pr_auc.std(ddof=1))} & "
                    f"{pm(d.f1_macro.mean(), d.f1_macro.std(ddof=1))} & {d.train_time_s.mean():.1f} \\\\")
    (TAB / "ablacion_arquitectura.tex").write_text("\n".join(rows).replace(",", "\\,"))

    l = pd.read_csv(RES / "ablation_leak_val.csv")
    rows = []
    lab = {"val_completa": "Validación completa", "val_solo_no_vistos": "Sólo textos no vistos",
           "val_solo_repetidos": "Sólo textos repetidos"}
    for e in ["val_completa", "val_solo_no_vistos", "val_solo_repetidos"]:
        cells = []
        for k in ["tfidf_lr", "bigru"]:
            d = l[(l.model == k) & (l["eval"] == e)]
            cells.append(pm(d.pr_auc.mean(), d.pr_auc.std(ddof=1)))
        n = int(l[l["eval"] == e].n.iloc[0])
        rows.append(f"{lab[e]} & {n} & " + " & ".join(cells) + " \\\\")
    (TAB / "fuga.tex").write_text("\n".join(rows))


def errors():
    te = load_split("test")
    z = np.load(RES / "test_preds.npz")
    thr = json.loads((RES / "thresholds.json").read_text())["thresholds"]
    out = te.copy()
    for k in ["tfidf_lr", "bigru"]:
        out[f"p_{k}"] = z[f"{k}_0"].round(3)
        out[f"err_{k}"] = (z[f"{k}_0"] >= thr[f"{k}_0"]).astype(int) != te.y.values
    wrong = out[out.err_tfidf_lr | out.err_bigru].copy()
    wrong["tipo"] = np.where(wrong.y == 1, "FN (spam no detectado)", "FP (ham marcado como spam)")
    wrong.sort_values(["tipo", "p_bigru"]).to_csv(RES / "errores_prueba_seed0.csv", index=False)
    s = {"bigru_FP": int(((out.y == 0) & out.err_bigru).sum()), "bigru_FN": int(((out.y == 1) & out.err_bigru).sum()),
         "lr_FP": int(((out.y == 0) & out.err_tfidf_lr).sum()), "lr_FN": int(((out.y == 1) & out.err_tfidf_lr).sum()),
         "ambos": int((out.err_bigru & out.err_tfidf_lr).sum()),
         "solo_bigru": int((out.err_bigru & ~out.err_tfidf_lr).sum()),
         "solo_lr": int((~out.err_bigru & out.err_tfidf_lr).sum())}
    (RES / "errores_resumen.json").write_text(json.dumps(s, indent=2))
    print(s)


def bootstrap(n_boot=2000, seed=0):
    """IC 95 % por bootstrap del conjunto de prueba para la diferencia de PR-AUC
    (media de las 5 semillas de BiGRU menos TF-IDF + RL). Remuestrea mensajes, no reentrena."""
    from sklearn.metrics import average_precision_score as ap
    z = np.load(RES / "test_preds.npz")
    y = z["y"]
    g = [z[f"bigru_{s}"] for s in range(5)]
    b = z["tfidf_lr_0"]
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        if y[i].sum() == 0:
            continue
        diffs.append(np.mean([ap(y[i], p[i]) for p in g]) - ap(y[i], b[i]))
    diffs = np.array(diffs)
    out = {"diff_mean": float(diffs.mean()), "ci95": [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))],
           "p_diff_le_0": float((diffs <= 0).mean())}
    (RES / "bootstrap_pr_auc.json").write_text(json.dumps(out, indent=2))
    print("Bootstrap:", out)


def make_all():
    FIG.mkdir(parents=True, exist_ok=True); TAB.mkdir(parents=True, exist_ok=True)
    fig_learning(); fig_pr_and_cm(); fig_size(); tables(); errors(); bootstrap()
    # copia para que paper/ compile por si sola (p. ej., subida a Overleaf)
    import shutil
    for src, dst in [(FIG, Path("paper/figuras")), (TAB, Path("paper/tablas"))]:
        dst.mkdir(parents=True, exist_ok=True)
        for f in src.glob("*.pdf" if src == FIG else "*.tex"):
            shutil.copy(f, dst / f.name)
    print("Figuras en", FIG, "y tablas en", TAB)


if __name__ == "__main__":
    make_all()
