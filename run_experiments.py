"""Regenera TODOS los resultados del articulo.

    python run_experiments.py            # todo (~30-40 min en CPU de 2 nucleos)
    python run_experiments.py --stage main

Etapas:
  tune      seleccion de hiperparametros en VALIDACION (semilla 0)
  main      tabla principal: 5 semillas, evaluacion UNICA en PRUEBA
  ablation  arquitectura, tamano de datos y fuga de informacion (en VALIDACION)
  errors    matrices de confusion, ejemplos mal clasificados, curvas (PRUEBA, ya evaluada en main)
"""
import argparse
import itertools
import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.data import DATA_DIR, download, load_split, make_splits
from src.train import (baseline_predict_texts, fit_baseline, fit_nn, metrics,
                       nn_predict_texts)

RES = Path("results")
RES.mkdir(exist_ok=True)
SEEDS = [0, 1, 2, 3, 4]
NN_GRID = {"hidden": [32, 64, 128], "dropout": [0.3, 0.5], "lr": [1e-3, 3e-3]}
C_GRID = [0.1, 1.0, 10.0, 100.0]


def save(obj, name):
    (RES / name).write_text(json.dumps(obj, indent=2, ensure_ascii=False))


def load(name):
    return json.loads((RES / name).read_text())


def ensure_data():
    download()
    if not (DATA_DIR / "splits" / "test.csv").exists():
        make_splits(dedup=True)
        make_splits(dedup=False, out_dir=DATA_DIR / "splits_leaky")


def stage_tune():
    tr, va = load_split("train"), load_split("val")
    rows = []
    for C in C_GRID:
        f = fit_baseline(tr, va, C=C)
        m = metrics(va.y.values, f["val_pred"], f["thr"])
        rows.append({"model": "tfidf_lr", "C": C, **m})
        print(rows[-1])
    best_C = max((r for r in rows if r["model"] == "tfidf_lr"), key=lambda r: r["pr_auc"])["C"]
    for h, d, lr in itertools.product(*NN_GRID.values()):
        f = fit_nn(tr, va, kind="bigru", seed=0, hidden=h, dropout=d, lr=lr)
        m = metrics(va.y.values, f["val_pred"], f["thr"])
        rows.append({"model": "bigru", "hidden": h, "dropout": d, "lr": lr,
                     "epochs": f["epochs_run"], **m})
        print(rows[-1])
    nn_rows = [r for r in rows if r["model"] == "bigru"]
    best = max(nn_rows, key=lambda r: r["pr_auc"])
    cfg = {"baseline": {"C": best_C},
           "bigru": {"hidden": best["hidden"], "dropout": best["dropout"], "lr": best["lr"]}}
    pd.DataFrame(rows).to_csv(RES / "tuning_val.csv", index=False)
    save(cfg, "best_config.json")
    print("Mejor configuracion:", cfg)


def run_models(tr, va, ev, cfg, seeds, kinds=("tfidf_lr", "bigru"), keep=False):
    """Entrena cada modelo con cada semilla y evalua en `ev`."""
    out, preds, fits = [], {}, {}
    for kind in kinds:
        for s in seeds:
            if kind == "tfidf_lr":
                f = fit_baseline(tr, va, seed=s, **cfg["baseline"])
                p = baseline_predict_texts(f, ev.text)
            else:
                hp = dict(cfg["bigru"])
                if kind == "meanemb":
                    hp.pop("hidden")
                f = fit_nn(tr, va, kind=kind, seed=s, **hp)
                p = nn_predict_texts(f, ev.text)
            m = metrics(ev.y.values, p, f["thr"])
            out.append({"model": kind, "seed": s, "n_params": f["n_params"],
                        "train_time_s": f["train_time"], "thr": f["thr"], **m})
            preds[(kind, s)] = p
            if keep:
                fits[(kind, s)] = f
            print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in out[-1].items()})
    return pd.DataFrame(out), preds, fits


def summarize(df, by="model"):
    cols = ["pr_auc", "roc_auc", "f1_macro", "precision_spam", "recall_spam", "train_time_s", "n_params"]
    cols = [c for c in cols if c in df]
    g = df.groupby(by)[cols]
    return g.mean().round(4).join(g.std(ddof=1).round(4), rsuffix="_std")


def stage_main():
    cfg = load("best_config.json")
    tr, va, te = load_split("train"), load_split("val"), load_split("test")
    df, preds, fits = run_models(tr, va, te, cfg, SEEDS, keep=True)
    df.to_csv(RES / "main_test_per_seed.csv", index=False)
    summ = summarize(df)
    summ.to_csv(RES / "main_table.csv")
    print("\n=== TABLA PRINCIPAL (prueba, media y DE sobre 5 semillas) ===\n", summ.T)
    # Prueba pareada por semilla para saber si la diferencia supera la variabilidad
    a = df[df.model == "bigru"].sort_values("seed").pr_auc.values
    b = df[df.model == "tfidf_lr"].sort_values("seed").pr_auc.values
    save({"diff_pr_auc_mean": float((a - b).mean()), "diff_pr_auc_std": float((a - b).std(ddof=1)),
          "per_seed_diff": (a - b).tolist()}, "main_diff.json")
    # Guardar predicciones de prueba y el modelo de la semilla 0 para el demo y el analisis de errores
    np.savez(RES / "test_preds.npz", **{f"{k}_{s}": v for (k, s), v in preds.items()},
             y=te.y.values)
    Path("models").mkdir(exist_ok=True)
    f = fits[("bigru", 0)]
    torch.save(f["model"].state_dict(), "models/bigru_seed0.pt")
    with open("models/bigru_seed0_meta.pkl", "wb") as fh:
        pickle.dump({"vocab": f["vocab"], "thr": f["thr"], "max_len": f["max_len"],
                     "cfg": cfg["bigru"], "vocab_size": len(f["vocab"])}, fh)
    with open("models/tfidf_lr_seed0.pkl", "wb") as fh:
        pickle.dump({"model": fits[("tfidf_lr", 0)]["model"], "thr": fits[("tfidf_lr", 0)]["thr"]}, fh)
    save({k: [h for h in fits[("bigru", k)]["history"]] for k in [0]}, "bigru_history_seed0.json")
    save({"thresholds": {f"{k}_{s}": fits[(k, s)]["thr"] for (k, s) in fits}}, "thresholds.json")


def stage_ablation():
    cfg = load("best_config.json")
    tr, va = load_split("train"), load_split("val")
    # A1: arquitectura (en validacion)
    df, _, _ = run_models(tr, va, va, cfg, SEEDS, kinds=("bigru", "gru", "meanemb"))
    df.to_csv(RES / "ablation_arch_val.csv", index=False)
    print(summarize(df).T)
    # A2: tamano del conjunto de entrenamiento (submuestreo estratificado fijo)
    rows = []
    for frac in [0.1, 0.25, 0.5, 1.0]:
        sub = tr if frac == 1.0 else tr.groupby("y", group_keys=False).sample(frac=frac, random_state=123)
        d, _, _ = run_models(sub, va, va, cfg, SEEDS)
        d["frac"], d["n_train"] = frac, len(sub)
        rows.append(d)
    df = pd.concat(rows)
    df.to_csv(RES / "ablation_size_val.csv", index=False)
    print(summarize(df, ["model", "frac"]))
    # A3: fuga de informacion. Particion SIN deduplicar: se evalua la misma validacion
    # completa (con textos repetidos de entrenamiento) y solo su subconjunto no visto.
    from src.data import group_key
    ldir = DATA_DIR / "splits_leaky"
    ltr, lva = load_split("train", ldir), load_split("val", ldir)
    seen = lva.text.map(group_key).isin(set(ltr.text.map(group_key))).values
    d, preds, _ = run_models(ltr, lva, lva, cfg, SEEDS)
    rows = []
    for r in d.itertuples():
        p = preds[(r.model, r.seed)]
        for name, mask in [("val_completa", np.ones_like(seen)), ("val_solo_no_vistos", ~seen),
                           ("val_solo_repetidos", seen)]:
            y = lva.y.values[mask]
            if y.min() == y.max():
                continue
            rows.append({"model": r.model, "seed": r.seed, "eval": name, "n": int(mask.sum()),
                         **metrics(y, p[mask], r.thr)})
    df = pd.DataFrame(rows)
    df.to_csv(RES / "ablation_leak_val.csv", index=False)
    print(df.groupby(["model", "eval"])[["n", "pr_auc", "f1_macro"]].agg(["mean", "std"]).round(4))


def stage_errors():
    import figures
    figures.make_all()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["all", "tune", "main", "ablation", "errors"], default="all")
    a = ap.parse_args()
    ensure_data()
    stages = ["tune", "main", "ablation", "errors"] if a.stage == "all" else [a.stage]
    for st in stages:
        print(f"\n########## {st} ##########")
        globals()[f"stage_{st}"]()
