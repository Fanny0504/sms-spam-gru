"""Descarga, limpieza, deduplicacion y particion del UCI SMS Spam Collection.

La particion se fija UNA vez (semilla SPLIT_SEED) y se guarda en data/splits/.
Todos los modelos y todas las semillas de entrenamiento usan esas mismas particiones.
"""
import hashlib
import re
import urllib.request
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_PATH = DATA_DIR / "sms.tsv"
SPLIT_DIR = DATA_DIR / "splits"

# Copia en GitHub del archivo original de UCI (mismo contenido: 5 574 mensajes).
# Fuente original: https://archive.ics.uci.edu/dataset/228/sms+spam+collection
URL = "https://raw.githubusercontent.com/justmarkham/pycon-2016-tutorial/master/data/sms.tsv"
SHA256 = "7d039a24a6083ed9ef0f806ebad56bbb976e3aeb8de05669173bfdc4996c239d"
SPLIT_SEED = 42


def download() -> Path:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    if not RAW_PATH.exists():
        print(f"Descargando {URL}")
        urllib.request.urlretrieve(URL, RAW_PATH)
    digest = hashlib.sha256(RAW_PATH.read_bytes()).hexdigest()
    if digest != SHA256:
        raise RuntimeError(f"SHA-256 inesperado: {digest}")
    return RAW_PATH


def load_raw() -> pd.DataFrame:
    df = pd.read_csv(RAW_PATH, sep="\t", header=None, names=["label", "text"], quoting=3)
    df["y"] = (df["label"] == "spam").astype(int)
    return df


def group_key(text: str) -> str:
    """Clave para detectar duplicados: minusculas y espacios colapsados."""
    return re.sub(r"\s+", " ", text.lower()).strip()


def make_splits(dedup: bool = True, out_dir: Path = SPLIT_DIR) -> dict:
    """70/15/15 estratificado. Con dedup=True se elimina cada mensaje repetido
    ANTES de partir, para que el mismo texto no aparezca en entrenamiento y prueba."""
    df = load_raw()
    df["key"] = df["text"].map(group_key)
    if dedup:
        df = df.drop_duplicates("key").reset_index(drop=True)
    train, tmp = train_test_split(df, test_size=0.30, stratify=df["y"], random_state=SPLIT_SEED)
    val, test = train_test_split(tmp, test_size=0.50, stratify=tmp["y"], random_state=SPLIT_SEED)
    out_dir.mkdir(parents=True, exist_ok=True)
    parts = {"train": train, "val": val, "test": test}
    for name, part in parts.items():
        part[["y", "text"]].to_csv(out_dir / f"{name}.csv", index=False)
    return parts


def load_split(name: str, split_dir: Path = SPLIT_DIR) -> pd.DataFrame:
    return pd.read_csv(split_dir / f"{name}.csv", keep_default_na=False)


def leakage_report(split_dir: Path = SPLIT_DIR) -> dict:
    """Cuenta mensajes de prueba/validacion cuyo texto normalizado aparece en entrenamiento."""
    tr = set(load_split("train", split_dir)["text"].map(group_key))
    out = {}
    for name in ("val", "test"):
        keys = load_split(name, split_dir)["text"].map(group_key)
        out[name] = int(keys.isin(tr).sum())
    return out


if __name__ == "__main__":
    download()
    raw = load_raw()
    print(f"Crudo: {len(raw)} mensajes, spam={raw.y.sum()}")
    parts = make_splits(dedup=True)
    for k, v in parts.items():
        print(f"{k}: n={len(v)} spam={v.y.sum()} ({v.y.mean():.1%})")
    print("Textos repetidos respecto de entrenamiento:", leakage_report())
    # Variante con fuga (solo para la ablacion de fuga de informacion)
    make_splits(dedup=False, out_dir=DATA_DIR / "splits_leaky")
    print("Variante sin deduplicar:", leakage_report(DATA_DIR / "splits_leaky"))
