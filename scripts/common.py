"""Utilitaires partages: chargement du CSV releves_klaxo3.csv."""
import os
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV_PATH = os.path.join(ROOT, "releves_klaxo3.csv")
FIGURES_DIR = os.path.join(ROOT, "figures")
os.makedirs(FIGURES_DIR, exist_ok=True)

COLS = [
    "datetime", "city", "state", "country", "shape",
    "duration_seconds", "duration_hours_min", "comments",
    "date_posted", "latitude", "longitude",
]


def load_raw(verbose=True):
    """Charge le CSV brut (sans en-tete). Certaines lignes ont un champ
    'comments' mal echappe (virgule non protegee) -> on utilise l'engine
    python avec on_bad_lines='warn' et on compte les lignes ignorees."""
    import warnings, io, contextlib
    buf = io.StringIO()
    with contextlib.redirect_stderr(buf), warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        df = pd.read_csv(CSV_PATH, header=None, names=COLS, engine="python", on_bad_lines="warn")
        n_bad = sum(1 for msg in w if "Skipping line" in str(msg.message))
    if verbose:
        print(f"[common.load_raw] lignes chargees: {len(df)}, lignes ignorees (mal formees): {n_bad}")
    return df


def parse_datetime(series):
    """Parse la colonne datetime. Gere '24:00' (minuit du jour suivant dans
    le format americain) en le remplacant par '00:00' et en ajoutant un jour."""
    s = series.astype(str).str.strip()
    has_2400 = s.str.contains(" 24:00", regex=False)
    s_fixed = s.str.replace(" 24:00", " 00:00", regex=False)
    dt = pd.to_datetime(s_fixed, format="%m/%d/%Y %H:%M", errors="coerce")
    # tenter un format generique pour les non-matches
    mask = dt.isna()
    if mask.any():
        dt.loc[mask] = pd.to_datetime(s_fixed[mask], errors="coerce")
    dt.loc[has_2400 & dt.notna()] = dt.loc[has_2400 & dt.notna()] + pd.Timedelta(days=1)
    return dt
