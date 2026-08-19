"""Phase 0 - Statistiques descriptives sur releves_klaxo3.csv (sans ML)."""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import load_raw, parse_datetime, FIGURES_DIR

df = load_raw()
n_total = len(df)

df["dt"] = parse_datetime(df["datetime"])
n_bad = df["dt"].isna().sum()
print(f"datetime non parsable (coerce -> NaT), exclues: {n_bad} / {n_total} ({100*n_bad/n_total:.3f}%)")

valid_all = df.dropna(subset=["dt"]).copy()

# Choix explicite: colonne `datetime` (date/heure de l'observation rapportee par
# le temoin), pas `date_posted` (date de mise en ligne = delai de moderation).
# Les stats a verifier portent sur "quand le ciel produit des releves".

n_pre1990 = (valid_all["dt"].dt.year < 1990).sum()
print(f"Lignes annee < 1990 (probables erreurs de millesime, exclues de la fenetre d'etude): {n_pre1990}")

valid = valid_all[(valid_all["dt"].dt.year >= 1990) & (valid_all["dt"].dt.year <= 2014)].copy()
print(f"Lignes retenues fenetre 1990-2014: {len(valid)}")

span_days = (valid["dt"].max() - valid["dt"].min()).days + 1
print(f"\nPeriode: {valid['dt'].min()} -> {valid['dt'].max()}  span_days={span_days}")
print(f"Moyenne releves/jour: {len(valid)/span_days:.2f}")

independence = valid[(valid["dt"].dt.month == 7) & (valid["dt"].dt.day == 4)]
print(f"\nReleves le 4 juillet (1990-2014): {len(independence)}")

dow = valid["dt"].dt.day_name().value_counts(normalize=True) * 100
print("\nJour de semaine (%):")
print(dow.round(1))
print(f"Samedi={dow.get('Saturday',0):.1f}%  Lundi={dow.get('Monday',0):.1f}%")

month = valid["dt"].dt.month_name().value_counts(normalize=True) * 100
print("\nMois (%):")
print(month.round(1))
print(f"Juillet={month.get('July',0):.1f}%  Fevrier={month.get('February',0):.1f}%")

annual = valid.groupby(valid["dt"].dt.year).size()
plt.figure(figsize=(10, 5))
plt.bar(annual.index, annual.values, color="steelblue")
plt.xlabel("Annee"); plt.ylabel("Nombre de releves")
plt.title("Volume annuel de releves (1990-2014)")
plt.tight_layout()
plt.savefig(os.path.join(FIGURES_DIR, "phase0_volume_annuel.png"), dpi=110)
plt.close()

growth_years = (annual.diff().dropna() > 0).sum()
total_years = len(annual) - 1
print(f"\nAnnees en hausse vs precedente: {growth_years}/{total_years} -> "
      f"{'NON continue' if growth_years < total_years else 'continue'}")

daily = valid.groupby(valid["dt"].dt.date).size().sort_values(ascending=False)
top10 = daily.head(10)
print("\nTop 10 jours:")
print(top10)

busiest_day, busiest_count = daily.index[0], daily.iloc[0]
print(f"\nJour record (1990-2014): {busiest_day} avec {busiest_count} releves")

indep_daily = independence.groupby(independence["dt"].dt.date).size().sort_values(ascending=False)
if len(indep_daily):
    best_j4_date, best_j4_count = indep_daily.index[0], indep_daily.iloc[0]
    rank = (daily > best_j4_count).sum() + 1
    print(f"Meilleur 4-juillet: {best_j4_date} avec {best_j4_count} releves -> rang {rank}/{len(daily)}")

top10.to_csv(os.path.join(FIGURES_DIR, "phase0_top10_jours.csv"))
print("\n--- RESUME PHASE 0 ---")
print(f"n_total={n_total} n_invalides={n_bad} n_pre1990={n_pre1990} n_fenetre={len(valid)} "
      f"span_days={span_days} moy_jour={len(valid)/span_days:.2f} n_july4={len(independence)} "
      f"pct_samedi={dow.get('Saturday',0):.1f} pct_lundi={dow.get('Monday',0):.1f} "
      f"pct_juillet={month.get('July',0):.1f} pct_fevrier={month.get('February',0):.1f} "
      f"jour_record={busiest_day} n_record={busiest_count} rang_4juillet={rank}")
