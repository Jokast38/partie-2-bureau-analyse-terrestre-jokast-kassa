"""Phase 0: reproduction des statistiques descriptives sur releves_klaxo3.csv."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from common import load_raw, parse_datetime, FIGURES_DIR
import os

pd.set_option("display.width", 120)

df = load_raw()
n_total = len(df)

dt = parse_datetime(df["datetime"])
n_unparsed = dt.isna().sum()
print(f"datetime non parsable: {n_unparsed} / {n_total} ({n_unparsed/n_total:.2%})")
df["dt"] = dt
df = df.dropna(subset=["dt"]).copy()
print(f"lignes retenues avec datetime valide: {len(df)}")

# Le dataset contient quelques centaines de releves historiques anterieurs
# a 1990 (evenements anciens rapportes tardivement, ex: 1906, 1910...).
# L'enonce cadre l'analyse sur la periode de transmission 1990-2014 : on
# restreint donc les stats "officielles" a cette fenetre, en le documentant.
n_before_1990 = (df["dt"].dt.year < 1990).sum()
n_after_2014 = (df["dt"].dt.year > 2014).sum()
print(f"lignes avant 1990 (exclues des stats headline): {n_before_1990}")
print(f"lignes apres 2014 (exclues des stats headline): {n_after_2014}")
df = df[(df["dt"].dt.year >= 1990) & (df["dt"].dt.year <= 2014)].copy()
print(f"lignes dans la fenetre 1990-2014: {len(df)}")

span_days = (df["dt"].max() - df["dt"].min()).days
print(f"Etendue: {df['dt'].min().date()} -> {df['dt'].max().date()} = {span_days} jours")
print(f"Moyenne de releves/jour: {len(df)/span_days:.2f}")

# July 4th
df["month"] = df["dt"].dt.month
df["day"] = df["dt"].dt.day
n_july4 = ((df["month"] == 7) & (df["day"] == 4)).sum()
print(f"Releves le 4 juillet (tous ans confondus): {n_july4}")

# day of week
dow_counts = df["dt"].dt.day_name().value_counts(normalize=True) * 100
print("Repartition par jour de semaine (%):")
print(dow_counts.round(1))

month_counts = df["month"].value_counts(normalize=True).sort_index() * 100
print("Repartition par mois (%):")
print(month_counts.round(1))

# busiest day overall + rank of july4
daily_counts = df["dt"].dt.date.value_counts().sort_values(ascending=False)
top10 = daily_counts.head(10)
print("Top 10 des jours les plus actifs:")
print(top10)

# rank of july 4th (any year) - need per-date, so find max july4 date instance and its rank
july4_dates = daily_counts[[d for d in daily_counts.index if d.month == 7 and d.day == 4]]
if len(july4_dates):
    best_july4 = july4_dates.idxmax()
    rank = daily_counts.index.get_loc(best_july4) + 1
    print(f"Meilleur 4 juillet: {best_july4} avec {july4_dates.max()} releves, rang global = {rank}")

busiest_day = daily_counts.index[0]
print(f"Jour record absolu: {busiest_day} avec {daily_counts.iloc[0]} releves")

# annual volume chart
df["year"] = df["dt"].dt.year
annual = df.groupby("year").size()
annual = annual[(annual.index >= 1990) & (annual.index <= 2014)]

fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(annual.index, annual.values, marker="o")
ax.set_title("Volume annuel de releves (1990-2014)")
ax.set_xlabel("Annee")
ax.set_ylabel("Nombre de releves")
ax.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(os.path.join(FIGURES_DIR, "phase0_annual_volume.png"), dpi=120)
print(f"Figure sauvegardee: figures/phase0_annual_volume.png")

# save top10 table
top10.to_csv(os.path.join(FIGURES_DIR, "phase0_top10_days.csv"))
print("Table top10 sauvegardee: figures/phase0_top10_days.csv")

print("\n--- RESUME (a reporter dans RAPPORT.md) ---")
print(f"n_total_bruts={n_total}")
print(f"n_datetime_invalides={n_unparsed}")
print(f"n_valides_1990_2014={len(df)}")
print(f"n_avant_1990={n_before_1990}")
print(f"span_days={span_days}")
print(f"releves_par_jour_moyenne={len(df)/span_days:.2f}")
print(f"n_july4={n_july4}")
print(f"pct_samedi={dow_counts.get('Saturday', 0):.1f}")
print(f"pct_lundi={dow_counts.get('Monday', 0):.1f}")
print(f"pct_juillet={month_counts.get(7, 0):.1f}")
print(f"pct_fevrier={month_counts.get(2, 0):.1f}")
print(f"jour_record={busiest_day} n={daily_counts.iloc[0]}")
print(f"rang_meilleur_july4={rank}")
