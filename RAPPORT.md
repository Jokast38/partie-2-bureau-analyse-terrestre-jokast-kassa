# Rapport - Le Bureau d'Analyse Terrestre

Ce rapport documente, phase par phase, l'implementation de l'exercice sur le
jeu de donnees `releves_klaxo3.csv` (88 679 lignes chargees, colonnes
`datetime, city, state, country, shape, duration_seconds, duration_hours_min,
comments, date_posted, latitude, longitude`, sans en-tete).

Environnement: Python 3.12, PyTorch 2.12.1 CPU (pas de GPU disponible),
scikit-learn 1.9, pandas 3.0. Toutes les phases impliquant un entrainement
sont volontairement sous-echantillonnees et limitees en epochs pour tourner
en quelques minutes sur CPU; chaque reduction d'echelle est documentee dans
sa section.

## Acte 1 - Setup & framing

### Phase 0 - Statistiques descriptives

Script: `scripts/phase0_stats.py` (utilitaires dans `scripts/common.py`).

**Chargement**: le CSV brut contient 196 lignes mal formees (virgules non
echappees dans `comments`, ex. ligne 877) -> chargees avec
`engine="python", on_bad_lines="warn"`, lignes ignorees comptees plutot que
silencieusement perdues. 88 679 lignes chargees.

**Choix de colonne temporelle**: `datetime` (date/heure de l'observation
rapportee par le temoin) plutot que `date_posted` (date de mise en ligne sur
le site, qui reflete le delai de moderation, pas le phenomene observe). Les
affirmations a verifier portent sur "quand le ciel produit des relevés".

**Parsing datetime**: format `%m/%d/%Y %H:%M`; l'heure `24:00` (invalide)
est remplacee par `00:00` du jour suivant (+1 jour) avant reparsing.
`errors="coerce"` utilise, NaT comptes explicitement: **0 ligne** non
parsable sur 88 679 (toutes les datetime du fichier sont bien formees une
fois `24:00` corrige).

**Decouverte / decision documentee**: la plage brute des dates va de 1906 a
2014, avec 7 178 lignes eparses avant 1990 (quelques relevés isolés par
annee, tres probablement des erreurs de saisie de millesime, ex. "19xx" pour
"20xx", vu leur rarete et leur dispersion). Les chiffres de reference de
l'enonce (8894 jours, ~9.2 relevés/jour, periode 1990-2014) ne se
retrouvent qu'en restreignant la fenetre d'etude a **1990-2014** — decision
prise et documentee ici: on exclut les 7178 lignes anterieures a 1990 des
statistiques temporelles (mais elles restent dans le CSV pour les autres
phases qui n'en ont pas besoin).

**Resultats (fenetre 1990-2014, n=81 501 relevés)**:
- Periode: 1990-01-01 00:15 -> 2014-05-08 18:45, soit **8 894 jours**.
- Moyenne: **9.16 relevés/jour** (attendu ~9.2, coherent).
- 4 juillet (toutes annees 1990-2014 confondues): **1 218 relevés**.
- Samedi: **17.7%**, Lundi: **12.6%** des relevés (attendu 17.7% / 12.6%, exact).
- Juillet: **11.3%**, Fevrier: **6.2%** des relevés (attendu 11.3% / 6.2%, exact).
- Croissance annuelle: **NON continue** — seulement 15 annees sur 24 sont en
  hausse par rapport a l'annee precedente (voir `figures/phase0_volume_annuel.png`).
- **Jour le plus actif de l'historique**: 2010-07-04 avec **206 relevés**.
- **Rang du 4 juillet dans le classement general de tous les jours**: le
  meilleur 4-juillet (2010-07-04, 206 relevés) est **rang 1 sur 7 663 jours
  distincts** — c'est litteralement LE jour record de toute la periode
  1990-2014, pas seulement un pic parmi d'autres.

Top 10 des jours les plus actifs (voir `figures/phase0_top10_jours.csv`):
2010-07-04 (206), 1999-11-16 (195), 2012-07-04 (191), 2013-07-04 (180),
2011-07-04 (155), 2009-09-19 (129), 2014-01-01 (99), 2013-12-31 (96),
2004-10-31 (94), 2009-07-04 (88). 6 des 10 plus grosses journees sont des
4-juillet.

Figure: `figures/phase0_volume_annuel.png` (volume par annee, 1990-2014).
Table: `figures/phase0_top10_jours.csv`.

