# Le Bureau d'Analyse Terrestre

Exercice ML/DL complet (18 phases, 4 actes) sur le jeu de donnees
`releves_klaxo3.csv` (releves d'observations, non fourni dans le depot —
voir ci-dessous).

**Rapport complet**: [`RAPPORT.md`](./RAPPORT.md) — une section par phase,
avec les chiffres mesures, le protocole utilise, et les decisions prises
(y compris celles qui ont echoue et ete corrigees).

## Pour lancer les scripts

1. Placer `releves_klaxo3.csv` (11 colonnes, sans en-tete) a la racine du
   projet. Le fichier n'est jamais versionne (voir `.gitignore`).
2. Verifier sa presence: `python scripts/get_data.py`
3. Installer les dependances: `pip install -r requirements.txt`
4. Lancer les scripts dans l'ordre des phases, ex:
   ```
   python scripts/phase0_stats.py
   python scripts/phase2_overfit_sanity.py
   python scripts/phase3_dataset_and_baselines.py
   ...
   python scripts/phase17_generation.py
   ```
   Chaque script est autonome et regenere ses propres figures dans
   `figures/`. `scripts/common.py` contient les utilitaires partages
   (chargement/nettoyage du CSV, reconstruction du dataset de l'Acte 2).

## Environnement

Python 3.12, PyTorch (CPU uniquement, aucun GPU disponible), scikit-learn,
transformers (DistilBERT, GPT-2). Toutes les phases d'entrainement sont
volontairement sous-echantillonnees et limitees en epochs pour tourner en
quelques minutes sur CPU — voir chaque section de `RAPPORT.md` pour le
detail des reductions d'echelle et leur justification.
