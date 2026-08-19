"""Verifie la presence du fichier de donnees releves_klaxo3.csv a la racine du repo.

Le fichier n'est jamais commite (voir .gitignore). Ce script ne le telecharge pas
(il est fourni localement pour cet exercice) ; il verifie juste sa presence et
donne une consigne claire si absent.
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSV_PATH = os.path.join(ROOT, "releves_klaxo3.csv")


def main():
    if os.path.exists(CSV_PATH):
        size_mb = os.path.getsize(CSV_PATH) / (1024 * 1024)
        print(f"OK: {CSV_PATH} present ({size_mb:.1f} Mo).")
        return 0
    print(
        "ERREUR: releves_klaxo3.csv est introuvable a la racine du repo.\n"
        "Placez le fichier releves_klaxo3.csv (11 colonnes, sans en-tete) "
        "a la racine avant de lancer les scripts de scripts/.",
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    sys.exit(main())
