"""
generate_data.py
-----------------
Génère un fichier CSV contenant les notes de N étudiants pour trois matières :
    - Maths (M)      coefficient 5
    - Physique (P)   coefficient 4
    - Anglais (A)    coefficient 2

Chaque ligne du CSV est indépendante des autres (aucune relation entre
l'étudiant i et l'étudiant i-1), ce qui rend le calcul de la moyenne
"embarrassingly parallel" : c'est cette propriété que le TP exploite.

Usage :
    python3 generate_data.py [N]
        N : nombre d'étudiants à générer (par défaut 1_500_000)
"""

import sys
import numpy as np
import pandas as pd

def generer_notes(n_etudiants: int, seed: int = 42) -> pd.DataFrame:
    """Génère n_etudiants lignes de notes réalistes (loi normale tronquée [0, 20])."""
    rng = np.random.default_rng(seed)

    def notes_realistes(moyenne, ecart_type, n):
        notes = rng.normal(loc=moyenne, scale=ecart_type, size=n)
        notes = np.clip(notes, 0, 20)
        return np.round(notes, 2)

    ids = np.arange(1, n_etudiants + 1)
    maths = notes_realistes(11.5, 3.5, n_etudiants)
    physique = notes_realistes(12.0, 3.2, n_etudiants)
    anglais = notes_realistes(13.0, 2.8, n_etudiants)

    df = pd.DataFrame({
        "id_etudiant": ids,
        "Maths": maths,
        "Physique": physique,
        "Anglais": anglais,
    })
    return df


def main():
    n_etudiants = int(sys.argv[1]) if len(sys.argv) > 1 else 1_500_000
    print(f"Génération de {n_etudiants:,} étudiants...".replace(",", " "))

    df = generer_notes(n_etudiants)

    chemin_sortie = "notes_etudiants.csv"
    df.to_csv(chemin_sortie, index=False)

    print(f"Fichier '{chemin_sortie}' généré avec succès ({n_etudiants:,} lignes).".replace(",", " "))
    print(df.head())


if __name__ == "__main__":
    main()
