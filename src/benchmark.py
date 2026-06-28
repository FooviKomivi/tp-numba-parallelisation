"""
benchmark.py
-------------
Charge les données, exécute les versions séquentielle et parallèle,
mesure leurs temps d'exécution, calcule le speedup, puis applique la
loi d'Amdahl pour en déduire la proportion parallélisable p du
programme.

Loi d'Amdahl :
    S(n) = 1 / ( (1 - p) + p / n )

où :
    S = speedup mesuré (T_sequentiel / T_parallele)
    n = nombre de threads / cœurs utilisés pour la version parallèle
    p = proportion du programme qui est parallélisable

En isolant p dans la formule ci-dessus :
    p = (S - 1) / ( S * (1 - 1/n) )       (valide pour n > 1)
"""

import sys
import os
import time
import json
import numpy as np
import pandas as pd
import numba

sys.path.insert(0, os.path.join(os.path.dirname(__file__)))
from sequentiel import calcul_moyennes_sequentiel
from parallele import calcul_moyennes_parallele


def charger_donnees(chemin_csv: str):
    df = pd.read_csv(chemin_csv)
    maths = df["Maths"].to_numpy(dtype=np.float64)
    physique = df["Physique"].to_numpy(dtype=np.float64)
    anglais = df["Anglais"].to_numpy(dtype=np.float64)
    return maths, physique, anglais


def chronometrer(fonction, *args, n_repetitions: int = 5) -> float:
    """
    Exécute `fonction` une première fois pour déclencher la compilation
    JIT de Numba (cette première exécution n'est PAS comptabilisée dans
    le temps mesuré), puis chronomètre n_repetitions exécutions et
    retourne le temps médian (en secondes).
    """
    # Warm-up : compilation JIT (non comptabilisée)
    _ = fonction(*args)

    temps = []
    for _ in range(n_repetitions):
        debut = time.perf_counter()
        _ = fonction(*args)
        fin = time.perf_counter()
        temps.append(fin - debut)

    return float(np.median(temps))


def deduire_proportion_amdahl(speedup: float, n: int) -> float:
    """Calcule p (proportion parallélisable) à partir du speedup mesuré
    et du nombre de threads n utilisés, via la loi d'Amdahl."""
    if n <= 1:
        return float("nan")
    p = (speedup - 1) / (speedup * (1 - 1 / n))
    return p


def main():
    chemin_csv = sys.argv[1] if len(sys.argv) > 1 else "../data/notes_etudiants.csv"
    n_repetitions = 11

    print("=" * 70)
    print("BENCHMARK - Calcul de moyenne séquentiel vs parallèle (Numba)")
    print("=" * 70)

    maths, physique, anglais = charger_donnees(chemin_csv)
    n_etudiants = maths.shape[0]
    print(f"Nombre d'étudiants chargés : {n_etudiants:,}".replace(",", " "))

    n_threads = numba.get_num_threads()
    n_cpu_systeme = os.cpu_count()
    print(f"Threads Numba configurés (NUMBA_NUM_THREADS) : {n_threads}")
    print(f"Cœurs logiques détectés par le système (os.cpu_count) : {n_cpu_systeme}")
    print()

    # --- Version séquentielle ---
    print("Exécution de la version séquentielle...")
    t_sequentiel = chronometrer(calcul_moyennes_sequentiel, maths, physique, anglais,
                                 n_repetitions=n_repetitions)
    print(f"  Temps médian (séquentiel) : {t_sequentiel*1000:.2f} ms")

    # --- Version parallèle ---
    print("Exécution de la version parallèle...")
    t_parallele = chronometrer(calcul_moyennes_parallele, maths, physique, anglais,
                                 n_repetitions=n_repetitions)
    print(f"  Temps médian (parallèle)  : {t_parallele*1000:.2f} ms")
    print()

    # --- Vérification de la correction du résultat ---
    res_seq = calcul_moyennes_sequentiel(maths, physique, anglais)
    res_par = calcul_moyennes_parallele(maths, physique, anglais)
    resultats_identiques = np.allclose(res_seq, res_par)
    print(f"Résultats séquentiel == parallèle (np.allclose) : {resultats_identiques}")
    print()

    # --- Speedup ---
    speedup = t_sequentiel / t_parallele
    print(f"Speedup mesuré S = T_sequentiel / T_parallele = {speedup:.4f}")

    # --- Loi d'Amdahl ---
    p = deduire_proportion_amdahl(speedup, n_threads)
    print(f"Proportion parallélisable déduite (loi d'Amdahl, n={n_threads}) : "
          f"p = {p:.4f}  ({p*100:.2f} %)" if n_threads > 1 else
          f"Proportion parallélisable : indéterminée (n={n_threads} thread -> "
          f"la loi d'Amdahl ne peut pas être inversée car n-1=0 au dénominateur)")
    print("=" * 70)

    # --- Sauvegarde des résultats dans un fichier JSON pour le rapport ---
    resultats = {
        "n_etudiants": n_etudiants,
        "n_threads_numba": n_threads,
        "n_cpu_systeme": n_cpu_systeme,
        "t_sequentiel_s": t_sequentiel,
        "t_parallele_s": t_parallele,
        "speedup": speedup,
        "p_amdahl": p,
        "resultats_identiques": bool(resultats_identiques),
        "n_repetitions": n_repetitions,
    }
    with open("../resultats/resultats_benchmark.json", "w") as f:
        json.dump(resultats, f, indent=2)
    print("Résultats sauvegardés dans resultats/resultats_benchmark.json")


if __name__ == "__main__":
    main()
