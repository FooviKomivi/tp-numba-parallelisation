"""
profilage.py
-------------
Mesure la part de temps "intrinsèquement séquentielle" (chargement du CSV,
non parallélisable) par rapport à la part "parallélisable" (le calcul des
moyennes) sur l'ensemble du programme. Permet de déduire une proportion p
THEORIQUE indépendante du nombre de cœurs disponibles, en complément de la
déduction empirique basée sur le speedup (voir benchmark.py).

p_theorique = T_calcul / (T_chargement + T_calcul)
"""
import time
import numpy as np
import pandas as pd
from sequentiel import calcul_moyennes_sequentiel

CHEMIN_CSV = "../data/notes_etudiants.csv"

# --- Chargement (partie non parallélisée dans ce TP) ---
t0 = time.perf_counter()
df = pd.read_csv(CHEMIN_CSV)
maths = df["Maths"].to_numpy(dtype=np.float64)
physique = df["Physique"].to_numpy(dtype=np.float64)
anglais = df["Anglais"].to_numpy(dtype=np.float64)
t1 = time.perf_counter()
t_chargement = t1 - t0

# --- Calcul (warm-up JIT puis mesure) ---
_ = calcul_moyennes_sequentiel(maths, physique, anglais)
temps_calc = []
for _ in range(5):
    t0 = time.perf_counter()
    _ = calcul_moyennes_sequentiel(maths, physique, anglais)
    t1 = time.perf_counter()
    temps_calc.append(t1 - t0)
t_calcul = float(np.median(temps_calc))

t_total = t_chargement + t_calcul
p_theorique = t_calcul / t_total

print(f"Temps de chargement CSV (non parallélisable) : {t_chargement*1000:.2f} ms")
print(f"Temps de calcul (parallélisable)              : {t_calcul*1000:.2f} ms")
print(f"Temps total                                   : {t_total*1000:.2f} ms")
print(f"Proportion parallélisable theorique p = T_calcul/T_total = {p_theorique:.4f} ({p_theorique*100:.2f} %)")

import json
with open("../resultats/profilage.json", "w") as f:
    json.dump({
        "t_chargement_s": t_chargement,
        "t_calcul_s": t_calcul,
        "t_total_s": t_total,
        "p_theorique": p_theorique
    }, f, indent=2)
