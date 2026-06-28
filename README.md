# TP — Paralléliser un calcul de moyenne avec Numba

**Auteur :** Foovi Komivi
**Programme :** Master Big Data Analytics 2024/2025 — UNCHK
**Encadrant :** M. Ibou Faye

## Sujet

Calculer la moyenne pondérée des notes (Maths ×5, Physique ×4, Anglais ×2) d'au moins
1 000 000 d'étudiants, en comparant une implémentation séquentielle et une implémentation
parallèle avec [Numba](https://numba.pydata.org/), puis déduire la proportion parallélisable
du programme via la loi d'Amdahl.

## Structure du dépôt

```
tp_numba/
├── data/
│   └── generate_data.py      # Génération du CSV (>= 1 000 000 étudiants)
├── src/
│   ├── sequentiel.py         # Version séquentielle (@njit)
│   ├── parallele.py          # Version parallèle (@njit(parallel=True), prange)
│   ├── benchmark.py          # Mesure du speedup + déduction de la loi d'Amdahl
│   └── profilage.py          # Profilage chargement CSV vs calcul
├── resultats/                # Résultats bruts (JSON) des exécutions
├── rapport/
│   ├── rapport.tex           # Rapport complet (XeLaTeX)
│   └── rapport.pdf           # Rapport compilé
├── requirements.txt
└── README.md
```

## Installation

```bash
pip install -r requirements.txt
```

## Utilisation

```bash
# 1. Générer les données (1 000 000 étudiants minimum, ici 1 000 000 par défaut)
python3 data/generate_data.py 1000000

# 2. Lancer le benchmark (séquentiel vs parallèle, speedup, loi d'Amdahl)
cd src
python3 benchmark.py ../data/notes_etudiants.csv

# 3. (optionnel) Profilage chargement vs calcul
python3 profilage.py
```

Le script `benchmark.py` affiche :
- les temps d'exécution médians des deux versions (sur 11 répétitions, après échauffement JIT) ;
- la vérification de l'égalité des résultats (`numpy.allclose`) ;
- le speedup mesuré $S = T_{séquentiel} / T_{parallèle}$ ;
- la proportion parallélisable $p$ déduite de la loi d'Amdahl inversée :
  $p = \dfrac{S-1}{S(1 - 1/n)}$, où $n$ est le nombre de threads Numba utilisés.

## ⚠️ Important — environnement multi-cœurs requis

Pour observer un **speedup réel**, ce code doit être exécuté sur une machine disposant de
**plusieurs cœurs CPU physiques**. Sur une machine à un seul cœur, le speedup mesuré sera
proche de 1, ce qui est attendu et expliqué en détail dans `rapport/rapport.pdf` (chapitres 3 à 5).

## Rapport

Le rapport complet (méthodologie, résultats, démonstration et application de la loi
d'Amdahl, discussion, limites) se trouve dans `rapport/rapport.pdf`.
