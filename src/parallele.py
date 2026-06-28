"""
parallele.py
-------------
Calcul PARALLELE de la moyenne pondérée de N étudiants avec Numba.

On utilise :
    - @njit(parallel=True) : active l'auto-paralléliseur de Numba
    - prange (au lieu de range) : indique explicitement à Numba que les
      itérations de la boucle sont indépendantes et peuvent être
      réparties sur plusieurs threads (un par cœur logique disponible).

Le calcul effectué est rigoureusement identique à la version séquentielle :
    Moyenne = (Maths * 5 + Physique * 4 + Anglais * 2) / 11

C'est le fait que chaque ligne (chaque étudiant) soit indépendante des
autres qui rend cette parallélisation à la fois correcte (pas de
dépendance entre itérations, pas de race condition) et efficace (pas de
synchronisation nécessaire entre threads).
"""

import numpy as np
from numba import njit, prange


COEF_MATHS = 5.0
COEF_PHYSIQUE = 4.0
COEF_ANGLAIS = 2.0
SOMME_COEFS = COEF_MATHS + COEF_PHYSIQUE + COEF_ANGLAIS  # 11.0


@njit(parallel=True, cache=True)
def calcul_moyennes_parallele(maths: np.ndarray,
                                physique: np.ndarray,
                                anglais: np.ndarray) -> np.ndarray:
    """
    Calcule la moyenne pondérée de chaque étudiant en répartissant les
    itérations de la boucle sur plusieurs threads grâce à prange.
    """
    n = maths.shape[0]
    moyennes = np.empty(n, dtype=np.float64)

    for i in prange(n):
        moyennes[i] = (maths[i] * COEF_MATHS
                        + physique[i] * COEF_PHYSIQUE
                        + anglais[i] * COEF_ANGLAIS) / SOMME_COEFS

    return moyennes
