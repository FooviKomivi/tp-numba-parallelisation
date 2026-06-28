"""
sequentiel.py
--------------
Calcul SEQUENTIEL de la moyenne pondérée de N étudiants, compilé en code
machine via Numba (@njit) mais SANS parallélisation (une seule boucle
classique `range`, exécutée par un seul thread).

Moyenne = (Maths * 5 + Physique * 4 + Anglais * 2) / 11
"""

import numpy as np
from numba import njit


COEF_MATHS = 5.0
COEF_PHYSIQUE = 4.0
COEF_ANGLAIS = 2.0
SOMME_COEFS = COEF_MATHS + COEF_PHYSIQUE + COEF_ANGLAIS  # 11.0


@njit(cache=True)
def calcul_moyennes_sequentiel(maths: np.ndarray,
                                physique: np.ndarray,
                                anglais: np.ndarray) -> np.ndarray:
    """
    Calcule la moyenne pondérée de chaque étudiant avec une boucle
    séquentielle classique (range). Chaque itération est pourtant
    totalement indépendante des autres : c'est cette indépendance que
    la version parallèle (parallele.py) va exploiter.
    """
    n = maths.shape[0]
    moyennes = np.empty(n, dtype=np.float64)

    for i in range(n):
        moyennes[i] = (maths[i] * COEF_MATHS
                        + physique[i] * COEF_PHYSIQUE
                        + anglais[i] * COEF_ANGLAIS) / SOMME_COEFS

    return moyennes
