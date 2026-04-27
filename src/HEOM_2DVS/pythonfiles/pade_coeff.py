import numpy as np
from math import sqrt, isclose

def pade_coeffs(N: int, stats: str = "B", form: str = "N-1/N"):
    
    if form not in ("N/N", "N-1/N"):
        raise ValueError("form must be 'N/N' or 'N-1/N'")
    if stats not in ("B", "F"):
        raise ValueError("stats must be 'B' or 'F'")
    if N <= 0:
        raise ValueError("N must be positive")

    PSDN = N
    NN = 0 if form == "N/N" else -1

    Msize = 2 * PSDN + 1 if NN == 0 else 2 * PSDN

    # b[i]
    if stats == "B":
        # 3,5,7,...
        b = 2.0 * (np.arange(Msize) + 1) + 1.0
    else:
        # 1,3,5,...
        b = 2.0 * (np.arange(Msize) + 1) - 1.0

    Ramgzi = np.zeros((Msize, Msize), dtype=float)
    for i in range(Msize):
        for j in (i - 1, i + 1):
            if 0 <= j < Msize:
                Ramgzi[i, j] = 1.0 / sqrt(b[i] * b[j])
    evals_gzi = np.linalg.eigh(Ramgzi)[0] 

    # gzi:
    gzi = np.empty(PSDN, dtype=float)
    for i in range(PSDN):
        gzi[i] = 2.0 / evals_gzi[Msize - 1 - i]

    # Ramzeta:
    Ramzeta = np.zeros((Msize - 1, Msize - 1), dtype=float)
    for i in range(Msize - 1):
        for j in (i - 1, i + 1):
            if 0 <= j < Msize - 1:
                Ramzeta[i, j] = 1.0 / sqrt(b[i + 1] * b[j + 1])
    evals_zeta = np.linalg.eigh(Ramzeta)[0]

    # zeta:
    zeta = np.empty(PSDN, dtype=float)
    for i in range(PSDN):
        lam = evals_zeta[(Msize - 1) - 1 - i]
        zeta[i] = 0.0 if isclose(lam, 0.0, abs_tol=1.0e-12) else 2.0 / lam

    if NN == 0:
        coff = 0.5 * 1.0 / (4.0 * float(PSDN + 1) * b[PSDN])
        Rn = coff * 2.0
    else:  # NN == -1
        coff = 0.5 * float(PSDN) * b[PSDN]
        Rn = 0.0

    # eta
    eta = np.empty(PSDN, dtype=float)
    for i in range(PSDN):
        zetamgzi = 1.0
        gzimgzi = 1.0
        for j in range(PSDN):
            if i != j:
                gzimgzi *= (gzi[j] * gzi[j] - gzi[i] * gzi[i])
            if not (j == PSDN - 1 and NN == -1):
                zetamgzi *= (zeta[j] * zeta[j] - gzi[i] * gzi[i])
        eta[i] = coff * zetamgzi / gzimgzi

    return gzi, eta, Rn
