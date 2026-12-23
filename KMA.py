import time
import numpy as np


# Komodo Mlipir Algorithm (KMA) - Suyanto et al., 2022
# Big males (high quality), one female and small males (mlipir movement)
def KMA(Positions, fobj, VRmin, VRmax, Max_iter):
    N, dim = Positions.shape[0], Positions.shape[1]
    lb = VRmin[0, :]
    ub = VRmax[0, :]
    p = 0.5                                  # portion of big males
    d = 0.5                                  # mlipir rate
    nBM = max(int(np.floor((p * N))), 2)
    X = Positions.copy()
    fit = np.asarray([fobj(X[i, :]) for i in range(N)], dtype=float)
    Best_score = np.min(fit)
    Best_pos = X[np.argmin(fit), :].copy()
    Convergence_curve = np.zeros(Max_iter)
    ct = time.time()
    for t in range(Max_iter):
        order = np.argsort(fit)
        X, fit = X[order, :], fit[order]
        BM = X[:nBM, :].copy()
        fBM = fit[:nBM].copy()
        Xnew_all = X.copy()
        # Big males movement
        for i in range(nBM):
            W = np.zeros(dim)
            for j in range(nBM):
                if i == j:
                    continue
                r1, r2 = np.random.rand(dim), np.random.rand()
                if fBM[j] < fBM[i] or r2 < 0.5:
                    W += r1 * (BM[j, :] - BM[i, :])
                else:
                    W += r1 * (BM[i, :] - BM[j, :])
            Xnew_all[i, :] = BM[i, :] + W
        # Female (the best of the remaining) : mating with the best big male or parthenogenesis
        f = nBM
        if f < N:
            if np.random.rand() < 0.5:
                r = np.random.rand(dim)
                Xnew_all[f, :] = r * BM[0, :] + (1 - r) * X[f, :]
            else:
                alpha = 0.1
                Xnew_all[f, :] = X[f, :] + (2 * np.random.rand(dim) - 1) * alpha * np.abs(ub - lb)
        # Small males : mlipir (follow big males on a part of the dimensions)
        for i in range(nBM + 1, N):
            W = np.zeros(dim)
            for j in range(nBM):
                mask = np.random.rand(dim) < d
                W += np.random.rand(dim) * (BM[j, :] - X[i, :]) * mask
            Xnew_all[i, :] = X[i, :] + W
        for i in range(N):
            xn = np.clip(Xnew_all[i, :], lb, ub)
            fn = fobj(xn)
            if fn < fit[i]:
                X[i, :], fit[i] = xn, fn
        if np.min(fit) < Best_score:
            Best_score = np.min(fit)
            Best_pos = X[np.argmin(fit), :].copy()
        Convergence_curve[t] = Best_score
    ct = time.time() - ct
    return Best_score, Convergence_curve, Best_pos, ct
