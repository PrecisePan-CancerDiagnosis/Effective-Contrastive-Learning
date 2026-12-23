import time
import numpy as np


# Red-billed Blue Magpie Optimizer (RBMO) - Fu et al., 2024
def RBMO(Positions, fobj, VRmin, VRmax, Max_iter):
    N, dim = Positions.shape[0], Positions.shape[1]
    lb = VRmin[0, :]
    ub = VRmax[0, :]
    epsilon = 0.5
    X = Positions.copy()
    fit = np.asarray([fobj(X[i, :]) for i in range(N)], dtype=float)
    best_idx = np.argmin(fit)
    Best_score = fit[best_idx]
    Best_pos = X[best_idx, :].copy()
    Convergence_curve = np.zeros(Max_iter)
    ct = time.time()
    for t in range(Max_iter):
        CF = (1 - (t + 1) / Max_iter) ** (2 * (t + 1) / Max_iter)
        # Search for food (exploration) - small groups (2-5) or large groups (10-N)
        for i in range(N):
            if np.random.rand() < epsilon:
                p = np.random.randint(2, min(5, N) + 1)
                sel = np.random.permutation(N)[:p]
            else:
                q = np.random.randint(min(10, N), N + 1)
                sel = np.random.permutation(N)[:q]
            rs = np.random.randint(N)
            Xnew = X[i, :] + (np.mean(X[sel, :], axis=0) - X[rs, :]) * np.random.rand(dim)
            Xnew = np.clip(Xnew, lb, ub)
            Fnew = fobj(Xnew)
            if Fnew < fit[i]:                       # food storage
                X[i, :], fit[i] = Xnew, Fnew
        # Attacking prey (exploitation)
        for i in range(N):
            if np.random.rand() < epsilon:
                p = np.random.randint(2, min(5, N) + 1)
                sel = np.random.permutation(N)[:p]
            else:
                q = np.random.randint(min(10, N), N + 1)
                sel = np.random.permutation(N)[:q]
            Xnew = Best_pos + CF * (np.mean(X[sel, :], axis=0) - X[i, :]) * np.random.randn(dim)
            Xnew = np.clip(Xnew, lb, ub)
            Fnew = fobj(Xnew)
            if Fnew < fit[i]:                       # food storage
                X[i, :], fit[i] = Xnew, Fnew
        best_idx = np.argmin(fit)
        if fit[best_idx] < Best_score:
            Best_score = fit[best_idx]
            Best_pos = X[best_idx, :].copy()
        Convergence_curve[t] = Best_score
    ct = time.time() - ct
    return Best_score, Convergence_curve, Best_pos, ct
