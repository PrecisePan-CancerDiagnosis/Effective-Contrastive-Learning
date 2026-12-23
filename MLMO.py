import time
import numpy as np


# Logarithmic mean of two vectors (element wise) ; L(a, a) = a
def Log_Mean(a, b):
    a = np.maximum(a, 1e-12)
    b = np.maximum(b, 1e-12)
    L = a.copy()
    diff = np.abs(a - b) > 1e-12
    L[diff] = (a[diff] - b[diff]) / (np.log(a[diff]) - np.log(b[diff]))
    return L


# Enhanced Logarithmic Mean Optimization (M-LMO) - Proposed -> update starts from line no 36

def MLMO(Positions, fobj, VRmin, VRmax, Max_iter, beta=0.2):
    N, dim = Positions.shape[0], Positions.shape[1]
    lb = VRmin[0, :]
    ub = VRmax[0, :]
    X = Positions.copy()
    fit = np.asarray([fobj(X[i, :]) for i in range(N)], dtype=float)
    best_idx = np.argmin(fit)
    Best_score = fit[best_idx]
    Best_pos = X[best_idx, :].copy()
    Convergence_curve = np.zeros(Max_iter)
    ct = time.time()
    for t in range(Max_iter):
        alpha = (t + 1) / Max_iter
        for i in range(N):
            j = np.random.choice([k for k in range(N) if k != i])
            # logarithmic mean is computed in the normalised space (all values > 0)
            xi = (X[i, :] - lb) / (ub - lb) + 1
            xj = (X[j, :] - lb) / (ub - lb) + 1
            L = (Log_Mean(xi, xj) - 1) * (ub - lb) + lb
            r = Best_score / (fit[i] + np.max(fit) + 1e-12)          # Modified r value
            x_new = L + beta * (r - 0.5) * (ub - lb)
            x_new = (1 - alpha) * x_new + alpha * Best_pos
            x_new = np.clip(x_new, lb, ub)
            f_new = fobj(x_new)
            worst = np.argmax(fit)
            if f_new < fit[worst]:
                X[worst, :], fit[worst] = x_new, f_new
        best_idx = np.argmin(fit)
        if fit[best_idx] < Best_score:
            Best_score = fit[best_idx]
            Best_pos = X[best_idx, :].copy()
        Convergence_curve[t] = Best_score
    ct = time.time() - ct
    return Best_score, Convergence_curve, Best_pos, ct
