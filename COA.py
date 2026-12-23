import time
import numpy as np


# CuttleFish Optimization Algorithm (COA) - Eesa, Brifcani & Orman, 2013
# Population divided in 4 groups; new solutions are built from Reflection and Visibility of the skin cells
def COA(Positions, fobj, VRmin, VRmax, Max_iter):
    N, dim = Positions.shape[0], Positions.shape[1]
    lb = VRmin[0, :]
    ub = VRmax[0, :]
    r1, r2 = 2.0, -1.0          # reflection interval
    v1, v2 = 1.0, -1.0          # visibility interval
    X = Positions.copy()
    fit = np.asarray([fobj(X[i, :]) for i in range(N)], dtype=float)
    best_idx = np.argmin(fit)
    Best_score = fit[best_idx]
    Best_pos = X[best_idx, :].copy()
    Convergence_curve = np.zeros(Max_iter)
    g = np.array_split(np.arange(N), 4)
    ct = time.time()
    for t in range(Max_iter):
        AVbest = np.mean(Best_pos)
        for i in range(N):
            R = np.random.rand(dim) * (r1 - r2) + r2
            V = np.random.rand(dim) * (v1 - v2) + v2
            if i in g[0]:            # G1 : interaction of chromatophores & iridophores (reflection + visibility)
                newP = R * X[i, :] + V * (Best_pos - X[i, :])
            elif i in g[1]:          # G2 : iridophores (local search around the best, R = 1)
                newP = Best_pos + V * (Best_pos - AVbest)
            elif i in g[2]:          # G3 : leucophores (reflected best)
                newP = R * Best_pos + V * (Best_pos - AVbest)
            else:                    # G4 : leucophores - random search
                newP = lb + np.random.rand(dim) * (ub - lb)
            newP = np.clip(newP, lb, ub)
            newF = fobj(newP)
            if newF < fit[i]:
                X[i, :], fit[i] = newP, newF
                if newF < Best_score:
                    Best_score, Best_pos = newF, newP.copy()
        Convergence_curve[t] = Best_score
    ct = time.time() - ct
    return Best_score, Convergence_curve, Best_pos, ct
