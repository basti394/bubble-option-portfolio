import numpy as np
from scipy.optimize import minimize

def optimize_long_only(mu_vec, Lam, alpha, upper=1.0):
    # min  -w'mu + alpha * w'Lam w   u.d.N.  sum(w) = 1,  0 <= w <= upper
    m = len(mu_vec)
    obj = lambda w: -w @ mu_vec + alpha * w @ Lam @ w
    jac = lambda w: -mu_vec + 2 * alpha * Lam @ w
    res = minimize(obj, np.full(m, 1 / m), jac=jac, method="SLSQP",
                   bounds=[(0, upper)] * m,
                   constraints=[{"type": "eq", "fun": lambda w: w.sum() - 1, "jac": lambda w: np.ones(m)}],
                   options={"ftol": 1e-12, "maxiter": 500})
    if not res.success:
        print("Warning:", res.message)
    w = np.clip(res.x, 0, upper)
    return w / w.sum()

def inputs(payoff, prices):
    mu = payoff.mean(axis=0) / prices - 1.0
    p = (payoff > 0).mean(axis=0)

    mu = np.append(mu, 0.0)
    p = np.append(p, 1.0)
    return mu, p

def lambda_matrix(payoff):
    I = (payoff > 0).astype(float)
    I = np.hstack([I, np.ones((I.shape[0], 1))])

    p = I.mean(axis=0)

    P_both = I.T @ I / I.shape[0]

    return P_both / np.maximum(np.outer(p, p), 1e-12)