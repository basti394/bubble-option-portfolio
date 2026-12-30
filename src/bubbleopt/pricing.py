import numpy as np
from scipy.stats import norm

def call_payoff(S_T, strikes):
    return np.maximum(S_T[:, None] - strikes[None, :], 0.0)

def market_calls(S_T_Q, strikes, S0, alpha, md):
    payoffs = call_payoff(S_T_Q, strikes)

    return payoffs.mean(axis=0) + alpha * S0 * md

def md_exact(S0, sigma, T):
    """
    Works only for inverse bessel
    :param S0:
    :param sigma:
    :param T:
    :return:
    """
    return 2.0 - 2.0 * norm.cdf(1.0 / (sigma * S0 * np.sqrt(T)))

def sample_ST_Q(S0, sigma, T, n, rng):
    # Exakte Endkurse von dS = sigma*S^2 dW unter Q.
    # Trick: S = 1/(sigma*R), R = Abstand einer 3D-Brownschen Bewegung vom Ursprung.
    r0 = 1.0 / (sigma * S0)                              # Startabstand
    Z = rng.normal(0.0, np.sqrt(T), size=(n, 3))         # 3D-Brownsche Bewegung in T (Std = sqrt(T))
    Z[:, 0] += r0                                        # Start bei (r0, 0, 0)
    R = np.linalg.norm(Z, axis=1)                        # Abstand je Szenario
    return 1.0 / (sigma * R)