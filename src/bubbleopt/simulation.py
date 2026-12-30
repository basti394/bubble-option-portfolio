import numpy as np

def explosion_rate(S0, sigma, a, T, n_steps, n, rng, S_max=1000):
    dt = T / n_steps
    Y = np.full(n, 1.0 / (sigma * S0))
    hit = np.zeros(n, dtype=bool)
    for _ in range(n_steps):
        S = 1.0 / (sigma * Y)
        Y = Y + (1.0 / Y - a * S) * dt - np.sqrt(dt) * rng.standard_normal(n)
        hit |= Y <= 1.0 / (sigma * S_max)     # Pfad war einmal über S_max (auch über die 0 gesprungen)
        Y = np.abs(Y)
    return hit.mean()

def sample_ST_P(S0, sigma, theta_fn, T_list, steps_per_year, n, rng):
    T_max = max(T_list)
    n_steps = int(round(steps_per_year * T_max))
    dt = T_max / n_steps

    # Zielschritte: k = T_i / dt, einmal auf ganze Zahlen gerundet
    target = [int(round(t / dt)) for t in T_list]
    for t, k in zip(T_list, target):
        assert abs(t / dt - k) < 1e-9, f"T = {t} does not fall on the time grid"

    out = np.full((n, len(T_list)), np.nan)
    R = np.full(n, 1.0 / (sigma * S0))

    for k in range(1, n_steps + 1):
        S = 1.0 / (sigma * R)
        R = R + (1.0 / R - theta_fn(S)) * dt - np.sqrt(dt) * rng.standard_normal(n)
        R = np.abs(R)

        for j, k_target in enumerate(target):
            if k == k_target:
                out[:, j] = 1.0 / (sigma * R)
    return out