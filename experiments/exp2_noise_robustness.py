"""
Experiment 2: Adversarial noise robustness on OneMax
Validates eps_max = alpha_clean / (1 + alpha_clean) threshold.

Run: python exp2_noise_robustness.py
Output: exp2_noise_results.csv, fig2_noise.png
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import csv

SEED     = 42
N        = 20
ALPHA    = 1.0          # clean alignment
N_RUNS   = 300
EPS_VALS = np.linspace(0.0, 0.65, 14)

def run_ea_noisy(n, alpha_clean, eps, n_runs=N_RUNS, rng=None):
    if rng is None:
        rng = np.random.default_rng(SEED)
    times = []
    for _ in range(n_runs):
        x = np.zeros(n, dtype=int)
        t = 0
        while x.sum() < n:
            zeros = np.where(x == 0)[0]
            ones  = np.where(x == 1)[0]
            k = len(zeros)
            if rng.random() < eps:                        # adversarial: flip a 1-bit
                idx = rng.choice(ones) if len(ones) > 0 else rng.choice(zeros)
            else:                                          # clean oracle
                p_plus = min(1.0, (1 + alpha_clean) * k / n)
                if rng.random() < p_plus and len(zeros) > 0:
                    idx = rng.choice(zeros)
                elif len(ones) > 0:
                    idx = rng.choice(ones)
                else:
                    idx = rng.choice(zeros)
            xn = x.copy()
            xn[idx] = 1 - xn[idx]
            if xn.sum() >= x.sum():
                x = xn
            t += 1
        times.append(t)
    return np.array(times)

def theoretical_bound(n, alpha_eff):
    if alpha_eff <= -1:
        return float('inf')
    return sum(n / max(1e-9, min(1.0, (1 + alpha_eff) * k / n)) for k in range(1, n + 1))

def main():
    rng = np.random.default_rng(SEED)
    eps_max = ALPHA / (1 + ALPHA)          # = 0.50
    std_bound = theoretical_bound(N, 0.0)

    print(f"eps_max (theoretical) = {eps_max:.3f}")
    print(f"{'eps':>6} {'mean_T':>8} {'bound':>8} {'speedup':>9}")

    rows = []
    for eps in EPS_VALS:
        alpha_eff = (1 - eps) * ALPHA - eps
        T = run_ea_noisy(N, ALPHA, eps, rng=rng)
        bound = theoretical_bound(N, alpha_eff)
        mean = T.mean()
        speedup = std_bound / mean
        print(f"{eps:>6.3f} {mean:>8.1f} {bound:>8.1f} {speedup:>9.3f}")
        rows.append([eps, mean, T.std(), bound, speedup])

    with open('exp2_noise_results.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['eps', 'mean_T', 'std_T', 'bound', 'speedup_vs_std'])
        w.writerows(rows)
    print("Saved: exp2_noise_results.csv")

if __name__ == '__main__':
    main()
