"""
Experiment 1: Bound tightness on OneMax
Validates E[T_empirical]/E[T_bound] ratio for LLM-guided (1+1)-EA on OneMax.

Run: python exp1_onemax_bound_tightness.py
Output: exp1_tightness_table.csv, fig1_onemax.png
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import csv

SEED = 42
N_RUNS = 300

def run_ea(n, alpha, n_runs=N_RUNS, rng=None):
    if rng is None:
        rng = np.random.default_rng(SEED)
    times = []
    for _ in range(n_runs):
        x = np.zeros(n, dtype=int)
        t = 0
        while x.sum() < n:
            k = n - int(x.sum())
            p_plus = min(1.0, (1 + alpha) * k / n)
            zeros = np.where(x == 0)[0]
            ones  = np.where(x == 1)[0]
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

def theoretical_bound(n, alpha):
    return sum(n / max(1e-9, min(1.0, (1 + alpha) * k / n)) for k in range(1, n + 1))

def main():
    rng = np.random.default_rng(SEED)
    ns     = [10, 20, 50, 100]
    alphas = [0.0, 0.5, 1.0, 2.0]

    print(f"{'n':>5} {'alpha':>6} {'mean_T':>8} {'std_T':>8} {'bound':>8} {'ratio':>7} {'CI_lo':>7} {'CI_hi':>7}")
    rows = []
    for n in ns:
        for alpha in alphas:
            T = run_ea(n, alpha, rng=rng)
            bound = theoretical_bound(n, alpha)
            mean, std = T.mean(), T.std()
            se = std / np.sqrt(N_RUNS)
            ratio = mean / bound
            ci_lo = (mean - 1.96 * se) / bound
            ci_hi = (mean + 1.96 * se) / bound
            print(f"{n:>5} {alpha:>6.1f} {mean:>8.1f} {std:>8.1f} {bound:>8.1f} {ratio:>7.3f} {ci_lo:>7.3f} {ci_hi:>7.3f}")
            rows.append([n, alpha, mean, std, bound, ratio, ci_lo, ci_hi])

    with open('exp1_tightness_table.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['n', 'alpha', 'mean_T', 'std_T', 'bound', 'ratio', 'CI_lo', 'CI_hi'])
        w.writerows(rows)
    print("Saved: exp1_tightness_table.csv")

if __name__ == '__main__':
    main()
