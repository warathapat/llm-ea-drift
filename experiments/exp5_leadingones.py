"""
Experiment 5: LeadingOnes - alignment measurement and hitting time
Three oracle types: uniform, Hamming-aware, structure-aware.

Run: python exp5_leadingones.py
Output: exp5_results.csv, fig5_leadingones.png
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import csv

SEED   = 42
N      = 20
N_RUNS = 300

def leadingones(x):
    k = 0
    for b in x:
        if b == 1: k += 1
        else: break
    return k

def run_lo_oracle(n, oracle_type, n_runs=N_RUNS, rng=None):
    if rng is None:
        rng = np.random.default_rng(SEED)
    times = []
    for _ in range(n_runs):
        x = np.zeros(n, dtype=int)
        t = 0
        while leadingones(x) < n and t < 500_000:
            zeros = np.where(x == 0)[0]
            ones  = np.where(x == 1)[0]
            k_ham = len(zeros)
            if oracle_type == 'uniform':
                idx = rng.integers(n)
            elif oracle_type == 'hamming':
                if rng.random() < k_ham / n and len(zeros) > 0:
                    idx = rng.choice(zeros)
                elif len(ones) > 0:
                    idx = rng.choice(ones)
                else:
                    idx = rng.choice(zeros)
            elif oracle_type == 'structure_aware':
                if len(zeros) > 0 and rng.random() < 0.8:
                    idx = zeros[0]        # first 0-bit = unique LO-improving flip
                else:
                    idx = rng.integers(n)
            xn = x.copy()
            xn[idx] = 1 - xn[idx]
            if leadingones(xn) >= leadingones(x):
                x = xn
            t += 1
        times.append(t)
    return np.array(times)

def measure_alpha(n, oracle_type, k_target, n_queries=200, rng=None):
    if rng is None:
        rng = np.random.default_rng(SEED)
    n_improving = 0
    for _ in range(n_queries):
        x = np.ones(n, dtype=int)
        wrong = rng.choice(n, k_target, replace=False)
        x[wrong] = 0
        zeros = list(wrong)
        ones  = [i for i in range(n) if x[i] == 1]
        k_ham = len(zeros)

        if oracle_type == 'uniform':
            idx = rng.integers(n)
        elif oracle_type == 'hamming':
            if rng.random() < k_ham / n and zeros:
                idx = rng.choice(zeros)
            elif ones:
                idx = rng.choice(ones)
            else:
                idx = rng.choice(zeros)
        elif oracle_type == 'structure_aware':
            if zeros and rng.random() < 0.8:
                idx = zeros[0]
            else:
                idx = rng.integers(n)

        if idx in set(zeros):
            n_improving += 1
    p_plus = n_improving / n_queries
    return n * p_plus / k_target - 1

def main():
    rng = np.random.default_rng(SEED)
    k_levels = [2, 5, 8, 12, 15, 18]
    oracles  = ['uniform', 'hamming', 'structure_aware']

    print("=== Alignment by oracle and level ===")
    alpha_rows = []
    for k in k_levels:
        row = [k]
        for ot in oracles:
            a = measure_alpha(N, ot, k, rng=rng)
            row.append(round(a, 3))
        print(f"k={k:2d}  " + "  ".join(f"{row[i+1]:+.3f}" for i in range(3)))
        alpha_rows.append(row)

    print("\n=== Hitting times (300 runs) ===")
    ht_rows = []
    for ot in oracles:
        T = run_lo_oracle(N, ot, rng=rng)
        se = T.std() / np.sqrt(N_RUNS)
        print(f"{ot:15s}:  E[T]={T.mean():.1f}  SE={se:.1f}")
        ht_rows.append([ot, T.mean(), T.std(), se])

    with open('exp5_results.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['k', 'alpha_uniform', 'alpha_hamming', 'alpha_structure_aware'])
        w.writerows(alpha_rows)
    with open('exp5_hitting_times.csv', 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['oracle', 'mean_T', 'std_T', 'SE'])
        w.writerows(ht_rows)
    print("Saved: exp5_results.csv, exp5_hitting_times.csv")

if __name__ == '__main__':
    main()
