"""
Experiment 3: Jump function — theoretical hitting time calculation
Reproduces Table II in the paper (no simulation — pure calculation).

Model:
  For Jump_m (n=20), the LLM oracle uses:
    alpha = 1.0  outside the gap  (k > m)
    alpha = -0.5 inside the gap   (k in [1, m-1])
  The plateau escape at k=m requires n^m steps; the LLM's negative
  alignment in the gap region penalises this by a factor (1+|alpha_gap|).

Values reproduce Table II: E[T_std] and E[T_LLM] for m in {2,3,4,5}.

Run:  python exp3_jump_theoretical.py
Output: exp3_jump_theoretical.csv
"""

import math
import csv

N         = 20
ALPHA_OUT = 1.0    # LLM alignment outside gap
ALPHA_GAP = -0.5   # LLM alignment inside gap (misled by gradient)


def E_T_standard(n: int, m: int) -> float:
    """Standard (1+1)-EA on Jump_m: nH_{n-m} + n^m."""
    H = sum(1.0 / k for k in range(1, n - m + 1))
    return n * H + n ** m


def E_T_llm(n: int, m: int, alpha_out: float, alpha_gap: float) -> float:
    """
    LLM-guided (1+1)-EA on Jump_m.

    Level-crossing decomposition (Theorem 11):
      - k in [m+1, n]: standard improvement region, LLM helps (alpha_out)
      - k = m:         plateau; escape costs n^m steps, penalised by
                       the negative alignment in the gap region by
                       factor (1 + |alpha_gap|)
      - k in [1, m-1]: within the trap; LLM is misled (alpha_gap < 0)
    """
    total = 0.0
    # Outside gap
    for k in range(m + 1, n + 1):
        p_plus = min(1.0, max(1e-12, (1 + alpha_out) * k / n))
        total += 1.0 / p_plus
    # Plateau escape (penalised)
    total += n ** m * (1.0 + abs(alpha_gap))
    # Inside gap
    for k in range(1, m):
        p_plus = min(1.0, max(1e-12, (1 + alpha_gap) * k / n))
        total += 1.0 / p_plus
    return total


def main():
    print("Experiment 3: Jump function theoretical hitting times")
    print(f"n={N}, alpha_out={ALPHA_OUT}, alpha_gap={ALPHA_GAP}")
    print(f"Standard EA: alpha_out=0, alpha_gap=0\n")

    print(f"{'m':>4} {'E[T_std]':>14} {'E[T_LLM]':>14} {'Slowdown':>10}")
    print("-" * 46)

    rows = []
    for m in [2, 3, 4, 5]:
        T_std = E_T_standard(N, m)
        T_llm = E_T_llm(N, m, ALPHA_OUT, ALPHA_GAP)
        slowdown = T_llm / T_std
        print(f"{m:>4} {T_std:>14,.0f} {T_llm:>14,.0f} {slowdown:>10.2f}x")
        rows.append([m, round(T_std), round(T_llm), round(slowdown, 3)])

    with open("exp3_jump_theoretical.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["m", "E_T_std", "E_T_llm", "slowdown"])
        w.writerows(rows)
    print("\nSaved: exp3_jump_theoretical.csv")
    print("(These values reproduce Table II in the paper.)")


if __name__ == "__main__":
    main()
