"""
Experiment 4: Measuring empirical alignment alpha from real LLM (Llama-3.2-3B)
Run this script on your local machine where Ollama is installed.

Requirements:
    pip install requests numpy matplotlib

Usage:
    python exp4_llm_alpha.py
"""

import requests
import numpy as np
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import time

# ── Config ───────────────────────────────────────────────────────────────────
OLLAMA_URL  = "http://localhost:11434/api/generate"
MODEL       = "llama3.2:3b"
N           = 20          # problem size
N_STATES    = 10          # number of test states per k level
N_QUERIES   = 20          # LLM queries per state (to estimate p_plus)
K_LEVELS    = [2, 5, 8, 12, 15, 18]  # which Hamming distances to test
SEED        = 42
np.random.seed(SEED)

# ── Helpers ──────────────────────────────────────────────────────────────────
def query_llm(prompt: str, temperature: float = 0.7) -> str:
    payload = {
        "model": MODEL,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": temperature, "num_predict": 50}
    }
    try:
        r = requests.post(OLLAMA_URL, json=payload, timeout=30)
        return r.json().get("response", "").strip()
    except Exception as e:
        return f"ERROR: {e}"

def build_prompt(x: np.ndarray, history: list[tuple]) -> str:
    """Ask LLM which bit index to flip next."""
    hist_str = "\n".join(
        f"  Step {i+1}: bits={list(h[0])}, fitness={h[1]}"
        for i, h in enumerate(history[-5:])  # last 5 steps
    )
    return f"""You are helping optimize a binary string to maximize the number of 1s (OneMax problem).

Current string (0-indexed): {list(x)}
Current fitness (number of 1s): {int(x.sum())}

Recent history:
{hist_str if hist_str else "  (no history yet)"}

Which single bit index (0 to {len(x)-1}) should be flipped to most likely increase fitness?
Reply with ONLY the integer index, nothing else."""

def parse_index(response: str, n: int) -> int | None:
    """Extract integer index from LLM response."""
    for token in response.strip().split():
        try:
            idx = int(token)
            if 0 <= idx < n:
                return idx
        except ValueError:
            continue
    return None

def compute_alpha(x: np.ndarray, x_opt: np.ndarray,
                  n_queries: int = N_QUERIES) -> tuple[float, float]:
    """
    Estimate alpha(x) = n * p_plus / k - 1
    by querying the LLM n_queries times and counting improving proposals.
    """
    k = int(np.sum(x != x_opt))
    if k == 0:
        return 0.0, 0.0

    improving_bits = set(np.where(x != x_opt)[0])
    history = []

    n_improving = 0
    n_valid     = 0

    for _ in range(n_queries):
        prompt = build_prompt(x, history)
        response = query_llm(prompt)
        idx = parse_index(response, N)
        if idx is not None:
            n_valid += 1
            if idx in improving_bits:
                n_improving += 1

    if n_valid == 0:
        return None, None

    p_plus = n_improving / n_valid
    alpha  = N * p_plus / k - 1
    se     = np.sqrt(p_plus * (1 - p_plus) / n_valid) * N / k  # SE of alpha
    return alpha, se

# ── Main experiment ───────────────────────────────────────────────────────────
def main():
    print(f"Experiment 4: Measuring alpha from {MODEL}")
    print(f"n={N}, {N_STATES} states per level, {N_QUERIES} queries per state")
    print("="*60)

    x_opt = np.ones(N, dtype=int)   # OneMax optimum = all 1s

    results = {}   # k -> list of (alpha, se)

    for k in K_LEVELS:
        print(f"\nLevel k={k} (Hamming distance to optimum):")
        alphas = []
        for state_i in range(N_STATES):
            # Random state with exactly k zeros
            x = np.ones(N, dtype=int)
            wrong_bits = np.random.choice(N, k, replace=False)
            x[wrong_bits] = 0

            alpha, se = compute_alpha(x, x_opt)
            if alpha is not None:
                alphas.append((alpha, se))
                std_alpha = N * (k/N) / k - 1  # = 0 always (baseline check)
                print(f"  state {state_i+1:2d}: alpha={alpha:+.3f} ± {se:.3f}  "
                      f"(baseline alpha=0.000)")
            else:
                print(f"  state {state_i+1:2d}: INVALID (no parseable response)")
            time.sleep(0.1)   # brief pause between states

        if alphas:
            mean_a = np.mean([a for a,_ in alphas])
            mean_se = np.mean([s for _,s in alphas])
            results[k] = (mean_a, mean_se, alphas)
            print(f"  --> mean alpha at k={k}: {mean_a:+.3f} ± {mean_se:.3f}")

    # ── Report ─────────────────────────────────────────────────────────────
    print("\n" + "="*60)
    print("SUMMARY")
    print(f"{'k':>4} {'mean alpha':>12} {'SE':>8} {'interpretation':>20}")
    print("-"*50)
    for k in K_LEVELS:
        if k in results:
            ma, mse, _ = results[k]
            interp = "LLM helps" if ma > 0.05 else ("neutral" if ma > -0.05 else "LLM hurts")
            print(f"{k:>4} {ma:>+12.3f} {mse:>8.3f} {interp:>20}")

    # ── Plot ───────────────────────────────────────────────────────────────
    ks      = [k for k in K_LEVELS if k in results]
    alphas  = [results[k][0] for k in ks]
    errors  = [results[k][1] for k in ks]

    fig, ax = plt.subplots(figsize=(7, 4.5))
    fig.patch.set_facecolor('white')
    ax.errorbar(ks, alphas, yerr=[2*e for e in errors],
                fmt='o-', color='#378ADD', linewidth=1.8,
                markersize=7, capsize=4, capthick=1.2, label='Llama-3.2-3B')
    ax.axhline(0, color='gray', lw=1.0, ls='--', label='Baseline (α=0, standard EA)')
    ax.fill_between(ks, [a-2*e for a,e in zip(alphas,errors)],
                        [a+2*e for a,e in zip(alphas,errors)],
                        alpha=0.12, color='#378ADD')
    ax.set_xlabel('Hamming distance k to optimum', fontsize=11)
    ax.set_ylabel('Empirical alignment α  (mean ± 2 SE)', fontsize=11)
    ax.set_title(f'Empirical α from {MODEL} on OneMax (n={N})',
                 fontsize=11, fontweight='500')
    ax.legend(fontsize=9)
    ax.spines[['top','right']].set_visible(False)
    plt.tight_layout()
    plt.savefig('exp4_alpha_llm.png', dpi=180, bbox_inches='tight',
                facecolor='white')
    print("\nFigure saved: exp4_alpha_llm.png")
    print("Raw results saved: exp4_results.json")

    with open("exp4_results.json", "w") as f:
        json.dump({str(k): results[k][:2] for k in results}, f, indent=2)

if __name__ == "__main__":
    main()
