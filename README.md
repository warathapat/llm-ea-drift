# LLM-EA Drift Analysis Framework

**Paper:** Convergence Rate of LLM-Guided Mutation under Structured Priors: A Drift Analysis Framework

**Authors:** Warattapop Thapatsuwan, Peeraya Thapatsuwan  
Kasetsart University Kamphaeng Saen, Nakhon Pathom 73140, Thailand

## Repository Structure

```
.
├── paper/
│   ├── llm_ea_paper_final.tex   # LaTeX source
│   └── llm_ea_paper_final.pdf   # Compiled manuscript
├── experiments/
│   ├── exp1_onemax_bound_tightness.py   # Exp 1: bound validation on OneMax
│   ├── exp2_noise_robustness.py          # Exp 2: adversarial noise threshold
│   ├── exp4_llm_alpha.py                 # Exp 4: real LLM alignment (requires Ollama)
│   └── exp5_leadingones.py               # Exp 5: LeadingOnes alignment study
├── data/
│   └── exp4_results.json                 # Empirical alpha from Llama-3.2-3B
└── figures/
    ├── fig1_onemax.png
    ├── fig2_noise.png
    ├── fig4_llm.png
    └── fig5_leadingones.png
```

## Requirements

```bash
pip install numpy matplotlib
```

Experiment 4 additionally requires [Ollama](https://ollama.com) with Llama-3.2-3B:
```bash
ollama pull llama3.2:3b
python experiments/exp4_llm_alpha.py
```

## Reproducing Experiments

```bash
python experiments/exp1_onemax_bound_tightness.py
python experiments/exp2_noise_robustness.py
python experiments/exp5_leadingones.py
```

Experiments 1, 2, and 5 use only NumPy and run on any machine.  
Experiment 4 requires a machine with Ollama installed (~2 GB RAM for Llama-3.2-3B).

## Citation

If you use this code, please cite:

```bibtex
@article{thapatsuwan2025llmea,
  title   = {Convergence Rate of {LLM}-Guided Mutation under Structured Priors:
             A Drift Analysis Framework},
  author  = {Thapatsuwan, Warattapop and Thapatsuwan, Peeraya},
  journal = {IEEE Transactions on Evolutionary Computation},
  year    = {2025},
  note    = {Under review}
}
```

## License

MIT License. See LICENSE file.
