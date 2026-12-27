# KinSeal: Contract-Enforced Causal Generation for Rare-Disease Trials

This repository accompanies **KinSeal: Contract-Enforced Causal Generation and Family-Aware Borrowing for Synthetic Control Arms in Rare-Disease Trials at UAE Public Hospitals**.

KinSeal is a proposed protocol for UAE public hospitals. A causal conditional variational autoencoder generates counterfactual control outcomes. A smart contract locks the model and analysis plan before enrollment, derives randomization and generation seeds after enrollment closes, computes family-aware borrowing weights, and triggers additional recruitment when synthetic and real controls disagree.

**Data disclosure:** The experiments use public IHDP data and public U.S. Diabetes 130-US Hospitals data. Trial outcomes in the diabetes-based benchmark and all family structures are simulated. No UAE patient data, Emirati Genome Programme data, or government endorsement are involved. This is a research prototype, not a clinical system.

## Contents

- `paper/`: LaTeX manuscript, bibliography, and compiled PDF.
- `src/`: data preparation, generative model, statistical analysis, experiments, summaries, figures, and tables.
- `contracts/`: Solidity smart contract and compiled artifact.
- `tests/`: local-EVM contract tests and Python analysis tests.
- `scripts/`: compilation, blockchain-seeded generation, and reproduction scripts.
- `data/`: public benchmark data and source description.
- `results/`: trial-level results, model checkpoints, summaries, and blockchain measurements.
- `figures/`: manuscript figures.
- `cover_letter.md`: cover letter for the target journal.

## Installation

Python 3.13, Node.js, Solidity 0.8.24, and a LaTeX distribution with IEEEtran and BibTeX are required.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
npm install
```

Install Solidity compiler 0.8.24 and make it available as `solc`, or set `SOLC` to its executable path. For example, with `solc-select`:

```bash
pip install solc-select
solc-select install 0.8.24
solc-select use 0.8.24
```

## Reproduce

```bash
bash scripts/reproduce.sh
```

The full experiment uses five seeds and 40 trials per seed, dataset, and scenario. It limits numerical libraries to one thread. A smaller run can be started with:

```bash
python src/experiments.py --seeds 1 --reps 3
```

To run only the contract and analysis tests against the supplied results:

```bash
node scripts/compile.js
node tests/contract.test.js
python -m unittest tests/test_analysis.py -v
```

The contract tests use an in-memory Ganache EVM and do not require a public blockchain or real wallet.

To compile only the manuscript:

```bash
bash scripts/build_paper.sh
```

For Overleaf, upload `KinSeal-overleaf.zip` and select `main.tex` as the main document.

## Main results

Across 2,400 null trials, KinSeal achieved a treatment-effect RMSE of 0.152, compared with 0.303 for unrestricted synthetic controls from the same causal VAE. Type-I error decreased from 16.3% to 6.2%. Global robust Bayesian borrowing achieved a lower overall RMSE of 0.143. Under opposing subgroup shifts, KinSeal achieved lower subgroup-specific RMSE (0.197 versus 0.535). See the manuscript for details and limitations.
