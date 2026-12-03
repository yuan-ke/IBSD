# IBSD reproducibility package

This is the public reproducibility package for *Multiscale Image
Classification via Iterative B-Spline Decomposition and Homogeneity Pursuit*.
It contains the minimum code, frozen protocols, and unrounded reference
summaries needed to reproduce every numerical table and figure in the main
document and its included appendices.

## Contents

- `src/ibsdcode/`: IBSD, competitors, simulations, and diagnostics.
- `workflows/`: definitive experiment, aggregation, figure, and verification scripts.
- `protocols/`: machine-readable specifications of the reported runs.
- `reference_outputs/results/`: unrounded summaries from the manuscript runs.
- `tests/`: unit and integration tests.
- `run_demo.py`: reduced end-to-end check of all experiment families.
- `run_all.py`: sequential full reproduction.

Fashion-MNIST is not redistributed. On first use, the Section 6 workflow
downloads the four official archives, verifies fixed SHA-256 digests, and
caches them under `data/fashion-mnist/`.

## Installation

Python 3.10 or newer is required. From the package directory:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[test]"
```

The dependencies are pinned in `pyproject.toml`. PyTorch is used only for the
DNN and CNN competitors; CPU execution is supported.

## Quick verification

Run the automated tests and the reduced workflow:

```powershell
python -m pytest -q
python run_demo.py
```

The demo uses seed 2026, two replications for Models 1--4, one paired draw for
each Fashion-MNIST task. It checks execution and
data flow but does not reproduce the manuscript estimates.

## Complete reproduction

```powershell
python run_all.py --workers 4
```

The wrapper runs:

1. Models 1 and 2 with C-IBSD, F-IBSD, Naive IBSD, Logistic, RF, SVM, DNN, and CNN;
2. the Model 3 robustness study;
3. the Model 4 multiscale-explanation study;
4. all six Fashion-MNIST upper-body garment pairs;
5. figure construction and numerical verification.

Each simulation condition uses 200 replications, and each Fashion-MNIST task
uses 30 paired training draws. All random streams derive from master seed
2026. The full run is computationally intensive and resumes from CSV
checkpoints after interruption.

Generated results are written under `results/`; manuscript-ready figures and
the run manifest are written under `paper_outputs/`.
`workflows/verify_reproduction.py` compares the principal generated summaries
with the unrounded archived values and confirms that all manuscript figures
were created.

## Implementation conventions

The representation uses the hierarchical-pivoted construction at nominal
B-spline dimensions 4, 8, 16, and 32. At each level it retains directions that
increase the span of earlier levels, uses pivoted-QR coordinates, and
normalizes retained sampled basis columns under the empirical grid norm. The
same fitted transformation is applied to training and future images.

Coordinates with zero training-sample variance are excluded before
classification. The remaining preliminary features are standardized with
training-sample moments. C-IBSD and F-IBSD share the preliminary
ridge-logistic fit and grouped refit and differ only in change-point
segmentation versus fused coefficient grouping. Frozen tuning grids and
competitor specifications are in `src/ibsdcode/definitive_protocol.py` and the
JSON files under `protocols/`.

The Fashion-MNIST analysis includes every unordered pair among T-shirt/top,
Pullover, Coat, and Shirt. The SVM uses standardized raw pixels with fixed
`C=1` and `gamma=0.25/p`, where `p=784`; the official test split is held fixed
across paired training draws.

See `REPRODUCTION_MAP.md` for the exact manuscript-to-output correspondence.

## License

The code is released under the MIT License. Fashion-MNIST remains subject to
its publishers' terms and should be cited as in the manuscript.
