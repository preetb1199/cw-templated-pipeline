# Contributing to `cw-templated-pipeline`

Contributions that improve numerical accuracy, test coverage, documentation clarity, IGWN interoperability, or performance are welcome.

## Data Release & Privacy Policy

This repository must remain **100% free of proprietary or collaboration-restricted materials**. Never commit:
- LIGO detector strain data, proprietary SFT files, or internal calibration products,
- Restricted hardware-injection parameter files or cluster-specific paths/hostnames,
- Private credentials, tokens, or binary datasets (`.sft`, `.npy`, `.npz`, `.dat`, `.gz`, `.cfg`).

The automated test suite includes `TestRepositorySanitization` to guard against accidental inclusion of restricted filenames or tokens.

## Development Setup

```bash
git clone https://github.com/preetb1199/cw-templated-pipeline.git
cd cw-templated-pipeline
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[viz,dev]"
```

## Verification Checklist Before Opening a Pull Request

Run all checks locally before submitting changes:

```bash
ruff check src tests scripts
mypy src
pytest -v --cov=cw_templated --cov-report=term-missing
python -m build
```

Guidelines:
- Keep strict Mypy passing (`mypy src`) without adding blanket `# type: ignore` comments.
- Any scientifically meaningful change to an estimator or physical model must be documented in `docs/mathematical_formulation.md` and accompanied by deterministic unit tests (and Monte Carlo validation where applicable).
- Clearly label any synthetic data outputs or figures as synthetic.
- Preserve proper attribution for external comparison methods (such as the $\mathcal{F}$-statistic and Bayesian parameter-estimation frameworks) and external dependencies (`lalsuite`, `numpy`, `matplotlib`).
