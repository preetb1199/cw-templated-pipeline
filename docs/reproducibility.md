# Reproducibility Guide

## Deterministic Execution

All synthetic data generation, glitch schedules, Monte Carlo ensembles, and showcase figures use explicit `numpy.random.default_rng(seed)` generators with deterministic per-`(detector, pulsar_id)` seed derivation. Re-running any command with the same `--seed` on the same Python/NumPy stack produces bit-reproducible matched-filter estimates (and identical serial vs. `ProcessPoolExecutor` results).

## Reproducing Every Artifact in This Repository

1. **Install in a clean virtual environment:**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -e ".[viz,dev]"
   ```
   To reproduce the exact third-party package versions verified for `v1.1.1` (without tightening flexible runtime bounds in `pyproject.toml`), pass the optional constraints snapshot:
   ```bash
   pip install -c constraints-verified.txt -e ".[viz,dev]"
   ```
2. **Verify static analysis, strict typing, and full mathematical + Monte Carlo test suite:**
   ```bash
   ruff check src tests scripts
   mypy src
   pytest -v --cov=cw_templated --cov-report=term-missing
   ```
3. **Regenerate all synthetic showcase, Monte Carlo validation, benchmark, and architecture figures (PNG + SVG):**
   ```bash
   python scripts/generate_showcase_assets.py
   python scripts/generate_architecture_diagram.py
   ```
   *(Published LIGO O4a figures in `docs/assets/published_results/` are unmodified CC BY 4.0 excerpts from Baxi et al. 2026 and are never overwritten by synthetic generator scripts; see [Figure Provenance](figure_provenance.md).)*
4. **Run standalone local benchmarks:**
   ```bash
   cw-templated benchmark --output-dir ./benchmark_output --seed 2026
   ```
5. **Verify clean packaging & wheel installation:**
   ```bash
   python -m build
   pip install --force-reinstall dist/cw_templated_pipeline-*.whl
   cw-templated --version
   ```

## Reproducibility Boundaries

- **Fully Reproducible Locally:** Core matched-filter estimators, Kepler solver, inverse-Tukey synthetic simulator, segment indexing, `.npz` archive auditing/backfill, Monte Carlo statistical validation, local performance benchmarks, and all generated plots in `docs/assets/architecture/`, `docs/assets/synthetic_validation/`, and `docs/assets/benchmarks/`.
- **Not Reproducible Without Authorized IGWN Access:** Actual LIGO O4 `H1`/`L1` detector strain SFTs (which produced the published figures in `docs/assets/published_results/`), official O4 hardware-injection parameter configurations, JPL DE405 ephemeris files, and operational cluster cron jobs. See [figure_provenance.md](figure_provenance.md), [igwn_integration.md](igwn_integration.md), and [limitations.md](limitations.md).
