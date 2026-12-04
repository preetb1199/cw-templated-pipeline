#!/usr/bin/env python3
"""
Generate 100%-synthetic showcase figures for `docs/assets/` used in `README.md`.

All pulsar frequencies, sky coordinates, spin-downs, orbital parameters, and
colored Gaussian + transient glitch realizations are deterministically simulated
from a fixed PRNG seed (zero real detector data).
"""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path


def main() -> None:
    """Run the synthetic O4 showcase and copy the 4 flagship figures into `docs/assets/`."""
    repo_root = Path(__file__).resolve().parent.parent
    src_dir = str(repo_root / "src")
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)

    from cw_templated.cli import run_synthetic_demo

    assets_dir = repo_root / "docs" / "assets"
    assets_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="cw_showcase_") as tmp:
        tmp_path = Path(tmp)
        run_synthetic_demo(
            tmp_path,
            n_epochs=120,
            workers=2,
            seed=2026,
            render_plots=True,
        )
        fig_dir = tmp_path / "figures"
        selected = [
            fig_dir / "H1_gated_ensemble_overview.png",
            fig_dir / "H1_gated_vs_ungated.png",
            fig_dir / "pulsars" / "H1_pulsar_04_quadrature_phase.png",
            fig_dir / "pulsars" / "H1_pulsar_10_cumulative_snr.png",
        ]
        for src in selected:
            if not src.is_file():
                raise FileNotFoundError(f"Expected showcase figure was not generated: {src}")
            dst = assets_dir / src.name.lower()
            shutil.copy2(src, dst)
            print(f"Copied showcase figure -> {dst}")


if __name__ == "__main__":
    main()
