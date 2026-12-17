"""Publication figures and the statistics table of a run (see src/pik3ca_wsi_mil/report.py for the list).

    python scripts/make_figures.py                    # latest run
    python scripts/make_figures.py --run runs/<run>   # a given run

Uses the development out-of-fold predictions and, if the run was tested (evaluate_test.py), the latest
test predictions. Writes runs/<run>/figures/: fig1...fig10 as PNG (300 dpi) and PDF, statistics.md/.json.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pik3ca_wsi_mil.ensemble import latest_run  # noqa: E402
from pik3ca_wsi_mil.report import make_figures  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=None, help="run folder (default: the latest)")
    args = ap.parse_args()
    run_dir = Path(args.run) if args.run else latest_run()
    out = make_figures(run_dir)
    print((out / "statistics.md").read_text(encoding="utf-8"))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
