"""Rebuild the manuscript figures and tables from the packaged reports."""

import argparse
from pathlib import Path
from shutil import copyfile
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "figures"
PAPER_FIGURES = ROOT / "paper" / "figures"
PLOT_SCRIPTS = ("gen_fig1_calibration.py", "gen_fig2_gate_distribution.py")
TABLE_SCRIPTS = (
    "gen_table1_calibration.py",
    "gen_table2_ablation.py",
    "gen_appendix_b_tables.py",
    "gen_appendix_c_static_tables.py",
    "gen_appendix_c_reflection_tables.py",
)
MAIN_ASSETS = (
    "fig1_calibration.pdf",
    "fig2_gate_distribution.pdf",
    "TABLE_1_calibration.tex",
    "TABLE_2_ablation.tex",
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--plot-python", default=sys.executable,
        help="Python interpreter with Matplotlib when plotting uses a separate environment.",
    )
    args = parser.parse_args()

    for script in PLOT_SCRIPTS:
        subprocess.run([args.plot_python, "-B", str(FIGURES / script)], cwd=ROOT, check=True)
    for script in TABLE_SCRIPTS:
        subprocess.run([sys.executable, "-B", str(FIGURES / script)], cwd=ROOT, check=True)
    for name in MAIN_ASSETS:
        copyfile(FIGURES / name, PAPER_FIGURES / name)


if __name__ == "__main__":
    main()
