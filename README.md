# SNR-Adaptive Hybrid Spectral Calibration for Distributed Coherent Radar

This repository contains the simulation code, frozen checkpoints, results, and manuscript sources for a course paper developed with the [ARIS research workflow](https://github.com/wanshuiyin/Auto-claude-code-research-in-sleep). The experiment evaluates relative-phase calibration on a fully connected four-receiver simulation.

## Setup

Use Python 3.13 and run the commands from the repository root. The numerical runs used Python 3.13.13, NumPy 2.4.4, and PyTorch 2.12.0. They run on CPU. Plot generation was verified with Matplotlib 3.10.9.

```bash
python -m venv .venv
```

Activate `.venv` with `source .venv/bin/activate` on macOS or Linux, or `.venv\Scripts\Activate.ps1` in PowerShell. You can also run the environment's Python executable directly.

```bash
python -m pip install -r requirements.txt
```

## Reproduce the primary test from frozen settings

The packaged R005 checkpoint and R010B validation selection are the inputs to the independent test. Use a new output directory for each run.

```bash
python -m radar_calibration.run_r010c --output runs/R010C-frozen
python scripts/check_primary_results.py runs/R010C-frozen/results.json
```

The test contains 56,000 multipath snapshots across 28 conditions and 7,000 direct-path-plus-noise control snapshots across seven conditions. The primary comparisons use hybrid minus reference error. The intervals are paired 95% bootstrap intervals in degrees.

| Nominal SNR group | Reference | Mean difference and 95% interval |
|---|---|---:|
| Low | Fixed handcrafted | −3.160590 [−3.315686, −3.006150] |
| Low | Rule-only adaptive | −2.019870 [−2.126154, −1.912087] |
| Moderate-to-high | Fixed handcrafted | −0.013123 [−0.023376, −0.002462] |
| Moderate-to-high | Rule-only adaptive | −0.010094 [−0.017935, −0.002662] |

The checker compares the four primary contrasts and interval endpoints within `1e-6` degrees and checks the saved decisions and condition grids. See the [full independent-test report](refine-logs/R010C/results.json) and [configuration](refine-logs/R010C/config.json).

## Retrain and rerun the experiments

Run these commands in order with an unused `runs/retrained` path. Each `evaluate` step writes results to the experiment directory created by the matching `train` step.

```bash
python -m radar_calibration.run_r005 train --output runs/retrained/R005
python -m radar_calibration.run_r005 evaluate --output runs/retrained/R005
python -m radar_calibration.run_r006 train --reference runs/retrained/R005 --output runs/retrained/R006
python -m radar_calibration.run_r006 evaluate --reference runs/retrained/R005 --output runs/retrained/R006
python -m radar_calibration.run_r008 --reference runs/retrained/R005 --ablation runs/retrained/R006 --output runs/retrained/R008
python -m radar_calibration.run_r010b --reference runs/retrained/R005 --output runs/retrained/R010B
python -m radar_calibration.run_r010c --reference runs/retrained/R005 --selection runs/retrained/R010B --output runs/retrained/R010C
python scripts/check_primary_results.py runs/retrained/R010C/results.json
```

| Run | Packaged contents |
|---|---|
| [R005](refine-logs/R005) | Frozen models, validation settings, static-weight comparisons, and paired errors |
| [R006](refine-logs/R006) | Feature-ablation checkpoints, results, and paired errors |
| [R008](refine-logs/R008) | Paired single- and double-reflection study |
| [R010B](refine-logs/R010B) | Validation candidate scores and locked gate settings |
| [R010C](refine-logs/R010C) | Independent held-out test, configuration, and paired errors |

## Rebuild the manuscript

Regenerate Figures 1 and 2 and Tables 1–22 from the packaged reports.

```bash
python scripts/build_paper_assets.py
```

The regenerated assets are copied to [paper/figures](paper/figures). If your plotting environment uses a separate interpreter, give its executable path with `--plot-python`.

Copy `cvpr.sty` and `ieeenat_fullname.bst` from the [CVPR 2026 LaTeX author kit](https://github.com/cvpr-org/author-kit/tree/CVPR2026-v1%28latex%29) into the `paper` directory. With Tectonic installed, build the PDF from that directory.

```bash
cd paper
tectonic main.tex
```

The output is `paper/main.pdf`. Minor font differences across plotting environments can change the appearance of regenerated figures.

## Verification

In a separate copy of the package, both the frozen test and the CPU retraining workflow reproduced the saved independent-test error arrays exactly. The rerun also reproduced the stored R005, R006, and R008 error arrays and every R010B candidate score. The regenerated figures and tables compiled to a 20-page PDF. This check used the existing local Python and plotting environments with the versions listed above.
