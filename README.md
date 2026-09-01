# uncertainty-optimal-viewpoints

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21995471.svg)](https://doi.org/10.5281/zenodo.21995471)

Code and data for **"Uncertainty-minimizing active viewpoint selection for depth-free robotic
measurement of strawberry petiole length"**.

The robot chooses each next viewpoint by minimizing the predicted variance of the measured
petiole length itself, rather than scene coverage, and measures from RGB views only, with no
depth sensor.

## What is here

| Path | Contents |
|---|---|
| `vision/` | Viewpoint policy, depth-free triangulation, uncertainty model, ablations and figure scripts |
| `weights/v3.pt` | Trained YOLO11m-pose keypoint detector (crown, junction) |
| `dataset/` | Annotated keypoint training set, 383 labeled images (336 train / 31 val / 16 test) |
| `data/ablation/` | Per-petiole measurements and caliper reference values behind every figure and table |

## Reproducing the paper's numbers

The Monte-Carlo steps are seeded (`np.random.default_rng(seed=0)`), so the reported values
reproduce exactly.

```bash
python -m vision.depth_compare --all        # Table 2 row 1, Fig. S1
python -m vision.ci_calibration             # Section 4.4, Fig. S2
python -m vision.parallax_stats_causal      # Tables 4 and 5 (causal scoring)
python -m vision.fig_levels5_causal         # Figure 5 (causal scoring)
python -m vision.width_pooled_test          # pooled width test, Section 4.3
python -m vision.ci_error_correlation       # CI-vs-error analysis, Sections 4.3-4.4
python -m vision.failure_decomposition      # failure decomposition, Section 4.3
```

> **Note.** `vision/depth_compare.py` defaults to a single session when run without arguments.
> Always pass `--all` to aggregate the full cohort.

## Dataset provenance

The annotated keypoint set in `dataset/` is redistributed here with the permission of the
project owner, under CC BY 4.0. Labels for the laboratory plants were generated without extra
annotation by projecting each plant's triangulated 3-D endpoints into all of its views; these
were combined with an additional set of strawberry images collected in the previous season, so
the detector sees plants beyond the two evaluation cohorts. The split is by plant, so no view of
a plant appears on both sides of it.

## Not included

Raw image sets (tens of GB) are available from the corresponding author on request. The
crown-visibility gate of Section 3.6 calls a commercial vision-language model API, so that one
component needs a third-party key; the prompt is reproduced in the paper's supplementary Text S1.

## Version 1.1.0

The view-selection ablation is now scored **causally**: an unvisited candidate is scored from the
forward projection of the current 3-D estimate, never from the candidate's own observation
(`view_selection.select_uncertainty_causal`, `ablation_parallax.select_parallax_causal`). The
`*_causal` scripts and result files under `data/` supersede the original hindsight-scored
ablation, whose selector is retained in `view_selection.py` for reference only and must not be
quoted as a policy result; `fig5_data.csv` and `fig5_ceiling.csv` are regenerated from the causal
results. Also added: the pooled interval-width test (`width_pooled_test.py`), the CI-vs-error
analysis (`ci_error_correlation.py`), the failure decomposition (`failure_decomposition.py`),
split-half repeatability (`repeatability.py`), the calibration-factor decomposition
(`calib_decomp.py`), the cohort-gap analysis (`cohort_gap.py`), the causal closed-loop protocol
(`live_nbv.py`, `data/_live_protocol.csv`), and a corrected `data/_results_combined.csv` with its
generator (`build_combined.py`).

## Citation

See `CITATION.cff`, or cite the paper once published.
