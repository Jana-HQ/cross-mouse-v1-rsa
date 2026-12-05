# Cross-Mouse V1 Representational Consistency — Analysis Repository

Neuropixels analysis of Allen Brain Observatory `brain_observatory_1.1` data.
32 mice, VISp (+ 5 extrastriate areas, LP, LGd and CA1), 118 natural-scene images.

Core finding: V1 passes through a transient low-dimensional state ~100 ms post-stimulus where cross-mouse representational consistency peaks.

![Fig. 2: temporal profile](figures/fig2_temporal_profile.png)

---

## Repository structure

```
preprocessed_data.zip
preprocessed_data/             ← auto-extracted by any notebook on first run
|
docs/
|   preprocessing_readme.md    ← documentation for preprocessing notebook
|   manuscript/                ← manuscript pdf and LaTeX source   
│
src/
│   utils.py                   ← shared functions (imported by all notebooks)
|   preprocessing_cross_mouse_v1_rsa.ipynb
│   requirements.txt           ← pip-installable dependencies
│
│   part1_data_and_consistency.ipynb
│   part2_temporal_profile.ipynb
│   part3_representational_geometry.ipynb
│   part4_cell_type_dissociation.ipynb
│   part5_controls.ipynb
│   part6_gratings_vs_natural_scenes.ipynb
│   part7_cross_area_hierarchy.ipynb
│
│   part1_outputs.npz          ← written by Part 1, read by Parts 5, 6, 7
│   part2_outputs.npz          ← written by Part 2, read by Parts 3, 4, 6, 7
│
figures/                       ← all figure PNGs saved here (auto-created)
```

> **Note — inter-notebook outputs:** `part1_outputs.npz` and `part2_outputs.npz`
> are written to the `src/` directory by their respective notebooks and
> read from the same location by downstream notebooks.
> Run the parts in order (1 → 2 → others) on first use.

---

## Preprocessed data archive

The archive `preprocessed_data.zip` is produced by the companion preprocessing
notebook (`src\preprocessing_cross_mouse_v1_rsa.ipynb`, included in
this repository), which requires AllenSDK and a one-time download of the NWB
files. Once generated it contains everything needed to reproduce all figures.

See `docs\preprocessing_readme.md` for full documentation.

---

## Notebook summary

| Notebook | Main figure | Supplementary | Key inputs | Outputs saved |
|---|---|---|---|---|
| **Part 1** — Data Quality & Core Consistency | Fig. 1 | — | `responses.h5` (trial_level) | `part1_outputs.npz` |
| **Part 2** — Temporal Profile | Fig. 2 | S1, S2, S3 | `responses.h5` (VISp tensors) | `part2_outputs.npz` |
| **Part 3** — Representational Geometry | Fig. 3 | S4 | `responses.h5`, `part2_outputs.npz` | — |
| **Part 4** — Cell-Type Dissociation | Fig. 4 | — | `responses.h5`, `units_meta.parquet`, `part2_outputs.npz` | — |
| **Part 5** — Controls | Fig. 5 | S5 | `responses.h5` (trial_level), `behavioral_state.parquet`, `part1_outputs.npz` | — |
| **Part 6** — Gratings vs. Natural Scenes | Fig. 6 | — | `responses.h5` (gratings), `noise_ceiling_gratings_VISp.npy`, `part2_outputs.npz`, `part1_outputs.npz` | — |
| **Part 7** — Cross-Area Hierarchy | Fig. 7 | — | `responses.h5` (all areas), `part1_outputs.npz`, `part2_outputs.npz` | — |

**Recommended run order (for first use):** 1 → 2 → {3, 4, 5, 6, 7} in any order.

Each notebook's number matches the main figure it produces. Two notebooks from the first submission were removed during revision for methodological concerns: a model of the participation-ratio trajectory and an image-level predictor analysis (CNN features); the remaining notebooks were renumbered.

---