# How Much of the Satellite–Poverty Temporal Gap Is Survey Noise?

Code for the AAAI-27 (AI for Social Impact) paper *How Much of the Satellite–Poverty
Temporal Gap Is Survey Noise? Measuring and Respecting the Label-Noise Ceiling*.

Each DHS "ground-truth" wealth label is the mean asset index of about 20 surveyed
households, so it carries sampling noise of variance s²/n. **SANE** (Survey-Anchored
Noise Estimation) estimates s² from the public cluster labels alone, fixes each
cluster's label-noise variance at s²/n_c, and trains the regressor by marginal
maximum likelihood. One trained model then gives:

- a label-reliability bound λ on the r² any predictor can reach, for wealth levels and
  for wealth change;
- a decomposition of the level-to-change accuracy gap into label noise and model error;
- empirical-Bayes fused maps that combine the survey label and the satellite prediction;
- power calculations for detecting change at a given aggregation level.

The repository contains the full pipeline: data indexing, baselines, SANE models
(ResNet and the DINOv3-SAT + spectral-CNN hybrid "SANE-F"), the change task, ceilings,
fusion, validation, and the scripts behind every table and figure.

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch torchvision            # pick the CUDA build for your machine
pip install -r requirements.txt
```

A GPU is needed for model training. The analyses after training (ceilings, fusion,
validation, the supplementary numbers) run on CPU from saved predictions.

## Data

No data is redistributed here. Put everything under `data/` (or point `SB_RAW_DIR`
elsewhere):

| What | Where to get it | Path under `data/` |
|---|---|---|
| SustainBench DHS imagery (6 archives) and `dhs_final_labels.csv` | [SustainBench](https://sustainlab-group.github.io/sustainbench/) | `*.tar.gz`, `dhs_final_labels.csv` |
| GADM 4.1 admin-1 boundaries (`gadm41_<ISO3>_1.json`) | [gadm.org](https://gadm.org/download_country.html) | `gadm41/` |
| SustainBench LSMS change task (Task 1B) labels and images | SustainBench task page | `sustainbench_lsms/` |
| Nigeria GHS-Panel (LSMS-ISA), housing module | [World Bank Microdata Library](https://microdata.worldbank.org/) (registration) | `LSMS/NGA_2010-2019_NUPD_v01_M_CSV/` |
| DINOv3-SAT weights (`facebook/dinov3-vitl16-pretrain-sat493m`, gated) | Hugging Face; accept the licence, then `hf auth login` | cache |
| SatMAE checkpoint (optional baseline) | `scripts/run_phase3.sh` header | `fmow_pretrain.pth` |

Environment variables: `SB_RAW_DIR` (data root, default `./data`), `SB_OUTPUT_DIR`
(outputs, default `./outputs`), `SB_TARGET` (label, default `asset_index`),
`SB_PYTHON` (interpreter used by the shell scripts, default `python`).

## Running the pipeline

```bash
bash scripts/extract_all.sh       # unpack the SustainBench archives
bash scripts/smoke_test.sh        # ~20 min plumbing check with tiny budgets
bash scripts/run_phase0.sh        # index, image features, classical + CNN baselines
bash scripts/run_phase1.sh        # s^2 estimate, repeated-survey pairs, SANE level models
bash scripts/run_phase2.sh        # change task, district change, ceilings
bash scripts/run_phase3.sh        # policy simulation, ablations, tables
```

`scripts/run_pipeline.sh` runs phases 0–3 in sequence.

Every module documents its inputs, outputs and options in its docstring
(`python -m src.<module> --help`). All hyper-parameters, band layouts and the
country split live in `src/config.py`.

## Repository layout

```
src/        all pipeline and analysis modules (run as python -m src.<module>)
scripts/    shell drivers for the pipeline phases
```

Outputs (indices, feature caches, checkpoints, predictions, metrics, figures) are
written to `outputs/` and are not tracked.

## License

Code: MIT (see `LICENSE`). The data used by the pipeline keep their own terms
(SustainBench/DHS, GADM, World Bank LSMS-ISA, DINOv3 licence) and are not covered by it.
