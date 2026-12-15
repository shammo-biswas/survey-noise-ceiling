# numbers

Result files behind the numbers in the paper and supplement. They contain summary
statistics only: no survey data, cluster coordinates or model predictions.

## Final version

Each file is written to `camera_ready/numbers/` by
`python -m src.camera_ready --items <item>`, unless a different command is given. The
script reads the predictions and metrics that the pipeline writes to `outputs/` (see
the main README).

| File | Contents | Command |
|---|---|---|
| `cr1_fusion_vs_fh_paired.json` | Fusion vs Fay–Herriot on the revisit pairs, paired country-clustered bootstrap (B = 3000) | `--items cr1` |
| `cr2_sample_size_within_strata.json` | Cluster size vs wealth within strata; ŝ² with a wealth control; within-stratum share of the variation in n | `--items cr2` |
| `cr3_district_change_gadm.json` | District change on time-stable GADM 4.1 admin-1 units (ResNet, SANE-F): r², λ, country-clustered CIs, gap decomposition | `--items cr3` |
| `cr4_nigeria_panel.json` | Nigeria GHS-Panel with full EA keys and cross-wave covariance | `--items cr4` |
| `cr5_sustainbench_lsms_change.json` | SustainBench LSMS change task: ŝ²_Δ, λ_Δ, sampling share; zero-shot level and change r² | `python -m src.lsms_predict && python -m src.lsms_change --r2` |
| `cr6_pseudopanel_variance_split.json` | Split of change-label variance into sampling, mismatch and real change (Sec. 3.7) | `--items cr6` |
| `cr7_fig2_tiles.json` | Fig. 2 tile values | `--items cr7` |
| `cr8_cluster_change_cis.json` | Country-clustered CIs for cluster-change r² and λ | `--items cr8` |
| `cr9_october_corrections.json` | Split-conformal coverage; fusion with s² = 1; Supp. E.4 components | `--items cr9` |
| `cr10_targeting.json` | Targeting (Supp. L) with ResNet, SANE-F and homoscedastic models, country-clustered CIs | `--items cr10` |
| `cr11_water_row.json` | Water index (Supp. G): water's own ŝ², two-stage SANE vs homoscedastic | `bash scripts/run_water_2stage.sh`, then `--items cr11` |
| `cr12_leaveout_s2.json` | Ceilings and noise share with ŝ² estimated without Colombia 2010 and Egypt 2014, and from them alone | `--items cr12` |
| `cr13_district_fusion_gadm.json` | District fusion (Table 3) and clusters per district-year on GADM units; detectable change | `--items cr13` |
| `cr14_clt_check_true_ea.json` | Gaussianity of the cluster mean on LSMS microdata with the true Nigeria EA keys (Supp. I.4) | `--items cr14` |
| `cr15_fig3_numbers.json` | Fig. 3: level and cluster-change r² with country-clustered CIs; LSMS change r²; s² = 1 fusion comparison; ŝ² sample | `--items cr15` (after cr5) |

## Review version

The other 42 files in this folder are the result files of the submitted version,
unchanged. `../MANIFEST.json` lists each one with its SHA-256 and the command that
produced it. Where the final version updates a review-version number, the final-version
file is the one that holds:

- `clt_check.json`: see `cr14`
- `lsms_validation.json`: see `cr4`
- `delta_admin_*_metrics.json` (survey admin-1 codes): see `cr3` (time-stable units)
- `district_year_sizes.json` and the district values in `vignette_numbers.json`: see `cr13`
- `aid_allocation.csv`, `aid_allocation_at20.json`: see `cr10`

## water/ and timesplit/

`../water/` holds the water-index study (Supp. G): the four review-version files listed
in `MANIFEST.json`, and `uq_both_water_index_2stage_*`, the two-stage model reported in
the final version (summarised in `cr11_water_row.json`).

`../timesplit/` holds the time-split study (Supp. H), as listed in `MANIFEST.json`.

## External inputs

- GADM 4.1 level-1 boundaries (gadm.org)
- SustainBench LSMS change task (Task 1B): `lsms_asset_diff_indices.csv`, `lsms_asset_indices.csv`, `lsms.tar.gz`
- LSMS-ISA Nigeria GHS-Panel (NUPD), housing module
