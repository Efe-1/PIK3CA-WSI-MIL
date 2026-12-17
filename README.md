# PIK3CA-WSI-MIL — Genotype Illusion Protection (GIP)

Code and audit analyses for **"Genotype illusion: when phenotype masquerades as mutation in pathology AI"**, combining a pan-cancer **Genotype Illusion Protection (GIP)** evaluation across **866 gene–cancer pairs in 23 TCGA cohorts** (with strictly nested stacking against clinical-pathologic and molecular phenotype ceilings, conditional permutation testing, positive controls, CPTAC-BRCA external validation, and a 33-study / published-table literature audit) with end-to-end **H&E whole-slide AttentionMIL / Phikon / H-optimus-0** mechanistic dissection of breast *PIK3CA*.

## Pipeline

| Step | Script | Output |
|---|---|---|
| 0. Slide list, labels, split (once) | `build_dataset.py` (catalogue), `build_labels.py`, `make_split.py` | `data/tcga_brca/` |
| 1. Patch library + features | `build_dataset.py` | `<library>/patches, features, records` |
| 2. Cross-validated training | `train_cv.py` | `runs/<time>_<name>/` |
| 3. Held-out test | `evaluate_test.py` | `runs/<run>/eval_test_<time>/` |
| 4. Paper figures + statistics | `make_figures.py` | `runs/<run>/figures/` |
| 5. Attention heatmaps | `attention_heatmap.py` | `runs/<run>/heatmaps/` |
| 6. Compare runs | `compare_runs.py` | `runs/comparison.md` |

## Layout
```
configs/
  tcga_phikon.yaml          main experiment: whole TCGA-BRCA cohort (950 patients)
  dataset_tcga_brca.yaml    patch-library settings (resolution, JPEG quality, folders)
  cohort_164/               experiments on the first 164-patient cohort
  sweep_164/                one-change hyperparameter sweep on that cohort
data/
  labels.csv, split.csv, features/       first cohort (164 patients)
  tcga_brca/                              whole cohort: gdc_slides.csv (GDC catalogue), labels.csv,
                                          labels_record.json, mutations_<sha>.txt (input snapshot), split.csv/json
  library_path.txt                        where the patch library is (machine-specific)
src/pik3ca_wsi_mil/
  tcga.py       TCGA barcodes (strict parsing), GDC catalogue, MD5-verified resumable downloads
  library.py    patch library: tissue patches as JPEG + features, atomic per-slide records
  labels.py     PIK3CA label rule (pik3ca_mutcalls_v1) from cBioPortal mutations.txt
  data.py       labels, splits, patient bags (in RAM or memory-mapped)
  model.py      AttentionMIL (Ilse et al. 2018)
  trainer.py    one CV fold: early stopping (inner split), patch subsampling, class weighting
  metrics.py    AUC (bootstrap / DeLong CI, DeLong test), permutation p, Wilson CIs, calibration, net benefit
  report.py     publication figures and the statistics table
  ensemble.py   loads all models of a run and averages their predictions
  progress.py   progress file + pause/stop control for the progress window
  extraction/   tissue mask, patch geometry, slide reader, Phikon / H-optimus-0 extractors, weight checks
scripts/        command-line tools (above); analysis/ = paper analyses
runs/           one folder per training run (config copy, predictions, metrics, models, figures)
logs/           progress files and job logs
```

## Patch library (`<library>/`, e.g. `S:/PIK3CA-library`)
```
LIBRARY.json                         settings (224 px, 0.5 um/px, tissue >= 50 %, JPEG q90 4:4:4, ...)
catalogue.csv                        GDC slide list it was built from
patches/<patient>/<slide stem>.zip   JPEG patches "<x>_<y>.jpg" (level-0 coordinates)
features/phikon/<slide stem>.npy     [patches, 768] float16, every tissue patch, from the decoded JPEG (added later)
records/<slide stem>.json            written last = slide complete; source MD5, coordinates, SHA-256 of outputs
```
`<slide stem>` = official GDC file name without `.svs` (contains the slide UUID).

## Environment
Python 3.12 virtual environment in `.venv` (torch 2.11 + CUDA 12.8, OpenSlide, transformers, scikit-learn,
matplotlib, pandas). Model weights are cached locally and SHA-256 verified.

```powershell
.\.venv\Scripts\python scripts\train_cv.py --config configs\tcga_phikon.yaml
.\.venv\Scripts\tensorboard --logdir runs
```

## Paper: the genotype illusion — reproducing the numbers

**Aim.** Test whether H&E models that "detect" a mutation learn the mutation or the phenotype the mutation is
enriched in (PAM50 subtype, histology, smoking, expression subtype, hypermutation). For each gene-cancer pair the
image AUC is compared with an image-free phenotype ceiling and the image's incremental contribution beyond phenotype.

**Data (not in this repository; download yourself):**
| Source | What | Where it goes |
|---|---|---|
| TCGA / GDC | BRCA diagnostic slides (MIL features) | patch library, `data/tcga_brca/` (`scripts/build_dataset.py`) |
| cBioPortal (PanCancer Atlas 2018, legacy TCGA) | mutations, clinical, PAM50, TMB, aneuploidy, hypoxia, smoking | `data/tcga_brca/clinical/`, `data/pancancer/` (`scripts/analysis/pancancer_fetch*.py`) |
| TCGAbiolinks subtype tables | LUAD/LUSC/BLCA/HNSC/SKCM expression subtypes | `data/pancancer/` (`pancancer_phenotypes_v5.py`) |
| MahmoodLab/TITAN (Hugging Face, gated) | `TCGA_TITAN_features.pkl` slide embeddings | `data/external/titan/` |
| MahmoodLab/Patho-Bench (Hugging Face) + NCI IDC | CPTAC-BRCA labels and slides (external cohort) | `data/external/` |
| github.com/engrodawood/HistBiases | published out-of-fold predictions | `data/external/` |
| Kather 2020, Arslan 2024, CHIEF 2024 | supplementary / source-data tables | `data/external/` (`*_fetch.py`) |

TITAN and UNI2-h features are CC-BY-NC-ND: they must not be redistributed (excluded in `.gitignore`).

**Environment.** Python 3.12; exact versions in `requirements-lock.txt` (`pip install -r requirements-lock.txt`;
torch is the CUDA 12.8 build, the file points pip to its index). Data download only: `requirements-data.txt`. Random seeds are fixed in each script and config.

**Reproduction.** `python scripts/reproduce.py --quick` checks the core breast values from cached OOF predictions and derived tables. The full pipeline requires external datasets and cached features not included here, including gated TITAN and CPTAC inputs; it can take several hours. Outputs are written under `reports/`; copying results into the separate paper folder is a manual step. MIL retraining is separate: `python scripts/retrain_mil.py`.

**Which script makes what.**
| Result | Script (`scripts/analysis/` unless noted) |
|---|---|
| Breast PIK3CA ceiling, MIL vs ceiling | `breast_ceiling_oof.py`, `what_model_learns_seeds.py`, `leakage_check.py` |
| Shuffle / subgroup / proxy MIL (#7a-d), residual (#10) | `r7a_analysis.py`, `r7bcd_analysis.py`, `r10_residual.py` |
| TITAN pan-cancer (linear, MLP), LUAD sensitivity | `titan_pancancer.py --pheno v5`, `titan_mlp.py --pheno v5`, `titan_mlp_compare.py`, `titan_luad_sensitivity.py`, `luad_egfr_subgroups.py` |
| Positive controls, group-level test, chance ceilings | `titan_msi_control.py`, `chief_fusion.py`, `group_level_test.py`, `chance_ceiling_check.py` |
| Published AUCs vs ceiling (Arslan, Kather, CHIEF) | `pancancer_ceiling_v4.py`, `kather2020_ceiling.py`, `chief2024_ceiling.py`, `rerun_ceilings_v5.py`, `ceilings_v4_v5_compare.py`, `chief_external_v5.py` |
| Dawood models | `dawood_independent_test.py`, `dawood_other_cancers.py`, `dawood_other_summary.py` |
| Benchmark validity | `benchmark_validity.py` |
| FDR, thresholds, power, morphology-only ceiling | `v02_short_analyses.py` |
| CPTAC-BRCA external test | `cptac_download.py`, `cptac_extract.py` (GPU), `cptac_apply.py` |
| Leakage audit, flexible reference, permutation null (v04) | `leakage_audit_v04.py`, `flexible_reference_v04.py`, `permutation_null_v04.py` |
| Unified Phase 2 strictly nested 445 BH pairs, 4-model references & ΔAUPRC | `phase2_unified_445.py`, `phase2_auprc_and_null.py` |
| Strictly nested positive controls & v7 sensitivity checks (RET/BRAF, MC3, all-866) | `phase2_positive_controls_nested.py`, `v7_sensitivity_checks.py` |
| All paper figures | `scripts/figures/paper_figures_v02.py` |

Download of every external source, with versions and dates: `scripts/data/fetch_external.py` and
`scripts/data/README.md`.

## Code map

```
scripts/data/fetch_external.py, build_dataset.py, build_labels.py   download data, patch library, labels
scripts/add_features.py                                              patch features (Phikon, H-optimus-0; GPU)
scripts/train_cv.py  (run_sweep.py, retrain_mil.py)                  attention-MIL, hospital-grouped 10-fold CV, 3 seeds
scripts/analysis/                                                    paper analyses (no training), outputs in reports/
  breast_*  what_model_learns*  r7*  r10*  leakage*                  breast PIK3CA: ceiling, phenotype tests, residual
  pancancer_*  titan_*  group_level_test  chance_ceiling_check       pan-cancer phenotype ceiling and TITAN probes
  kather2020_*  chief*  rerun_ceilings_v5  dawood_*  benchmark_*     audit of published results
  cptac_*                                                            external cohort
scripts/figures/paper_figures_v02.py                                 all figures, from the paper's result tables
scripts/reproduce.py                                                 re-run analyses + figures from cached OOF / features
```

Shared pieces: phenotype variables `pancancer_ceiling_v2.phenotypes` / `pancancer_phenotypes_v5.phenotypes`;
breast cohort and ceiling `breast_ceiling_oof.load_cohort`, `oof_grouped`; folds `titan_pancancer.folds_for`
(StratifiedGroupKFold by tissue-source site, 5 x 3); incremental contribution
`pik3ca_wsi_mil.metrics.paired_delta_auc`; decision rule `titan_pancancer.classify`; bootstrap
`pik3ca_wsi_mil.metrics.bootstrap_auc_ci`.

## Licenses

| What | License |
|---|---|
| Code (this repository) | MIT, see `LICENSE` |
| Patient-level scores and result tables (source data tables, OOF scores) | CC BY 4.0 |
| MIL weights built on H-optimus-0 (planned for a future Zenodo deposit; no DOI or public archive is currently available; not in this repository) | intended MIT release; **research use only, not for clinical use** |
| MIL weights built on Phikon (Owkin, non-commercial), UNI2-h or TITAN (CC-BY-NC-ND) | not distributed |
| Third-party data and models (TCGA/GDC, cBioPortal, CPTAC, TITAN, UNI2-h, H-optimus-0, published tables) | their own terms; download them from the source (see "Data") |

