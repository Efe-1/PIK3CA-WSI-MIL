# External data: where it comes from, which version, when

Downloaded with `scripts/data/fetch_external.py <source>` (or the fetch scripts it calls). Everything lands in
`data/external/` or `data/pancancer/`, both git-ignored: this repository redistributes none of it. Extra packages:
`pip install -r requirements-data.txt`.

| Source (`fetch_external.py` step) | Where from | Version / date used in the paper | Licence / access | Local folder |
|---|---|---|---|---|
| TITAN slide embeddings (`titan`) | Hugging Face `MahmoodLab/TITAN`, file `TCGA_TITAN_features.pkl` | `main`, downloaded 2026-12-13 | CC-BY-NC-ND 4.0, gated (accept terms, `huggingface-cli login`) | `data/external/titan/` |
| Patho-Bench labels (`pathobench`) | Hugging Face dataset `MahmoodLab/Patho-Bench`, task `cptac_brca/PIK3CA_mutation` | `main`, 2026-12-14 | see dataset card | `data/external/pathobench/` |
| CPTAC-BRCA slides (`idc`) | NCI Imaging Data Commons (`idc-index`, `sm_index`), collection `cptac_brca`; 112 slides of the Patho-Bench cases | IDC index of 2026-12-14 | open access | `data/external/cptac_brca_slides/` |
| cBioPortal (`cbioportal`) | `https://www.cbioportal.org/api`: TCGA PanCancer Atlas 2018 studies, legacy TCGA studies, `brca_cptac_2020` | queried 2026-12-13/14 (API has no version pin) | public | `data/pancancer/`, `data/external/cptac_brca_cbio/` |
| GDC (`gdc`) | `https://api.gdc.cancer.gov`: PanCanAtlas files (`r10_fetch.py`), CPTAC-BRCA diagnoses; TCGA-BRCA slides via `scripts/build_dataset.py` | GDC data release current on 2026-12-04 (slides), 2026-12-14 (rest) | open access | `data/tcga_brca/`, `data/external/cptac_brca_cbio/` |
| Published supplementary tables (`suppl`) | Springer Nature ESM: Kather 2020 (10.1038/s43018-020-0087-6), CHIEF / Wang 2024 (10.1038/s41586-024-07894-z), Neidlinger 2025 (10.1038/s41551-025-01516-3), Prov-GigaPath / Xu 2024 (10.1038/s41586-024-07441-w) | as published; downloaded 2026-12-13/14 | publisher terms | `data/external/<paper>/` |
| Arslan 2024 Supplementary Data 1 (manual) | 10.1038/s43856-024-00471-5, "Supplementary Data 1" | as published; 2026-12-13 | publisher terms | `data/pancancer/arslan2024_supp_data1.xlsx` (`arslan_genes.csv` derived) |
| Dawood et al. predictions (`dawood`) | `github.com/engrodawood/HistBiases`, `output/Predictions/*.csv` | branch `main`, 2026-12-13 | see repository | `data/external/dawood_histbiases/` |
| TCGA expression subtypes (`tcgabiolinks`) | Bioconductor `TCGAbiolinks_2.42.0.tar.gz`, tables in `R/sysdata.rda` | 2.42.0, 2026-12-13 | Artistic-2.0 / GPL (package) | `data/external/tcgabiolinks/` |
| CHIEF SI Table 18 counts | typed from CHIEF Supplementary Information (`MOESM1_SI.pdf`), not downloadable as a table | — | — | `data/external/chief2024/si_table18_training_counts.csv` |

Not reconstructed: the IDC manifest query in `fetch_external.py idc` was rewritten from the session record
(`idc-index` `sm_index` join); the manifest used in the paper is the file of 2026-12-14. The other steps are the
same calls as the original downloads.
