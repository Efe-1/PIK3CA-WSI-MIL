"""Download the external data used in the paper into data/external/ and data/pancancer/ (all git-ignored).

    .venv\\Scripts\\python.exe scripts/data/fetch_external.py list            # sources, versions, targets
    .venv\\Scripts\\python.exe scripts/data/fetch_external.py all             # everything that needs no login
    .venv\\Scripts\\python.exe scripts/data/fetch_external.py titan pathobench # selected sources

Sources and versions: scripts/data/README.md. Nothing here is redistributed by this repository: each source
keeps its own licence (TITAN features CC-BY-NC-ND 4.0, gated: accept the terms on Hugging Face and log in with
`huggingface-cli login` first; the token stays in the Hugging Face cache, never in this repo).

The cBioPortal and GDC steps call the existing fetch scripts (scripts/analysis/*_fetch*.py), so there is one copy
of each query. Files are skipped when already present (pass --force to download again).
"""
from __future__ import annotations

import argparse
import io
import json
import subprocess
import sys
import tarfile
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXT = ROOT / "data" / "external"
PY = sys.executable
UA = {"User-Agent": "pik3ca-wsi-mil-fetch/1.0"}

ESM = "https://static-content.springer.com/esm/art%3A10.1038%2F{doi}/MediaObjects/{stem}_MOESM{n}_ESM.{ext}"
SUPPL = {  # folder: (doi suffix, file stem, {MOESM n: ext}, local name pattern)
    "kather2020": ("s43018-020-0087-6", "43018_2020_87", {1: "pdf", 2: "pdf", **{n: "xlsx" for n in range(3, 17)}}),
    "chief2024": ("s41586-024-07894-z", "41586_2024_7894",
                  {1: "pdf", 2: "pdf", **{n: "xlsx" for n in range(3, 10)}, 10: "csv", 11: "csv", 12: "xlsx", 13: "xlsx"}),
    "neidlinger2025": ("s41551-025-01516-3", "41551_2025_1516",
                       {1: "pdf", 2: "pdf", 3: "pdf", **{n: "xlsx" for n in range(4, 16)}}),
    "gigapath2024": ("s41586-024-07441-w", "41586_2024_7441", {1: "pdf"}),
}
DAWOOD = "https://raw.githubusercontent.com/engrodawood/HistBiases/main/output/Predictions/{}.csv"
DAWOOD_FILES = [f"tcga_{c}_{fm}_{agg}" for c in ("brca", "colon", "luad", "ucec")
                for fm in ("CTransPath", "SHUFFLE") for agg in ("CLAM", "SGraph")] + ["tcga_brca_Grade"]
TCGABIOLINKS = "https://bioconductor.org/packages/release/bioc/src/contrib/TCGAbiolinks_2.42.0.tar.gz"
SUBTYPE_TABLES = ["luad.subtype", "lusc.subtype", "blca.subtype", "hnsc.subtype", "skcm.subtype", "pancan2018"]


def get(url: str, dest: Path, force: bool) -> None:
    if dest.exists() and not force:
        print(f"  have  {dest.relative_to(ROOT)}")
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r:
        dest.write_bytes(r.read())
    print(f"  got   {dest.relative_to(ROOT)}")


def run(script: str, *args: str) -> None:
    print(f"  run   {script} {' '.join(args)}")
    subprocess.run([PY, str(ROOT / script), *args], check=True, cwd=ROOT)


def titan(force):
    """TITAN TCGA slide embeddings, Hugging Face MahmoodLab/TITAN (gated, CC-BY-NC-ND 4.0): TCGA_TITAN_features.pkl."""
    from huggingface_hub import hf_hub_download  # gated: needs `huggingface-cli login` + accepted terms
    for f in ("TCGA_TITAN_features.pkl", "README.md"):
        if force or not (EXT / "titan" / f).exists():
            hf_hub_download("MahmoodLab/TITAN", f, local_dir=EXT / "titan")
    print("  TITAN features: data/external/titan/")


def pathobench(force):
    """Patho-Bench task labels, Hugging Face dataset MahmoodLab/Patho-Bench: cptac_brca/PIK3CA_mutation."""
    from huggingface_hub import hf_hub_download
    for task in ("cptac_brca/PIK3CA_mutation",):
        for f in ("k=all.tsv", "config.yaml"):
            if force or not (EXT / "pathobench" / task / f).exists():
                hf_hub_download("MahmoodLab/Patho-Bench", f"{task}/{f}", repo_type="dataset",
                                local_dir=EXT / "pathobench")
    print("  Patho-Bench labels: data/external/pathobench/")


def idc(force):
    """CPTAC-BRCA slide manifest (NCI IDC, idc-index sm_index) for the Patho-Bench cases; then the DICOM download."""
    import pandas as pd
    man = EXT / "pathobench" / "cptac_brca_idc_manifest.csv"
    if force or not man.exists():
        from idc_index import IDCClient
        c = IDCClient()
        c.fetch_index("sm_index")
        lab = pd.read_csv(EXT / "pathobench/cptac_brca/PIK3CA_mutation/k=all.tsv", sep="\t")
        q = ("SELECT s.SeriesInstanceUID, s.ContainerIdentifier, i.PatientID, i.SeriesDescription, "
             "s.embeddingMedium AS em, s.fixative AS fx, s.min_PixelSpacing_2sf AS ps, "
             "s.ObjectiveLensPower AS obj, i.series_size_MB AS mb FROM sm_index s JOIN index i USING (SeriesInstanceUID) "
             "WHERE i.collection_id = 'cptac_brca'")
        sm = c.sql_query(q)
        sm["slide_id"] = sm.PatientID + "-" + sm.ContainerIdentifier
        m = lab.merge(sm, on="slide_id", how="inner")
        m.to_csv(man, index=False)
        print(f"  manifest {len(m)} slides -> {man.relative_to(ROOT)}")
    run("scripts/analysis/cptac_download.py")


def cbioportal(force):
    """Public cBioPortal REST API (www.cbioportal.org/api): PanCancer Atlas + legacy studies, CPTAC-BRCA clinical."""
    run("scripts/analysis/pancancer_fetch.py", "--genes", "data/pancancer/arslan_genes.csv")
    run("scripts/analysis/pancancer_fetch_extra.py")
    run("scripts/analysis/kather2020_fetch.py")
    run("scripts/analysis/chief2024_fetch.py")
    run("scripts/analysis/chief_fusion_fetch.py")
    out = EXT / "cptac_brca_cbio"
    for kind in ("PATIENT", "SAMPLE"):
        get(f"https://www.cbioportal.org/api/studies/brca_cptac_2020/clinical-data?clinicalDataType={kind}"
            "&projection=SUMMARY&pageSize=100000", out / f"{kind}.json", force)


def gdc(force):
    """GDC API (api.gdc.cancer.gov): PI3K-pathway / RPPA / purity files (r10_fetch.py) and CPTAC-BRCA diagnoses.
    The TCGA-BRCA slide catalogue and slides come from scripts/build_dataset.py (src/pik3ca_wsi_mil/tcga.py)."""
    import pandas as pd
    run("scripts/analysis/r10_fetch.py")
    out = EXT / "cptac_brca_cbio" / "gdc_diagnoses.csv"
    if out.exists() and not force:
        print(f"  have  {out.relative_to(ROOT)}")
        return
    ids = pd.read_csv(EXT / "pathobench/cptac_brca/PIK3CA_mutation/k=all.tsv", sep="\t").case_id.unique().tolist()
    filt = {"op": "in", "content": {"field": "submitter_id", "value": ids}}
    params = {"filters": json.dumps(filt), "size": "1000", "format": "json",
              "fields": "submitter_id,project.project_id,diagnoses.primary_diagnosis,diagnoses.tumor_grade"}
    url = "https://api.gdc.cancer.gov/cases?" + urllib.parse.urlencode(params)
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r:
        hits = json.load(r)["data"]["hits"]
    rows = [{"case_id": h["submitter_id"], "project": h["project"]["project_id"],
             "dx": (h.get("diagnoses") or [{}])[0].get("primary_diagnosis"),
             "grade": (h.get("diagnoses") or [{}])[0].get("tumor_grade")} for h in hits]
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"  got   {out.relative_to(ROOT)} ({len(rows)} cases)")


def suppl(force):
    """Published supplementary tables (Springer Nature ESM). Arslan 2024 Supplementary Data 1: manual (see README)."""
    for folder, (doi, stem, files) in SUPPL.items():
        for n, ext in files.items():
            name = f"MOESM{n}_SI.pdf" if (folder in ("chief2024", "gigapath2024") and n == 1) else f"MOESM{n}.{ext}"
            try:
                get(ESM.format(doi=doi, stem=stem, n=n, ext=ext), EXT / folder / name, force)
            except Exception as e:  # not every MOESM number exists for every paper
                print(f"  skip  {folder} MOESM{n}: {e}")
    ar = ROOT / "data" / "pancancer" / "arslan2024_supp_data1.xlsx"
    if not ar.exists():
        print("  MANUAL Arslan et al. 2024 (doi 10.1038/s43856-024-00471-5): save 'Supplementary Data 1' as "
              "data/pancancer/arslan2024_supp_data1.xlsx (arslan_genes.csv in the repo is derived from it).")


def dawood(force):
    """Dawood et al. (HistBiases) per-patient out-of-fold predictions, github.com/engrodawood/HistBiases (main)."""
    for f in DAWOOD_FILES:
        get(DAWOOD.format(f), EXT / "dawood_histbiases" / f"{f}.csv", force)


def tcgabiolinks(force):
    """TCGA marker-paper expression subtypes: TCGAbiolinks 2.42.0 (Bioconductor), tables in R/sysdata.rda."""
    out = EXT / "tcgabiolinks"
    tgz = out / "TCGAbiolinks_2.42.0.tar.gz"
    get(TCGABIOLINKS, tgz, force)
    if all((out / f"{t}.csv").exists() for t in SUBTYPE_TABLES[:-1]) and not force:
        return
    import rdata  # pyreadr cannot parse this sysdata.rda; the `rdata` package can
    with tarfile.open(tgz) as t:
        raw = t.extractfile("TCGAbiolinks/R/sysdata.rda").read()
    conv = rdata.conversion.convert(rdata.parser.parse_data(raw))
    for name in SUBTYPE_TABLES:
        if name in conv:
            fn = "pancan2018_subtypes.csv" if name == "pancan2018" else f"{name}.csv"
            conv[name].to_csv(out / fn, index=False)
            print(f"  wrote {(out / fn).relative_to(ROOT)}")


STEPS = {"titan": titan, "pathobench": pathobench, "idc": idc, "cbioportal": cbioportal, "gdc": gdc,
         "suppl": suppl, "dawood": dawood, "tcgabiolinks": tcgabiolinks}
NO_LOGIN = ["pathobench", "cbioportal", "gdc", "suppl", "dawood", "tcgabiolinks", "idc"]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("steps", nargs="+", help=f"list | all | {' | '.join(STEPS)}")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if a.steps == ["list"]:
        for k, f in STEPS.items():
            print(f"{k:13s} {' '.join((f.__doc__ or '').split())}")
        return
    for s in (NO_LOGIN if a.steps == ["all"] else a.steps):
        print(f"[{s}]")
        STEPS[s](a.force)


if __name__ == "__main__":
    main()
