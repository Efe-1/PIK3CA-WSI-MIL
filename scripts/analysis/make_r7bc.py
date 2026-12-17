"""Requests #7b and #7c: data folders and configs (both extractors, 3 seeds each).

    .venv\\Scripts\\python.exe scripts/analysis/make_r7bc.py

7b  train + test ONLY inside a subgroup, real PIK3CA labels, same hospital-grouped folds (patients outside the
    subgroup are marked ineligible, so the split simply drops them):
      r7b_luma        PAM50 = LumA
      r7b_luma_duct   PAM50 = LumA and histology = ductal
7c  proxy MIL: the same 943 patients, the label replaced by a phenotype (patients with unknown value ineligible);
    the OOF score is later scored on PIK3CA (r7_analysis):
      r7c_luma        LumA vs other PAM50 (PAM50 unknown -> ineligible)
      r7c_lobular     lobular vs other histology (unknown -> ineligible)
      r7c_er          ER positive vs negative (unknown/indeterminate -> ineligible)
Each config = exact copy of the real model's config.yaml (runs/tcga/sitecv10/*_tcga_<extractor>) except
data_dir, name, run_group (tcga/r7b_subgroup, tcga/r7c_proxy); seeds = the real model's 3 seeds.
"""
import csv
import shutil
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "analysis"))
from breast_ceiling_oof import load_cohort  # noqa: E402

SRC = ROOT / "data" / "tcga_brca"


def main():
    o, _, _ = load_cohort()
    hist = o.histology.str.lower()
    er = o.er.astype(str).str.lower()
    tasks = {  # name: (group, {patient: target} )
        "r7b_luma": ("tcga/r7b_subgroup", {p: int(t) for p, t in o.t[o.pam50 == "LumA"].items()}),
        "r7b_luma_duct": ("tcga/r7b_subgroup", {p: int(t) for p, t in o.t[(o.pam50 == "LumA") & (hist == "ductal")].items()}),
        "r7c_luma": ("tcga/r7c_proxy", {p: int(v == "LumA") for p, v in o.pam50.items() if v != "NA"}),
        "r7c_lobular": ("tcga/r7c_proxy", {p: int(v == "lobular") for p, v in hist.items() if v not in ("na", "", "missing")}),   # "mixed" counts as not lobular
        "r7c_er": ("tcga/r7c_proxy", {p: int(v.startswith("pos")) for p, v in er.items() if v.startswith(("pos", "neg"))}),
    }
    with open(SRC / "labels.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    fields = list(rows[0])
    for name, (group, tgt) in tasks.items():
        d = ROOT / "data" / "tcga_brca_r7" / name
        d.mkdir(parents=True, exist_ok=True)
        out = []
        for r in rows:
            r = dict(r)
            if r["patient_id"] in tgt and r["eligible"] == "yes":
                r["target"] = str(tgt[r["patient_id"]])
                r["label"] = "MUT" if tgt[r["patient_id"]] else "WT"   # MUT = positive class of the task
            else:
                r["eligible"], r["exclusion_reason"] = "no", f"not_in_task:{name}"
            out.append(r)
        with open(d / "labels.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(out)
        shutil.copy2(SRC / "split_allsitecv10.csv", d / "split_allsitecv10.csv")
        n = sum(r["eligible"] == "yes" for r in out); pos = sum(r["eligible"] == "yes" and r["target"] == "1" for r in out)
        print(f"{name:15s} n={n:4d} positive={pos:4d}")
        for ex in ("hoptimus", "phikon"):
            real = sorted((ROOT / "runs/tcga/sitecv10").glob(f"*_tcga_{ex}"))[-1]
            cfg = yaml.safe_load((real / "config.yaml").read_text(encoding="utf-8"))
            cfg.update(name=f"{name}_{ex}", run_group=group, data_dir=f"data/tcga_brca_r7/{name}")
            head = (f"# Request #7{name[2]}: {name} (scripts/analysis/make_r7bc.py).\n"
                    f"# Identical to {real.name}/config.yaml except data_dir, name, run_group.\n")
            (ROOT / "configs" / "sweep_tcga" / f"{name}_{ex}.yaml").write_text(
                head + yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")


if __name__ == "__main__":
    main()
