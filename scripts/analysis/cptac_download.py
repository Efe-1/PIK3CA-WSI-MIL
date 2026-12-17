"""Download the 112 CPTAC-BRCA slides of Patho-Bench cptac_brca/PIK3CA_mutation from NCI IDC (open access, DICOM).
Manifest: data/external/pathobench/cptac_brca_idc_manifest.csv (built from idc-index sm_index).
Output: data/external/cptac_brca_slides/<PatientID>/<SeriesInstanceUID>/*.dcm"""
from pathlib import Path
import pandas as pd
from idc_index import IDCClient

ROOT = Path(__file__).resolve().parents[2]
m = pd.read_csv(ROOT / "data/external/pathobench/cptac_brca_idc_manifest.csv")
out = ROOT / "data/external/cptac_brca_slides"
out.mkdir(parents=True, exist_ok=True)
IDCClient().download_from_selection(seriesInstanceUID=m.SeriesInstanceUID.tolist(), downloadDir=str(out),
                                    dirTemplate="%PatientID/%SeriesInstanceUID", show_progress_bar=True)
print("done")
