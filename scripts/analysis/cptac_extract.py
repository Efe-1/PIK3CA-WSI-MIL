"""CODE_MESAJI_v02b A3: H-optimus-0 features of the 112 CPTAC-BRCA slides with the paper's pipeline.

Same code and settings as the TCGA patch library (library.build_slide, configs/dataset_tcga_brca.yaml `patch`):
DICOM read with wsidicom through an OpenSlide-like adapter; Otsu tissue mask on HSV saturation, 224 px patches at 0.5 um/px (Lanczos from the finest level >= 0.5 um/px),
tissue >= 50 %, JPEG q90 4:4:4 round trip before the extractor. No JPEGs are kept (max_saved = 0).
Input : data/external/cptac_brca_slides/<PatientID>/<SeriesInstanceUID>/*.dcm (cptac_download.py)
Output: data/external/cptac_brca_lib/{features/hoptimus/<slide_id>.npy, records/<slide_id>.json}
Also writes data/external/cptac_brca_lib/slide_info.csv (DICOM specimen preparation, mpp).
"""
import sys
from pathlib import Path

import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from pik3ca_wsi_mil.extraction.hoptimus import HOptimusExtractor  # noqa: E402
from pik3ca_wsi_mil.extraction.slide_reader import OpenSlideReader  # noqa: E402
from pik3ca_wsi_mil.library import Library, LibrarySettings, build_slide  # noqa: E402
from pik3ca_wsi_mil.tcga import SlideFile  # noqa: E402


class _DicomSlide:
    """OpenSlide-like view of a DICOM WSI series via wsidicom (OpenSlide 4.0.1 cannot decode the JPEG 2000 / YBR
    frames of CPTAC). Same interface the pipeline uses: dimensions, level_*, properties, read_region (level-0
    location, RGBA, unscanned/outside area transparent -> composited to white by OpenSlideReader)."""

    def __init__(self, folder):
        from wsidicom import WsiDicom
        folder = Path(folder).parent if Path(folder).is_file() else Path(folder)
        self._s = WsiDicom.open(sorted(folder.glob("*.dcm")))
        self._lv = list(self._s.levels)
        w0 = self._lv[0].size.width
        self.dimensions = (w0, self._lv[0].size.height)
        self.level_count = len(self._lv)
        self.level_dimensions = tuple((lv.size.width, lv.size.height) for lv in self._lv)
        self.level_downsamples = tuple(w0 / lv.size.width for lv in self._lv)
        mpp = self._lv[0].mpp
        self.properties = {"openslide.mpp-x": str(mpp.width), "openslide.mpp-y": str(mpp.height),
                           "openslide.vendor": "dicom"}

    def read_region(self, location, level, size):
        from PIL import Image
        lv, ds = self._lv[level], self.level_downsamples[level]
        x, y = int(round(location[0] / ds)), int(round(location[1] / ds))
        w, h = size
        out = Image.new("RGBA", (w, h), (255, 255, 255, 0))
        x0, y0 = max(x, 0), max(y, 0)
        x1, y1 = min(x + w, lv.size.width), min(y + h, lv.size.height)
        if x1 > x0 and y1 > y0:
            im = self._s.read_region((x0, y0), lv.level, (x1 - x0, y1 - y0)).convert("RGBA")
            out.paste(im, (x0 - x, y0 - y))
        return out

    def close(self):
        self._s.close()


class _DicomModule:
    OpenSlide = _DicomSlide


def specimen_info(dcm: Path) -> dict:
    """Embedding / fixative from the DICOM Specimen Preparation Sequence (free text kept as found)."""
    try:
        import pydicom
        ds = pydicom.dcmread(dcm, stop_before_pixels=True)
        txt = []
        for sd in getattr(ds, "SpecimenDescriptionSequence", []):
            for step in getattr(sd, "SpecimenPreparationSequence", []):
                for it in getattr(step, "SpecimenPreparationStepContentItemSequence", []):
                    name = getattr(getattr(it, "ConceptNameCodeSequence", [None])[0], "CodeMeaning", "")
                    val = getattr(it, "TextValue", None) or getattr(
                        (getattr(it, "ConceptCodeSequence", None) or [None])[0], "CodeMeaning", None)
                    if val:
                        txt.append(f"{name}={val}")
        return {"specimen_preparation": "; ".join(txt), "image_type": "\\".join(getattr(ds, "ImageType", []))}
    except Exception as e:  # noqa: BLE001
        return {"specimen_preparation": f"unreadable: {type(e).__name__}", "image_type": ""}


def main():
    m = pd.read_csv(ROOT / "data/external/pathobench/cptac_brca_idc_manifest.csv")
    if len(sys.argv) > 1:  # test on a subset: slide ids containing the argument
        m = m[m.slide_id.str.contains(sys.argv[1])]
    cfg = yaml.safe_load((ROOT / "configs/dataset_tcga_brca.yaml").read_text(encoding="utf-8"))
    patch = {k: v for k, v in cfg["patch"].items() if k != "max_saved_patches"}
    lib = Library(ROOT / "data/external/cptac_brca_lib", LibrarySettings(**patch, max_saved_patches=0))
    ext = HOptimusExtractor()
    ext.load("cuda" if torch.cuda.is_available() else "cpu")
    info = []
    for i, r in m.iterrows():
        folder = ROOT / "data/external/cptac_brca_slides" / r.PatientID / r.SeriesInstanceUID
        dcms = sorted(folder.glob("*.dcm")) if not any(f.suffix != ".dcm" for f in folder.glob("*")) else []
        s = SlideFile(file_id=r.ContainerIdentifier, file_name=r.slide_id + ".svs", md5="", size=0,
                      patient_id=r.case_id, site="CPTAC", sample_type="01", slide_kind="DX")
        row = {"slide_id": r.slide_id, "case_id": r.case_id, "n_dcm": len(dcms)}
        if dcms:
            row |= specimen_info(dcms[0])
        if not dcms:
            row["status"] = "missing"
        elif lib.is_complete(s, "hoptimus"):
            row["status"] = "done before"
        else:
            try:
                with OpenSlideReader(dcms[0], openslide_module=_DicomModule) as reader:
                    rec = build_slide(lib, s, reader, ext, source="IDC", source_path=f"IDC/{r.SeriesInstanceUID}",
                                      max_saved=0)
                row |= {"status": "ok", "slide_mpp": rec["slide_mpp"], "patches": rec["patches"]}
            except Exception as e:  # noqa: BLE001
                row["status"] = f"failed: {type(e).__name__}: {str(e)[:120]}"
        info.append(row)
        print(f"[{i + 1}/{len(m)}] {r.slide_id}: {row['status']} {row.get('patches', '')}", flush=True)
    pd.DataFrame(info).to_csv(ROOT / "data/external/cptac_brca_lib/slide_info.csv", index=False)


if __name__ == "__main__":
    main()
