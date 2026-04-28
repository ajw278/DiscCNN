#!/usr/bin/env python3
"""Prepare a reference-format observational NPZ from the survey Excel workbook.

By default this writes an NPZ that matches the compact reference layout used in
`observed_sample_prepared.npz`, while applying the requested sample cuts:

- require a finite stellar accretion measurement (`Macc`)
- require 1.5 <= Mstar <= 4.0 Msun
- require distance < 500 pc
- require finite positive dust mass (`Mdust`)
- require finite positive flux (`flux`)

Reference-compatible output layout
----------------------------------
Top-level arrays / scalars:
- `sample`                  structured array with fields:
    `mstar_msun`, `flux140_mjy`, `mdust_mearth`, `mdust_mearth_err`,
    `det`, `log_macc_msun_per_yr`, `log_macc_msun_per_yr_err`
- `names`                   object array of target names
- `mstar_msun`              float array
- `flux140_mjy`             float array
- `detected`                int8 array
- `mass_min_msun`           scalar float
- `mass_max_msun`           scalar float
- `target_distance_pc`      scalar float
- `source_file`             scalar string
- `log_macc_msun_per_yr`    float array
- `log_macc_err`            float array
- `source_col_macc`         scalar string

Detection / upper-limit convention
----------------------------------
A source is marked as a detection if its S/N is at least `snr_threshold`
(default 3). The S/N is evaluated from

- `flux / e_flux` when both are available, otherwise
- `Mdust / e_Mdust` as a fallback proxy.

For non-detections (`det=0`), the stored `flux140_mjy` and `mdust_mearth`
values are set to the corresponding N-sigma upper limits rather than the raw
measured values, because downstream code interprets the values of rows with
`det=0` as left-censoring limits.

Notes
-----
- `flux140_mjy` is computed from the workbook `flux` column by scaling each
  source to a common target distance:
      flux140 = flux * (distance / target_distance_pc)**2
- To match the reference file, `log_macc_err` is taken from the lower error
  column `e_Macc` when available, with `E_Macc` used only as a fallback.
"""

import argparse
import re
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

NS_MAIN = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
NS_REL = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
NS = {"a": NS_MAIN, "r": NS_REL}


# -----------------------------------------------------------------------------
# Lightweight XLSX reader
# -----------------------------------------------------------------------------


def _col_ref_to_index(cell_ref: str) -> int:
    m = re.match(r"([A-Z]+)(\d+)$", str(cell_ref))
    if m is None:
        raise ValueError(f"Bad cell reference: {cell_ref!r}")
    col = m.group(1)
    idx = 0
    for ch in col:
        idx = idx * 26 + (ord(ch) - ord("A") + 1)
    return idx - 1



def _load_shared_strings(zf: zipfile.ZipFile) -> List[str]:
    if "xl/sharedStrings.xml" not in zf.namelist():
        return []
    root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
    out: List[str] = []
    for si in root:
        text = "".join(node.text or "" for node in si.iter(f"{{{NS_MAIN}}}t"))
        out.append(text)
    return out



def _sheet_target(zf: zipfile.ZipFile, sheet_name: str) -> str:
    wb = ET.fromstring(zf.read("xl/workbook.xml"))
    rels = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
    relmap = {rel.attrib["Id"]: rel.attrib["Target"] for rel in rels}

    sheets = wb.find("a:sheets", NS)
    if sheets is None:
        raise ValueError("Workbook has no sheets")

    for sh in sheets:
        if sh.attrib.get("name") == sheet_name:
            rid = sh.attrib[f"{{{NS_REL}}}id"]
            target = relmap[rid]
            return target if target.startswith("xl/") else f"xl/{target}"

    available = [sh.attrib.get("name", "") for sh in sheets]
    raise ValueError(f"Sheet {sheet_name!r} not found. Available sheets: {available}")



def read_xlsx_sheet(path: Path, sheet_name: str) -> List[Dict[str, str]]:
    with zipfile.ZipFile(path) as zf:
        strings = _load_shared_strings(zf)
        target = _sheet_target(zf, sheet_name)
        root = ET.fromstring(zf.read(target))
        sheet_data = root.find("a:sheetData", NS)
        if sheet_data is None:
            raise ValueError(f"No sheetData found in sheet {sheet_name!r}")

        rows_sparse: List[Dict[int, str]] = []
        max_col = -1
        for row in sheet_data:
            vals: Dict[int, str] = {}
            for cell in row:
                ref = cell.attrib.get("r", "")
                idx = _col_ref_to_index(ref)
                max_col = max(max_col, idx)
                t = cell.attrib.get("t")
                v = cell.find("a:v", NS)
                if v is not None:
                    raw = v.text or ""
                    if t == "s":
                        value = strings[int(raw)]
                    else:
                        value = raw
                else:
                    is_node = cell.find("a:is", NS)
                    if is_node is not None:
                        value = "".join(node.text or "" for node in is_node.iter(f"{{{NS_MAIN}}}t"))
                    else:
                        value = ""
                vals[idx] = value
            rows_sparse.append(vals)

    table = [[vals.get(i, "") for i in range(max_col + 1)] for vals in rows_sparse]
    if not table:
        return []

    headers = [str(x).strip() for x in table[0]]
    return [{headers[i]: row[i] for i in range(len(headers))} for row in table[1:]]


# -----------------------------------------------------------------------------
# Small helpers
# -----------------------------------------------------------------------------


def _safe_float(x: object) -> float:
    if x is None:
        return float("nan")
    s = str(x).strip()
    if s == "" or s.lower() in {"nan", "none", "null"}:
        return float("nan")
    try:
        return float(s)
    except Exception:
        return float("nan")



def _is_finite(x: float) -> bool:
    return np.isfinite(x).item()



def _pick_log_macc_err(err_lo: float, err_hi: float) -> float:
    """Match the reference file convention: prefer e_Macc, fallback to E_Macc."""
    if _is_finite(err_lo) and err_lo >= 0.0:
        return float(err_lo)
    if _is_finite(err_hi) and err_hi >= 0.0:
        return float(err_hi)
    return float("nan")



def _dust_per_flux(mdust_mearth: float, flux_mjy: float) -> float:
    if _is_finite(mdust_mearth) and mdust_mearth > 0.0 and _is_finite(flux_mjy) and flux_mjy > 0.0:
        return float(mdust_mearth / flux_mjy)
    return float("nan")



def _classify_detection_and_limits(
    *,
    flux_mjy: float,
    e_flux_mjy: float,
    mdust_mearth: float,
    e_mdust_mearth: float,
    snr_threshold: float,
) -> Tuple[int, float, float, float]:
    """Return det flag plus flux/mdust values to store.

    Returns
    -------
    det : int
        1 for detection, 0 for non-detection.
    flux_store_mjy : float
        Measured flux for detections, N-sigma upper limit for non-detections.
    mdust_store_mearth : float
        Measured dust mass for detections, mass upper limit for non-detections.
    mdust_err_store_mearth : float
        Dust-mass uncertainty to store.
    """
    thr = float(snr_threshold)
    if not (_is_finite(thr) and thr > 0.0):
        raise ValueError(f"Bad snr_threshold={snr_threshold!r}")

    '''# Prefer flux-based S/N when possible.
    if _is_finite(flux_mjy) and _is_finite(e_flux_mjy) and e_flux_mjy > 0.0:
        det = int(flux_mjy >= thr * e_flux_mjy)
        if det:
            flux_store = float(flux_mjy)
            mdust_store = float(mdust_mearth)
            mdust_err_store = float(e_mdust_mearth) if _is_finite(e_mdust_mearth) and e_mdust_mearth >= 0.0 else float("nan")
            return det, flux_store, mdust_store, mdust_err_store

        flux_ul = float(thr * e_flux_mjy)
        ratio = _dust_per_flux(mdust_mearth, flux_mjy)
        if _is_finite(ratio):
            mdust_ul = float(ratio * flux_ul)
            mdust_err_store = float(ratio * e_flux_mjy)
        elif _is_finite(e_mdust_mearth) and e_mdust_mearth > 0.0:
            mdust_ul = float(thr * e_mdust_mearth)
            mdust_err_store = float(e_mdust_mearth)
        else:
            mdust_ul = float(mdust_mearth) if _is_finite(mdust_mearth) and mdust_mearth > 0.0 else float("nan")
            mdust_err_store = float("nan")
        return 0, flux_ul, mdust_ul, mdust_err_store'''

    # Fallback: dust-mass-based S/N proxy.
    if _is_finite(mdust_mearth) and _is_finite(e_mdust_mearth):
        det = int(mdust_mearth >= thr * e_mdust_mearth)&(e_mdust_mearth > 0.0)
        ratio = _dust_per_flux(mdust_mearth, flux_mjy)
        if det:
            flux_store = float(flux_mjy)
            mdust_store = float(mdust_mearth)
            mdust_err_store = float(e_mdust_mearth)
            return det, flux_store, mdust_store, mdust_err_store
        if e_mdust_mearth> 0.0:
            mdust_ul = float(thr * e_mdust_mearth)
        else:
            mdust_ul = float(mdust_mearth)
        if _is_finite(ratio):
            flux_ul = float(mdust_ul / ratio)
        else:
            flux_ul = float(flux_mjy) if _is_finite(flux_mjy) and flux_mjy > 0.0 else float("nan")
        return 0, flux_ul, mdust_ul, float(e_mdust_mearth)

    # If we cannot evaluate the S/N at all, fall back to treating the row as a detection.
    return (
        1,
        float(flux_mjy),
        float(mdust_mearth),
        float(e_mdust_mearth) if _is_finite(e_mdust_mearth) and e_mdust_mearth >= 0.0 else float("nan"),
    )


# -----------------------------------------------------------------------------
# Main selection / export
# -----------------------------------------------------------------------------


def build_reference_payload(
    rows: List[Dict[str, str]],
    *,
    mstar_min: float,
    mstar_max: float,
    distance_max_pc: float,
    target_distance_pc: float,
    source_file: str,
    source_col_macc: str,
    snr_threshold: float,
) -> Dict[str, np.ndarray]:
    names: List[str] = []
    mstar_msun: List[float] = []
    flux140_mjy: List[float] = []
    mdust_mearth: List[float] = []
    mdust_mearth_err: List[float] = []
    detected: List[int] = []
    log_macc_msun_per_yr: List[float] = []
    log_macc_err: List[float] = []

    for row in rows:
        dist = _safe_float(row.get("distance"))
        mstar = _safe_float(row.get("Mstar"))
        flux = _safe_float(row.get("flux"))
        e_flux = _safe_float(row.get("e_flux"))
        mdust = _safe_float(row.get("Mdust"))
        emdust = _safe_float(row.get("e_Mdust"))
        log_macc = _safe_float(row.get(source_col_macc))
        err_hi = _safe_float(row.get("E_Macc"))
        err_lo = _safe_float(row.get("e_Macc"))

        if not _is_finite(log_macc):
            continue
        if not (_is_finite(mstar) and (mstar_min <= mstar <= mstar_max)):
            continue
        if not (_is_finite(dist) and (dist < distance_max_pc) and dist > 0.0):
            continue
        if not (_is_finite(mdust) and (mdust > 0.0)):
            continue
        if not (_is_finite(flux) and (flux > 0.0)):
            continue

        det, flux_store, mdust_store, mdust_err_store = _classify_detection_and_limits(
            flux_mjy=float(flux),
            e_flux_mjy=float(e_flux),
            mdust_mearth=float(mdust),
            e_mdust_mearth=float(emdust),
            snr_threshold=float(snr_threshold),
        )

        if not (_is_finite(flux_store) and flux_store > 0.0):
            continue
        if not (_is_finite(mdust_store) and mdust_store > 0.0):
            continue

        names.append(str(row.get("Name", "")).strip())
        mstar_msun.append(float(mstar))
        flux140_mjy.append(float(flux_store) * (float(dist) / float(target_distance_pc)) ** 2)
        mdust_mearth.append(float(mdust_store))
        mdust_mearth_err.append(float(mdust_err_store) if _is_finite(mdust_err_store) else float("nan"))
        detected.append(int(det))
        log_macc_msun_per_yr.append(float(log_macc))
        log_macc_err.append(_pick_log_macc_err(err_lo, err_hi))

    names_arr = np.asarray(names, dtype=object)
    mstar_arr = np.asarray(mstar_msun, dtype=float)
    flux140_arr = np.asarray(flux140_mjy, dtype=float)
    mdust_arr = np.asarray(mdust_mearth, dtype=float)
    mdust_err_arr = np.asarray(mdust_mearth_err, dtype=float)
    det_arr = np.asarray(detected, dtype=np.int8)
    macc_arr = np.asarray(log_macc_msun_per_yr, dtype=float)
    macc_err_arr = np.asarray(log_macc_err, dtype=float)

    sample_dtype = [
        ("mstar_msun", "<f8"),
        ("flux140_mjy", "<f8"),
        ("mdust_mearth", "<f8"),
        ("mdust_mearth_err", "<f8"),
        ("det", "i1"),
        ("log_macc_msun_per_yr", "<f8"),
        ("log_macc_msun_per_yr_err", "<f8"),
    ]
    sample = np.empty(names_arr.size, dtype=sample_dtype)
    sample["mstar_msun"] = mstar_arr
    sample["flux140_mjy"] = flux140_arr
    sample["mdust_mearth"] = mdust_arr
    sample["mdust_mearth_err"] = mdust_err_arr
    sample["det"] = det_arr
    sample["log_macc_msun_per_yr"] = macc_arr
    sample["log_macc_msun_per_yr_err"] = macc_err_arr

    return {
        "sample": sample,
        "names": names_arr,
        "mstar_msun": mstar_arr,
        "flux140_mjy": flux140_arr,
        "detected": det_arr,
        "mass_min_msun": np.array(float(mstar_min), dtype=float),
        "mass_max_msun": np.array(float(mstar_max), dtype=float),
        "target_distance_pc": np.array(float(target_distance_pc), dtype=float),
        "source_file": np.array(str(source_file)),
        "log_macc_msun_per_yr": macc_arr,
        "log_macc_err": macc_err_arr,
        "source_col_macc": np.array(str(source_col_macc)),
    }



def _default_output_name(input_path: Path, sheet_name: str, mstar_min: float, mstar_max: float, distance_max_pc: float) -> Path:
    stem = input_path.stem
    tag = f"{sheet_name.lower().replace(' ', '_')}_mstar_{mstar_min:g}_{mstar_max:g}_dist_lt_{distance_max_pc:g}_with_macc_reference_format"
    return input_path.with_name(f"{stem}_{tag}.npz")



def main() -> None:
    ap = argparse.ArgumentParser(description="Prepare a reference-format observational NPZ from the survey Excel workbook.")
    ap.add_argument("input_xlsx", type=Path, help="Input .xlsx workbook")
    ap.add_argument("--sheet", default="Survey", help="Sheet name to read")
    ap.add_argument("--output", type=Path, default=None, help="Output NPZ path")
    ap.add_argument("--mstar-min", type=float, default=1.5, help="Minimum stellar mass [Msun]")
    ap.add_argument("--mstar-max", type=float, default=4.0, help="Maximum stellar mass [Msun]")
    ap.add_argument("--distance-max", type=float, default=500.0, help="Maximum distance [pc], exclusive")
    ap.add_argument("--target-distance-pc", type=float, default=140.0, help="Reference distance used for flux140_mjy")
    ap.add_argument("--source-col-macc", default="Macc", help="Workbook column used for log accretion rates")
    ap.add_argument("--source-file-label", default=None, help="Override value stored in source_file")
    ap.add_argument("--snr-threshold", type=float, default=3.0, help="Detection threshold in sigma; rows below this are written as upper limits")
    args = ap.parse_args()

    rows = read_xlsx_sheet(args.input_xlsx, args.sheet)
    if not rows:
        raise RuntimeError(f"No data rows found in sheet {args.sheet!r} of {args.input_xlsx}")

    payload = build_reference_payload(
        rows,
        mstar_min=float(args.mstar_min),
        mstar_max=float(args.mstar_max),
        distance_max_pc=float(args.distance_max),
        target_distance_pc=float(args.target_distance_pc),
        source_file=str(args.source_file_label or args.input_xlsx.name),
        source_col_macc=str(args.source_col_macc),
        snr_threshold=float(args.snr_threshold),
    )

    output = args.output
    if output is None:
        output = _default_output_name(args.input_xlsx, args.sheet, args.mstar_min, args.mstar_max, args.distance_max)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output, **payload)

    det = np.asarray(payload["detected"], np.int8)
    print(f"Saved {output}")
    print(f"n_final = {payload['names'].size}")
    print(f"n_det = {int(np.sum(det == 1))}")
    print(f"n_ul  = {int(np.sum(det == 0))}")
    print(f"snr_threshold = {float(args.snr_threshold):.3g}")
    print(f"mass range = [{float(payload['mass_min_msun']):.1f}, {float(payload['mass_max_msun']):.1f}] Msun")
    print(f"distance cut = d < {float(args.distance_max):.1f} pc")
    print(f"target_distance_pc = {float(payload['target_distance_pc']):.1f}")


if __name__ == "__main__":
    main()
