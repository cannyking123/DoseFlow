import os
import json
import numpy as np
from tqdm import tqdm
import pydicom
import SimpleITK as sitk


def jsonify(x):
    if x is None:
        return None

    if isinstance(x, dict):
        return {str(k): jsonify(v) for k, v in x.items()}

    if isinstance(x, (bytes, bytearray)):
        if len(x) == 4:
            try:
                return float(np.frombuffer(x, dtype='<f4')[0])
            except Exception:
                pass
        elif len(x) == 8:
            try:
                return float(np.frombuffer(x, dtype='<f8')[0])
            except Exception:
                pass
        try:
            return x.decode("utf-8", errors="ignore")
        except Exception:
            return str(x)

    if isinstance(x, np.generic):
        return x.item()

    if isinstance(x, np.ndarray):
        return x.tolist()

    if isinstance(x, (list, tuple)):
        return [jsonify(v) for v in x]

    try:
        if hasattr(x, "__float__"):
            return float(x)
        if hasattr(x, "__int__"):
            return int(x)
    except Exception:
        pass

    if isinstance(x, (str, int, float, bool)):
        return x

    return str(x)

def get_private_float_pair(ds, tag):
    elem = ds.get(tag)
    if elem is None:
        return None, None
    val = elem.value
    if isinstance(val, (bytes, bytearray)) and len(val) >= 8:
        try:
            v0 = float(np.frombuffer(val[:4], dtype='<f4')[0])
            v1 = float(np.frombuffer(val[4:8], dtype='<f4')[0])
            return v0, v1
        except Exception:
            pass
    return None, None

def get_private_ascii(ds, tag):
    elem = ds.get(tag)
    if elem is None:
        return None
    val = elem.value
    if isinstance(val, (bytes, bytearray)):
        try:
            return val.decode("ascii", errors="ignore").strip()
        except Exception:
            return None
    return str(val).strip()
def is_dicom(path: str) -> bool:
    try:
        ds = pydicom.dcmread(path, stop_before_pixels=True, force=False)
        if not hasattr(ds, "SOPClassUID"):
            return False
        return True
    except Exception:
        return False


def list_files_recursive(root_dir: str):
    files = []
    for root, _, fnames in os.walk(root_dir):
        for fn in fnames:
            files.append(os.path.join(root, fn))
    return files


def moving_average_1d(x, w=21):
    w = int(max(3, w))
    if w % 2 == 0:
        w += 1
    pad = w // 2
    xp = np.pad(x, (pad, pad), mode="reflect")
    kernel = np.ones(w, dtype=np.float32) / w
    return np.convolve(xp, kernel, mode="valid").astype(np.float32)


def get_private_float(ds, tag):
    elem = ds.get(tag)
    if elem is None:
        return None
    val = elem.value

    if isinstance(val, (bytes, bytearray)) and len(val) >= 4:
        try:
            return float(np.frombuffer(val[:4], dtype='<f4')[0])
        except Exception:
            pass

    try:
        return float(val)
    except Exception:
        return None


def get_str_tag(ds, tag):
    elem = ds.get(tag)
    if elem is None:
        return None
    try:
        return str(elem.value).strip()
    except Exception:
        return None


def normalize_manufacturer_name(x):
    if x is None:
        return "UNKNOWN"

    s = str(x).upper().strip()

    if "SIEMENS" in s:
        return "SIEMENS"
    if "GE" in s or "GENERAL ELECTRIC" in s:
        return "GE"

    return s if len(s) > 0 else "UNKNOWN"


def infer_case_manufacturer(metas):
    names = []
    for m in metas:
        manu = m.get("ManufacturerNorm", None)
        if manu is not None:
            names.append(manu)

    if len(names) == 0:
        return "UNKNOWN", {}

    unique, counts = np.unique(names, return_counts=True)
    stats = {str(k): int(v) for k, v in zip(unique, counts)}
    best = str(unique[np.argmax(counts)])
    return best, stats


TAG_PS = (0x7033, 0x1065)


def decode_photon_statistics_any(ds):
    PHYS_LO, PHYS_HI = 100.0, 1e7

    elem = ds.get(TAG_PS, None)
    if elem is None:
        return None

    raw = elem.value
    if raw is None:
        return None

    if not isinstance(raw, (bytes, bytearray)):
        try:
            arr = np.array(list(raw), dtype=np.float32)
            if arr.size > 0:
                return arr
        except Exception:
            return None

    # Test floating-point representations before integer representations.
    candidates = ["<f4", "<f8", "<u2", "<u4", "<i2", "<i4"]
    best = None
    best_score = -1

    for dt in candidates:
        try:
            arr = np.frombuffer(raw, dtype=np.dtype(dt))
            if arr.size == 0:
                continue

            arr_f = arr.astype(np.float64)

            finite_ratio = float(np.mean(np.isfinite(arr_f)))
            positive_ratio = float(np.mean(arr_f > 0))

            finite_vals = arr_f[np.isfinite(arr_f)]
            if finite_vals.size == 0:
                continue

            med = float(np.median(finite_vals))
            phys_ok = PHYS_LO < med < PHYS_HI

            # Integer candidates are distinguished by their plausible photon counts.
            score = finite_ratio + positive_ratio + (1.0 if phys_ok else -2.0)

            if finite_ratio > 0.8 and positive_ratio > 0.5 and phys_ok:
                if score > best_score:
                    best = arr_f.astype(np.float32)
                    best_score = score
        except Exception:
            continue

    return best


def choose_best_ps_length(ps_list):
    lengths = [a.size for a in ps_list if a is not None and a.size > 0]
    if len(lengths) == 0:
        return None, {}

    unique, counts = np.unique(lengths, return_counts=True)
    stats = {int(k): int(v) for k, v in zip(unique, counts)}
    best_len = int(unique[np.argmax(counts)])
    return best_len, stats


# Projection arrays use (view, detector row, detector column) order.
def decode_ctpd_projection(ds):
    """
    Match helix2fan.read_data.read_projections().

    pydicom.pixel_array returns the DICOM image as (Rows, Columns), but the
    rebinning code expects CT-PD projections as (Columns, Rows).  The old
    "smaller dimension is nv" heuristic swapped detector-v and detector-u for
    TCIA projection data and causes z-direction banding in coronal/sagittal
    views.
    """
    rows = int(ds.Rows)
    cols = int(ds.Columns)
    pixel_repr = int(getattr(ds, "PixelRepresentation", 0))
    dtype = np.dtype("<i2" if pixel_repr else "<u2")

    raw = np.frombuffer(ds.PixelData, dtype=dtype)
    if raw.size != rows * cols:
        # Conservative fallback for uncommon transfer syntaxes.
        return ds.pixel_array.astype(np.float32).T

    return raw.reshape((cols, rows), order="F").astype(np.float32)


def standardize_projection_shape(proj_arr):
    if proj_arr.ndim != 3:
        raise ValueError(f"Expected 3D projection data, got shape {proj_arr.shape}")

    # Do not infer detector axes from dimension size.  In DICOM-CT-PD / TCIA,
    # the axial detector dimension can be larger than the transverse dimension.
    return proj_arr.astype(np.float32)


def load_reference_from_dicom_series(dicom_dir):
    reader = sitk.ImageSeriesReader()
    series_ids = reader.GetGDCMSeriesIDs(dicom_dir)
    if not series_ids:
        raise RuntimeError(f"No DICOM series found in {dicom_dir}")

    series_id = series_ids[0]
    file_names = reader.GetGDCMSeriesFileNames(dicom_dir, series_id)
    if not file_names:
        raise RuntimeError(f"Could not list DICOM files in {dicom_dir}")

    reader.SetFileNames(file_names)
    ref_img = reader.Execute()

    ref_arr = sitk.GetArrayFromImage(ref_img).astype(np.float32)

    ref_info = {
        "size_xyz": tuple(int(v) for v in ref_img.GetSize()),
        "spacing_xyz": tuple(float(v) for v in ref_img.GetSpacing()),
        "origin_xyz": tuple(float(v) for v in ref_img.GetOrigin()),
        "direction_3x3": tuple(float(v) for v in ref_img.GetDirection()),
        "pixel_type": str(ref_img.GetPixelIDTypeAsString()),
        "intensity_min": float(np.min(ref_arr)),
        "intensity_max": float(np.max(ref_arr)),
        "intensity_mean": float(np.mean(ref_arr)),
        "intensity_std": float(np.std(ref_arr)),
        "num_files": len(file_names),
        "series_id": str(series_id),
        "array_shape_zyx": list(ref_arr.shape),
    }

    return ref_img, ref_arr, ref_info


def save_reference_info(case_dir, ref_img, ref_arr, ref_info):
    ref_dir = os.path.join(case_dir, "reference_info")
    os.makedirs(ref_dir, exist_ok=True)

    with open(os.path.join(ref_dir, "reference_info.json"), "w", encoding="utf-8") as f:
        json.dump(ref_info, f, indent=2, ensure_ascii=False)

    ref_nii_path = os.path.join(ref_dir, "reference_image.nii.gz")
    sitk.WriteImage(ref_img, ref_nii_path)

    np.save(os.path.join(ref_dir, "reference_image.npy"), ref_arr.astype(np.float32))

    print(f"[OK] Saved reference_info.json: {os.path.join(ref_dir, 'reference_info.json')}")
    print(f"[OK] Saved reference_image.nii.gz: {ref_nii_path}")


def step1_extract_ctpd(input_dir, output_dir, max_files=None):
    os.makedirs(output_dir, exist_ok=True)

    all_files = list_files_recursive(input_dir)

    dicom_files = []
    for p in all_files:
        name = os.path.basename(p).lower()
        if name in ["license", "readme", "readme.txt", "license.txt"]:
            continue
        if is_dicom(p):
            dicom_files.append(p)

    if not dicom_files:
        raise RuntimeError(f"No DICOM files found in {input_dir}")

    if max_files is not None:
        dicom_files = dicom_files[:max_files]

    header_records = []
    for p in tqdm(dicom_files, desc="Reading headers"):
        try:
            ds = pydicom.dcmread(p, stop_before_pixels=True, force=True)
            inst_elem = ds.get((0x0020, 0x0013), None)
            inst = int(inst_elem.value) if inst_elem is not None else 0
            header_records.append((inst, p))
        except Exception:
            continue

    header_records.sort()

    TAGS = {
        "slope": (0x0028, 0x1053),
        "intercept": (0x0028, 0x1052),
        "kvp": (0x0018, 0x0060),
        "ma": (0x0018, 0x1151),
        "pitch": (0x0018, 0x9311),

        "manufacturer": (0x0008, 0x0070),
        "model": (0x0008, 0x1090),
        "software_versions": (0x0018, 0x1020),
        "device_serial": (0x0018, 0x1000),
        "institution": (0x0008, 0x0080),

        "phi0": (0x7031, 0x1001),
        "z0": (0x7031, 0x1002),
        "rho0": (0x7031, 0x1003),

        "dangles": (0x7033, 0x100B),  # SourceAngularPositionShift
        "dz": (0x7033, 0x100C),  # SourceAxialPositionShift
        "drho": (0x7033, 0x100D),  # SourceRadialDistanceShift

        "det_central_element": (0x7031, 0x1033),
        "dsd":         (0x7031, 0x1031),
        "du":          (0x7029, 0x1002),
        "dv":          (0x7029, 0x1006),
        "mu_water_str": (0x7041, 0x1001),
        "dso_std": (0x0018, 0x1111),

    }

    projections = []
    metas = []
    ps_list = []

    print("[STEP1] Reading CT projections...")

    for inst, p in tqdm(header_records, desc="Processing files"):
        try:
            ds = pydicom.dcmread(p, force=True)

            arr = decode_ctpd_projection(ds)
            slope = float(ds.get(TAGS["slope"], 1.0).value) if ds.get(TAGS["slope"]) else 1.0
            intercept = float(ds.get(TAGS["intercept"], 0.0).value) if ds.get(TAGS["intercept"]) else 0.0
            arr = arr * slope + intercept
            projections.append(arr)

            ps_list.append(decode_photon_statistics_any(ds))

            manufacturer_raw = get_str_tag(ds, TAGS["manufacturer"])
            model_raw = get_str_tag(ds, TAGS["model"])
            software_raw = get_str_tag(ds, TAGS["software_versions"])
            device_serial_raw = get_str_tag(ds, TAGS["device_serial"])
            institution_raw = get_str_tag(ds, TAGS["institution"])
            det_col, det_row = get_private_float_pair(ds, TAGS["det_central_element"])

            meta = {
                "InstanceNumber": int(inst),
                "Rows": int(ds.Rows),
                "Columns": int(ds.Columns),

                "Manufacturer": manufacturer_raw,
                "ManufacturerNorm": normalize_manufacturer_name(manufacturer_raw),
                "ManufacturerModelName": model_raw,
                "SoftwareVersions": software_raw,
                "DeviceSerialNumber": device_serial_raw,
                "InstitutionName": institution_raw,

                "KVP": jsonify(ds.get(TAGS["kvp"]).value) if ds.get(TAGS["kvp"]) else None,
                "XrayTubeCurrent_mA": jsonify(ds.get(TAGS["ma"]).value) if ds.get(TAGS["ma"]) else None,
                "SpiralPitchFactor": jsonify(ds.get(TAGS["pitch"]).value) if ds.get(TAGS["pitch"]) else None,

                "phi0": get_private_float(ds, TAGS["phi0"]),
                "z0": get_private_float(ds, TAGS["z0"]),
                "rho0": get_private_float(ds, TAGS["rho0"]),

                "dangles": get_private_float(ds, TAGS["dangles"]),
                "dz": get_private_float(ds, TAGS["dz"]),
                "drho": get_private_float(ds, TAGS["drho"]),
                "dsd": get_private_float(ds, TAGS["dsd"]),
                "du": get_private_float(ds, TAGS["du"]),
                "dv": get_private_float(ds, TAGS["dv"]),
                "mu_water_str": get_private_ascii(ds, TAGS["mu_water_str"]),
                "dso_std": get_private_float(ds, TAGS["dso_std"]),
                **dict(zip(
                    ["det_central_col", "det_central_row"],
                    get_private_float_pair(ds, TAGS["det_central_element"])
                )),

            }

            metas.append(meta)

        except Exception as e:
            print(f"Skipping file {p}: {e}")
            continue

    if len(projections) == 0:
        raise RuntimeError("No projections could be decoded.")

    proj_arr = np.stack(projections, axis=0).astype(np.float32)
    proj_arr = standardize_projection_shape(proj_arr)

    n_views, nv, nu = proj_arr.shape

    best_ps_len, ps_len_stats = choose_best_ps_length(ps_list)
    if best_ps_len is None:
        photon_stats = np.full((n_views, nu), np.nan, dtype=np.float32)
        ps_match = 0.0
        chosen_ps_len = None
    else:
        photon_stats = np.full((n_views, best_ps_len), np.nan, dtype=np.float32)
        matched = 0
        for i, a in enumerate(ps_list):
            if a is not None and a.size == best_ps_len:
                photon_stats[i] = a.astype(np.float32)
                matched += 1
        ps_match = matched / max(1, n_views)
        chosen_ps_len = best_ps_len

    np.save(os.path.join(output_dir, "projections.npy"), proj_arr)
    np.save(os.path.join(output_dir, "photon_stats.npy"), photon_stats)

    with open(os.path.join(output_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump([jsonify(m) for m in metas], f, indent=2, ensure_ascii=False)

    case_manufacturer, manufacturer_stats = infer_case_manufacturer(metas)

    summary = {
        "num_views": int(n_views),
        "shape": list(proj_arr.shape),
        "nv": int(nv),
        "nu": int(nu),
        "projection_layout": "ctpd_columns_rows",
        "projection_u_flip_applied": False,
        "PS_len": chosen_ps_len,
        "PS_match": float(ps_match),
        "PS_len_stats": ps_len_stats,
        "case_manufacturer": case_manufacturer,
        "manufacturer_stats": manufacturer_stats,
    }

    with open(os.path.join(output_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    return proj_arr, metas, photon_stats, summary


def step2_estimate_aec(metas):
    case_manufacturer, manufacturer_stats = infer_case_manufacturer(metas)

    mA = np.array(
        [float(m.get("XrayTubeCurrent_mA", np.nan) or np.nan) for m in metas],
        dtype=np.float32
    )
    valid_mask = np.isfinite(mA)
    mA_valid = mA[valid_mask]

    if mA_valid.size == 0:
        raise RuntimeError("Cannot estimate exposure control without valid tube-current values.")

    mA_filled = np.where(valid_mask, mA, np.median(mA_valid)).astype(np.float32)
    mA_rel = mA_filled / max(np.mean(mA_filled), 1e-8)

    mean_mA = float(np.mean(mA_valid))
    std_mA = float(np.std(mA_valid))
    cv_mA = float(std_mA / max(mean_mA, 1e-8))
    valid_ratio = float(np.mean(valid_mask))

    if case_manufacturer == "SIEMENS":
        info = {
            "case_manufacturer": case_manufacturer,
            "manufacturer_stats": manufacturer_stats,
            "mean_mA": mean_mA,
            "std_mA": std_mA,
            "cv_mA": cv_mA,
            "valid_ratio": valid_ratio,
            "note": "Siemens: use per-view tube current from the header as the AEC scale."
        }
        return mA_rel.astype(np.float32), "AEC_header_SIEMENS", info

    if case_manufacturer == "GE":
        if cv_mA < 0.01:
            info = {
                "case_manufacturer": case_manufacturer,
                "manufacturer_stats": manufacturer_stats,
                "mean_mA": mean_mA,
                "std_mA": std_mA,
                "cv_mA": cv_mA,
                "valid_ratio": valid_ratio,
                "note": "GE: nearly constant header tube current may be a scan average; use unit scale instead of per-view AEC."
            }
            aec_rel = np.ones_like(mA_rel, dtype=np.float32)
            return aec_rel, "AEC_GE_constant_header_fallback", info
        else:
            info = {
                "case_manufacturer": case_manufacturer,
                "manufacturer_stats": manufacturer_stats,
                "mean_mA": mean_mA,
                "std_mA": std_mA,
                "cv_mA": cv_mA,
                "valid_ratio": valid_ratio,
                "note": "GE: use varying header tube current as an AEC proxy, distinct from peripheral pre-log estimation."
            }
            return mA_rel.astype(np.float32), "AEC_header_GE_approx", info

    info = {
        "case_manufacturer": case_manufacturer,
        "manufacturer_stats": manufacturer_stats,
        "mean_mA": mean_mA,
        "std_mA": std_mA,
        "cv_mA": cv_mA,
        "valid_ratio": valid_ratio,
        "note": "Unknown manufacturer: approximate AEC with header tube current."
    }
    return mA_rel.astype(np.float32), "AEC_header_UNKNOWN", info


def step3_prepare_N0A_from_photon_stats(
        photon_stats,
        n_cols,
        min_quanta=1e-6,
        smooth_window=0,
        min_valid_ratio=0.3,
):
    """Estimate detector-column incident quanta from per-view PhotonStatistics.

    Resample valid profiles and fill missing views with the median valid profile.
    Preserve the absolute scale without reapplying AEC or bowtie normalization.
    """
    photon_stats = np.asarray(photon_stats, dtype=np.float32)

    if photon_stats.ndim != 2:
        raise ValueError(f"Expected a 2D photon_stats array, got shape {photon_stats.shape}")

    n_views, ps_len = photon_stats.shape

    finite_mask = np.isfinite(photon_stats).all(axis=1)
    positive_mask = (photon_stats > 0).any(axis=1)
    valid_mask = finite_mask & positive_mask
    valid_ratio = float(np.mean(valid_mask))

    if valid_ratio < min_valid_ratio:
        return None, "PS_unreliable_for_absolute_N0A", {
            "valid_ratio": valid_ratio,
            "n_views": int(n_views),
            "ps_len": int(ps_len),
            "n_cols": int(n_cols),
            "reason": f"Fraction of valid PhotonStatistics rows is below {min_valid_ratio}."
        }

    ps_valid = np.clip(photon_stats[valid_mask], min_quanta, None)

    if ps_len != n_cols:
        x_old = np.linspace(0.0, 1.0, ps_len, dtype=np.float32)
        x_new = np.linspace(0.0, 1.0, n_cols, dtype=np.float32)
        ps_valid_resampled = np.stack(
            [np.interp(x_new, x_old, row).astype(np.float32) for row in ps_valid],
            axis=0
        )
        resampled = True
    else:
        ps_valid_resampled = ps_valid.astype(np.float32)
        resampled = False

    if smooth_window is not None and int(smooth_window) > 2:
        smoothed_rows = []
        for row in ps_valid_resampled:
            smoothed_rows.append(moving_average_1d(row, w=int(smooth_window)))
        ps_valid_resampled = np.stack(smoothed_rows, axis=0).astype(np.float32)

    # Fill missing views with the median profile of the valid views.
    median_profile = np.median(ps_valid_resampled, axis=0).astype(np.float32)

    N0A_from_PS = np.tile(median_profile[None, :], (n_views, 1)).astype(np.float32)
    N0A_from_PS[valid_mask] = ps_valid_resampled

    N0A_from_PS = np.clip(N0A_from_PS, min_quanta, None).astype(np.float32)

    info = {
        "valid_ratio": valid_ratio,
        "n_views": int(n_views),
        "ps_len_original": int(ps_len),
        "n_cols_output": int(n_cols),
        "resampled": bool(resampled),
        "smooth_window": int(smooth_window) if smooth_window is not None else 0,
        "filled_invalid_rows_with_median_profile": bool(np.any(~valid_mask)),
        "num_invalid_rows_filled": int(np.sum(~valid_mask)),
        "N0A_min": float(np.min(N0A_from_PS)),
        "N0A_max": float(np.max(N0A_from_PS)),
        "N0A_mean": float(np.mean(N0A_from_PS)),
        "N0A_std": float(np.std(N0A_from_PS)),
    }

    return N0A_from_PS, "PS_absolute_resampled", info


def process_one_case(input_path, case_dir, reference_dicom_dir=None, max_files=None):
    proj, metas, ps, _ = step1_extract_ctpd(input_path, case_dir, max_files=max_files)

    out_dir = os.path.join(case_dir, "step23_out")
    os.makedirs(out_dir, exist_ok=True)

    case_manufacturer, manufacturer_stats = infer_case_manufacturer(metas)
    print("case manufacturer:", case_manufacturer)
    print("manufacturer stats:", manufacturer_stats)

    aec_scale, aec_method, aec_info = step2_estimate_aec(metas)
    np.save(os.path.join(out_dir, "aec_mA_rel.npy"), aec_scale.astype(np.float32))
    np.save(os.path.join(out_dir, "aec_scale.npy"), aec_scale.astype(np.float32))

    n_cols = proj.shape[2]
    N0A_from_PS, method_name, info = step3_prepare_N0A_from_photon_stats(
        photon_stats=ps,
        n_cols=n_cols,
        min_quanta=1e-6,
        smooth_window=0,
        min_valid_ratio=0.3
    )

    print("AEC method:", aec_method)
    print("AEC info:", aec_info)
    print("N0A method:", method_name)
    print("N0A info:", info)

    if N0A_from_PS is not None:
        np.save(os.path.join(out_dir, "N0A_from_PS.npy"), N0A_from_PS.astype(np.float32))
        valid_mask = np.isfinite(ps).all(axis=1) & (ps > 0).any(axis=1)
        np.save(os.path.join(out_dir, "PS_valid_mask.npy"), valid_mask.astype(np.uint8))

        print("[OK] Saved N0A_from_PS.npy, shape =", N0A_from_PS.shape)
        print("[OK] Saved PS_valid_mask.npy, valid fraction =", float(np.mean(valid_mask)))
    else:
        print(
            "[WARN] No N0A_from_PS was generated. Supply I0_col.npy to enable "
            "the I0/AEC fallback, or use residual-based scaling."
        )

    step23_summary = {
        "case_manufacturer": case_manufacturer,
        "manufacturer_stats": manufacturer_stats,
        "aec_method": aec_method,
        "aec_info": aec_info,
        "aec_scale_file": "aec_scale.npy",
        "n0a_method": method_name,
        "n0a_info": info,
        "n0a_file": "N0A_from_PS.npy" if N0A_from_PS is not None else None,
        "n_cols": int(n_cols),
    }

    with open(os.path.join(out_dir, "step23_summary.json"), "w", encoding="utf-8") as f:
        json.dump(step23_summary, f, indent=2, ensure_ascii=False)

    with open(os.path.join(out_dir, "case_manufacturer.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "case_manufacturer": case_manufacturer,
                "manufacturer_stats": manufacturer_stats
            },
            f,
            indent=2,
            ensure_ascii=False
        )

    if reference_dicom_dir is not None:
        print(f"[INFO] Reading the reference DICOM series: {reference_dicom_dir}")
        ref_img, ref_arr, ref_info = load_reference_from_dicom_series(reference_dicom_dir)
        save_reference_info(case_dir, ref_img, ref_arr, ref_info)

def main():
    import argparse
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Extract projection arrays and N0A for one CT-PD series")
    parser.add_argument("--projection-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--reference-dicom-dir", type=Path)
    args = parser.parse_args()
    if not args.projection_dir.is_dir():
        parser.error("--projection-dir must be an existing directory")
    if args.reference_dicom_dir is not None and not args.reference_dicom_dir.is_dir():
        parser.error("--reference-dicom-dir must be an existing directory")
    args.output_dir.mkdir(parents=True, exist_ok=False)
    process_one_case(str(args.projection_dir), str(args.output_dir),
                     str(args.reference_dicom_dir) if args.reference_dicom_dir else None)


if __name__ == "__main__":
    main()
