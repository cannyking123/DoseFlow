"""Projection-informed, residual-calibrated low-dose CT simulation.

Use projection statistics to estimate the spatial noise amplitude and paired
CT residuals to estimate a 3D noise power spectrum. Add independently sampled
noise to the full-dose image in image space. Missing projection inputs trigger
residual-based scaling. This does not simulate scanner reconstruction.
"""

import argparse
import json
import math
import os
import re
import time
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import SimpleITK as sitk

from scipy.ndimage import (
    binary_closing,
    binary_dilation,
    binary_fill_holes,
    find_objects,
    gaussian_filter,
    label,
    map_coordinates,
    zoom,
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


FULL_NII_PATH = ""
LOW_NII_PATH = ""
CASE_DIR = ""
ROOT_DIR = r""
OUTPUT_DIR = r""
OUTPUT_DIR_NAME = "image_domain_noise_projection_informed_v22_results"

FULL_NII_DIR = ""
LOW_NII_DIR = ""
CASE_ROOT_DIR = ""
BATCH_OUTPUT_ROOT_DIR = ""
BATCH_SUMMARY_DIR_NAME = "image_domain_noise_v22_batch_summary"
CALIBRATION_CASE_IDS_PATH = ""

FULL_REL_PATH = os.path.join("reference_info", "reference_image.nii.gz")
LOW_REL_PATH_CANDIDATES = (
    os.path.join("lowdose_info", "lowdose_image.nii.gz"),
    os.path.join("reference_info", "lowdose_image.nii.gz"),
    "lowdose_image.nii.gz",
    "low_dose.nii.gz",
    "LDCT.nii.gz",
    "Low Dose Images.nii.gz",
)

PROJECTIONS_REL_CANDIDATES = (
    "projections.npy",
    os.path.join("projection_info", "projections.npy"),
    os.path.join("step1_out", "projections.npy"),
)
META_REL_CANDIDATES = (
    "meta.json",
    os.path.join("projection_info", "meta.json"),
    os.path.join("step1_out", "meta.json"),
)
STEP23_DIR_CANDIDATES = (
    "step23_out",
    "step23",
    "step2_out",
)

DOSE_LIST = (
    1.00,
    0.50,
    0.33,
    0.25,
    0.20,
    0.17,
    0.13,
    0.10,
    0.05
)

# Default relative doses of the official low-dose references.
DEFAULT_REFERENCE_DOSE = 0.1
AUTO_INFER_REF_DOSE_FROM_BODY_PART = True
BODY_PART_REF_DOSE = {
    "chest": 0.1,
    "abdomen": 0.25,
    "head": 0.25,
    "unknown": DEFAULT_REFERENCE_DOSE,
}

BASE_SEED = 1234
NUM_NOISE_REALIZATIONS = 1
USE_SHARED_NOISE_ACROSS_DOSES = False

BODY_SEED_HU = -700.0
MIN_BODY_AREA_PIXELS = 1000
BODY_CLOSE_ITERATIONS = 2
BODY_DILATE_ITERATIONS = 8

USE_LOW_GRADIENT_REGION_FOR_SIGMA = True
GRADIENT_PERCENTILE_FOR_NOISE_REGION = 60.0
MIN_REGION_VOXELS_FOR_SIGMA = 5000
RESIDUAL_HIGHPASS_SIGMA_ZYX = (3.0, 5.0, 5.0)
SIGMA_MAP_SMOOTH_ZYX = (0.8, 1.3, 1.3)
LOCAL_SIGMA_SMOOTH_ZYX = (3.0, 5.0, 5.0)
LOCAL_SIGMA_BLEND = 0.60  # sigma_map_ref = blend * local_sigma + (1-blend) * region_sigma

NPS_PATCH_SIZE_ZYX = (32, 64, 64)
NPS_PATCH_STRIDE_ZYX = (16, 32, 32)
NPS_MAX_PATCHES = 256
NPS_MIN_PATCHES = 20
NPS_MIN_BODY_FRACTION = 0.70
NPS_MIN_LOWGRAD_FRACTION = 0.40
NPS_FILTER_SMOOTH_SIGMA = (0.8, 0.8, 0.8)
NPS_EPS = 1e-8

NOISE_PATCH_SIZE_ZYX = NPS_PATCH_SIZE_ZYX
NOISE_PATCH_STRIDE_ZYX = NPS_PATCH_STRIDE_ZYX

FALLBACK_NOISE_FINE_SIGMA_ZYX = (0.25, 0.55, 0.55)
FALLBACK_NOISE_COARSE_SIGMA_ZYX = (1.0, 1.2, 1.2)
FALLBACK_NOISE_FINE_WEIGHT = 0.85
FALLBACK_NOISE_COARSE_WEIGHT = 0.15

ENABLE_PROJECTION_INFORMED_SIGMA = True
PROJECTION_SIGMA_MODE = "fanbeam_proxy"
# Electronic noise is disabled in the reported simulation.
ELECTRONIC_NOISE_NE = 0.0
PROJ_LOG_CLIP_MIN = -2.0
PROJ_LOG_CLIP_MAX = 12.0
PROJ_MIN_COUNTS = 1.0
PROJ_VAR_CLIP_PERCENTILE = 99.7

# Sampling settings for low-resolution backprojection.
PROJ_VIEW_STRIDE_SIGMA = 32
PROJ_DOWNSAMPLE_Z = 2
PROJ_DOWNSAMPLE_YX = 4
PROJ_MAX_SELECTED_VIEWS = 800
PROJ_BACKPROJECT_CHUNK_VIEWS = 32
PROJ_CENTERED_XY = True
PROJ_CENTER_Z_TO_MEDIAN_Z0 = True
PROJ_FLIP_U = False
PROJ_FLIP_V = False
PROJ_REVERSE_ANGLES = False
PROJ_ANGLE_OFFSET_DEG = 0.0
PROJ_USE_ROW_DIMENSION = True
PROJ_VALID_MIN_VIEWS_PER_SLICE = 5
PROJ_PROXY_SMOOTH_LOWRES_SIGMA = (0.8, 1.0, 1.0)
PROJ_PROXY_FINAL_SMOOTH_ZYX = (1.0, 2.0, 2.0)
PROJ_NORMALIZATION_PERCENTILES = (10.0, 90.0)
PROJ_ENFORCE_ANALYTIC_DOSE_RATIO = True
PROJ_GLOBAL_SIGMA_GAIN = 1.0
ENABLE_REGION_SIGMA_GAIN = True
REGION_SIGMA_GAIN = {
    "internal_air": 1.0,
    "lung": 1.0,
    "soft": 1.0,
    "bone": 1.0,
}
BODY_PART_PROJ_GLOBAL_SIGMA_GAIN = {
    "chest": 1.0,
    "abdomen": 1.0,
    "head": 1.0,
    "unknown": 1.0,
}
BODY_PART_REGION_SIGMA_GAIN = {
    "chest": {},
    "abdomen": {},
    "head": {},
    "unknown": {},
}

# Clip after simulation only if explicitly requested.
ENABLE_HU_CLIP = False
CLIP_HU_MIN = -1024.0
CLIP_HU_MAX = 3071.0

SAVE_DEBUG_PNG = False
SAVE_BODY_MASK_NII = False
SAVE_SIGMA_MAP_NII_DEBUG = False
SAVE_PROJECTION_SIGMA_MAPS = False
SAVE_NPS_FILTER_NPY = True
SAVE_NOISE_MAP_NPY = False
SAVE_DELTA_MAP_NPY = False
SAVE_NPY = False
CONTINUE_ON_ERROR = True
SKIP_COMPLETED_CASES = True


def ensure_dir(path: str) -> None:
    if path:
        os.makedirs(path, exist_ok=True)


def save_json(obj: Any, path: str) -> None:
    ensure_dir(os.path.dirname(path))
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False)


def load_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def format_duration(seconds: float) -> str:
    seconds = float(max(seconds, 0.0))
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = seconds - hours * 3600 - minutes * 60
    if hours > 0:
        return f"{hours:d}h {minutes:02d}m {secs:05.2f}s"
    if minutes > 0:
        return f"{minutes:d}m {secs:05.2f}s"
    return f"{secs:.2f}s"


def local_time_string(ts: Optional[float] = None) -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(time.time() if ts is None else ts))


def dose_to_tag(dose: float) -> str:
    dose = float(dose)
    if abs(dose - 1.0) < 1e-8: return "1p0"
    if abs(dose - 0.5) < 1e-8: return "0p5"
    if abs(dose - 1.0/3.0) < 1e-8: return "1over3"
    if abs(dose - 0.25) < 1e-8: return "0p25"
    if abs(dose - 0.2) < 1e-8: return "0p2"
    if abs(dose - 1.0/6.0) < 1e-8: return "1over6"
    if abs(dose - 0.125) < 1e-8: return "0p125"
    if abs(dose - 0.1) < 1e-8: return "0p1"
    if abs(dose - 0.05) < 1e-8: return "0p05"
    return f"{dose:.6f}".rstrip("0").rstrip(".").replace(".", "p")


def dose_to_filename_value(dose: float) -> str:
    s = f"{float(dose):.6f}".rstrip("0").rstrip(".")
    if "." not in s:
        s += ".0"
    return s


def generated_nii_filename(case_id: str, dose: float) -> str:
    return f"{case_id}_{dose_to_filename_value(dose)}.nii.gz"


def compute_dose_scale(dose: float, reference_dose: float) -> float:
    """Scale noise amplitude relative to the official low-dose reference."""
    dose = float(dose)
    reference_dose = float(reference_dose)
    if abs(dose - 1.0) < 1e-8:
        return 0.0
    if dose <= 0 or dose > 1:
        raise ValueError(f"Expected dose in (0, 1], got {dose}")
    if reference_dose <= 0 or reference_dose >= 1:
        raise ValueError(f"Expected reference_dose in (0, 1), got {reference_dose}")
    return float(math.sqrt(max((1.0 / dose - 1.0) / (1.0 / reference_dose - 1.0), 0.0)))


def array_stats(arr: np.ndarray, mask: Optional[np.ndarray] = None) -> Dict[str, Any]:
    arr = np.asarray(arr)
    vals = arr[np.asarray(mask) > 0] if mask is not None else arr.ravel()
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return {"n": 0, "min": None, "max": None, "mean": None, "std": None, "p1": None, "p99": None}
    return {
        "n": int(vals.size),
        "min": float(np.min(vals)),
        "max": float(np.max(vals)),
        "mean": float(np.mean(vals)),
        "std": float(np.std(vals)),
        "p1": float(np.percentile(vals, 1)),
        "p99": float(np.percentile(vals, 99)),
    }


def robust_std(x: np.ndarray, trim_percent: float = 2.0) -> float:
    x = np.asarray(x, dtype=np.float32)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return float("nan")
    lo, hi = np.percentile(x, [trim_percent, 100.0 - trim_percent])
    x = x[(x >= lo) & (x <= hi)]
    if x.size == 0:
        return float("nan")
    return float(np.std(x))


def read_image(path: str) -> Tuple[sitk.Image, np.ndarray]:
    img = sitk.ReadImage(path)
    arr = sitk.GetArrayFromImage(img).astype(np.float32)  # z, y, x
    return img, arr


def save_like_ref(arr_zyx: np.ndarray, ref_img: sitk.Image, path: str) -> None:
    ensure_dir(os.path.dirname(path))
    out = sitk.GetImageFromArray(np.asarray(arr_zyx, dtype=np.float32))
    out.CopyInformation(ref_img)
    sitk.WriteImage(out, path)
    print(f"  Saved: {path}")


def save_mask_like_ref(mask_zyx: np.ndarray, ref_img: sitk.Image, path: str) -> None:
    ensure_dir(os.path.dirname(path))
    out = sitk.GetImageFromArray(np.asarray(mask_zyx, dtype=np.uint8))
    out.CopyInformation(ref_img)
    sitk.WriteImage(out, path)
    print(f"  Saved: {path}")


def resample_to_reference_if_needed(moving_img: sitk.Image, ref_img: sitk.Image, interpolator=sitk.sitkLinear) -> sitk.Image:
    same_size = moving_img.GetSize() == ref_img.GetSize()
    same_spacing = np.allclose(moving_img.GetSpacing(), ref_img.GetSpacing(), atol=1e-5)
    same_origin = np.allclose(moving_img.GetOrigin(), ref_img.GetOrigin(), atol=1e-4)
    same_direction = np.allclose(moving_img.GetDirection(), ref_img.GetDirection(), atol=1e-5)
    if same_size and same_spacing and same_origin and same_direction:
        return moving_img
    print("[WARN] Resampling the moving image to the full-dose reference grid.")
    return sitk.Resample(
        moving_img,
        ref_img,
        sitk.Transform(),
        interpolator,
        -1024.0,
        moving_img.GetPixelID(),
    )


def first_existing(case_dir: str, rel_candidates: Sequence[str]) -> Optional[str]:
    for rel in rel_candidates:
        p = os.path.join(case_dir, rel)
        if os.path.exists(p):
            return p
    return None


def find_case_dirs(root_dir: str) -> List[str]:
    root = Path(root_dir)
    ref_files = list(root.rglob("reference_image.nii.gz"))
    case_dirs = []
    for ref in ref_files:
        if ref.parent.name == "reference_info":
            case_dirs.append(str(ref.parent.parent))
    return sorted(set(case_dirs))


def find_lowdose_image(case_dir: str) -> Optional[str]:
    p = first_existing(case_dir, LOW_REL_PATH_CANDIDATES)
    if p:
        return p
    patterns = ["*low*dose*.nii*", "*Low*Dose*.nii*", "*LDCT*.nii*", "*lowdose*.nii*"]
    for pat in patterns:
        found = list(Path(case_dir).rglob(pat))
        found = [p for p in found if OUTPUT_DIR_NAME not in str(p)]
        if found:
            return str(found[0])
    return None


def infer_case_dir_from_full_path(full_path: str) -> str:
    p = Path(full_path).resolve()
    if p.parent.name == "reference_info":
        return str(p.parent.parent)
    return str(p.parent)


def load_ref_info_if_exists(case_dir: str) -> Dict[str, Any]:
    p = os.path.join(case_dir, "reference_info", "reference_info.json")
    if os.path.exists(p):
        try:
            return load_json(p)
        except Exception:
            return {}
    return {}


def infer_body_part(case_dir_or_text: str, ref_info: Optional[Dict[str, Any]] = None) -> str:
    text = str(case_dir_or_text).lower()
    if ref_info:
        text += " " + json.dumps(ref_info, ensure_ascii=False).lower()
    if re.search(r"(^|[\\/ _.-])l\d+($|[\\/ _.-])", text):
        return "abdomen"
    if re.search(r"(^|[\\/ _.-])c\d+($|[\\/ _.-])", text):
        return "chest"
    if any(k in text for k in ["abdomen", "abdominal", "abd"]):
        return "abdomen"
    if any(k in text for k in ["head", "brain"]):
        return "head"
    if any(k in text for k in ["chest", "thorax", "lung"]):
        return "chest"
    return "unknown"


def get_reference_dose(body_part: str) -> float:
    if AUTO_INFER_REF_DOSE_FROM_BODY_PART:
        return float(BODY_PART_REF_DOSE.get(body_part, DEFAULT_REFERENCE_DOSE))
    return float(DEFAULT_REFERENCE_DOSE)


def _select_component_near_center(mask2d: np.ndarray, min_area: int = 1000) -> np.ndarray:
    lab, n = label(mask2d.astype(bool))
    if n == 0:
        return np.zeros_like(mask2d, dtype=bool)
    h, w = mask2d.shape
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    best_label, best_score = 0, -1e18
    objs = find_objects(lab)
    for i, slc in enumerate(objs, start=1):
        if slc is None:
            continue
        comp = lab[slc] == i
        area = int(comp.sum())
        if area < min_area:
            continue
        yy, xx = np.where(lab == i)
        my, mx = float(np.mean(yy)), float(np.mean(xx))
        dist2 = (my - cy) ** 2 + (mx - cx) ** 2
        score = area - 0.02 * dist2
        if score > best_score:
            best_score = score
            best_label = i
    if best_label == 0:
        counts = np.bincount(lab.ravel())
        counts[0] = 0
        best_label = int(np.argmax(counts))
        if counts[best_label] == 0:
            return np.zeros_like(mask2d, dtype=bool)
    return lab == best_label


def build_body_envelope_mask(clean_hu: np.ndarray) -> np.ndarray:
    clean_hu = np.asarray(clean_hu, dtype=np.float32)
    nz, ny, nx = clean_hu.shape
    body = np.zeros((nz, ny, nx), dtype=bool)
    structure2d = np.ones((3, 3), dtype=bool)
    valid_slices = []
    for z in range(nz):
        seed = clean_hu[z] > BODY_SEED_HU
        if int(seed.sum()) < MIN_BODY_AREA_PIXELS:
            continue
        m = seed
        for _ in range(BODY_CLOSE_ITERATIONS):
            m = binary_closing(m, structure=structure2d)
        for _ in range(BODY_DILATE_ITERATIONS):
            m = binary_dilation(m, structure=structure2d)
        m = binary_fill_holes(m)
        m = _select_component_near_center(m, MIN_BODY_AREA_PIXELS)
        m = binary_fill_holes(m)
        if int(m.sum()) >= MIN_BODY_AREA_PIXELS:
            body[z] = m
            valid_slices.append(z)
    if len(valid_slices) == 0:
        raise RuntimeError("Could not build a body-envelope mask: no valid body slices.")
    valid_slices = np.array(valid_slices, dtype=int)
    for z in range(nz):
        if int(body[z].sum()) == 0:
            nearest = int(valid_slices[np.argmin(np.abs(valid_slices - z))])
            body[z] = body[nearest]
    body = binary_closing(body, structure=np.ones((3, 3, 3), dtype=bool))
    body = binary_fill_holes(body)
    if int(body.sum()) == 0:
        raise RuntimeError("Could not build a body-envelope mask: the mask is empty.")
    return body.astype(bool)


def build_tissue_masks(clean_hu: np.ndarray, body_mask: np.ndarray) -> Dict[str, np.ndarray]:
    clean_hu = np.asarray(clean_hu, dtype=np.float32)
    body_mask = body_mask.astype(bool)
    return {
        "outside": ~body_mask,
        "internal_air": body_mask & (clean_hu <= -950),
        "lung": body_mask & (clean_hu > -950) & (clean_hu <= -300),
        "soft": body_mask & (clean_hu > -300) & (clean_hu <= 300),
        "bone": body_mask & (clean_hu > 300),
        "body": body_mask,
    }


def compute_gradient_magnitude_zyx(arr: np.ndarray) -> np.ndarray:
    arr = arr.astype(np.float32)
    gz, gy, gx = np.gradient(arr)
    return np.sqrt(gx * gx + gy * gy + gz * gz).astype(np.float32)


def build_low_gradient_mask(clean_hu: np.ndarray, body_mask: np.ndarray) -> np.ndarray:
    if not USE_LOW_GRADIENT_REGION_FOR_SIGMA:
        return body_mask.astype(bool)
    grad = compute_gradient_magnitude_zyx(clean_hu)
    vals = grad[body_mask > 0]
    vals = vals[np.isfinite(vals)]
    if vals.size < 1000:
        return body_mask.astype(bool)
    thr = float(np.percentile(vals, GRADIENT_PERCENTILE_FOR_NOISE_REGION))
    return ((grad <= thr) & body_mask).astype(bool)


# Residual amplitude and NPS calibration.

def mask_aware_gaussian(arr: np.ndarray, mask: np.ndarray, sigma: Tuple[float, float, float]) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float32)
    mask_f = np.asarray(mask, dtype=np.float32)
    num = gaussian_filter(arr * mask_f, sigma=sigma)
    den = gaussian_filter(mask_f, sigma=sigma)
    return (num / np.maximum(den, 1e-6)).astype(np.float32)


def compute_highpass_residual(full_hu: np.ndarray, low_hu: np.ndarray, body_mask: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    residual = (low_hu.astype(np.float32) - full_hu.astype(np.float32)).astype(np.float32)
    trend = mask_aware_gaussian(residual, body_mask, RESIDUAL_HIGHPASS_SIGMA_ZYX)
    residual_hp = residual - trend
    residual_hp[~body_mask] = 0.0
    return residual.astype(np.float32), residual_hp.astype(np.float32)


def calibrate_region_sigma_from_residual(residual_hp: np.ndarray, masks: Dict[str, np.ndarray], low_gradient_mask: np.ndarray) -> Dict[str, Any]:
    sigma: Dict[str, float] = {}
    stats: Dict[str, Any] = {}
    for region in ["internal_air", "lung", "soft", "bone"]:
        region_mask = masks[region] & low_gradient_mask
        n = int(region_mask.sum())
        used_low_gradient = True
        if n < MIN_REGION_VOXELS_FOR_SIGMA:
            region_mask = masks[region]
            n = int(region_mask.sum())
            used_low_gradient = False
        if n < 100:
            sigma_val = float("nan")
        else:
            sigma_val = robust_std(residual_hp[region_mask], trim_percent=2.0)
        sigma[region] = sigma_val
        stats[region] = {
            "n_voxels": n,
            "sigma_robust_std": sigma_val,
            "used_low_gradient_mask": bool(used_low_gradient),
            "residual_hp_stats": array_stats(residual_hp, region_mask),
        }
    for region in ["internal_air", "lung", "soft", "bone"]:
        if (not np.isfinite(sigma.get(region, np.nan))) or sigma[region] <= 0:
            if region == "lung" and np.isfinite(sigma.get("soft", np.nan)):
                sigma[region] = float(sigma["soft"])
            elif region == "bone" and np.isfinite(sigma.get("soft", np.nan)):
                sigma[region] = float(0.8 * sigma["soft"])
            else:
                sigma[region] = {"internal_air": 2.0, "lung": 35.0, "soft": 25.0, "bone": 18.0}[region]
            stats[region]["fallback_used"] = True
        else:
            stats[region]["fallback_used"] = False
    return {"sigma": {k: float(v) for k, v in sigma.items()}, "region_stats": stats}


def build_region_sigma_map(clean_hu: np.ndarray, masks: Dict[str, np.ndarray], sigma: Dict[str, float]) -> np.ndarray:
    sigma_map = np.zeros_like(clean_hu, dtype=np.float32)
    sigma_map[masks["internal_air"]] = float(sigma["internal_air"])
    sigma_map[masks["lung"]] = float(sigma["lung"])
    sigma_map[masks["soft"]] = float(sigma["soft"])
    sigma_map[masks["bone"]] = float(sigma["bone"])
    sigma_map[masks["outside"]] = 0.0
    sigma_map = gaussian_filter(sigma_map, sigma=SIGMA_MAP_SMOOTH_ZYX).astype(np.float32)
    sigma_map[masks["outside"]] = 0.0
    return sigma_map


def get_effective_global_sigma_gain(body_part: Optional[str] = None) -> float:
    body_gain = BODY_PART_PROJ_GLOBAL_SIGMA_GAIN.get(str(body_part or "unknown"), 1.0)
    return float(PROJ_GLOBAL_SIGMA_GAIN) * float(body_gain)


def get_effective_region_sigma_gain(body_part: Optional[str] = None) -> Dict[str, float]:
    gains = {k: float(v) for k, v in REGION_SIGMA_GAIN.items()}
    body_specific = BODY_PART_REGION_SIGMA_GAIN.get(str(body_part or "unknown"), {})
    if isinstance(body_specific, dict):
        for region, gain in body_specific.items():
            gains[str(region)] = float(gain)
    return gains


def apply_region_sigma_gain(sigma_map: np.ndarray, masks: Dict[str, np.ndarray], body_part: Optional[str] = None) -> np.ndarray:
    if not ENABLE_REGION_SIGMA_GAIN:
        return sigma_map.astype(np.float32)
    out = np.asarray(sigma_map, dtype=np.float32).copy()
    for region, gain in get_effective_region_sigma_gain(body_part).items():
        if region in masks:
            out[masks[region]] *= float(gain)
    if "outside" in masks:
        out[masks["outside"]] = 0.0
    return out.astype(np.float32)


def build_local_sigma_map_from_residual(residual_hp: np.ndarray, body_mask: np.ndarray) -> np.ndarray:
    mask_f = body_mask.astype(np.float32)
    mean = mask_aware_gaussian(residual_hp, body_mask, LOCAL_SIGMA_SMOOTH_ZYX)
    resid0 = (residual_hp - mean) * mask_f
    local_var = mask_aware_gaussian(resid0 * resid0, body_mask, LOCAL_SIGMA_SMOOTH_ZYX)
    local_sigma = np.sqrt(np.maximum(local_var, 0.0)).astype(np.float32)
    vals = local_sigma[body_mask > 0]
    if vals.size > 1000:
        hi = float(np.percentile(vals, 99.5))
        local_sigma = np.clip(local_sigma, 0.0, max(hi, 1.0)).astype(np.float32)
    local_sigma[~body_mask] = 0.0
    return local_sigma


def make_hann_window_3d(shape: Tuple[int, int, int]) -> np.ndarray:
    wz = np.hanning(shape[0]).astype(np.float32)
    wy = np.hanning(shape[1]).astype(np.float32)
    wx = np.hanning(shape[2]).astype(np.float32)
    win = wz[:, None, None] * wy[None, :, None] * wx[None, None, :]
    return np.maximum(win, 1e-4).astype(np.float32)


def iter_patch_starts(shape: Tuple[int, int, int], patch: Tuple[int, int, int], stride: Tuple[int, int, int]):
    starts_per_dim = []
    for n, p, s in zip(shape, patch, stride):
        if n <= p:
            starts = [0]
        else:
            starts = list(range(0, n - p + 1, s))
            if starts[-1] != n - p:
                starts.append(n - p)
        starts_per_dim.append(starts)
    for z in starts_per_dim[0]:
        for y in starts_per_dim[1]:
            for x in starts_per_dim[2]:
                yield z, y, x


def estimate_3d_nps_filter_from_residual(
    residual_hp: np.ndarray,
    body_mask: np.ndarray,
    low_gradient_mask: np.ndarray,
    out_dir: str,
    seed: int = BASE_SEED,
) -> Dict[str, Any]:
    """Estimate the 3D NPS filter from windowed high-pass residual patches."""
    rng = np.random.default_rng(seed)
    shape = residual_hp.shape
    patch = tuple(int(v) for v in NPS_PATCH_SIZE_ZYX)
    stride = tuple(int(v) for v in NPS_PATCH_STRIDE_ZYX)
    if any(shape[i] < patch[i] for i in range(3)):
        raise RuntimeError(f"Image shape {shape} is smaller than the NPS patch {patch}")

    candidates = list(iter_patch_starts(shape, patch, stride))
    rng.shuffle(candidates)
    win = make_hann_window_3d(patch)
    power_sum = None
    used = []

    for z, y, x in candidates:
        if len(used) >= NPS_MAX_PATCHES:
            break
        slc = (slice(z, z + patch[0]), slice(y, y + patch[1]), slice(x, x + patch[2]))
        bm = body_mask[slc]
        lg = low_gradient_mask[slc]
        body_frac = float(np.mean(bm))
        lowgrad_frac = float(np.mean(lg))
        if body_frac < NPS_MIN_BODY_FRACTION or lowgrad_frac < NPS_MIN_LOWGRAD_FRACTION:
            continue
        p = residual_hp[slc].astype(np.float32)
        valid = bm & lg
        if int(valid.sum()) < 100:
            continue
        p = p - float(np.mean(p[valid]))
        p = p * win
        F = np.fft.fftn(p)
        P = (np.abs(F) ** 2).astype(np.float64)
        if power_sum is None:
            power_sum = P
        else:
            power_sum += P
        used.append((z, y, x, body_frac, lowgrad_frac))

    if power_sum is None or len(used) < NPS_MIN_PATCHES:
        raise RuntimeError(f"Too few usable NPS patches: {len(used)} < {NPS_MIN_PATCHES}")

    nps = (power_sum / float(len(used))).astype(np.float32)
    nps = gaussian_filter(nps, sigma=NPS_FILTER_SMOOTH_SIGMA).astype(np.float32)
    nps = np.maximum(nps, NPS_EPS)
    H = np.sqrt(nps).astype(np.float32)
    H /= float(np.sqrt(np.mean(H * H)) + 1e-8)

    if SAVE_NPS_FILTER_NPY:
        ensure_dir(out_dir)
        np.save(os.path.join(out_dir, "nps3d_filter_H.npy"), H.astype(np.float32))
        np.save(os.path.join(out_dir, "nps3d_power.npy"), nps.astype(np.float32))

    return {
        "filter": H.astype(np.float32),
        "nps": nps.astype(np.float32),
        "used_patches": used,
        "summary": {
            "source": "residual_highpass_3d_nps",
            "patch_size_zyx": list(patch),
            "stride_zyx": list(stride),
            "n_used_patches": int(len(used)),
            "filter_stats": array_stats(H),
            "nps_stats": array_stats(nps),
        },
    }


def generate_nps_shaped_noise_patchwise(
    shape: Tuple[int, int, int],
    body_mask: np.ndarray,
    H: np.ndarray,
    seed: int,
) -> np.ndarray:
    """Generate spatially correlated noise by overlap-adding filtered patches."""
    rng = np.random.default_rng(seed)
    patch = tuple(int(v) for v in NOISE_PATCH_SIZE_ZYX)
    stride = tuple(int(v) for v in NOISE_PATCH_STRIDE_ZYX)
    if tuple(H.shape) != patch:
        raise ValueError(f"H shape {H.shape} must match the noise patch {patch}")
    out = np.zeros(shape, dtype=np.float32)
    wsum = np.zeros(shape, dtype=np.float32)
    win = make_hann_window_3d(patch)

    for z, y, x in iter_patch_starts(shape, patch, stride):
        eps = rng.normal(0.0, 1.0, size=patch).astype(np.float32)
        F = np.fft.fftn(eps)
        p = np.fft.ifftn(F * H).real.astype(np.float32)
        p = p - float(np.mean(p))
        p_std = float(np.std(p))
        if p_std > 1e-8:
            p = p / p_std
        slc = (slice(z, z + patch[0]), slice(y, y + patch[1]), slice(x, x + patch[2]))
        out[slc] += p * win
        wsum[slc] += win

    noise = out / np.maximum(wsum, 1e-6)
    vals = noise[body_mask > 0]
    vals = vals[np.isfinite(vals)]
    if vals.size < 100:
        raise RuntimeError("Too few body voxels to normalize NPS-shaped noise.")
    noise = (noise - float(np.mean(vals))) / (float(np.std(vals)) + 1e-8)
    noise[~body_mask] = 0.0
    return noise.astype(np.float32)


def generate_fallback_correlated_noise(shape: Tuple[int, int, int], body_mask: np.ndarray, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    randn_fine = rng.normal(0.0, 1.0, size=shape).astype(np.float32)
    randn_coarse = rng.normal(0.0, 1.0, size=shape).astype(np.float32)
    fine_noise = gaussian_filter(randn_fine, sigma=FALLBACK_NOISE_FINE_SIGMA_ZYX).astype(np.float32)
    coarse_noise = gaussian_filter(randn_coarse, sigma=FALLBACK_NOISE_COARSE_SIGMA_ZYX).astype(np.float32)
    noise = (FALLBACK_NOISE_FINE_WEIGHT * fine_noise + FALLBACK_NOISE_COARSE_WEIGHT * coarse_noise).astype(np.float32)
    vals = noise[body_mask > 0]
    vals = vals[np.isfinite(vals)]
    if vals.size < 100:
        raise RuntimeError("Too few body voxels to normalize fallback noise.")
    noise = (noise - float(np.mean(vals))) / (float(np.std(vals)) + 1e-8)
    noise[~body_mask] = 0.0
    return noise.astype(np.float32)


def _first_finite_scalar(val: Any) -> Optional[float]:
    """Return the first finite scalar from a metadata value."""
    if val is None:
        return None
    try:
        arr = np.asarray(val, dtype=np.float64).ravel()
        arr = arr[np.isfinite(arr)]
        if arr.size > 0:
            return float(arr[0])
    except Exception:
        pass
    try:
        return float(val)
    except Exception:
        return None


def _get_from_dict_or_nested(d: Dict[str, Any], keys: Sequence[str]) -> Optional[Any]:
    """Look up keys in a metadata record or its nested dictionaries."""
    if not isinstance(d, dict):
        return None
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    for parent in ["geometry", "scanner", "dicom", "params", "meta"]:
        child = d.get(parent)
        if isinstance(child, dict):
            for k in keys:
                if k in child and child[k] is not None:
                    return child[k]
    return None


def _extract_first(meta: Any, keys: Sequence[str], default: Optional[float] = None) -> Optional[Any]:
    """Read a scalar geometry field from shared or per-view metadata."""
    if isinstance(meta, list):
        for item in meta:
            val = _get_from_dict_or_nested(item, keys)
            out = _first_finite_scalar(val)
            if out is not None:
                return out
        return default

    if isinstance(meta, dict):
        val = _get_from_dict_or_nested(meta, keys)
        out = _first_finite_scalar(val)
        if out is not None:
            return out

    return default


def _extract_meta_array(meta: Any, keys: Sequence[str], n_views: int, default: Optional[float] = None) -> np.ndarray:
    """Read one value per projection view from shared or per-view metadata."""
    if isinstance(meta, list):
        vals = []
        ok = True
        n_take = min(n_views, len(meta))
        for i in range(n_take):
            val = _get_from_dict_or_nested(meta[i], keys)
            out = _first_finite_scalar(val)
            if out is None:
                ok = False
                break
            vals.append(out)
        if ok and len(vals) > 0:
            arr = np.asarray(vals, dtype=np.float64)
            if arr.size < n_views:
                # Extend truncated metadata with the last valid view.
                pad = np.full(n_views - arr.size, arr[-1], dtype=np.float64)
                arr = np.concatenate([arr, pad], axis=0)
            return arr[:n_views].astype(np.float64)
        if default is not None:
            return np.full(n_views, float(default), dtype=np.float64)
        raise KeyError(f"Per-view field missing from the metadata list: {keys}")

    if isinstance(meta, dict):
        val = _get_from_dict_or_nested(meta, keys)
        if val is not None:
            try:
                arr = np.asarray(val, dtype=np.float64)
                if arr.ndim == 0:
                    return np.full(n_views, float(arr), dtype=np.float64)
                arr = arr.ravel()
                if arr.size == n_views:
                    return arr.astype(np.float64)
                if arr.size > n_views:
                    return arr[:n_views].astype(np.float64)
                if arr.size > 0 and default is not None:
                    pad = np.full(n_views - arr.size, float(default), dtype=np.float64)
                    return np.concatenate([arr, pad], axis=0).astype(np.float64)
            except Exception:
                pass

        for view_key in ["views", "view_meta", "frames", "projections_meta"]:
            if view_key in meta and isinstance(meta[view_key], list) and len(meta[view_key]) > 0:
                vals = []
                ok = True
                n_take = min(n_views, len(meta[view_key]))
                for i in range(n_take):
                    val = _get_from_dict_or_nested(meta[view_key][i], keys)
                    out = _first_finite_scalar(val)
                    if out is None:
                        ok = False
                        break
                    vals.append(out)
                if ok and vals:
                    arr = np.asarray(vals, dtype=np.float64)
                    if arr.size < n_views:
                        pad = np.full(n_views - arr.size, arr[-1], dtype=np.float64)
                        arr = np.concatenate([arr, pad], axis=0)
                    return arr[:n_views].astype(np.float64)

    if default is not None:
        return np.full(n_views, float(default), dtype=np.float64)
    raise KeyError(f"Array field missing from metadata: {keys}")

def find_projection_artifacts(case_dir: str) -> Dict[str, Optional[str]]:
    proj_path = first_existing(case_dir, PROJECTIONS_REL_CANDIDATES)
    meta_path = first_existing(case_dir, META_REL_CANDIDATES)
    if proj_path is None:
        found = list(Path(case_dir).rglob("projections.npy"))
        if found:
            proj_path = str(found[0])
    if meta_path is None:
        found = list(Path(case_dir).rglob("meta.json"))
        if found:
            meta_path = str(found[0])

    step23_dir = None
    for rel in STEP23_DIR_CANDIDATES:
        p = os.path.join(case_dir, rel)
        if os.path.isdir(p):
            step23_dir = p
            break
    if step23_dir is None:
        found = [p for p in Path(case_dir).rglob("step23_out") if p.is_dir()]
        if found:
            step23_dir = str(found[0])

    n0a_path = i0_col_path = aec_path = None
    if step23_dir:
        p = os.path.join(step23_dir, "N0A_from_PS.npy")
        if os.path.exists(p): n0a_path = p
        p = os.path.join(step23_dir, "I0_col.npy")
        if os.path.exists(p): i0_col_path = p
        p = os.path.join(step23_dir, "aec_scale.npy")
        if os.path.exists(p): aec_path = p
    else:
        found = list(Path(case_dir).rglob("N0A_from_PS.npy"))
        if found: n0a_path = str(found[0])
        found = list(Path(case_dir).rglob("I0_col.npy"))
        if found: i0_col_path = str(found[0])
        found = list(Path(case_dir).rglob("aec_scale.npy"))
        if found: aec_path = str(found[0])

    return {
        "projections": proj_path,
        "meta": meta_path,
        "step23_dir": step23_dir,
        "N0A_from_PS": n0a_path,
        "I0_col": i0_col_path,
        "aec_scale": aec_path,
    }


def load_projection_data_and_n0a(case_dir: str) -> Dict[str, Any]:
    paths = find_projection_artifacts(case_dir)
    if paths["projections"] is None or paths["meta"] is None:
        raise FileNotFoundError(f"Could not find projections.npy or meta.json: {paths}")
    print(f"[PROJ] projections: {paths['projections']}")
    print(f"[PROJ] meta: {paths['meta']}")
    proj = np.load(paths["projections"], mmap_mode="r")
    if proj.ndim != 3:
        raise ValueError(f"Expected projections.npy in (views, nv, nu) order, got shape {proj.shape}")
    n_views, nv, nu = proj.shape
    meta = load_json(paths["meta"])

    n0a = None
    n0a_source = None
    if paths["N0A_from_PS"] is not None:
        n0a_arr = np.load(paths["N0A_from_PS"], mmap_mode="r")
        n0a = np.asarray(n0a_arr, dtype=np.float32)
        n0a_source = paths["N0A_from_PS"]
    elif paths["I0_col"] is not None and paths["aec_scale"] is not None:
        i0_col = np.asarray(np.load(paths["I0_col"], mmap_mode="r"), dtype=np.float32).ravel()
        aec = np.asarray(np.load(paths["aec_scale"], mmap_mode="r"), dtype=np.float32).ravel()
        if i0_col.size != nu:
            raise ValueError(f"I0_col size {i0_col.size} != nu {nu}")
        if aec.size < n_views:
            raise ValueError(f"aec_scale size {aec.size} < views {n_views}")
        n0a = aec[:n_views, None] * i0_col[None, :]
        n0a_source = f"{paths['I0_col']} + {paths['aec_scale']}"
    else:
        raise FileNotFoundError("Supply N0A_from_PS.npy or both I0_col.npy and aec_scale.npy.")

    return {
        "proj": proj,
        "n0a": n0a,
        "meta": meta,
        "paths": paths,
        "n0a_source": n0a_source,
        "shape": (int(n_views), int(nv), int(nu)),
    }


def get_n0a_view(n0a: np.ndarray, j: int, nv: int, nu: int) -> np.ndarray:
    """Return the incident quanta map for view j in detector row-column order."""
    if n0a.ndim == 3:
        arr = np.asarray(n0a[j], dtype=np.float32)
        if arr.shape != (nv, nu):
            raise ValueError(f"N0A[j] shape {arr.shape} != {(nv,nu)}")
        return arr
    if n0a.ndim == 2:
        if n0a.shape[1] == nu:
            return np.broadcast_to(np.asarray(n0a[j], dtype=np.float32)[None, :], (nv, nu))
        if n0a.shape[0] == nv and n0a.shape[1] == nu:
            return np.asarray(n0a, dtype=np.float32)
    if n0a.ndim == 1 and n0a.size == nu:
        return np.broadcast_to(np.asarray(n0a, dtype=np.float32)[None, :], (nv, nu))
    raise ValueError(f"Unsupported N0A shape: {n0a.shape}")


def compute_varadd_projection_view(P_view: np.ndarray, N0A_view: np.ndarray, dose: float) -> np.ndarray:
    P = np.asarray(P_view, dtype=np.float32)
    P = np.clip(P, PROJ_LOG_CLIP_MIN, PROJ_LOG_CLIP_MAX)
    N0A = np.asarray(N0A_view, dtype=np.float32)
    I_full = np.maximum(N0A * np.exp(-P), PROJ_MIN_COUNTS)
    I_dose = np.maximum(float(dose) * I_full, PROJ_MIN_COUNTS)
    ne2 = float(ELECTRONIC_NOISE_NE) ** 2
    var_full = (I_full + ne2) / np.maximum(I_full * I_full, 1e-6)
    var_d = (I_dose + ne2) / np.maximum(I_dose * I_dose, 1e-6)
    var_add = np.maximum(var_d - var_full, 0.0).astype(np.float32)
    return var_add


def get_image_lowres_coords(ref_img: sitk.Image, full_shape: Tuple[int, int, int]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Tuple[int, int, int]]:
    nz, ny, nx = full_shape
    z_idx = np.arange(0, nz, int(PROJ_DOWNSAMPLE_Z), dtype=np.int32)
    y_idx = np.arange(0, ny, int(PROJ_DOWNSAMPLE_YX), dtype=np.int32)
    x_idx = np.arange(0, nx, int(PROJ_DOWNSAMPLE_YX), dtype=np.int32)
    if z_idx[-1] != nz - 1: z_idx = np.r_[z_idx, nz - 1]
    if y_idx[-1] != ny - 1: y_idx = np.r_[y_idx, ny - 1]
    if x_idx[-1] != nx - 1: x_idx = np.r_[x_idx, nx - 1]

    sx, sy, sz = ref_img.GetSpacing()
    ox, oy, oz = ref_img.GetOrigin()

    if PROJ_CENTERED_XY:
        xs = (x_idx.astype(np.float64) - (nx - 1) / 2.0) * float(sx)
        ys = (y_idx.astype(np.float64) - (ny - 1) / 2.0) * float(sy)
    else:
        xs = ox + x_idx.astype(np.float64) * float(sx)
        ys = oy + y_idx.astype(np.float64) * float(sy)
    zs_physical = oz + z_idx.astype(np.float64) * float(sz)
    return z_idx, y_idx, x_idx, (len(z_idx), len(y_idx), len(x_idx)), xs, ys, zs_physical


def select_projection_views(n_views: int) -> np.ndarray:
    stride = max(1, int(PROJ_VIEW_STRIDE_SIGMA))
    idx = np.arange(0, n_views, stride, dtype=np.int32)
    max_views = int(PROJ_MAX_SELECTED_VIEWS) if PROJ_MAX_SELECTED_VIEWS else 0
    if max_views > 0 and idx.size > max_views:
        idx = np.linspace(0, n_views - 1, max_views).round().astype(np.int32)
        idx = np.unique(idx)
    if PROJ_REVERSE_ANGLES:
        idx = idx[::-1].copy()
    return idx


def compute_projection_variance_proxy_map_lowres(
    proj_bundle: Dict[str, Any],
    ref_img: sitk.Image,
    body_mask: np.ndarray,
    dose: float,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """Backproject a variance proxy on a low-resolution fan-beam grid.

    The proxy is calibrated against residuals at the reference dose.
    """
    proj = proj_bundle["proj"]
    n0a = proj_bundle["n0a"]
    meta = proj_bundle["meta"]
    n_views, nv, nu = proj_bundle["shape"]

    dsd = float(_extract_first(meta, ["dsd", "DSD", "DistanceSourceToDetector"], 1085.6))
    dso = float(_extract_first(meta, ["dso_std", "dso", "DSO", "DistanceSourceToPatient"], 595.0))
    du = float(_extract_first(meta, ["du", "det_col_spacing", "DetectorElementTransverseSpacing"], 1.285))
    dv = float(_extract_first(meta, ["dv", "det_row_spacing", "DetectorElementAxialSpacing"], 1.285))
    det_c_col = float(_extract_first(meta, ["det_central_col", "det_center_col", "det_central_element_col"], (nu - 1) / 2.0))
    det_c_row = float(_extract_first(meta, ["det_central_row", "det_center_row", "det_central_element_row"], (nv - 1) / 2.0))

    phi = _extract_meta_array(meta, ["phi0", "angle", "angles", "view_angle", "view_angles"], n_views, default=None)
    z0 = _extract_meta_array(meta, ["z0", "z", "source_z", "table_z"], n_views, default=0.0)
    phi = phi.astype(np.float64) + math.radians(float(PROJ_ANGLE_OFFSET_DEG))

    view_idx = select_projection_views(n_views)
    z_idx, y_idx, x_idx, low_shape, xs, ys, zs_physical = get_image_lowres_coords(ref_img, body_mask.shape)
    nzl, nyl, nxl = low_shape
    X, Y = np.meshgrid(xs, ys, indexing="xy")  # (nyl,nxl)

    if PROJ_CENTER_Z_TO_MEDIAN_Z0:
        # Align scanner and image z coordinates by their respective centers.
        sz = float(ref_img.GetSpacing()[2])
        zs = (z_idx.astype(np.float64) - (body_mask.shape[0] - 1) / 2.0) * sz + float(np.median(z0))
    else:
        zs = zs_physical

    acc = np.zeros((nzl, nyl, nxl), dtype=np.float64)
    wacc = np.zeros((nzl, nyl, nxl), dtype=np.float64)

    print(f"[PROJ] dose={dose:.6f}, proxy lowres shape={low_shape}, selected views={view_idx.size}, nv={nv}, nu={nu}")

    for count, j in enumerate(view_idx):
        P_view = np.asarray(proj[int(j)], dtype=np.float32)
        N0A_view = get_n0a_view(n0a, int(j), nv, nu)
        var_add = compute_varadd_projection_view(P_view, N0A_view, dose)
        vals = var_add[np.isfinite(var_add)]
        if vals.size > 1000:
            clip_hi = float(np.percentile(vals, PROJ_VAR_CLIP_PERCENTILE))
            if np.isfinite(clip_hi) and clip_hi > 0:
                var_add = np.minimum(var_add, clip_hi).astype(np.float32)

        theta = float(phi[int(j)])
        c, s = math.cos(theta), math.sin(theta)
        p_r = X * c + Y * s
        p_u = -X * s + Y * c
        if PROJ_FLIP_U:
            p_u = -p_u
        denom = np.maximum(dso - p_r, 1e-3)
        lam = dsd / denom
        col_map = det_c_col + (lam * p_u) / du
        # Use a bounded inverse-square geometric weight.
        geom_w = (dsd / np.maximum(denom, 1.0)) ** 2
        geom_w = np.clip(geom_w, 0.1, 10.0)

        for iz, z_mm in enumerate(zs):
            if PROJ_USE_ROW_DIMENSION:
                v_off = lam * (float(z_mm) - float(z0[int(j)]))
                if PROJ_FLIP_V:
                    v_off = -v_off
                row_map = det_c_row + v_off / dv
                coords = np.vstack([row_map.ravel(), col_map.ravel()])
                sampled = map_coordinates(var_add, coords, order=1, mode="constant", cval=np.nan).reshape(nyl, nxl)
            else:
                # In column-only mode, average the variance over detector rows.
                var_col = np.nanmean(var_add, axis=0)
                sampled = np.interp(col_map.ravel(), np.arange(nu), var_col, left=np.nan, right=np.nan).reshape(nyl, nxl)

            valid = np.isfinite(sampled) & (sampled >= 0)
            if not np.any(valid):
                continue
            ww = geom_w * valid.astype(np.float64)
            acc[iz] += np.nan_to_num(sampled, nan=0.0).astype(np.float64) * ww
            wacc[iz] += ww

        if (count + 1) % 50 == 0 or (count + 1) == view_idx.size:
            print(f"[PROJ]   processed views {count+1}/{view_idx.size}")

    mean_var = acc / np.maximum(wacc, 1e-8)
    valid_slice_views = np.sum(wacc > 0, axis=(1, 2))
    mean_var[~np.isfinite(mean_var)] = 0.0
    proxy = np.sqrt(np.maximum(mean_var, 0.0)).astype(np.float32)
    proxy = gaussian_filter(proxy, sigma=PROJ_PROXY_SMOOTH_LOWRES_SIGMA).astype(np.float32)

    body_lr = body_mask[np.ix_(z_idx, y_idx, x_idx)]
    proxy[~body_lr] = 0.0
    if np.any(body_lr):
        vals = proxy[body_lr]
        vals = vals[np.isfinite(vals) & (vals > 0)]
        if vals.size > 100:
            hi = float(np.percentile(vals, 99.5))
            proxy = np.clip(proxy, 0.0, max(hi, 1e-6)).astype(np.float32)

    summary = {
        "mode": "fanbeam_proxy",
        "dose": float(dose),
        "selected_views": int(view_idx.size),
        "view_stride": int(PROJ_VIEW_STRIDE_SIGMA),
        "lowres_shape_zyx": list(proxy.shape),
        "downsample_z": int(PROJ_DOWNSAMPLE_Z),
        "downsample_yx": int(PROJ_DOWNSAMPLE_YX),
        "geometry": {"dsd": dsd, "dso": dso, "du": du, "dv": dv, "det_c_col": det_c_col, "det_c_row": det_c_row},
        "proxy_stats_lowres_body": array_stats(proxy, body_lr),
        "wacc_stats": array_stats(wacc),
        "n_invalid_or_low_coverage_slices": int(np.sum(valid_slice_views < PROJ_VALID_MIN_VIEWS_PER_SLICE)),
    }
    return proxy, summary


def upsample_lowres_to_full(lowres: np.ndarray, full_shape: Tuple[int, int, int]) -> np.ndarray:
    factors = [full_shape[i] / lowres.shape[i] for i in range(3)]
    out = zoom(lowres, zoom=factors, order=1)
    # Zoom may round to a slightly different size; crop or edge-pad to match.
    out2 = np.zeros(full_shape, dtype=np.float32)
    z = min(full_shape[0], out.shape[0])
    y = min(full_shape[1], out.shape[1])
    x = min(full_shape[2], out.shape[2])
    out2[:z, :y, :x] = out[:z, :y, :x]
    if z < full_shape[0]: out2[z:, :y, :x] = out2[z-1:z, :y, :x]
    if y < full_shape[1]: out2[:, y:, :x] = out2[:, y-1:y, :x]
    if x < full_shape[2]: out2[:, :, x:] = out2[:, :, x-1:x]
    return out2.astype(np.float32)


def compute_scalar_projection_scale(proj_bundle: Dict[str, Any], dose: float, reference_dose: float) -> float:
    """Estimate a global dose scale from projection statistics alone."""
    proj = proj_bundle["proj"]
    n0a = proj_bundle["n0a"]
    n_views, nv, nu = proj_bundle["shape"]
    idx = select_projection_views(n_views)
    def median_var_for_d(d: float) -> float:
        vals_all = []
        for j in idx[:min(idx.size, 256)]:
            P_view = np.asarray(proj[int(j)], dtype=np.float32)
            N0A_view = get_n0a_view(n0a, int(j), nv, nu)
            var_add = compute_varadd_projection_view(P_view, N0A_view, d)
            vals = var_add[np.isfinite(var_add) & (var_add > 0)]
            if vals.size > 1000:
                vals_all.append(float(np.median(vals)))
        if not vals_all:
            return 0.0
        return float(np.median(vals_all))
    v_d = median_var_for_d(dose)
    v_ref = median_var_for_d(reference_dose)
    if v_d <= 0 or v_ref <= 0:
        return compute_dose_scale(dose, reference_dose)
    return float(math.sqrt(v_d / v_ref))


def build_projection_informed_sigma_maps(
    case_dir: str,
    ref_img: sitk.Image,
    body_mask: np.ndarray,
    sigma_ref_residual: np.ndarray,
    reference_dose: float,
    output_dir: str,
    global_sigma_gain: Optional[float] = None,
) -> Tuple[Dict[str, np.ndarray], Dict[str, Any]]:
    """Build additive noise amplitude maps for the requested doses."""
    if not ENABLE_PROJECTION_INFORMED_SIGMA:
        return {}, {"enabled": False, "reason": "disabled"}
    effective_global_gain = float(PROJ_GLOBAL_SIGMA_GAIN if global_sigma_gain is None else global_sigma_gain)
    try:
        proj_bundle = load_projection_data_and_n0a(case_dir)
    except Exception as e:
        return {}, {"enabled": True, "success": False, "reason": f"load_projection_failed: {e}"}

    sigma_maps: Dict[str, np.ndarray] = {}
    summaries: Dict[str, Any] = {
        "enabled": True,
        "success": False,
        "mode": PROJECTION_SIGMA_MODE,
        "projection_paths": proj_bundle.get("paths"),
        "n0a_source": proj_bundle.get("n0a_source"),
        "projection_shape": list(proj_bundle.get("shape")),
        "reference_dose": float(reference_dose),
        "dose_summaries": {},
    }

    body_vals_ref = sigma_ref_residual[body_mask > 0]
    body_vals_ref = body_vals_ref[np.isfinite(body_vals_ref) & (body_vals_ref > 0)]
    if body_vals_ref.size < 100:
        return {}, {**summaries, "reason": "residual sigma map body values too few"}
    ref_sigma_med = float(np.median(body_vals_ref))

    try:
        if PROJECTION_SIGMA_MODE == "scalar_projection_scale":
            for dose in DOSE_LIST:
                if abs(float(dose) - 1.0) < 1e-8:
                    continue
                raw_scale = compute_scalar_projection_scale(proj_bundle, float(dose), reference_dose)
                target_scale = compute_dose_scale(float(dose), reference_dose)
                scale = target_scale if PROJ_ENFORCE_ANALYTIC_DOSE_RATIO else raw_scale
                sigma_maps[dose_to_tag(dose)] = (sigma_ref_residual * scale).astype(np.float32)
                summaries["dose_summaries"][dose_to_tag(dose)] = {
                    "dose": float(dose),
                    "raw_scalar_projection_scale": float(raw_scale),
                    "target_analytic_scale": float(target_scale),
                    "used_scale": float(scale),
                    "dose_ratio_policy": "analytic_global_ratio" if PROJ_ENFORCE_ANALYTIC_DOSE_RATIO else "projection_scalar_ratio",
                }
            summaries["success"] = True
            return sigma_maps, summaries

        # Calibrate the reference-dose proxy against the residual amplitude.
        ref_proxy_lr, ref_summary = compute_projection_variance_proxy_map_lowres(proj_bundle, ref_img, body_mask, float(reference_dose))
        ref_proxy_full = upsample_lowres_to_full(ref_proxy_lr, body_mask.shape)
        ref_proxy_full = gaussian_filter(ref_proxy_full, sigma=PROJ_PROXY_FINAL_SMOOTH_ZYX).astype(np.float32)
        ref_proxy_full[~body_mask] = 0.0
        proxy_ref_vals = ref_proxy_full[body_mask > 0]
        proxy_ref_vals = proxy_ref_vals[np.isfinite(proxy_ref_vals) & (proxy_ref_vals > 0)]
        if proxy_ref_vals.size < 100:
            raise RuntimeError("Too few valid voxels in the reference projection proxy.")
        p_lo, p_hi = np.percentile(proxy_ref_vals, PROJ_NORMALIZATION_PERCENTILES)
        valid_norm = body_mask & np.isfinite(ref_proxy_full) & (ref_proxy_full >= p_lo) & (ref_proxy_full <= p_hi) & (ref_proxy_full > 0)
        if int(valid_norm.sum()) < 1000:
            valid_norm = body_mask & (ref_proxy_full > 0)
        scale_to_hu = float(np.median(sigma_ref_residual[valid_norm]) / (np.median(ref_proxy_full[valid_norm]) + 1e-8))
        summaries["reference_proxy_summary"] = ref_summary
        summaries["scale_to_hu"] = scale_to_hu
        summaries["ref_sigma_median_body"] = ref_sigma_med
        summaries["dose_ratio_policy"] = "projection_spatial_pattern_plus_analytic_global_ratio" if PROJ_ENFORCE_ANALYTIC_DOSE_RATIO else "raw_projection_proxy_ratio"
        summaries["global_sigma_gain"] = float(effective_global_gain)
        summaries["electronic_noise_ne"] = float(ELECTRONIC_NOISE_NE)

        for dose in DOSE_LIST:
            dose = float(dose)
            if abs(dose - 1.0) < 1e-8:
                continue
            tag = dose_to_tag(dose)
            if abs(dose - reference_dose) < 1e-8:
                proxy_lr = ref_proxy_lr
                d_summary = dict(ref_summary)
            else:
                proxy_lr, d_summary = compute_projection_variance_proxy_map_lowres(proj_bundle, ref_img, body_mask, dose)
            proxy_full = upsample_lowres_to_full(proxy_lr, body_mask.shape)
            proxy_full = gaussian_filter(proxy_full, sigma=PROJ_PROXY_FINAL_SMOOTH_ZYX).astype(np.float32)
            proxy_full[~body_mask] = 0.0

            target_scale = compute_dose_scale(dose, reference_dose)
            raw_proxy_scale = float("nan")
            ratio_correction = 1.0
            if PROJ_ENFORCE_ANALYTIC_DOSE_RATIO:
                ratio_mask = valid_norm & np.isfinite(proxy_full) & (proxy_full > 0) & np.isfinite(ref_proxy_full) & (ref_proxy_full > 0)
                if int(ratio_mask.sum()) >= 1000:
                    raw_proxy_scale = float(np.median(proxy_full[ratio_mask]) / (np.median(ref_proxy_full[ratio_mask]) + 1e-8))
                    if np.isfinite(raw_proxy_scale) and raw_proxy_scale > 1e-8:
                        ratio_correction = float(target_scale / raw_proxy_scale)
                        proxy_full = (proxy_full * ratio_correction).astype(np.float32)

            sigma_map = (proxy_full * scale_to_hu * effective_global_gain).astype(np.float32)
            sigma_map[~body_mask] = 0.0
            vals = sigma_map[body_mask > 0]
            vals = vals[np.isfinite(vals) & (vals > 0)]
            if vals.size > 100:
                hi = float(np.percentile(vals, 99.5))
                sigma_map = np.clip(sigma_map, 0.0, max(hi, 1.0)).astype(np.float32)
            sigma_maps[tag] = sigma_map
            d_summary["target_analytic_scale_to_reference"] = float(target_scale)
            d_summary["raw_projection_proxy_scale_to_reference"] = raw_proxy_scale
            d_summary["projection_proxy_ratio_correction"] = float(ratio_correction)
            d_summary["dose_ratio_policy"] = summaries["dose_ratio_policy"]
            d_summary["global_sigma_gain"] = float(effective_global_gain)
            d_summary["sigma_map_stats_body_after_scaling"] = array_stats(sigma_map, body_mask)
            summaries["dose_summaries"][tag] = d_summary
            if SAVE_PROJECTION_SIGMA_MAPS:
                save_like_ref(sigma_map, ref_img, os.path.join(output_dir, "debug", f"sigma_map_projection_dose_{tag}.nii.gz"))

        summaries["success"] = True
        return sigma_maps, summaries
    except Exception as e:
        summaries["success"] = False
        summaries["reason"] = f"projection_sigma_failed: {e}"
        summaries["traceback"] = traceback.format_exc()
        return {}, summaries


def _imshow_with_window(ax, img2d, title: str, vmin: float, vmax: float, cmap: str = "gray"):
    ax.imshow(img2d, cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_title(title, fontsize=9)
    ax.axis("off")


def save_debug_png(clean_hu: np.ndarray, low_hu: Optional[np.ndarray], delta_hu: Optional[np.ndarray], body_mask: np.ndarray, sigma_map: np.ndarray, out_path: str, title: str) -> None:
    ensure_dir(os.path.dirname(out_path))
    nz, ny, nx = clean_hu.shape
    z, y, x = nz // 2, ny // 2, nx // 2
    fig, axes = plt.subplots(5, 3, figsize=(12, 16))
    _imshow_with_window(axes[0, 0], clean_hu[z], "clean axial", -1000, 500)
    _imshow_with_window(axes[0, 1], clean_hu[:, y, :], "clean coronal", -1000, 500)
    _imshow_with_window(axes[0, 2], clean_hu[:, :, x], "clean sagittal", -1000, 500)
    if low_hu is not None:
        _imshow_with_window(axes[1, 0], low_hu[z], "noisy axial", -1000, 500)
        _imshow_with_window(axes[1, 1], low_hu[:, y, :], "noisy coronal", -1000, 500)
        _imshow_with_window(axes[1, 2], low_hu[:, :, x], "noisy sagittal", -1000, 500)
    else:
        for j in range(3): axes[1, j].axis("off")
    if delta_hu is not None:
        _imshow_with_window(axes[2, 0], delta_hu[z], "delta axial", -100, 100, cmap="bwr")
        _imshow_with_window(axes[2, 1], delta_hu[:, y, :], "delta coronal", -100, 100, cmap="bwr")
        _imshow_with_window(axes[2, 2], delta_hu[:, :, x], "delta sagittal", -100, 100, cmap="bwr")
    else:
        for j in range(3): axes[2, j].axis("off")
    _imshow_with_window(axes[3, 0], body_mask[z].astype(np.float32), "body mask axial", 0, 1)
    _imshow_with_window(axes[3, 1], body_mask[:, y, :].astype(np.float32), "body mask coronal", 0, 1)
    _imshow_with_window(axes[3, 2], body_mask[:, :, x].astype(np.float32), "body mask sagittal", 0, 1)
    if np.any(body_mask):
        vmax_sigma = float(np.percentile(sigma_map[body_mask > 0], 99))
        vmax_sigma = max(vmax_sigma, 1.0)
    else:
        vmax_sigma = 50.0
    _imshow_with_window(axes[4, 0], sigma_map[z], "sigma axial", 0, vmax_sigma, cmap="magma")
    _imshow_with_window(axes[4, 1], sigma_map[:, y, :], "sigma coronal", 0, vmax_sigma, cmap="magma")
    _imshow_with_window(axes[4, 2], sigma_map[:, :, x], "sigma sagittal", 0, vmax_sigma, cmap="magma")
    fig.suptitle(title, fontsize=12)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()


def save_noise_hist(delta: np.ndarray, body_mask: np.ndarray, out_path: str, title: str) -> None:
    ensure_dir(os.path.dirname(out_path))
    vals = delta[body_mask > 0]
    vals = vals[np.isfinite(vals)]
    if vals.size == 0:
        return
    plt.figure(figsize=(7, 5))
    plt.hist(vals, bins=200, density=True, alpha=0.8)
    plt.xlim(-200, 200)
    plt.xlabel("delta HU")
    plt.ylabel("density")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()


def prepare_residual_calibration(
    case_dir: str,
    full_img: sitk.Image,
    full_hu: np.ndarray,
    masks: Dict[str, np.ndarray],
    low_gradient_mask: np.ndarray,
    body_part: str,
    output_dir: str,
    low_path_override: Optional[str] = None,
) -> Dict[str, Any]:
    low_path = low_path_override if low_path_override else find_lowdose_image(case_dir)
    reference_dose = get_reference_dose(body_part)
    if low_path is None or not os.path.exists(low_path):
        raise FileNotFoundError("The official low-dose reference is required for case-specific residual and NPS calibration.")

    print(f"[CALIB] official low-dose: {low_path}")
    low_img = sitk.ReadImage(low_path)
    low_img = resample_to_reference_if_needed(low_img, full_img, interpolator=sitk.sitkLinear)
    low_hu = sitk.GetArrayFromImage(low_img).astype(np.float32)

    residual, residual_hp = compute_highpass_residual(full_hu, low_hu, masks["body"])
    region_calib = calibrate_region_sigma_from_residual(residual_hp, masks, low_gradient_mask)
    region_sigma_map = build_region_sigma_map(full_hu, masks, region_calib["sigma"])
    local_sigma_map = build_local_sigma_map_from_residual(residual_hp, masks["body"])
    sigma_ref = (LOCAL_SIGMA_BLEND * local_sigma_map + (1.0 - LOCAL_SIGMA_BLEND) * region_sigma_map).astype(np.float32)
    sigma_ref[masks["outside"]] = 0.0
    sigma_ref = gaussian_filter(sigma_ref, sigma=SIGMA_MAP_SMOOTH_ZYX).astype(np.float32)
    sigma_ref[masks["outside"]] = 0.0

    try:
        nps_info = estimate_3d_nps_filter_from_residual(residual_hp, masks["body"], low_gradient_mask, os.path.join(output_dir, "debug"))
        nps_filter = nps_info["filter"]
        nps_success = True
        nps_summary = nps_info["summary"]
    except Exception as e:
        print(f"[WARN] NPS estimation failed; using correlated Gaussian noise: {e}")
        nps_filter = None
        nps_success = False
        nps_summary = {"source": "fallback_gaussian", "reason": str(e), "traceback": traceback.format_exc()}

    calib = {
        "source": "case_specific_official_lowdose_residual_calibration",
        "official_lowdose_path": low_path,
        "reference_dose": float(reference_dose),
        "body_part": body_part,
        "region_sigma": region_calib["sigma"],
        "region_stats": region_calib["region_stats"],
        "residual_stats_body": array_stats(residual, masks["body"]),
        "residual_hp_stats_body": array_stats(residual_hp, masks["body"]),
        "region_sigma_map_stats_body": array_stats(region_sigma_map, masks["body"]),
        "local_sigma_map_stats_body": array_stats(local_sigma_map, masks["body"]),
        "sigma_ref_stats_body": array_stats(sigma_ref, masks["body"]),
        "nps_filter_success": bool(nps_success),
        "nps_filter_summary": nps_summary,
    }
    save_json(calib, os.path.join(output_dir, "calibration_v22_residual.json"))

    if SAVE_SIGMA_MAP_NII_DEBUG:
        save_like_ref(region_sigma_map, full_img, os.path.join(output_dir, "debug", "sigma_map_region_refdose.nii.gz"))
        save_like_ref(local_sigma_map, full_img, os.path.join(output_dir, "debug", "sigma_map_local_refdose.nii.gz"))
        save_like_ref(sigma_ref, full_img, os.path.join(output_dir, "debug", "sigma_map_residual_refdose_blended.nii.gz"))
        save_like_ref(residual_hp, full_img, os.path.join(output_dir, "debug", "official_low_minus_full_residual_highpass.nii.gz"))

    if SAVE_DEBUG_PNG:
        save_debug_png(
            clean_hu=full_hu,
            low_hu=low_hu,
            delta_hu=residual_hp,
            body_mask=masks["body"],
            sigma_map=sigma_ref,
            out_path=os.path.join(output_dir, "debug", "residual_calibration_debug.png"),
            title=f"Residual calibration, ref_dose={reference_dose}",
        )
        save_noise_hist(residual_hp, masks["body"], os.path.join(output_dir, "debug", "residual_hp_hist.png"), "official low - full high-pass residual")

    return {
        "calibration": calib,
        "low_hu": low_hu,
        "residual": residual,
        "residual_hp": residual_hp,
        "sigma_ref": sigma_ref,
        "nps_filter": nps_filter,
    }


def prepare_global_paired_subset_calibration(
    full_img: sitk.Image,
    full_hu: np.ndarray,
    masks: Dict[str, np.ndarray],
    body_part: str,
    output_dir: str,
    global_calibration: Dict[str, Any],
) -> Dict[str, Any]:
    selected_calibration = global_calibration.get("by_body_part", {}).get(body_part, global_calibration)
    reference_dose = float(selected_calibration.get("reference_dose", get_reference_dose(body_part)))
    region_sigma = selected_calibration.get("region_sigma_median", {})
    if not region_sigma:
        raise RuntimeError("The pooled calibration is missing region_sigma_median; cannot simulate this unpaired case.")
    sigma = {
        "internal_air": float(region_sigma.get("internal_air", region_sigma.get("soft", 2.0))),
        "lung": float(region_sigma.get("lung", region_sigma.get("soft", 35.0))),
        "soft": float(region_sigma.get("soft", 25.0)),
        "bone": float(region_sigma.get("bone", 0.8 * float(region_sigma.get("soft", 25.0)))),
    }

    region_sigma_map = build_region_sigma_map(full_hu, masks, sigma)
    sigma_ref = region_sigma_map.astype(np.float32)
    sigma_ref[masks["outside"]] = 0.0

    nps_filter = None
    nps_filter_path = selected_calibration.get("nps_filter_path")
    if nps_filter_path and os.path.exists(nps_filter_path):
        nps_filter = np.load(nps_filter_path).astype(np.float32)

    calib = {
        "source": "global_paired_subset_residual_calibration",
        "official_lowdose_path": None,
        "reference_dose": float(reference_dose),
        "body_part": body_part,
        "region_sigma": sigma,
        "region_stats": {},
        "residual_stats_body": None,
        "residual_hp_stats_body": None,
        "region_sigma_map_stats_body": array_stats(region_sigma_map, masks["body"]),
        "local_sigma_map_stats_body": None,
        "sigma_ref_stats_body": array_stats(sigma_ref, masks["body"]),
        "nps_filter_success": bool(nps_filter is not None),
        "nps_filter_summary": {
            "source": "mean_nps_filter_from_paired_subset" if nps_filter is not None else "fallback_gaussian",
            "group_name": selected_calibration.get("group_name", "overall"),
            "n_calibration_cases": selected_calibration.get("n_cases_used"),
            "filter_path": nps_filter_path,
        },
        "selected_global_calibration_group": selected_calibration.get("group_name", "overall"),
        "global_calibration_summary": global_calibration,
    }
    save_json(calib, os.path.join(output_dir, "calibration_v22_residual.json"))

    if SAVE_SIGMA_MAP_NII_DEBUG:
        save_like_ref(region_sigma_map, full_img, os.path.join(output_dir, "debug", "sigma_map_global_region_refdose.nii.gz"))

    return {
        "calibration": calib,
        "low_hu": None,
        "residual": None,
        "residual_hp": None,
        "sigma_ref": sigma_ref,
        "nps_filter": nps_filter,
    }


def generate_multidose_v22(
    case_dir: str,
    output_dir: str,
    full_path: str,
    full_img: sitk.Image,
    full_hu: np.ndarray,
    masks: Dict[str, np.ndarray],
    sigma_ref: np.ndarray,
    nps_filter: Optional[np.ndarray],
    calibration: Dict[str, Any],
    case_id: Optional[str] = None,
) -> Dict[str, Any]:
    reference_dose = float(calibration["reference_dose"])
    output_case_id = case_id or Path(case_dir).name
    body_part = str(calibration.get("body_part", "unknown"))
    effective_global_gain = get_effective_global_sigma_gain(body_part)
    effective_region_gain = get_effective_region_sigma_gain(body_part)

    print("[PROJ] Building projection-informed additive noise maps...")
    projection_sigma_maps, projection_summary = build_projection_informed_sigma_maps(
        case_dir=case_dir,
        ref_img=full_img,
        body_mask=masks["body"],
        sigma_ref_residual=sigma_ref,
        reference_dose=reference_dose,
        output_dir=output_dir,
        global_sigma_gain=effective_global_gain,
    )
    save_json(projection_summary, os.path.join(output_dir, "projection_sigma_summary.json"))
    use_projection = bool(projection_sigma_maps) and bool(projection_summary.get("success", False))
    print(f"[PROJ] projection-informed sigma success={use_projection}")
    if not use_projection:
        print(f"[PROJ] Using residual-based noise scaling: {projection_summary.get('reason')}")

    per_dose_stats: Dict[str, Any] = {}
    dose_list = sorted([float(d) for d in DOSE_LIST], reverse=True)
    realization_dirs = [output_dir]
    if NUM_NOISE_REALIZATIONS > 1:
        realization_dirs = [os.path.join(output_dir, f"realization_{i:03d}") for i in range(NUM_NOISE_REALIZATIONS)]
        for rd in realization_dirs:
            ensure_dir(rd)

    for r_idx, rd in enumerate(realization_dirs):
        if any(abs(d - 1.0) < 1e-8 for d in dose_list):
            full_out_path = os.path.join(rd, generated_nii_filename(output_case_id, 1.0))
            save_like_ref(full_hu, full_img, full_out_path)
            print(f"  Copying the full-dose image: {full_out_path}")
            key = dose_to_tag(1.0) if NUM_NOISE_REALIZATIONS == 1 else f"r{r_idx:03d}_{dose_to_tag(1.0)}"
            per_dose_stats[key] = {
                "dose": 1.0,
                "dose_tag": dose_to_tag(1.0),
                "noise_added": False,
                "output_path": full_out_path,
                "clean_stats_body": array_stats(full_hu, masks["body"]),
                "low_stats_body": array_stats(full_hu, masks["body"]),
                "delta_stats_body": {"n": int(masks["body"].sum()), "min": 0.0, "max": 0.0, "mean": 0.0, "std": 0.0, "p1": 0.0, "p99": 0.0},
            }

        for dose in dose_list:
            if abs(dose - 1.0) < 1e-8:
                continue
            tag = dose_to_tag(dose)
            seed = BASE_SEED + 100000 * r_idx + int(round(dose * 1000000))
            if USE_SHARED_NOISE_ACROSS_DOSES:
                seed = BASE_SEED + 100000 * r_idx

            if nps_filter is not None:
                noise = generate_nps_shaped_noise_patchwise(full_hu.shape, masks["body"], nps_filter, seed=seed)
                texture_source = "residual_3d_nps_filter"
            else:
                noise = generate_fallback_correlated_noise(full_hu.shape, masks["body"], seed=seed)
                texture_source = "fallback_gaussian_correlated_noise"

            if use_projection and tag in projection_sigma_maps:
                sigma_add_map = projection_sigma_maps[tag].astype(np.float32)
                sigma_source = "projection_informed_dose_specific_sigma_map"
                dose_scale = None
            else:
                dose_scale = compute_dose_scale(dose, reference_dose)
                sigma_add_map = (sigma_ref * dose_scale).astype(np.float32)
                sigma_source = "residual_sigma_map_global_dose_scale_fallback"

            sigma_add_map = apply_region_sigma_gain(sigma_add_map, masks, body_part=body_part)
            sigma_add_map[masks["outside"]] = 0.0
            delta = (sigma_add_map * noise).astype(np.float32)
            delta[masks["outside"]] = 0.0
            low_hu_unclipped = (full_hu.astype(np.float32) + delta).astype(np.float32)
            if ENABLE_HU_CLIP:
                low_hu = np.clip(low_hu_unclipped, CLIP_HU_MIN, CLIP_HU_MAX).astype(np.float32)
            else:
                low_hu = low_hu_unclipped

            out_path = os.path.join(rd, generated_nii_filename(output_case_id, dose))
            save_like_ref(low_hu, full_img, out_path)

            if SAVE_NPY:
                np.save(os.path.join(rd, f"imgnoise_v22_dose_{tag}.npy"), low_hu.astype(np.float32))
            if SAVE_NOISE_MAP_NPY:
                np.save(os.path.join(rd, f"noise_unit_v22_dose_{tag}.npy"), noise.astype(np.float32))
            if SAVE_DELTA_MAP_NPY:
                np.save(os.path.join(rd, f"delta_v22_dose_{tag}.npy"), delta.astype(np.float32))

            key = tag if NUM_NOISE_REALIZATIONS == 1 else f"r{r_idx:03d}_{tag}"
            per_dose_stats[key] = {
                "dose": float(dose),
                "dose_tag": tag,
                "realization_index": int(r_idx),
                "noise_added": True,
                "output_path": out_path,
                "texture_source": texture_source,
                "sigma_source": sigma_source,
                "hu_clip_enabled": bool(ENABLE_HU_CLIP),
                "hu_clip_min": float(CLIP_HU_MIN),
                "hu_clip_max": float(CLIP_HU_MAX),
                "unclipped_low_stats_body": array_stats(low_hu_unclipped, masks["body"]),
                "dose_scale_if_fallback": None if dose_scale is None else float(dose_scale),
                "body_part": body_part,
                "effective_global_sigma_gain": float(effective_global_gain),
                "region_sigma_gain_enabled": bool(ENABLE_REGION_SIGMA_GAIN),
                "region_sigma_gain": effective_region_gain,
                "clean_stats_body": array_stats(full_hu, masks["body"]),
                "low_stats_body": array_stats(low_hu, masks["body"]),
                "delta_stats_body": array_stats(delta, masks["body"]),
                "delta_stats_lung": array_stats(delta, masks["lung"]),
                "delta_stats_soft": array_stats(delta, masks["soft"]),
                "delta_stats_bone": array_stats(delta, masks["bone"]),
                "sigma_add_map_stats_body": array_stats(sigma_add_map, masks["body"]),
                "noise_unit_stats_body": array_stats(noise, masks["body"]),
            }

            if SAVE_DEBUG_PNG:
                debug_dir = os.path.join(rd, "debug")
                save_debug_png(
                    clean_hu=full_hu,
                    low_hu=low_hu,
                    delta_hu=delta,
                    body_mask=masks["body"],
                    sigma_map=sigma_add_map,
                    out_path=os.path.join(debug_dir, f"dose_{tag}_clean_noisy_delta.png"),
                    title=f"V2.2 dose={dose:.6f}, sigma={sigma_source}, texture={texture_source}",
                )
                save_noise_hist(delta, masks["body"], os.path.join(debug_dir, f"dose_{tag}_delta_hist.png"), f"V2.2 delta histogram, dose={dose:.6f}")

    warnings = []
    for r_idx in range(NUM_NOISE_REALIZATIONS):
        pairs = []
        for dose in dose_list:
            if abs(dose - 1.0) < 1e-8:
                continue
            tag = dose_to_tag(dose)
            key = tag if NUM_NOISE_REALIZATIONS == 1 else f"r{r_idx:03d}_{tag}"
            if key in per_dose_stats:
                std = per_dose_stats[key]["delta_stats_body"]["std"]
                pairs.append((float(dose), float(std)))
        pairs_sorted = sorted(pairs, key=lambda x: x[0], reverse=True)
        stds = [p[1] for p in pairs_sorted]
        ok = all(stds[i] <= stds[i + 1] + 1e-6 for i in range(len(stds) - 1))
        if not ok:
            warnings.append({"type": "delta_std_monotonic_check_failed", "realization_index": r_idx, "dose_std_pairs_high_to_low": pairs_sorted})

    result = {"per_dose_stats": per_dose_stats, "warnings": warnings, "projection_sigma_summary": projection_summary}
    save_json(result, os.path.join(output_dir, "per_dose_stats.json"))
    return result


def process_one_case(
    case_dir: str,
    full_path_override: Optional[str] = None,
    low_path_override: Optional[str] = None,
    output_dir_override: Optional[str] = None,
    case_id: Optional[str] = None,
    global_calibration: Optional[Dict[str, Any]] = None,
    use_case_lowdose_if_available: bool = True,
) -> Dict[str, Any]:
    case_start_perf = time.perf_counter()
    case_start_wall = time.time()
    case_start_time = local_time_string(case_start_wall)
    print("\n" + "=" * 100)
    print(f"[CASE] {case_dir}")
    print("=" * 100)

    full_path = full_path_override if full_path_override else os.path.join(case_dir, FULL_REL_PATH)
    if not os.path.exists(full_path):
        raise FileNotFoundError(f"Could not find the full-dose reference image: {full_path}")
    output_dir = output_dir_override if output_dir_override else os.path.join(case_dir, OUTPUT_DIR_NAME)
    ensure_dir(output_dir)
    ensure_dir(os.path.join(output_dir, "debug"))

    ref_info = load_ref_info_if_exists(case_dir)
    body_part_hint = f"{case_id or ''} {case_dir}"
    if full_path_override: body_part_hint += " " + full_path_override
    if low_path_override: body_part_hint += " " + low_path_override
    body_part = infer_body_part(body_part_hint, ref_info)

    full_img, full_hu = read_image(full_path)
    print(f"[INFO] full path: {full_path}")
    print(f"[INFO] full shape zyx={full_hu.shape}")
    print(f"[INFO] spacing xyz={full_img.GetSpacing()}, origin={full_img.GetOrigin()}")
    print(f"[INFO] body_part={body_part}")

    print("[MASK] Building body and tissue masks...")
    body_mask = build_body_envelope_mask(full_hu)
    masks = build_tissue_masks(full_hu, body_mask)
    low_gradient_mask = build_low_gradient_mask(full_hu, body_mask)

    if SAVE_BODY_MASK_NII:
        save_mask_like_ref(body_mask.astype(np.uint8), full_img, os.path.join(output_dir, "debug", "body_mask_debug.nii.gz"))
        save_mask_like_ref(masks["lung"].astype(np.uint8), full_img, os.path.join(output_dir, "debug", "lung_mask_debug.nii.gz"))
        save_mask_like_ref(masks["soft"].astype(np.uint8), full_img, os.path.join(output_dir, "debug", "soft_mask_debug.nii.gz"))
        save_mask_like_ref(masks["bone"].astype(np.uint8), full_img, os.path.join(output_dir, "debug", "bone_mask_debug.nii.gz"))

    print("[CALIB] Calibrating noise amplitude and NPS...")
    low_path_for_case = low_path_override if low_path_override else (find_lowdose_image(case_dir) if use_case_lowdose_if_available else None)
    if low_path_for_case and os.path.exists(low_path_for_case):
        res_cal = prepare_residual_calibration(
            case_dir=case_dir,
            full_img=full_img,
            full_hu=full_hu,
            masks=masks,
            low_gradient_mask=low_gradient_mask,
            body_part=body_part,
            output_dir=output_dir,
            low_path_override=low_path_for_case,
        )
        calibration_mode = "case_specific_official_lowdose"
    elif global_calibration is not None:
        print("[CALIB] Using pooled paired-subset calibration; no official low-dose image is available.")
        res_cal = prepare_global_paired_subset_calibration(
            full_img=full_img,
            full_hu=full_hu,
            masks=masks,
            body_part=body_part,
            output_dir=output_dir,
            global_calibration=global_calibration,
        )
        calibration_mode = "global_paired_subset"
    else:
        raise FileNotFoundError("This case has no official low-dose image and no pooled paired-subset calibration.")

    print("[GEN] Simulating CT images at the requested doses...")
    gen_result = generate_multidose_v22(
        case_dir=case_dir,
        output_dir=output_dir,
        full_path=full_path,
        full_img=full_img,
        full_hu=full_hu,
        masks=masks,
        sigma_ref=res_cal["sigma_ref"],
        nps_filter=res_cal["nps_filter"],
        calibration=res_cal["calibration"],
        case_id=case_id or Path(case_dir).name,
    )

    case_elapsed_seconds = float(time.perf_counter() - case_start_perf)
    case_end_wall = time.time()
    case_summary = {
        "case_id": case_id or Path(case_dir).name,
        "case_dir": case_dir,
        "full_path": full_path,
        "output_dir": output_dir,
        "timing": {
            "start_time_local": case_start_time,
            "end_time_local": local_time_string(case_end_wall),
            "elapsed_seconds": case_elapsed_seconds,
            "elapsed_minutes": case_elapsed_seconds / 60.0,
            "elapsed_hms": format_duration(case_elapsed_seconds),
        },
        "calibration_mode": calibration_mode,
        "body_part": body_part,
        "method": "V2.2_projection_informed_and_residual_calibrated_3D_image_domain_LDCT_like_synthesis",
        "note": "This is not projection-domain photon simulation; projection data are used to estimate dose-specific image-domain sigma maps.",
        "dose_1p0_noise_added": False,
        "dose_list": [float(d) for d in DOSE_LIST],
        "reference_dose": float(res_cal["calibration"]["reference_dose"]),
        "official_lowdose_path": res_cal["calibration"].get("official_lowdose_path"),
        "residual_calibration": res_cal["calibration"],
        "projection_sigma_success": bool(gen_result.get("projection_sigma_summary", {}).get("success", False)),
        "projection_sigma_summary": gen_result.get("projection_sigma_summary", {}),
        "full_image_info": {
            "shape_zyx": list(full_hu.shape),
            "spacing_xyz": list(full_img.GetSpacing()),
            "origin_xyz": list(full_img.GetOrigin()),
            "direction": list(full_img.GetDirection()),
            "stats_body": array_stats(full_hu, masks["body"]),
        },
        "mask_voxels": {k: int(v.sum()) for k, v in masks.items() if k != "outside"},
        "warnings": gen_result.get("warnings", []),
        "parameters": {
            "DEFAULT_REFERENCE_DOSE": DEFAULT_REFERENCE_DOSE,
            "ENABLE_PROJECTION_INFORMED_SIGMA": ENABLE_PROJECTION_INFORMED_SIGMA,
            "PROJECTION_SIGMA_MODE": PROJECTION_SIGMA_MODE,
            "ELECTRONIC_NOISE_NE": ELECTRONIC_NOISE_NE,
            "PROJ_VIEW_STRIDE_SIGMA": PROJ_VIEW_STRIDE_SIGMA,
            "PROJ_DOWNSAMPLE_Z": PROJ_DOWNSAMPLE_Z,
            "PROJ_DOWNSAMPLE_YX": PROJ_DOWNSAMPLE_YX,
            "PROJ_CENTERED_XY": PROJ_CENTERED_XY,
            "PROJ_CENTER_Z_TO_MEDIAN_Z0": PROJ_CENTER_Z_TO_MEDIAN_Z0,
            "PROJ_FLIP_U": PROJ_FLIP_U,
            "PROJ_FLIP_V": PROJ_FLIP_V,
            "PROJ_REVERSE_ANGLES": PROJ_REVERSE_ANGLES,
            "PROJ_ANGLE_OFFSET_DEG": PROJ_ANGLE_OFFSET_DEG,
            "PROJ_ENFORCE_ANALYTIC_DOSE_RATIO": PROJ_ENFORCE_ANALYTIC_DOSE_RATIO,
            "PROJ_GLOBAL_SIGMA_GAIN": PROJ_GLOBAL_SIGMA_GAIN,
            "BODY_PART_PROJ_GLOBAL_SIGMA_GAIN": {k: float(v) for k, v in BODY_PART_PROJ_GLOBAL_SIGMA_GAIN.items()},
            "ENABLE_REGION_SIGMA_GAIN": ENABLE_REGION_SIGMA_GAIN,
            "REGION_SIGMA_GAIN": {k: float(v) for k, v in REGION_SIGMA_GAIN.items()},
            "BODY_PART_REGION_SIGMA_GAIN": {
                bp: {region: float(gain) for region, gain in gains.items()}
                for bp, gains in BODY_PART_REGION_SIGMA_GAIN.items()
            },
            "NPS_PATCH_SIZE_ZYX": NPS_PATCH_SIZE_ZYX,
            "NPS_PATCH_STRIDE_ZYX": NPS_PATCH_STRIDE_ZYX,
            "LOCAL_SIGMA_BLEND": LOCAL_SIGMA_BLEND,
            "USE_SHARED_NOISE_ACROSS_DOSES": USE_SHARED_NOISE_ACROSS_DOSES,
            "ENABLE_HU_CLIP": ENABLE_HU_CLIP,
            "CLIP_HU_MIN": CLIP_HU_MIN,
            "CLIP_HU_MAX": CLIP_HU_MAX,
            "SAVE_DEBUG_PNG": SAVE_DEBUG_PNG,
            "SAVE_BODY_MASK_NII": SAVE_BODY_MASK_NII,
            "SAVE_SIGMA_MAP_NII_DEBUG": SAVE_SIGMA_MAP_NII_DEBUG,
            "SAVE_PROJECTION_SIGMA_MAPS": SAVE_PROJECTION_SIGMA_MAPS,
            "SKIP_COMPLETED_CASES": SKIP_COMPLETED_CASES,
            "BASE_SEED": BASE_SEED,
        },
    }
    save_json(case_summary, os.path.join(output_dir, "case_summary.json"))
    print(f"[DONE] Case complete in {format_duration(case_elapsed_seconds)}")
    return case_summary


def strip_nii_suffix(path: Path) -> str:
    name = path.name
    if name.endswith(".nii.gz"):
        return name[:-7]
    if name.endswith(".nii"):
        return name[:-4]
    return path.stem


def list_nii_files(folder: str) -> Dict[str, str]:
    root = Path(folder).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"NIfTI directory not found: {root}")
    out: Dict[str, str] = {}
    for pattern in ("*.nii.gz", "*.nii"):
        for p in sorted(root.glob(pattern)):
            case_id = strip_nii_suffix(p)
            out[case_id] = str(p.resolve())
    return out


def load_calibration_case_ids(path: str) -> Tuple[Optional[set], str]:
    if not path:
        return None, ""
    p = Path(path)
    if not p.is_absolute():
        p = Path(__file__).resolve().parent / p
    if not p.exists():
        return None, str(p)

    ids = set()
    with open(p, "r", encoding="utf-8") as f:
        for line in f:
            line = line.split("#", 1)[0].strip()
            if not line:
                continue
            for token in line.replace(",", " ").split():
                token = token.strip()
                if not token:
                    continue
                ids.add(strip_nii_suffix(Path(token)))
    return (ids if ids else None), str(p)


def find_case_dir_for_id(case_root_dir: str, case_id: str) -> str:
    if not case_root_dir:
        return ""
    root = Path(case_root_dir).resolve()
    direct = root / case_id
    if direct.is_dir():
        return str(direct)
    matches = [p for p in root.rglob(case_id) if p.is_dir()]
    matches = [p for p in matches if OUTPUT_DIR_NAME not in str(p)]
    if matches:
        matches = sorted(matches, key=lambda p: (len(p.parts), str(p)))
        return str(matches[0])
    return ""


def make_batch_output_dir(batch_output_root: str, case_id: str, case_dir: str) -> str:
    if batch_output_root:
        return str(Path(batch_output_root).resolve() / case_id)
    if case_dir:
        return os.path.join(case_dir, OUTPUT_DIR_NAME)
    return ""


def expected_generated_output_paths(case_id: str, output_dir: str) -> List[str]:
    return [os.path.join(output_dir, generated_nii_filename(case_id, float(dose))) for dose in DOSE_LIST]


def load_completed_case_summary_if_available(case_id: str, output_dir: str) -> Optional[Dict[str, Any]]:
    if not SKIP_COMPLETED_CASES or not output_dir:
        return None
    summary_path = os.path.join(output_dir, "case_summary.json")
    per_dose_path = os.path.join(output_dir, "per_dose_stats.json")
    required_paths = expected_generated_output_paths(case_id, output_dir) + [summary_path, per_dose_path]
    for path in required_paths:
        if (not os.path.exists(path)) or os.path.getsize(path) <= 0:
            return None
    try:
        summary = load_json(summary_path)
    except Exception as e:
        print(f"[WARN] Could not read the output summary; regenerating case {case_id}: {e}")
        return None
    summary["case_id"] = case_id
    summary["skipped_existing_completed_case"] = True
    return summary


def build_case_timing_rows(summaries: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for summary in summaries:
        timing = summary.get("timing", {}) if isinstance(summary, dict) else {}
        elapsed = timing.get("elapsed_seconds")
        rows.append({
            "case_id": summary.get("case_id"),
            "case_dir": summary.get("case_dir"),
            "output_dir": summary.get("output_dir"),
            "body_part": summary.get("body_part"),
            "calibration_mode": summary.get("calibration_mode"),
            "projection_sigma_success": summary.get("projection_sigma_success"),
            "skipped_existing_completed_case": bool(summary.get("skipped_existing_completed_case", False)),
            "start_time_local": timing.get("start_time_local"),
            "end_time_local": timing.get("end_time_local"),
            "elapsed_seconds": elapsed,
            "elapsed_minutes": (float(elapsed) / 60.0) if elapsed is not None else None,
            "elapsed_hms": timing.get("elapsed_hms"),
        })
    return rows


def write_simple_csv(rows: List[Dict[str, Any]], path: str) -> None:
    if not rows:
        return
    ensure_dir(os.path.dirname(path))
    keys: List[str] = []
    for row in rows:
        for key in row.keys():
            if key not in keys:
                keys.append(key)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        f.write(",".join(keys) + "\n")
        for row in rows:
            vals = []
            for key in keys:
                val = row.get(key)
                text = "" if val is None else str(val)
                if any(ch in text for ch in [",", "\"", "\n", "\r"]):
                    text = "\"" + text.replace("\"", "\"\"") + "\""
                vals.append(text)
            f.write(",".join(vals) + "\n")


def build_paired_nii_batch(
    full_nii_dir: str,
    low_nii_dir: str,
    case_root_dir: str,
    batch_output_root: str,
) -> Tuple[List[Dict[str, str]], List[Dict[str, Any]]]:
    full_files = list_nii_files(full_nii_dir)
    low_files = list_nii_files(low_nii_dir) if low_nii_dir else {}
    all_ids = sorted(full_files)
    pairs: List[Dict[str, str]] = []
    missing: List[Dict[str, Any]] = []
    for case_id in all_ids:
        full_path = full_files.get(case_id)
        low_path = low_files.get(case_id)
        if not full_path:
            missing.append({
                "case_id": case_id,
                "has_full": bool(full_path),
                "has_low": bool(low_path),
                "full_path": full_path,
                "low_path": low_path,
            })
            continue
        case_dir = find_case_dir_for_id(case_root_dir, case_id)
        if not low_path:
            missing.append({
                "case_id": case_id,
                "has_full": True,
                "has_low": False,
                "full_path": full_path,
                "low_path": None,
                "note": "Excluded from calibration; generation uses pooled paired-subset calibration.",
            })
        output_dir = make_batch_output_dir(batch_output_root, case_id, case_dir)
        pairs.append({
            "case_id": case_id,
            "full_path": full_path,
            "low_path": low_path or "",
            "case_dir": case_dir,
            "output_dir": output_dir,
        })
    extra_low_only = sorted(set(low_files) - set(full_files))
    for case_id in extra_low_only:
        missing.append({
            "case_id": case_id,
            "has_full": False,
            "has_low": True,
            "full_path": None,
            "low_path": low_files.get(case_id),
            "note": "Skipped: no matching full-dose volume.",
        })
    return pairs, missing


def build_global_calibration_from_paired_summaries(
    paired_summaries: List[Dict[str, Any]],
    batch_summary_dir: str,
) -> Optional[Dict[str, Any]]:
    def build_group(selected_summaries: List[Dict[str, Any]], group_name: str) -> Optional[Dict[str, Any]]:
        region_values: Dict[str, List[float]] = {r: [] for r in ["internal_air", "lung", "soft", "bone"]}
        filters: List[np.ndarray] = []
        used_cases: List[str] = []
        reference_doses: List[float] = []

        for summary in selected_summaries:
            calib = summary.get("residual_calibration", {})
            region_sigma = calib.get("region_sigma", {})
            if not region_sigma:
                continue
            for region in region_values:
                val = region_sigma.get(region)
                if val is not None and np.isfinite(float(val)) and float(val) > 0:
                    region_values[region].append(float(val))
            ref_dose = calib.get("reference_dose")
            if ref_dose is not None and np.isfinite(float(ref_dose)):
                reference_doses.append(float(ref_dose))

            out_dir = summary.get("output_dir")
            filter_path = os.path.join(out_dir, "debug", "nps3d_filter_H.npy") if out_dir else ""
            if filter_path and os.path.exists(filter_path):
                try:
                    filt = np.load(filter_path).astype(np.float32)
                    if not filters or filt.shape == filters[0].shape:
                        filters.append(filt)
                        used_cases.append(str(summary.get("case_id") or Path(str(summary.get("case_dir", ""))).name))
                except Exception as e:
                    print(f"[WARN] Could not read the NPS filter: {filter_path}: {e}")

        region_sigma_median = {
            region: float(np.median(vals))
            for region, vals in region_values.items()
            if vals
        }
        if not region_sigma_median:
            return None

        safe_group = re.sub(r"[^A-Za-z0-9_.-]+", "_", group_name)
        nps_filter_path = ""
        if filters:
            H = np.mean(np.stack(filters, axis=0), axis=0).astype(np.float32)
            H /= float(np.sqrt(np.mean(H * H)) + 1e-8)
            ensure_dir(batch_summary_dir)
            nps_filter_path = os.path.join(batch_summary_dir, f"global_paired_subset_nps3d_filter_H_{safe_group}.npy")
            np.save(nps_filter_path, H.astype(np.float32))

        return {
            "source": "paired_subset_median_region_sigma_and_mean_nps_filter",
            "group_name": group_name,
            "n_cases_used": int(len(selected_summaries)),
            "case_ids_used": [str(s.get("case_id") or Path(str(s.get("case_dir", ""))).name) for s in selected_summaries],
            "n_nps_filters_used": int(len(filters)),
            "nps_filter_cases_used": used_cases,
            "nps_filter_path": nps_filter_path,
            "reference_dose": float(np.median(reference_doses)) if reference_doses else float(DEFAULT_REFERENCE_DOSE),
            "region_sigma_median": region_sigma_median,
            "region_sigma_n_cases": {region: len(vals) for region, vals in region_values.items()},
        }

    global_calibration = build_group(paired_summaries, "overall")
    if global_calibration is None:
        return None

    by_body_part: Dict[str, Any] = {}
    for body_part in sorted({str(s.get("body_part", "unknown")) for s in paired_summaries}):
        group_summaries = [s for s in paired_summaries if str(s.get("body_part", "unknown")) == body_part]
        group_calib = build_group(group_summaries, f"body_part_{body_part}")
        if group_calib is not None:
            by_body_part[body_part] = group_calib
    global_calibration["by_body_part"] = by_body_part
    global_calibration["note"] = "Use by_body_part calibration when available; C* chest uses reference dose 0.1, L* abdomen uses reference dose 0.25."
    ensure_dir(batch_summary_dir)
    save_json(global_calibration, os.path.join(batch_summary_dir, "global_paired_subset_calibration.json"))
    return global_calibration


def process_paired_nii_batch(
    full_nii_dir: str,
    low_nii_dir: str,
    case_root_dir: str,
    batch_output_root: str,
    calibration_case_ids_path: str = "",
) -> Dict[str, Any]:
    pairs, missing = build_paired_nii_batch(full_nii_dir, low_nii_dir, case_root_dir, batch_output_root)
    if not pairs:
        raise RuntimeError("No full-dose NIfTI volumes found.")

    print(f"[BATCH] full dir: {Path(full_nii_dir).resolve()}")
    print(f"[BATCH] low dir: {Path(low_nii_dir).resolve() if low_nii_dir else ''}")
    print(f"[BATCH] case root: {Path(case_root_dir).resolve() if case_root_dir else ''}")
    calibration_case_ids, calibration_case_ids_resolved_path = load_calibration_case_ids(calibration_case_ids_path)
    lowdose_items = [item for item in pairs if item.get("low_path")]
    if calibration_case_ids is None:
        paired_items = lowdose_items
        validation_holdout_items: List[Dict[str, str]] = []
        calibration_case_ids_missing = []
        calibration_subset_source = "all_available_paired_cases"
    else:
        paired_items = [item for item in lowdose_items if item["case_id"] in calibration_case_ids]
        validation_holdout_items = [item for item in lowdose_items if item["case_id"] not in calibration_case_ids]
        usable_calibration_ids = {item["case_id"] for item in paired_items}
        calibration_case_ids_missing = sorted(calibration_case_ids - usable_calibration_ids)
        calibration_subset_source = "calibration_case_ids_txt"
        if not paired_items:
            raise RuntimeError(
                f"The calibration list contains no usable paired full-dose and low-dose cases."
                f" path={calibration_case_ids_resolved_path}, ids={sorted(calibration_case_ids)}"
            )
    paired_case_ids = {item["case_id"] for item in paired_items}
    global_generation_items = [item for item in pairs if item["case_id"] not in paired_case_ids]
    print(
        f"[BATCH] full cases={len(pairs)}, calibration cases={len(paired_items)}, "
        f"validation-holdout paired cases={len(validation_holdout_items)}, "
        f"global-generation cases={len(global_generation_items)}, missing records={len(missing)}"
    )
    if calibration_case_ids is not None:
        print(f"[BATCH] calibration_case_ids: {calibration_case_ids_resolved_path}")
        if calibration_case_ids_missing:
            print(f"[WARN] Skipping calibration IDs without usable paired volumes: {calibration_case_ids_missing}")

    summaries: List[Dict[str, Any]] = []
    paired_summaries: List[Dict[str, Any]] = []
    global_generation_summaries: List[Dict[str, Any]] = []
    skipped_completed: List[Dict[str, Any]] = []
    errors: List[Dict[str, Any]] = []
    summary_root = Path(batch_output_root).resolve() if batch_output_root else Path(case_root_dir).resolve()
    batch_out = str(summary_root / BATCH_SUMMARY_DIR_NAME)
    ensure_dir(batch_out)

    print("[BATCH] Calibrating from paired full-dose and official low-dose scans...")
    for item in paired_items:
        try:
            existing_summary = load_completed_case_summary_if_available(item["case_id"], item["output_dir"])
            if existing_summary is not None:
                print(f"[SKIP] case_id={item['case_id']} already complete; reusing the case summary.")
                summaries.append(existing_summary)
                paired_summaries.append(existing_summary)
                skipped_completed.append({"case_id": item["case_id"], "output_dir": item["output_dir"], "stage": "calibration"})
                continue
            if not item["case_dir"]:
                print(f"[WARN] case_id={item['case_id']} has no projection directory; trying residual-only scaling.")
            summary = process_one_nii_pair(
                full_nii_path=item["full_path"],
                low_nii_path=item["low_path"],
                case_dir=item["case_dir"],
                output_dir=item["output_dir"],
                case_id=item["case_id"],
            )
            summary["case_id"] = item["case_id"]
            summaries.append(summary)
            paired_summaries.append(summary)
        except Exception as e:
            print(f"[ERROR] Calibration case failed: {item['case_id']}")
            print(str(e))
            traceback.print_exc()
            errors.append({**item, "error": str(e), "traceback": traceback.format_exc()})
            if not CONTINUE_ON_ERROR:
                raise

    global_calibration = build_global_calibration_from_paired_summaries(paired_summaries, batch_out)
    if global_generation_items and global_calibration is None:
        msg = "Some cases require pooled calibration, but no pooled calibration was produced."
        if CONTINUE_ON_ERROR:
            print(f"[ERROR] {msg}")
            for item in global_generation_items:
                errors.append({**item, "error": msg})
        else:
            raise RuntimeError(msg)

    if global_generation_items and global_calibration is not None:
        print("[BATCH] Generating the remaining cases with pooled calibration...")
    for item in global_generation_items:
        if global_calibration is None:
            continue
        try:
            existing_summary = load_completed_case_summary_if_available(item["case_id"], item["output_dir"])
            if existing_summary is not None:
                print(f"[SKIP] case_id={item['case_id']} already complete; reusing the case summary.")
                existing_summary["official_lowdose_path_for_validation"] = item.get("low_path") or None
                existing_summary["is_validation_holdout_with_official_lowdose"] = bool(item.get("low_path"))
                summaries.append(existing_summary)
                global_generation_summaries.append(existing_summary)
                skipped_completed.append({"case_id": item["case_id"], "output_dir": item["output_dir"], "stage": "global_generation"})
                continue
            if not item["case_dir"]:
                print(f"[WARN] case_id={item['case_id']} has no projection directory; trying residual-only scaling.")
            summary = process_one_case(
                case_dir=item["case_dir"] or infer_case_dir_from_full_path(item["full_path"]),
                full_path_override=item["full_path"],
                low_path_override=None,
                output_dir_override=item["output_dir"],
                case_id=item["case_id"],
                global_calibration=global_calibration,
                use_case_lowdose_if_available=False,
            )
            summary["case_id"] = item["case_id"]
            summary["official_lowdose_path_for_validation"] = item.get("low_path") or None
            summary["is_validation_holdout_with_official_lowdose"] = bool(item.get("low_path"))
            summaries.append(summary)
            global_generation_summaries.append(summary)
        except Exception as e:
            print(f"[ERROR] Generation with pooled calibration failed for case {item['case_id']}")
            print(str(e))
            traceback.print_exc()
            errors.append({**item, "error": str(e), "traceback": traceback.format_exc()})
            if not CONTINUE_ON_ERROR:
                raise

    case_timing_rows = build_case_timing_rows(summaries)
    timing_elapsed = [float(r["elapsed_seconds"]) for r in case_timing_rows if r.get("elapsed_seconds") is not None]
    timing_summary = {
        "n_timed_cases": len(timing_elapsed),
        "total_elapsed_seconds_sum": float(np.sum(timing_elapsed)) if timing_elapsed else None,
        "mean_elapsed_seconds": float(np.mean(timing_elapsed)) if timing_elapsed else None,
        "median_elapsed_seconds": float(np.median(timing_elapsed)) if timing_elapsed else None,
        "max_elapsed_seconds": float(np.max(timing_elapsed)) if timing_elapsed else None,
    }

    out = {
        "mode": "full_nii_batch_with_optional_lowdose_calibration_subset",
        "full_nii_dir": str(Path(full_nii_dir).resolve()),
        "low_nii_dir": str(Path(low_nii_dir).resolve()) if low_nii_dir else "",
        "case_root_dir": str(Path(case_root_dir).resolve()) if case_root_dir else "",
        "batch_output_root": str(Path(batch_output_root).resolve()) if batch_output_root else "",
        "calibration_subset_source": calibration_subset_source,
        "calibration_case_ids_path": calibration_case_ids_resolved_path,
        "calibration_case_ids_requested": sorted(calibration_case_ids) if calibration_case_ids is not None else None,
        "calibration_case_ids_missing_or_unusable": calibration_case_ids_missing,
        "n_full_cases": len(pairs),
        "n_paired_calibration_cases": len(paired_items),
        "n_validation_holdout_cases_with_lowdose": len(validation_holdout_items),
        "n_global_generation_cases": len(global_generation_items),
        "n_missing_records": len(missing),
        "n_skipped_completed_cases": len(skipped_completed),
        "n_success": len(summaries),
        "n_error": len(errors),
        "missing_records": missing,
        "skipped_completed_cases": skipped_completed,
        "cases": pairs,
        "calibration_cases": paired_items,
        "validation_holdout_cases_with_lowdose": validation_holdout_items,
        "global_generation_cases": global_generation_items,
        "case_summaries": summaries,
        "paired_case_summaries": paired_summaries,
        "global_generation_case_summaries": global_generation_summaries,
        "case_timing_rows": case_timing_rows,
        "case_timing_summary": timing_summary,
        "global_calibration": global_calibration,
        "errors": errors,
        "output_naming": "<batch_output_root>/<case_id>/<case_id>_<dose>.nii.gz",
        "gain_parameters_used": {
            "PROJ_GLOBAL_SIGMA_GAIN": float(PROJ_GLOBAL_SIGMA_GAIN),
            "BODY_PART_PROJ_GLOBAL_SIGMA_GAIN": {k: float(v) for k, v in BODY_PART_PROJ_GLOBAL_SIGMA_GAIN.items()},
            "ENABLE_REGION_SIGMA_GAIN": bool(ENABLE_REGION_SIGMA_GAIN),
            "REGION_SIGMA_GAIN": {k: float(v) for k, v in REGION_SIGMA_GAIN.items()},
            "BODY_PART_REGION_SIGMA_GAIN": {
                bp: {region: float(gain) for region, gain in gains.items()}
                for bp, gains in BODY_PART_REGION_SIGMA_GAIN.items()
            },
        },
    }
    save_json(out, os.path.join(batch_out, "batch_summary.json"))
    save_json({"rows": case_timing_rows, "summary": timing_summary}, os.path.join(batch_out, "case_timing_summary.json"))
    write_simple_csv(case_timing_rows, os.path.join(batch_out, "case_timing_summary.csv"))
    print(f"[BATCH] Summary saved to {batch_out}")
    return out


def process_one_nii_pair(
    full_nii_path: str,
    low_nii_path: str,
    case_dir: str,
    output_dir: str,
    case_id: Optional[str] = None,
) -> Dict[str, Any]:
    full_nii_path = str(Path(full_nii_path).resolve())
    low_nii_path = str(Path(low_nii_path).resolve())
    if not os.path.exists(full_nii_path):
        raise FileNotFoundError(f"Full-dose reference NIfTI not found: {full_nii_path}")
    if not os.path.exists(low_nii_path):
        raise FileNotFoundError(f"Official low-dose NIfTI not found: {low_nii_path}")
    if not case_dir:
        case_dir = infer_case_dir_from_full_path(full_nii_path)
        print(f"[WARN] No --case-dir specified. Searching for projections under {case_dir}; using residual-only scaling if unavailable.")
    output_dir = str(Path(output_dir).resolve()) if output_dir else os.path.join(case_dir, OUTPUT_DIR_NAME)
    return process_one_case(
        case_dir=case_dir,
        full_path_override=full_nii_path,
        low_path_override=low_nii_path,
        output_dir_override=output_dir,
        case_id=case_id or strip_nii_suffix(Path(full_nii_path)),
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="V2.2 projection-informed + residual-calibrated 3D image-domain LDCT-like simulation")
    parser.add_argument("--full-nii", default="", help="Full-dose reference NIfTI.")
    parser.add_argument("--low-nii", default="", help="Official low-dose NIfTI for residual and NPS calibration.")
    parser.add_argument("--case-dir", default="", help="Case directory with projections.npy, meta.json, and photon-statistics arrays.")
    parser.add_argument("--full-dir", default="", help="Directory of full-dose NIfTI volumes (batch mode).")
    parser.add_argument("--low-dir", default="", help="Directory of official low-dose NIfTI volumes (batch mode).")
    parser.add_argument("--case-root-dir", default="", help="Root of the projection directories, matched by case ID (batch mode).")
    parser.add_argument("--batch-output-root", default="", help="Batch output root. If omitted, write under each case directory.")
    parser.add_argument("--calibration-case-ids", default="", help="Calibration subset file: one case ID per line, with optional # comments.")
    parser.add_argument("--root-dir", default="", help="Root directory to search for reference_info/reference_image.nii.gz.")
    parser.add_argument("--output-dir", default="", help="Output directory for single-case mode.")
    parser.add_argument("--reference-dose", type=float, default=None, help="Relative dose of the official low-dose reference.")
    parser.add_argument("--projection-mode", default=None, choices=["fanbeam_proxy", "scalar_projection_scale"], help="Method for estimating the projection-informed noise scale.")
    parser.add_argument("--disable-projection-sigma", action="store_true", help="Use residual-based scaling without projection information.")
    parser.add_argument("--global-sigma-gain", type=float, default=None, help="Global multiplicative gain on the additive noise standard deviation.")
    parser.add_argument("--region-gain-json", default="", help='Tissue-specific gain as a JSON object or JSON file, for example {"soft":1.05,"bone":1.20}')
    parser.add_argument("--region-gain", action="append", default=[], help="Tissue-specific gain as region=gain; repeat as needed.")
    parser.add_argument("--body-part-gain-json", default="", help="Anatomy-specific gains as a JSON object or JSON file.")
    parser.add_argument("--disable-region-gain", action="store_true", help="Disable tissue-specific gains.")
    parser.add_argument("--enable-hu-clip", action="store_true", help="Clip generated intensities to the configured HU range; disabled by default.")
    parser.add_argument("--clip-hu-min", type=float, default=None, help="Lower HU clip bound; only used with --enable-hu-clip.")
    parser.add_argument("--clip-hu-max", type=float, default=None, help="Upper HU clip bound; only used with --enable-hu-clip.")
    parser.add_argument("--view-stride", type=int, default=None, help="Projection-view stride for estimating the noise scale.")
    parser.add_argument("--ds-yx", type=int, default=None, help="In-plane downsampling factor for the projection proxy.")
    parser.add_argument("--ds-z", type=int, default=None, help="Through-plane downsampling factor for the projection proxy.")
    parser.add_argument("--dose", type=float, nargs="+", help="Explicit generation fractions; include 1.0 to export the reference.")
    return parser.parse_args()


def apply_cli_overrides(args: argparse.Namespace) -> None:
    global DEFAULT_REFERENCE_DOSE, PROJECTION_SIGMA_MODE, ENABLE_PROJECTION_INFORMED_SIGMA
    global AUTO_INFER_REF_DOSE_FROM_BODY_PART
    global DOSE_LIST
    if args.dose is not None:
        if len(set(args.dose)) != len(args.dose) or any(not 0.0 < d <= 1.0 for d in args.dose):
            raise ValueError("Use distinct relative doses in (0, 1].")
        DOSE_LIST = tuple(args.dose)
    global PROJ_VIEW_STRIDE_SIGMA, PROJ_DOWNSAMPLE_YX, PROJ_DOWNSAMPLE_Z
    global PROJ_GLOBAL_SIGMA_GAIN, ENABLE_REGION_SIGMA_GAIN, REGION_SIGMA_GAIN
    global BODY_PART_PROJ_GLOBAL_SIGMA_GAIN, BODY_PART_REGION_SIGMA_GAIN
    global ENABLE_HU_CLIP, CLIP_HU_MIN, CLIP_HU_MAX
    if args.reference_dose is not None:
        if not 0.0 < args.reference_dose < 1.0:
            raise ValueError("--reference-dose must be a fraction in (0, 1).")
        DEFAULT_REFERENCE_DOSE = float(args.reference_dose)
        AUTO_INFER_REF_DOSE_FROM_BODY_PART = False
    if args.projection_mode is not None:
        PROJECTION_SIGMA_MODE = args.projection_mode
    if args.disable_projection_sigma:
        ENABLE_PROJECTION_INFORMED_SIGMA = False
    if args.global_sigma_gain is not None:
        PROJ_GLOBAL_SIGMA_GAIN = float(args.global_sigma_gain)
    if args.disable_region_gain:
        ENABLE_REGION_SIGMA_GAIN = False
    if args.enable_hu_clip:
        ENABLE_HU_CLIP = True
    if args.clip_hu_min is not None:
        CLIP_HU_MIN = float(args.clip_hu_min)
    if args.clip_hu_max is not None:
        CLIP_HU_MAX = float(args.clip_hu_max)
    if args.region_gain_json:
        gain_src = args.region_gain_json
        if os.path.exists(gain_src):
            with open(gain_src, "r", encoding="utf-8") as f:
                gains = json.load(f)
        else:
            gains = json.loads(gain_src)
        if not isinstance(gains, dict):
            raise ValueError("--region-gain-json must be a JSON object.")
        REGION_SIGMA_GAIN.update({str(k): float(v) for k, v in gains.items()})
        ENABLE_REGION_SIGMA_GAIN = True
    if args.body_part_gain_json:
        gain_src = args.body_part_gain_json
        if os.path.exists(gain_src):
            with open(gain_src, "r", encoding="utf-8") as f:
                gains = json.load(f)
        else:
            gains = json.loads(gain_src)
        code_values = gains.get("suggested_code_values", gains) if isinstance(gains, dict) else {}
        body_global = code_values.get("BODY_PART_PROJ_GLOBAL_SIGMA_GAIN", {})
        body_region = code_values.get("BODY_PART_REGION_SIGMA_GAIN", {})
        if isinstance(body_global, dict):
            BODY_PART_PROJ_GLOBAL_SIGMA_GAIN.update({str(k): float(v) for k, v in body_global.items() if v is not None})
        if isinstance(body_region, dict):
            for bp, region_gains in body_region.items():
                if isinstance(region_gains, dict):
                    BODY_PART_REGION_SIGMA_GAIN.setdefault(str(bp), {})
                    BODY_PART_REGION_SIGMA_GAIN[str(bp)].update({str(k): float(v) for k, v in region_gains.items() if v is not None})
        ENABLE_REGION_SIGMA_GAIN = True
    for item in args.region_gain:
        if "=" not in item:
            raise ValueError(f"--region-gain expects region=gain; got {item}")
        region, gain = item.split("=", 1)
        region = region.strip()
        if not region:
            raise ValueError(f"--region-gain is missing the region name: {item}")
        REGION_SIGMA_GAIN[region] = float(gain)
        ENABLE_REGION_SIGMA_GAIN = True
    if args.view_stride is not None:
        PROJ_VIEW_STRIDE_SIGMA = int(args.view_stride)
    if args.ds_yx is not None:
        PROJ_DOWNSAMPLE_YX = int(args.ds_yx)
    if args.ds_z is not None:
        PROJ_DOWNSAMPLE_Z = int(args.ds_z)


def main() -> None:
    args = parse_args()
    apply_cli_overrides(args)

    full_nii = args.full_nii or FULL_NII_PATH
    low_nii = args.low_nii or LOW_NII_PATH
    case_dir_cfg = args.case_dir or CASE_DIR
    root_dir_cfg = args.root_dir or ROOT_DIR
    output_dir = args.output_dir or OUTPUT_DIR
    full_nii_dir = args.full_dir or FULL_NII_DIR
    low_nii_dir = args.low_dir or LOW_NII_DIR
    case_root_dir = args.case_root_dir or CASE_ROOT_DIR
    batch_output_root = args.batch_output_root or BATCH_OUTPUT_ROOT_DIR
    calibration_case_ids_path = str(Path(args.calibration_case_ids).resolve()) if args.calibration_case_ids else CALIBRATION_CASE_IDS_PATH
    if calibration_case_ids_path and not Path(calibration_case_ids_path).is_file():
        raise FileNotFoundError(calibration_case_ids_path)

    if full_nii or low_nii:
        if not full_nii or not low_nii:
            raise ValueError("Single-case NIfTI mode requires both --full-nii and --low-nii.")
        print("[MAIN] Processing one NIfTI pair and its projections.")
        process_one_nii_pair(full_nii, low_nii, case_dir_cfg, output_dir)
        print("\n[MAIN] Complete: success=1, error=0")
        return

    explicit_paired_batch = bool(args.full_dir or args.low_dir)
    configured_paired_batch = bool(FULL_NII_DIR or LOW_NII_DIR) and not bool(case_dir_cfg or root_dir_cfg)
    if explicit_paired_batch or configured_paired_batch:
        if output_dir:
            raise ValueError("Use --batch-output-root rather than --output-dir in paired batch mode.")
        if not full_nii_dir or not low_nii_dir:
            raise ValueError("Paired batch mode requires both --full-dir and --low-dir.")
        print("[MAIN] Processing paired NIfTI volumes and their projections.")
        out = process_paired_nii_batch(
            full_nii_dir=full_nii_dir,
            low_nii_dir=low_nii_dir,
            case_root_dir=case_root_dir,
            batch_output_root=batch_output_root,
            calibration_case_ids_path=calibration_case_ids_path,
        )
        print("\n[MAIN] Complete")
        print(f"  success={out['n_success']}, error={out['n_error']}, missing_records={out['n_missing_records']}")
        return

    if case_dir_cfg:
        process_one_case(case_dir_cfg, output_dir_override=output_dir or None)
        print("\n[MAIN] Complete: success=1, error=0")
        return

    if not root_dir_cfg:
        raise ValueError("Use --case-dir, --root-dir, --full-nii with --low-nii, or --full-dir with --low-dir.")
    if output_dir:
        raise ValueError("--output-dir is only supported in single-case mode.")
    case_dirs = find_case_dirs(root_dir_cfg)

    if not case_dirs:
        raise RuntimeError("No cases found.")

    print(f"[MAIN] Found {len(case_dirs)} cases.")
    summaries = []
    errors = []
    for case_dir in case_dirs:
        try:
            summary = process_one_case(case_dir)
            summaries.append(summary)
        except Exception as e:
            print(f"[ERROR] Case failed: {case_dir}")
            print(str(e))
            traceback.print_exc()
            errors.append({"case_dir": case_dir, "error": str(e), "traceback": traceback.format_exc()})
            if not CONTINUE_ON_ERROR:
                raise

    if root_dir_cfg:
        batch_out = os.path.join(root_dir_cfg, "image_domain_noise_v22_batch_summary")
        ensure_dir(batch_out)
        case_timing_rows = build_case_timing_rows(summaries)
        timing_elapsed = [float(r["elapsed_seconds"]) for r in case_timing_rows if r.get("elapsed_seconds") is not None]
        timing_summary = {
            "n_timed_cases": len(timing_elapsed),
            "total_elapsed_seconds_sum": float(np.sum(timing_elapsed)) if timing_elapsed else None,
            "mean_elapsed_seconds": float(np.mean(timing_elapsed)) if timing_elapsed else None,
            "median_elapsed_seconds": float(np.median(timing_elapsed)) if timing_elapsed else None,
            "max_elapsed_seconds": float(np.max(timing_elapsed)) if timing_elapsed else None,
        }
        save_json({
            "n_cases": len(case_dirs),
            "n_success": len(summaries),
            "n_error": len(errors),
            "case_summaries": summaries,
            "case_timing_rows": case_timing_rows,
            "case_timing_summary": timing_summary,
            "errors": errors,
        }, os.path.join(batch_out, "batch_summary.json"))
        save_json({"rows": case_timing_rows, "summary": timing_summary}, os.path.join(batch_out, "case_timing_summary.json"))
        write_simple_csv(case_timing_rows, os.path.join(batch_out, "case_timing_summary.csv"))
        print(f"[MAIN] batch Summary saved to {batch_out}")

    print("\n[MAIN] Complete")
    print(f"  success={len(summaries)}, error={len(errors)}")


if __name__ == "__main__":
    main()
