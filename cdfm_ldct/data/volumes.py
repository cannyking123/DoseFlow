"""Data-only interface; no internal data paths or downloads."""

from dataclasses import dataclass
from functools import lru_cache
import json
import math
from pathlib import Path
import random

import numpy as np
import torch
from torch.utils.data import Dataset, get_worker_info

from cdfm_ldct.data.patch_sampler import RandomPatchSampler
from cdfm_ldct.doseflow import PATCH_SIZE, REGIONS, TRAIN_DOSES


@dataclass(frozen=True)
class Case:
    case_id: str
    region: str
    doses: dict[float, Path]
    reference: Path | None


def load_cases(manifest, require_reference=True):
    path = Path(manifest).expanduser().resolve()
    seen = set()
    cases = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        try:
            region = str(row["region"]).strip().lower()
            case_id = str(row["case_id"]).strip()
            if region not in REGIONS or not case_id or case_id in seen:
                raise ValueError("unknown region, empty case_id, or duplicate case_id")
            doses = {}
            for key, value in row["doses"].items():
                dose = float(key)
                if not 0.0 < dose <= 1.0 or dose in doses:
                    raise ValueError("doses must be unique fractions in (0, 1]")
                doses[dose] = (path.parent / Path(value).expanduser()).resolve()
            reference = ((path.parent / Path(row["reference"]).expanduser()).resolve()
                         if row.get("reference") else doses.get(1.0))
            if require_reference and reference is None:
                raise ValueError("a standard-dose reference is required")
            if reference is not None and doses.get(1.0, reference) != reference:
                raise ValueError("doses[1.0] and reference disagree")
            doses.pop(1.0, None)
            all_paths = list(doses.values()) + ([reference] if reference is not None else [])
            if len(set(all_paths)) != len(all_paths):
                raise ValueError("distinct observations must not alias the same path")
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{path.name}:{number}: {exc}") from exc
        seen.add(case_id)
        cases.append(Case(case_id, region, doses, reference))
    if not cases:
        raise ValueError("Manifest contains no cases.")
    return cases


def validate_disjoint(train, validation):
    if {c.case_id for c in train} & {c.case_id for c in validation}:
        raise ValueError("Training and validation case IDs overlap.")
    def paths(cases):
        return {p for c in cases for p in (*c.doses.values(), c.reference) if p is not None}
    if paths(train) & paths(validation):
        raise ValueError("Training and validation volume paths overlap.")


def select_auxiliary(source_dose, paths, source_path=None):
    """Reference benchmark: exclude the query, take top three, sort ascending."""
    source_path = Path(source_path).resolve() if source_path is not None else None
    eligible = [d for d in TRAIN_DOSES if d in paths
                and not math.isclose(d, source_dose, rel_tol=0.0, abs_tol=1e-6)
                and (source_path is None or Path(paths[d]).resolve() != source_path)]
    if len(eligible) < 3:
        raise ValueError("DoseFlow-M needs three distinct aligned low-dose observations from the benchmark dose bank.")
    chosen = [(d, paths[d]) for d in eligible[-3:]]
    if len({Path(p).resolve() for _, p in chosen}) != 3:
        raise ValueError("Selected auxiliary CT paths must be distinct.")
    return chosen


@lru_cache(maxsize=24)
def volume_map(path):
    if Path(path).suffix.lower() != ".npy":
        raise ValueError("Input volumes must be .npy files.")
    arr = np.load(path, mmap_mode="r", allow_pickle=False)
    if arr.ndim == 3:
        arr = arr[None]
    if arr.ndim != 4 or arr.shape[0] != 1 or min(arr.shape) < 1:
        raise ValueError(f"Expected [D,H,W] or [1,D,H,W], got {arr.shape}.")
    if not np.issubdtype(arr.dtype, np.floating) and not np.issubdtype(arr.dtype, np.integer):
        raise ValueError("CT intensities must be real numbers.")
    return arr


def _values(arr, scale):
    x = np.array(arr, dtype=np.float32, copy=True)
    if not np.isfinite(x).all():
        raise ValueError("CT intensities contain NaN or Inf.")
    if scale == "hu":
        np.clip(x, -1000.0, 2000.0, out=x)
        x = (x + 1000.0) / 1500.0 - 1.0
    elif scale != "normalized":
        raise ValueError("scale must be 'hu' or 'normalized'")
    elif x.min() < -1.00001 or x.max() > 1.00001:
        raise ValueError("Expected normalized intensities in [-1,1]. Use --scale hu for CT in HU.")
    return torch.from_numpy(x)


def load_volume(path, scale="normalized"):
    return _values(volume_map(Path(path)), scale)


def _patch(path, starts, size, scale):
    arr = volume_map(path)
    slab = arr[(slice(None), *(slice(a, a + n) for a, n in zip(starts, size)))]
    out = torch.zeros((1, *size), dtype=torch.float32)
    out[(slice(None), *(slice(0, n) for n in slab.shape[-3:]))] = _values(slab, scale)
    return out


class TrainingPatches(Dataset):
    def __init__(self, cases, variant, scale, seed=42, patch_size=PATCH_SIZE, samples=1000):
        self.cases, self.variant, self.scale = cases, variant, scale
        self.patch_size, self.samples = tuple(patch_size), samples
        self.rng = random.Random(seed)
        self.sampler = RandomPatchSampler(self.patch_size)
        for c in cases:
            if c.reference is None or any(d not in c.doses for d in TRAIN_DOSES):
                raise ValueError("Each training case must have all four training doses and a reference.")
            shapes = {volume_map(p).shape for p in [c.reference, *(c.doses[d] for d in TRAIN_DOSES)]}
            if len(shapes) != 1:
                raise ValueError(f"Case {c.case_id!r}: source, reference and auxiliary grids differ.")

    def __len__(self):
        return self.samples

    def __getitem__(self, index):
        c = self.cases[index % len(self.cases)]
        d = self.rng.choice(TRAIN_DOSES)
        starts = self.sampler.sample_starts(volume_map(c.doses[d]).shape[-3:], self.rng)
        source = _patch(c.doses[d], starts, self.patch_size, self.scale)
        sample = {
            "source": source,
            "target": _patch(c.reference, starts, self.patch_size, self.scale),
            "dose": torch.tensor(d, dtype=torch.float32),
            "region": torch.tensor(REGIONS[c.region], dtype=torch.long),
        }
        if self.variant == "m":
            # Training uses all four doses; the held-out test excludes the source.
            sample["bank"] = torch.stack([
                source if bd == d else _patch(c.doses[bd], starts, self.patch_size, self.scale)
                for bd in TRAIN_DOSES
            ])
            sample["bank_doses"] = torch.tensor(TRAIN_DOSES, dtype=torch.float32)
        return sample


def seed_worker(_):
    get_worker_info().dataset.rng.seed(torch.initial_seed() % (2**32))
