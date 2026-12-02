from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import torch

from cdfm_ldct.flow.coordinates import DoseCoordinate


@dataclass
class RandomPatchSampler:
    patch_size: Sequence[int]

    def sample_starts(self, spatial_shape: Sequence[int], rng: random.Random) -> Tuple[int, int, int]:
        starts = []
        for dim, patch in zip(spatial_shape, self.patch_size):
            if dim <= patch:
                starts.append(0)
            else:
                starts.append(rng.randint(0, dim - patch))
        return tuple(starts)  # type: ignore[return-value]


def crop_3d(volume: torch.Tensor, starts: Sequence[int], patch_size: Sequence[int]) -> torch.Tensor:
    if volume.ndim != 4:
        raise ValueError(f"Expected channel-first 3D tensor, got {tuple(volume.shape)}")
    c, d, h, w = volume.shape
    out = volume.new_zeros((c, int(patch_size[0]), int(patch_size[1]), int(patch_size[2])))
    src_slices = []
    dst_slices = []
    for start, patch, dim in zip(starts, patch_size, (d, h, w)):
        end = min(start + int(patch), dim)
        valid = max(end - start, 0)
        src_slices.append(slice(start, end))
        dst_slices.append(slice(0, valid))
    out[(slice(None), *dst_slices)] = volume[(slice(None), *src_slices)]
    return out
