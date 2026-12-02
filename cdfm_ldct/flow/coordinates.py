from __future__ import annotations

import math
from dataclasses import dataclass
import torch


@dataclass(frozen=True)
class DoseCoordinate:
    dose_min: float = 0.1

    def __post_init__(self) -> None:
        if not 0.0 < self.dose_min < 1.0:
            raise ValueError("dose_min must be in (0, 1).")

    def dose_to_s_tensor(self, dose: torch.Tensor) -> torch.Tensor:
        dose = dose.float()
        # Validate on CPU without synchronizing every CUDA conversion.
        if dose.device.type == "cpu" and torch.any(dose <= 0):
            raise ValueError("Dose values must be positive.")
        return torch.log(1.0 / dose) / math.log(1.0 / self.dose_min)
