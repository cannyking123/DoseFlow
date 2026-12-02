from __future__ import annotations

from typing import Callable

import torch

ModelFn = Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]


def _view_step(step: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    return step.view(step.shape[0], *([1] * (x.ndim - 1)))


def heun_step(
    model_fn: ModelFn,
    x: torch.Tensor,
    s: torch.Tensor,
    s_next: torch.Tensor,
    region_id: torch.Tensor,
) -> torch.Tensor:
    h = _view_step(s_next - s, x)
    v1 = model_fn(x, s, region_id)
    pred = x + h * v1
    v2 = model_fn(pred, s_next, region_id)
    return x + 0.5 * h * (v1 + v2)
