from __future__ import annotations

import copy

import torch


class EMA:
    def __init__(self, model: torch.nn.Module, momentum: float = 0.999) -> None:
        self.model = copy.deepcopy(model)
        self.model.eval()
        for param in self.model.parameters():
            param.requires_grad_(False)
        self.momentum = float(momentum)

    @torch.no_grad()
    def update(
        self,
        model: torch.nn.Module,
        *,
        trainable_only: bool = False,
    ) -> None:
        source = dict(model.named_parameters())
        target_parameters = []
        source_parameters = []
        for name, target_param in self.model.named_parameters():
            if trainable_only and not source[name].requires_grad:
                continue
            target_parameters.append(target_param)
            source_parameters.append(source[name].detach())
        if target_parameters:
            torch._foreach_mul_(target_parameters, self.momentum)
            torch._foreach_add_(
                target_parameters,
                source_parameters,
                alpha=1.0 - self.momentum,
            )
        source_buffers = dict(model.named_buffers())
        for name, target_buffer in self.model.named_buffers():
            target_buffer.copy_(source_buffers[name])
