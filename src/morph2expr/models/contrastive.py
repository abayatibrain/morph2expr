"""Symmetric InfoNCE contrastive loss with a learnable temperature.

Per ADR-0003: the loss is the CLIP-style symmetric InfoNCE — for a batch
of ``N`` paired examples we compute the ``(N, N)`` similarity matrix and
average two cross-entropy losses, one for each direction (morphology ->
expression and expression -> morphology).

Temperature is parameterised as ``log_temperature`` (a single learnable
scalar) initialised at ``log(1 / 0.07)`` per CLIP's default. Returning
the temperature itself in clamp-protected form keeps the optimisation
stable.
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class LearnableTemperature(nn.Module):
    """Single-scalar learnable temperature, ADR-0003 default init."""

    def __init__(
        self,
        *,
        init_value: float = 0.07,
        max_log_temperature: float = math.log(100.0),
    ) -> None:
        super().__init__()
        if init_value <= 0:
            raise ValueError(f"init_value must be positive; got {init_value}")
        # Store as log so the optimiser sees an unconstrained scalar.
        self.log_temperature = nn.Parameter(torch.tensor(math.log(1.0 / init_value)))
        self.max_log_temperature = max_log_temperature

    def forward(self) -> torch.Tensor:
        # Clamp from below at 1 (i.e. temperature <= 1) and above at
        # exp(max_log_temperature) to prevent the loss surface from
        # collapsing toward singular values.
        return torch.clamp(self.log_temperature, max=self.max_log_temperature).exp()


def symmetric_infonce(
    z_a: torch.Tensor,
    z_b: torch.Tensor,
    *,
    temperature: torch.Tensor | float = 1.0 / 0.07,
) -> torch.Tensor:
    """Symmetric InfoNCE between two L2-normalised batches.

    Parameters
    ----------
    z_a, z_b
        ``(batch, projection_dim)`` tensors. Must be L2-normalised
        (the encoders in :mod:`encoders` do this automatically).
    temperature
        Inverse-temperature scalar; the logits are
        ``temperature * (z_a @ z_b.T)``. Pass the output of a
        :class:`LearnableTemperature` to make it trainable.

    Returns
    -------
    Scalar loss = mean of (a -> b) and (b -> a) cross-entropy terms.
    """
    if z_a.shape != z_b.shape:
        raise ValueError(f"z_a shape {tuple(z_a.shape)} != z_b shape {tuple(z_b.shape)}")
    if z_a.ndim != 2:
        raise ValueError(f"z_a must be 2-D; got shape {tuple(z_a.shape)}")
    if isinstance(temperature, (int, float)):
        temperature = torch.tensor(float(temperature), device=z_a.device)

    logits = temperature * (z_a @ z_b.t())
    targets = torch.arange(z_a.shape[0], device=z_a.device)

    loss_a = F.cross_entropy(logits, targets)
    loss_b = F.cross_entropy(logits.t(), targets)
    return 0.5 * (loss_a + loss_b)


__all__ = ["LearnableTemperature", "symmetric_infonce"]
