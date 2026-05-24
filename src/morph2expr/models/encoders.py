"""Modality encoders for morph2expr.

Per ADR-0002, encoders are medium MLPs:

* 3 fully-connected layers.
* Hidden dim = 512.
* Projection dim = 256 (the shared embedding space).
* Dropout = 0.2.
* LayerNorm on every hidden activation.
* GELU activation.

Two encoders, one per modality:

* :class:`MorphologyEncoder` — input is a CellProfiler-feature vector
  from JUMP-CP (default 1024 features).
* :class:`ExpressionEncoder` — input is an L1000 z-score vector
  (978 landmark genes, padded to 1024).

Both implement the same forward contract: ``(batch_size, in_dim) ->
(batch_size, projection_dim)``. Outputs are L2-normalised so cosine
similarity reduces to a dot product (the standard CLIP convention).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass(frozen=True)
class EncoderConfig:
    """Hyperparameters for a single-modality encoder.

    Defaults match ADR-0002.
    """

    in_dim: int
    hidden_dim: int = 512
    projection_dim: int = 256
    n_hidden_layers: int = 2
    """``n_hidden_layers + 1`` total Linear layers (the +1 is the final
    projection). Default 2 + 1 = 3, per ADR-0002."""
    dropout: float = 0.2
    activation: str = "gelu"


def _make_activation(name: str) -> nn.Module:
    name = name.lower()
    if name == "gelu":
        return nn.GELU()
    if name == "relu":
        return nn.ReLU(inplace=True)
    raise ValueError(f"unsupported activation: {name!r}")


class _MLPEncoder(nn.Module):
    """Shared MLP body. Subclassed for modality-specific naming/typing."""

    def __init__(self, config: EncoderConfig) -> None:
        super().__init__()
        self.config = config

        layers: list[nn.Module] = []
        prev = config.in_dim
        for _ in range(config.n_hidden_layers):
            layers.append(nn.Linear(prev, config.hidden_dim))
            layers.append(nn.LayerNorm(config.hidden_dim))
            layers.append(_make_activation(config.activation))
            layers.append(nn.Dropout(config.dropout))
            prev = config.hidden_dim
        layers.append(nn.Linear(prev, config.projection_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.net(x)
        # L2-normalise so cosine similarity is just a dot product.
        return torch.nn.functional.normalize(z, dim=-1)

    @property
    def projection_dim(self) -> int:
        return self.config.projection_dim


class MorphologyEncoder(_MLPEncoder):
    """Encodes morphology feature vectors (e.g., JUMP-CP CellProfiler features)."""


class ExpressionEncoder(_MLPEncoder):
    """Encodes transcriptomic feature vectors (e.g., L1000 z-scores)."""


def num_parameters(module: nn.Module) -> int:
    """Count trainable parameters; used by tests + the README's param table."""
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


__all__ = [
    "EncoderConfig",
    "ExpressionEncoder",
    "MorphologyEncoder",
    "num_parameters",
]
