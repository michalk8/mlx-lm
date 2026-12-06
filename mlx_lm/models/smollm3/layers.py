# Copyright © 2025 Apple Inc.

import mlx.core as mx
import mlx.nn as nn

__all__ = [
    "NoPE",
]


class NoPE(nn.Module):
    """No-op used to disable rotary embeddings in selected layers."""

    def __call__(self, x: mx.array, offset: int | mx.array = 0) -> mx.array:
        return x
