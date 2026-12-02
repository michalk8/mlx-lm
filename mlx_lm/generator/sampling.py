# Copyright © 2026 Apple Inc.

import dataclasses
from collections.abc import Sequence

import mlx.core as mx

from mlx_lm import sample_utils

__all__ = [
    "TokenBuffer",
    "TokenLogprob",
    "apply_processors",
    "greedy",
    "sample_batch",
    "select_logprobs",
]


@dataclasses.dataclass(frozen=True, kw_only=True)
class TokenLogprob:
    """The log probability of a token, and the most likely tokens with theirs."""

    token: int
    logprob: float
    top: tuple[tuple[int, float], ...]


class TokenBuffer:
    """A growing 1D token buffer for logits processors."""

    _CHUNK = 256

    def __init__(self, tokens: Sequence[int]):
        self._buffer = mx.array(tokens, dtype=mx.int32)
        self._size = len(tokens)

    def update_and_fetch(self, token: mx.array) -> mx.array:
        start = self._size
        end = start + len(token)
        needed = ((end + self._CHUNK - 1) // self._CHUNK) * self._CHUNK
        if needed > self._buffer.size:
            zeros = mx.zeros(needed - self._buffer.size, dtype=mx.int32)
            self._buffer = mx.concatenate([self._buffer, zeros])
        self._buffer[start:end] = token
        self._size = end
        return self._buffer[:end]


def greedy(logprobs: mx.array) -> mx.array:
    """Pick the highest-probability token for each row."""
    return mx.argmax(logprobs, axis=-1)


def apply_processors(
    inputs: mx.array,
    logits: mx.array,
    *,
    processors: Sequence[Sequence[sample_utils.LogitsProcessor]],
    buffers: Sequence[TokenBuffer | None],
) -> tuple[mx.array, list[mx.array]]:
    """Run each row's logits processors against its token history."""
    if not any(processors):
        return logits, []

    processed = []
    contexts = []
    for index, (row_processors, buffer) in enumerate(
        zip(processors, buffers, strict=True)
    ):
        row_logits = logits[index : index + 1]
        if row_processors:
            context = buffer.update_and_fetch(inputs[index : index + 1])
            contexts.append(context)
            for processor in row_processors:
                row_logits = processor(context, row_logits)
        processed.append(row_logits)
    return mx.concatenate(processed, axis=0), contexts


def sample_batch(
    samplers: Sequence[sample_utils.Sampler], logprobs: mx.array
) -> mx.array:
    """Sample every row, batching rows that share the same sampler object."""
    if all(sampler is samplers[0] for sampler in samplers):
        return samplers[0](logprobs).reshape(-1).astype(mx.uint32)

    # Group sequences sharing a sampler so each distinct sampler runs once.
    groups = {}
    for index, sampler in enumerate(samplers):
        key = id(sampler)
        if key not in groups:
            groups[key] = (sampler, [])
        groups[key][1].append(index)

    results = [None] * len(samplers)
    for sampler, indices in groups.values():
        group_tokens = (
            sampler(logprobs[mx.array(indices, dtype=mx.int32)])
            .reshape(-1)
            .astype(mx.uint32)
        )
        for offset, index in enumerate(indices):
            results[index] = group_tokens[offset : offset + 1]
    return mx.concatenate(results, axis=0)


def select_logprobs(
    top_counts: Sequence[int | None], sampled: mx.array, logprobs: mx.array
) -> dict[int, tuple[mx.array, mx.array, mx.array]]:
    """Extract chosen and top-k logprobs for rows that requested them."""
    selected = {}
    for index, num_top in enumerate(top_counts):
        if num_top is None:
            continue
        row_lp = logprobs[index]
        token_lp = row_lp[sampled[index]]
        if num_top > 0:
            top = mx.argsort(-row_lp)[:num_top]
            top_lp = row_lp[top]
        else:
            top = mx.zeros(0, dtype=mx.uint32)
            top_lp = mx.zeros(0, dtype=row_lp.dtype)
        selected[index] = (token_lp, top, top_lp)
    return selected
