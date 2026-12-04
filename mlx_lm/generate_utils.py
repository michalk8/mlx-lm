# Copyright © 2023 Apple Inc.

from dataclasses import dataclass
from typing import Self

__all__ = ["BatchStats"]


@dataclass(kw_only=True, repr=True)
class BatchStats:
    """
    What batch generation did over an interval.

    ``prompt_time``, ``decode_time`` and ``overhead_time`` partition
    ``wall_time``.

    Args:
        prompt_tokens (int): The number of prompt tokens processed.
        prompt_time (float): The time in seconds spent in prompt processing.
        generation_tokens (int): The number of generated tokens.
        generation_steps (int): The number of decoding steps taken. One step
            emits a token per decoding sequence, so this is at most
            ``generation_tokens``.
        decode_time (float): The time in seconds spent in the decode step.
        wall_time (float): The duration of the interval.
        peak_memory (float): The process-wide peak memory in GB over the
            interval.
    """

    prompt_tokens: int = 0
    prompt_time: float = 0.0
    generation_tokens: int = 0
    generation_steps: int = 0
    decode_time: float = 0.0
    wall_time: float = 0.0
    peak_memory: float = 0.0

    @property
    def prompt_tps(self) -> float:
        """The prompt processing tokens-per-second."""
        return (
            0.0 if self.prompt_time <= 0.0 else (self.prompt_tokens / self.prompt_time)
        )

    @property
    def decode_tps(self) -> float:
        """The tokens-per-second of the decode step, excluding caller-side work."""
        return (
            0.0
            if self.decode_time <= 0.0
            else (self.generation_tokens / self.decode_time)
        )

    @property
    def generation_time(self) -> float:
        """The time in seconds spent generating, excluding prompt processing."""
        return max(0.0, self.wall_time - self.prompt_time)

    @property
    def generation_tps(self) -> float:
        """The tokens-per-second for generation."""
        if self.generation_time <= 0:
            return 0.0
        return self.generation_tokens / self.generation_time

    @property
    def overhead_time(self) -> float:
        """Interval time spent neither decoding nor processing prompts."""
        return max(0.0, self.wall_time - self.prompt_time - self.decode_time)

    def __iadd__(self, other: "BatchStats") -> Self:
        self.prompt_tokens += other.prompt_tokens
        self.prompt_time += other.prompt_time
        self.generation_tokens += other.generation_tokens
        self.generation_steps += other.generation_steps
        self.decode_time += other.decode_time
        self.wall_time += other.wall_time
        self.peak_memory = max(self.peak_memory, other.peak_memory)
        return self
