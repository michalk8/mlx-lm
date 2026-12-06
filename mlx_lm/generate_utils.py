# Copyright © 2023 Apple Inc.

from dataclasses import dataclass

__all__ = ["BatchStats"]


@dataclass(kw_only=True, repr=True)
class BatchStats:
    """
    What one batch_generate call did.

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
        wall_time (float): The duration of the call in seconds.
        peak_memory (float): The process-wide peak memory in GB so far, read
            when the call ends.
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
        """Time spent neither decoding nor processing prompts."""
        return max(0.0, self.wall_time - self.prompt_time - self.decode_time)
