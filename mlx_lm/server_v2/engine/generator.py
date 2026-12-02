# Copyright © 2026 Apple Inc.

import collections
import dataclasses
from collections.abc import Mapping, Sequence

import mlx.core as mx
import mlx.nn as nn

from mlx_lm import sample_utils, utils
from mlx_lm.cache import (
    DenseTokenStorage,
    ModelCache,
    PrefixCache,
    TokenStorageFactory,
)

__all__ = ["Generator", "NewTokens", "Step", "TokenLogprob"]

# Periodically release unused MLX allocator buffers during non-stop decode.
_CLEAR_CACHE_INTERVAL = 512


def _greedy(logprobs: mx.array) -> mx.array:
    return mx.argmax(logprobs, axis=-1)


@dataclasses.dataclass(frozen=True, kw_only=True)
class TokenLogprob:
    """The log probability of a token, and the most likely tokens with theirs."""

    token: int
    logprob: float
    top: tuple[tuple[int, float], ...]


@dataclasses.dataclass(frozen=True, kw_only=True)
class NewTokens:
    """The tokens a forward gave one sequence."""

    handle: int
    tokens: tuple[int, ...]
    logprobs: tuple[TokenLogprob, ...] = ()
    # True once the sequence hit max_tokens and left the generator.
    done: bool = False


@dataclasses.dataclass(frozen=True, kw_only=True)
class Step:
    """What one step did."""

    cached: Mapping[int, int]
    new_tokens: tuple[NewTokens, ...]


class Generator:
    """Schedules, prefills, and decodes sequences of one model by handle.

    A sequence stays live from ``add`` until ``max_tokens`` or ``remove``. The
    decode runs one step ahead of the returned tokens so the next forward
    overlaps with reading the previous step's tokens.
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        decode_concurrency: int = 32,
        token_storage: TokenStorageFactory = DenseTokenStorage,
        prefix_cache: PrefixCache | None = None,
        keep_kind: str | None = None,
        prefill_step_size: int = 2048,
    ):
        if decode_concurrency < 1:
            raise ValueError(
                f"decode_concurrency must be at least 1, not {decode_concurrency}."
            )
        if prefill_step_size < 1:
            raise ValueError(
                f"prefill_step_size must be at least 1, not {prefill_step_size}."
            )
        if prefix_cache is not None:
            if keep_kind is None:
                keep_kind = prefix_cache.kinds[0]
            elif keep_kind not in prefix_cache.kinds:
                raise ValueError(
                    f"The prefix cache must accept {keep_kind!r}, not only "
                    f"{prefix_cache.kinds}."
                )

        self._model = model
        self._token_storage = token_storage
        self._prefix_cache = prefix_cache
        self._keep_kind = keep_kind
        self._prefill_step_size = prefill_step_size

        probe = model.create_cache(token_storage=token_storage)
        self._trimmable = (
            prefix_cache.agreed_max_rollback(probe) is None
            if prefix_cache is not None
            else probe.max_rollback is None
        )
        self._decode_concurrency = decode_concurrency if _supports_batch(probe) else 1

        self._stream = mx.default_stream(mx.default_device())
        self._old_wired_limit = utils.maybe_set_recommended_wired_limit()
        self._closed = False
        self._error: str | None = None

        self._sequences: dict[int, _Sequence] = {}
        self._waiting: collections.deque[int] = collections.deque()
        self._prefilling: int | None = None
        self._decode_cache: ModelCache | None = None
        # Decoding handle -> sequence index in _decode_cache.
        self._decode_index: dict[int, int] = {}
        self._freed: list[_FreedSequence] = []
        self._pending: _Pending | None = None
        self._cancelled: set[int] = set()
        self._decode_steps = 0

    def add(
        self,
        handle: int,
        *,
        tokens: Sequence[int],
        sampler: sample_utils.Sampler = _greedy,
        logits_processors: Sequence[sample_utils.LogitsProcessor] = (),
        logprobs: int | None = None,
        max_tokens: int | None = None,
        checkpoints: Sequence[tuple[int, str]] = (),
    ) -> None:
        """Queue ``handle`` to prefill ``tokens`` and decode until ``max_tokens``
        or ``remove``."""
        self._check_open()
        if handle in self._sequences:
            raise ValueError(f"Handle {handle} is already live.")
        if max_tokens is not None and max_tokens < 1:
            raise ValueError(f"max_tokens must be at least 1, not {max_tokens}.")
        if logprobs is not None and logprobs < 0:
            raise ValueError(f"logprobs must be non-negative, not {logprobs}.")

        prompt = tuple(tokens)
        if not prompt:
            raise ValueError("A sequence needs at least one prompt token.")

        validated = self._validate_checkpoints(checkpoints, len(prompt))
        self._sequences[handle] = _Sequence(
            tokens=prompt,
            sampler=sampler,
            processors=tuple(logits_processors),
            logprobs=logprobs,
            max_tokens=max_tokens,
            checkpoints=validated,
        )
        self._waiting.append(handle)

    def step(self) -> Step:
        """Prefill waiting sequences up to ``prefill_step_size`` and
        ``decode_concurrency``, decode every decoding sequence by one token, and
        return what the previous step sampled. After a failed forward the
        generator is unusable."""
        self._check_open()
        try:
            return self._step()
        except BaseException as exc:
            # Store only the message so traceback frames don't pin GPU arrays.
            self._error = f"{type(exc).__name__}: {exc}"
            raise

    def remove(self, handles: Sequence[int], *, keep: bool = True) -> None:
        """End live sequences; ignore already-ended handles. With ``keep``,
        store what their caches hold in the prefix cache."""
        self._check_open()
        for handle in dict.fromkeys(handles):
            if handle in self._sequences:
                self._remove_one(handle, keep=keep)

        # Free memory and keep in prefix cache right away if nothing is decoding.
        if not self._decode_index:
            freed_indices = self._keep_freed()
            if freed_indices and self._decode_cache is not None:
                self._decode_cache.free_sequences(freed_indices)
            self._pending = None
            self._cancelled.clear()

    def close(self) -> None:
        """Release caches and restore the wired memory limit."""
        if self._closed:
            return
        self._closed = True
        try:
            mx.synchronize(self._stream)
            self._sequences.clear()
            self._waiting.clear()
            self._prefilling = None
            self._decode_cache = None
            self._decode_index.clear()
            self._freed.clear()
            self._pending = None
            self._cancelled.clear()
        finally:
            if self._old_wired_limit is not None:
                mx.set_wired_limit(self._old_wired_limit)
                self._old_wired_limit = None

    def __enter__(self) -> "Generator":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        del exc_type, exc_val, exc_tb
        self.close()

    def __len__(self) -> int:
        return len(self._sequences)

    @property
    def num_decoding(self) -> int:
        """The number of sequences in the decode batch."""
        return len(self._decode_index)

    @property
    def num_waiting(self) -> int:
        """The number of sequences queued before prefill."""
        return len(self._waiting)

    @property
    def is_trimmable(self) -> bool:
        """Whether every layer's cache rolls back freely across all ranks."""
        return self._trimmable

    @property
    def nbytes(self) -> int:
        """Bytes held by the active decode and prefill caches."""
        total = 0 if self._decode_cache is None else self._decode_cache.nbytes
        if self._prefilling is not None:
            prefill_cache = self._sequences[self._prefilling].cache
            if prefill_cache is not None:
                total += prefill_cache.nbytes
        return total

    def _check_open(self) -> None:
        if self._closed:
            raise ValueError("The generator is closed.")
        if self._error is not None:
            raise RuntimeError(f"The generator failed: {self._error}")

    def _validate_checkpoints(
        self, checkpoints: Sequence[tuple[int, str]], prompt_length: int
    ) -> tuple[tuple[int, str], ...]:
        if self._prefix_cache is None:
            return ()

        kinds = self._prefix_cache.kinds
        validated = []
        previous = 0
        for position, kind in checkpoints:
            if not 0 < position < prompt_length:
                raise ValueError(
                    f"Checkpoint at {position} must fall inside a prompt of "
                    f"{prompt_length} tokens."
                )
            if position <= previous:
                raise ValueError("Checkpoint positions must strictly increase.")
            if kind not in kinds:
                raise ValueError(f"Kinds are {kinds}, not {kind!r}.")
            validated.append((position, str(kind)))
            previous = position
        return tuple(validated)

    def _step(self) -> Step:
        previous, cancelled = self._pending, self._cancelled
        self._pending = None
        self._cancelled = set()

        completed = self._retire_completed()
        freed_indices = self._keep_freed()
        # If no decoding sequences remain, empty the decode cache in O(1) now so
        # full prefix hits below can restore straight into it.
        if freed_indices and not self._decode_index:
            self._decode_cache.free_sequences(freed_indices)
            freed_indices = []

        cached, joining = self._run_prefill(has_freed=bool(freed_indices))
        self._update_decode_cache(freed_indices, joining)

        ran_handles = self._queue_decode()
        new_tokens = self._collect_previous(
            previous,
            cancelled=cancelled,
            completed=completed,
            ran_handles=ran_handles,
        )
        return Step(cached=cached, new_tokens=new_tokens)

    def _retire_completed(self) -> set[int]:
        """Move decoding sequences that reached max_tokens into the freed list."""
        completed = set()
        for handle in list(self._decode_index):
            sequence = self._sequences[handle]
            if (
                sequence.max_tokens is not None
                and sequence.num_sampled >= sequence.max_tokens
            ):
                index = self._decode_index.pop(handle)
                self._sequences.pop(handle)
                self._freed.append(
                    _FreedSequence(
                        index=index, tokens=sequence.cached_tokens, keep=True
                    )
                )
                completed.add(handle)
        return completed

    def _remove_one(self, handle: int, *, keep: bool) -> None:
        sequence = self._sequences.pop(handle)
        if handle in self._decode_index:
            index = self._decode_index.pop(handle)
            self._freed.append(
                _FreedSequence(index=index, tokens=sequence.cached_tokens, keep=keep)
            )
            self._cancelled.add(handle)
            return

        if handle != self._prefilling:
            self._waiting.remove(handle)
            return

        self._prefilling = None
        if (
            keep
            and self._prefix_cache is not None
            and sequence.cache is not None
            and sequence.num_prefilled > sequence.num_cached
        ):
            self._prefix_cache.keep(
                sequence.tokens[: sequence.num_prefilled],
                cache=sequence.cache,
                sequence=0,
                kind=self._keep_kind,
            )
        sequence.cache = None

    def _keep_freed(self) -> list[int]:
        if not self._freed:
            return []

        freed = self._freed
        self._freed = []
        if self._prefix_cache is not None and self._decode_cache is not None:
            for item in freed:
                if item.keep and item.tokens:
                    self._prefix_cache.keep(
                        item.tokens,
                        cache=self._decode_cache,
                        sequence=item.index,
                        kind=self._keep_kind,
                    )
        return [item.index for item in freed]

    def _run_prefill(self, *, has_freed: bool) -> tuple[dict[int, int], list[int]]:
        cached = {}
        joining = []
        tokens_left = self._prefill_step_size

        if self._prefilling is not None:
            handle = self._prefilling
            sequence = self._sequences[handle]
            tokens_left -= self._prefill_sequence(sequence, tokens_left)
            if sequence.num_prefilled == len(sequence.tokens) - 1:
                self._prefilling = None
                joining.append(handle)

        while (
            tokens_left > 0
            and self._prefilling is None
            and self._waiting
            and len(self._decode_index) + len(joining) < self._decode_concurrency
        ):
            handle = self._waiting.popleft()
            sequence = self._sequences[handle]
            prompt_end = len(sequence.tokens) - 1

            # On a 100% prefix hit (or 1-token prompt) with no freed slot to
            # reuse, restore straight into the decode cache to skip a copy.
            if not has_freed and self._try_direct_join(handle, sequence, prompt_end):
                cached[handle] = sequence.num_cached
                continue

            cache = self._model.create_cache(token_storage=self._token_storage)
            if self._prefix_cache is not None and prompt_end > 0:
                _, sequence.num_cached = self._prefix_cache.restore(
                    sequence.tokens[:-1], cache=cache
                )
            else:
                cache.allocate_sequence()
            if sequence.num_cached < prompt_end:
                cache.reserve(prompt_end)
            sequence.cache = cache
            sequence.num_prefilled = sequence.num_cached
            cached[handle] = sequence.num_cached

            tokens_left -= self._prefill_sequence(sequence, tokens_left)
            if sequence.num_prefilled == prompt_end:
                joining.append(handle)
            else:
                self._prefilling = handle

        return cached, joining

    def _try_direct_join(
        self, handle: int, sequence: "_Sequence", prompt_end: int
    ) -> bool:
        if prompt_end == 0:
            cache = self._ensure_decode_cache()
            index = cache.allocate_sequence()
            sequence.num_cached = 0
            sequence.num_prefilled = 0
            self._prepare_for_decode(sequence)
            self._decode_index[handle] = index
            return True

        if self._prefix_cache is None:
            return False

        cache = self._ensure_decode_cache()
        if (
            self._prefix_cache.match_length(sequence.tokens[:-1], cache=cache)
            != prompt_end
        ):
            return False

        index, num_cached = self._prefix_cache.restore(
            sequence.tokens[:-1], cache=cache
        )
        sequence.num_cached = num_cached
        sequence.num_prefilled = num_cached
        self._prepare_for_decode(sequence)
        self._decode_index[handle] = index
        return True

    def _ensure_decode_cache(self) -> ModelCache:
        if self._decode_cache is None:
            self._decode_cache = self._model.create_cache(
                token_storage=self._token_storage
            )
        return self._decode_cache

    def _prefill_sequence(self, sequence: "_Sequence", budget: int) -> int:
        computed = 0
        prompt_end = len(sequence.tokens) - 1
        cache = sequence.cache
        while computed < budget and sequence.num_prefilled < prompt_end:
            start = sequence.num_prefilled
            chunk_end = _chunk_end(
                start,
                num_tokens=budget - computed,
                prompt_end=prompt_end,
                checkpoints=sequence.checkpoints,
            )
            chunk = mx.array(sequence.tokens[start:chunk_end], dtype=mx.uint32)[None]
            self._model(
                chunk, cache=cache.allocate_tokens(num_tokens=chunk_end - start)
            )
            mx.async_eval(cache.state)

            sequence.num_prefilled = chunk_end
            computed += chunk_end - start

            if self._prefix_cache is not None:
                for position, kind in sequence.checkpoints:
                    if position == chunk_end:
                        self._prefix_cache.keep(
                            sequence.tokens[:chunk_end],
                            cache=cache,
                            sequence=0,
                            kind=kind,
                        )
        return computed

    def _update_decode_cache(
        self, freed_indices: list[int], joining: list[int]
    ) -> None:
        if not freed_indices and not joining:
            return

        for handle in joining:
            self._prepare_for_decode(self._sequences[handle])

        reused = min(len(freed_indices), len(joining))
        for index, handle in zip(freed_indices[:reused], joining[:reused], strict=True):
            sequence = self._sequences[handle]
            self._decode_cache.replace_sequences(
                (index,), source=sequence.cache, sequences=(0,)
            )
            sequence.cache = None
            self._decode_index[handle] = index

        extra_freed = freed_indices[reused:]
        if extra_freed:
            remaining = self._decode_cache.free_sequences(extra_freed)
            old_to_new = {old: new for new, old in enumerate(remaining)}
            self._decode_index = {
                handle: old_to_new[index]
                for handle, index in self._decode_index.items()
            }

        extra_joining = joining[reused:]
        if extra_joining:
            # Order longest first so the decode cache adopts it or grows once.
            ordered = sorted(
                extra_joining,
                key=lambda handle: self._sequences[handle].cache.lengths[0],
                reverse=True,
            )
            if not self._decode_index:
                first = ordered.pop(0)
                sequence = self._sequences[first]
                self._decode_cache = sequence.cache
                sequence.cache = None
                self._decode_index[first] = 0

            if ordered:
                decode_cache = self._ensure_decode_cache()
                targets = decode_cache.allocate_sequences(num_sequences=len(ordered))
                for index, handle in zip(targets, ordered, strict=True):
                    sequence = self._sequences[handle]
                    decode_cache.replace_sequences(
                        (index,), source=sequence.cache, sequences=(0,)
                    )
                    sequence.cache = None
                    self._decode_index[handle] = index

    def _prepare_for_decode(self, sequence: "_Sequence") -> None:
        if sequence.processors:
            sequence.token_buffer = _TokenBuffer(sequence.tokens[:-1])
        sequence.next_token = mx.array([sequence.tokens[-1]], dtype=mx.uint32)

    def _queue_decode(self) -> set[int]:
        if not self._decode_index:
            return set()

        ordered = [None] * len(self._decode_index)
        for handle, index in self._decode_index.items():
            ordered[index] = (handle, self._sequences[handle])

        sequences = [sequence for _, sequence in ordered]
        inputs = mx.concatenate([seq.next_token for seq in sequences])[:, None]
        logits = self._model(
            inputs, cache=self._decode_cache.allocate_tokens(num_tokens=1)
        )[:, -1, :]

        logits, contexts = _apply_processors(sequences, inputs[:, 0], logits)
        # Upcast before normalization to avoid bfloat16 logprob quantization.
        logits = logits.astype(mx.float32)
        logprobs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        sampled = _sample_batch(sequences, logprobs)
        logprob_arrays = _select_logprobs(sequences, sampled, logprobs)

        mx.async_eval(sampled, logprob_arrays, contexts, self._decode_cache.state)
        self._decode_steps += 1

        handles = []
        ran_handles = set()
        for index, (handle, sequence) in enumerate(ordered):
            if sequence.num_sampled > 0:
                ran_handles.add(handle)
            sequence.next_token = sampled[index : index + 1]
            sequence.num_sampled += 1
            handles.append(handle)

        self._pending = _Pending(
            handles=tuple(handles), tokens=sampled, logprobs=logprob_arrays
        )
        return ran_handles

    def _collect_previous(
        self,
        previous: "_Pending | None",
        *,
        cancelled: set[int],
        completed: set[int],
        ran_handles: set[int],
    ) -> tuple[NewTokens, ...]:
        if previous is None:
            return ()

        mx.eval(previous.tokens, list(previous.logprobs.values()))
        if self._decode_steps > 0 and self._decode_steps % _CLEAR_CACHE_INTERVAL == 0:
            mx.clear_cache()
        token_ids = previous.tokens.tolist()

        results = []
        for index, handle in enumerate(previous.handles):
            token_id = token_ids[index]
            if handle in ran_handles:
                self._sequences[handle].generated.append(token_id)
            if handle in cancelled:
                continue

            logprobs = ()
            if index in previous.logprobs:
                token_lp, top_ids, top_lps = previous.logprobs[index]
                pairs = tuple(zip(top_ids.tolist(), top_lps.tolist(), strict=True))
                logprobs = (
                    TokenLogprob(token=token_id, logprob=token_lp.item(), top=pairs),
                )
            results.append(
                NewTokens(
                    handle=handle,
                    tokens=(token_id,),
                    logprobs=logprobs,
                    done=handle in completed,
                )
            )
        return tuple(results)


@dataclasses.dataclass(eq=False, kw_only=True)
class _Sequence:
    """State of one live sequence."""

    tokens: tuple[int, ...]
    sampler: sample_utils.Sampler
    processors: tuple[sample_utils.LogitsProcessor, ...]
    logprobs: int | None
    max_tokens: int | None
    checkpoints: tuple[tuple[int, str], ...]

    cache: ModelCache | None = None
    num_cached: int = 0
    num_prefilled: int = 0

    generated: list[int] = dataclasses.field(default_factory=list)
    token_buffer: "_TokenBuffer | None" = None
    next_token: mx.array | None = None
    num_sampled: int = 0

    @property
    def cached_tokens(self) -> tuple[int, ...]:
        """The prompt plus every generated token the decode cache holds."""
        if not self.generated:
            return self.tokens
        return self.tokens + tuple(self.generated)


@dataclasses.dataclass(frozen=True, kw_only=True)
class _FreedSequence:
    """A decode sequence that ended and waits to be kept and freed or reused."""

    index: int
    tokens: tuple[int, ...]
    keep: bool


@dataclasses.dataclass(frozen=True, kw_only=True)
class _Pending:
    """The previous step's async-evaluated decode output."""

    handles: tuple[int, ...]
    tokens: mx.array
    logprobs: dict[int, tuple[mx.array, mx.array, mx.array]]


class _TokenBuffer:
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


def _supports_batch(probe: ModelCache) -> bool:
    try:
        probe.allocate_sequences(num_sequences=2)
    except ValueError:
        return False
    return True


def _chunk_end(
    start: int,
    *,
    num_tokens: int,
    prompt_end: int,
    checkpoints: Sequence[tuple[int, str]],
) -> int:
    next_checkpoints = [pos for pos, _ in checkpoints if pos > start]
    return min(start + num_tokens, prompt_end, *next_checkpoints)


def _apply_processors(
    sequences: list[_Sequence], inputs: mx.array, logits: mx.array
) -> tuple[mx.array, list[mx.array]]:
    if not any(sequence.processors for sequence in sequences):
        return logits, []

    processed = []
    contexts = []
    for index, sequence in enumerate(sequences):
        sequence_logits = logits[index : index + 1]
        if sequence.processors:
            context = sequence.token_buffer.update_and_fetch(inputs[index : index + 1])
            contexts.append(context)
            for processor in sequence.processors:
                sequence_logits = processor(context, sequence_logits)
        processed.append(sequence_logits)
    return mx.concatenate(processed, axis=0), contexts


def _sample_batch(sequences: list[_Sequence], logprobs: mx.array) -> mx.array:
    samplers = [sequence.sampler for sequence in sequences]
    if all(sampler is samplers[0] for sampler in samplers):
        return samplers[0](logprobs)

    # Group sequences sharing a sampler so each distinct sampler runs once.
    groups = {}
    for index, sampler in enumerate(samplers):
        key = id(sampler)
        if key not in groups:
            groups[key] = (sampler, [])
        groups[key][1].append(index)

    results = [None] * len(sequences)
    for sampler, indices in groups.values():
        group_tokens = sampler(logprobs[mx.array(indices, dtype=mx.int32)])
        for offset, index in enumerate(indices):
            results[index] = group_tokens[offset : offset + 1]
    return mx.concatenate(results, axis=0)


def _select_logprobs(
    sequences: list[_Sequence], sampled: mx.array, logprobs: mx.array
) -> dict[int, tuple[mx.array, mx.array, mx.array]]:
    selected = {}
    for index, sequence in enumerate(sequences):
        num_top = sequence.logprobs
        if num_top is None:
            continue
        sequence_lp = logprobs[index]
        token_lp = sequence_lp[sampled[index]]
        if num_top > 0:
            top = mx.argsort(-sequence_lp)[:num_top]
            top_lp = sequence_lp[top]
        else:
            top = mx.zeros(0, dtype=mx.uint32)
            top_lp = mx.zeros(0, dtype=sequence_lp.dtype)
        selected[index] = (token_lp, top, top_lp)
    return selected
