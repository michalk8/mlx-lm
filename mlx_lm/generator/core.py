# Copyright © 2026 Apple Inc.

import collections
import contextlib
import dataclasses
import logging
import types
from collections.abc import Iterator, Mapping, Sequence
from typing import Self

import mlx.core as mx
import mlx.nn as nn

from mlx_lm import sample_utils
from mlx_lm.cache import (
    DenseTokenStorage,
    ModelCache,
    PrefixCache,
    TokenStorageFactory,
    agreed_max_rollback,
)
from mlx_lm.generator import sampling

__all__ = ["Generator", "NewTokens", "Step", "TokenLogprob"]

_logger = logging.getLogger(__name__)

# Periodically release unused MLX allocator buffers during non-stop decode.
_CLEAR_CACHE_INTERVAL = 512

# Decode headroom reserved alongside a prompt so short generations don't regrow.
_RESERVED_DECODE_TOKENS = 256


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
    is_done: bool = False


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
        prefill_step_size: int = 2048,
        group: mx.distributed.Group | None = None,
    ):
        if decode_concurrency < 1:
            raise ValueError(
                f"decode_concurrency must be at least 1, not {decode_concurrency}."
            )
        if prefill_step_size < 1:
            raise ValueError(
                f"prefill_step_size must be at least 1, not {prefill_step_size}."
            )

        self._model = model
        self._token_storage = token_storage
        self._prefix_cache = prefix_cache
        # The kind evicted first.
        self._keep_kind = None if prefix_cache is None else prefix_cache.kinds[0]
        self._prefill_step_size = prefill_step_size
        self._group = group

        probe = model.create_cache(token_storage=token_storage)
        self._max_rollback = agreed_max_rollback(probe, group=group)
        # TODO: drop once DeepSeek-V4.1's cache batches: the only one that can't.
        is_batchable = _agreed_all(_supports_batch(probe), group=group)
        if decode_concurrency > 1 and not is_batchable:
            _logger.warning(
                "The model's cache holds one sequence: decoding one at a time, "
                "not %d.",
                decode_concurrency,
            )
        self._decode_concurrency = decode_concurrency if is_batchable else 1

        self._stream = mx.default_stream(mx.default_device())
        self._is_closed = False
        self._error: str | None = None

        self._sequences: dict[int, LiveSequence] = {}
        self._waiting: collections.deque[int] = collections.deque()
        self._prefilling: int | None = None
        self._decode_cache: ModelCache | None = None
        # Decoding handle -> sequence index in _decode_cache.
        self._decode_index: dict[int, int] = {}
        self._freed: list[FreedSequence] = []
        self._pending: Pending | None = None
        self._cancelled: set[int] = set()
        self._decode_steps = 0

    def add(
        self,
        handle: int,
        *,
        tokens: Sequence[int],
        sampler: sample_utils.Sampler = sample_utils.greedy_sampler,
        logits_processors: Sequence[sample_utils.LogitsProcessor] = (),
        logprobs: int | None = None,
        max_tokens: int | None = None,
        checkpoints: Sequence[tuple[int, str]] = (),
    ) -> None:
        """Queue ``handle`` to prefill ``tokens`` and decode until ``max_tokens``
        or ``remove``. Sequences sharing a ``sampler`` object are sampled together."""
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
        self._sequences[handle] = LiveSequence(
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
        return what the previous step sampled. After a failed step the
        generator is unusable."""
        self._check_open()
        with self._record_failure():
            return self._step()

    def remove(self, handles: Sequence[int], *, keep: bool = True) -> None:
        """End live sequences; ignore already-ended handles. With ``keep``,
        store what their caches hold in the prefix cache."""
        self._check_open()
        with self._record_failure():
            for handle in handles:
                if handle in self._sequences:
                    self._remove_one(handle, keep=keep)

            # With nothing decoding, keep and free right away.
            if not self._decode_index:
                if freed_indices := self._keep_freed():
                    self._decode_cache.free_sequences(freed_indices)
                self._pending = None
                self._cancelled.clear()

    def close(self) -> None:
        """Synchronize the stream and release active caches."""
        if self._is_closed:
            return
        self._is_closed = True
        try:
            mx.synchronize(self._stream)
        finally:
            self._sequences.clear()
            self._waiting.clear()
            self._prefilling = None
            self._decode_cache = None
            self._decode_index.clear()
            self._freed.clear()
            self._pending = None
            self._cancelled.clear()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: types.TracebackType | None,
    ) -> None:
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
    def max_rollback(self) -> int | None:
        """How far every layer's cache rolls back on the most limited rank;
        None for no limit."""
        return self._max_rollback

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
        if self._is_closed:
            raise ValueError("The generator is closed.")
        if self._error is not None:
            raise RuntimeError(f"The generator failed: {self._error}")

    @contextlib.contextmanager
    def _record_failure(self) -> Iterator[None]:
        """A failure inside leaves the generator unusable."""
        try:
            yield
        except BaseException as exc:
            # Store only the message so traceback frames don't pin GPU arrays.
            self._error = f"{type(exc).__name__}: {exc}"
            raise

    def _validate_checkpoints(
        self, checkpoints: Sequence[tuple[int, str]], prompt_length: int
    ) -> dict[int, str]:
        previous = 0
        for position, _ in checkpoints:
            if type(position) is not int:
                raise ValueError(f"Checkpoint positions are ints, not {position!r}.")
            if not 0 < position < prompt_length:
                raise ValueError(
                    f"Checkpoint at {position} must fall inside a prompt of "
                    f"{prompt_length} tokens."
                )
            if position <= previous:
                raise ValueError("Checkpoint positions must strictly increase.")
            previous = position
        if self._prefix_cache is None:
            return {}

        kinds = self._prefix_cache.kinds
        validated = {}
        for position, kind in checkpoints:
            if kind not in kinds:
                raise ValueError(f"Kinds are {kinds}, not {kind!r}.")
            validated[position] = str(kind)
        return validated

    def _remove_one(self, handle: int, *, keep: bool) -> None:
        if handle in self._decode_index:
            self._free_decoding(handle, keep=keep)
            self._cancelled.add(handle)
            return

        sequence = self._sequences.pop(handle)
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
                group=self._group,
            )
        sequence.cache = None

    def _free_decoding(self, handle: int, *, keep: bool) -> None:
        index = self._decode_index.pop(handle)
        sequence = self._sequences.pop(handle)
        tokens = (
            sequence.cached_tokens if keep and self._prefix_cache is not None else None
        )
        self._freed.append(FreedSequence(index=index, tokens=tokens))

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

        self._queue_decode()
        new_tokens = self._collect_previous(
            previous, cancelled=cancelled, completed=completed
        )

        if self._decode_steps >= _CLEAR_CACHE_INTERVAL:
            mx.clear_cache()
            self._decode_steps = 0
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
                self._free_decoding(handle, keep=True)
                completed.add(handle)
        return completed

    def _keep_freed(self) -> list[int]:
        if not self._freed:
            return []

        freed = self._freed
        self._freed = []
        if self._prefix_cache is not None:
            for item in freed:
                if item.tokens is not None:
                    self._prefix_cache.keep(
                        item.tokens,
                        cache=self._decode_cache,
                        sequence=item.index,
                        kind=self._keep_kind,
                        group=self._group,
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
            # reuse, restore straight into the decode cache once there is one.
            if not has_freed and self._try_direct_join(handle, sequence, prompt_end):
                cached[handle] = sequence.num_cached
                continue

            self._start_prefill(sequence, prompt_end)
            cached[handle] = sequence.num_cached

            tokens_left -= self._prefill_sequence(sequence, tokens_left)
            if sequence.num_prefilled == prompt_end:
                joining.append(handle)
            else:
                self._prefilling = handle

        return cached, joining

    def _try_direct_join(
        self, handle: int, sequence: "LiveSequence", prompt_end: int
    ) -> bool:
        if prompt_end == 0:
            cache = self._ensure_decode_cache()
            self._reserve_decode((handle,))
            index = cache.allocate_sequence()
            num_cached = 0
        else:
            if (
                self._decode_cache is None
                or self._prefix_cache is None
                or len(self._prefix_cache) == 0
            ):
                return False
            cache = self._decode_cache
            prefix = sequence.tokens[:-1]
            matched = self._prefix_cache.match_length(
                prefix, cache=cache, group=self._group
            )
            if matched != prompt_end:
                return False
            self._reserve_decode((handle,))
            index, num_cached = self._prefix_cache.restore(
                prefix, cache=cache, group=self._group
            )

        sequence.num_cached = num_cached
        sequence.num_prefilled = num_cached
        self._prepare_for_decode(sequence)
        self._decode_index[handle] = index
        return True

    def _start_prefill(self, sequence: "LiveSequence", prompt_end: int) -> None:
        cache = self._model.create_cache(token_storage=self._token_storage)
        cache.reserve(_reserved_length(sequence))
        if self._prefix_cache is not None and prompt_end > 0:
            _, sequence.num_cached = self._prefix_cache.restore(
                sequence.tokens[:-1], cache=cache, group=self._group
            )
        else:
            cache.allocate_sequence()
        sequence.cache = cache
        sequence.num_prefilled = sequence.num_cached

    def _ensure_decode_cache(self) -> ModelCache:
        if self._decode_cache is None:
            self._decode_cache = self._model.create_cache(
                token_storage=self._token_storage
            )
        return self._decode_cache

    def _prefill_sequence(self, sequence: "LiveSequence", budget: int) -> int:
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

            if (kind := sequence.checkpoints.get(chunk_end)) is not None:
                self._prefix_cache.keep(
                    sequence.tokens[:chunk_end],
                    cache=cache,
                    sequence=0,
                    kind=kind,
                    group=self._group,
                )
        return computed

    def _update_decode_cache(
        self, freed_indices: list[int], joining: list[int]
    ) -> None:
        if not freed_indices and not joining:
            return

        for handle in joining:
            self._prepare_for_decode(self._sequences[handle])

        # Before rows move: grow at most once, shrink once long sequences leave.
        if self._decode_cache is not None:
            self._reserve_decode(joining)

        reused = min(len(freed_indices), len(joining))
        if reused:
            self._place_sequences(freed_indices[:reused], joining[:reused])

        extra_freed = freed_indices[reused:]
        if extra_freed:
            remaining = self._decode_cache.free_sequences(extra_freed)
            old_to_new = {old: new for new, old in enumerate(remaining)}
            self._decode_index = {
                handle: old_to_new[index]
                for handle, index in self._decode_index.items()
            }

        extra_joining = joining[reused:]
        if not extra_joining:
            return

        # Adopt a solo prefill cache directly; multi-joins start fresh so an
        # expanded prefill ring doesn't inflate every joined row.
        if not self._decode_index and len(extra_joining) == 1:
            handle = extra_joining[0]
            sequence = self._sequences[handle]
            self._decode_cache = sequence.cache
            sequence.cache = None
            self._decode_index[handle] = 0
            return

        decode_cache = self._ensure_decode_cache()
        self._reserve_decode(extra_joining)
        targets = decode_cache.allocate_sequences(num_sequences=len(extra_joining))
        self._place_sequences(targets, extra_joining)

    def _place_sequences(self, targets: Sequence[int], handles: Sequence[int]) -> None:
        for index, handle in zip(targets, handles, strict=True):
            sequence = self._sequences[handle]
            self._decode_cache.replace_sequences(
                (index,), source=sequence.cache, sequences=(0,)
            )
            sequence.cache = None
            self._decode_index[handle] = index

    def _reserve_decode(self, joining: Sequence[int]) -> None:
        """Reserve decode-cache slots for the decoding sequences and ``joining``."""
        handles = [*self._decode_index, *joining]
        if handles:
            length = max(
                _reserved_length(self._sequences[handle]) for handle in handles
            )
            self._decode_cache.reserve(length)

    def _prepare_for_decode(self, sequence: "LiveSequence") -> None:
        if sequence.processors:
            sequence.token_buffer = sampling.TokenBuffer(sequence.tokens[:-1])
        sequence.next_token = mx.array([sequence.tokens[-1]], dtype=mx.uint32)

    def _queue_decode(self) -> None:
        if not self._decode_index:
            return

        ordered = [None] * len(self._decode_index)
        for handle, index in self._decode_index.items():
            ordered[index] = (handle, self._sequences[handle])

        sequences = [sequence for _, sequence in ordered]
        inputs = mx.concatenate([seq.next_token for seq in sequences])[:, None]
        logits = self._model(
            inputs, cache=self._decode_cache.allocate_tokens(num_tokens=1)
        )[:, -1, :]

        logits, contexts = sampling.apply_processors(
            inputs[:, 0],
            logits,
            processors=[seq.processors for seq in sequences],
            buffers=[seq.token_buffer for seq in sequences],
        )
        # Upcast before normalization to avoid bfloat16 logprob quantization.
        logits = logits.astype(mx.float32)
        logprobs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        sampled = sampling.sample_batch([seq.sampler for seq in sequences], logprobs)
        logprob_arrays = sampling.select_logprobs(
            [seq.logprobs for seq in sequences], sampled, logprobs
        )

        mx.async_eval(sampled, logprob_arrays, contexts, self._decode_cache.state)
        self._decode_steps += 1

        handles = []
        for index, (handle, sequence) in enumerate(ordered):
            sequence.next_token = sampled[index : index + 1]
            sequence.num_sampled += 1
            handles.append(handle)

        self._pending = Pending(
            handles=tuple(handles), tokens=sampled, logprobs=logprob_arrays
        )

    def _collect_previous(
        self,
        previous: "Pending | None",
        *,
        cancelled: set[int],
        completed: set[int],
    ) -> tuple[NewTokens, ...]:
        if previous is None:
            return ()

        mx.eval(previous.tokens, list(previous.logprobs.values()))
        token_ids = previous.tokens.tolist()
        keep_history = self._prefix_cache is not None

        results = []
        for index, handle in enumerate(previous.handles):
            if handle in cancelled:
                continue

            token_id = token_ids[index]
            is_done = handle in completed
            # A completed sequence's last sample is never fed, so it isn't in the cache.
            if keep_history and not is_done:
                self._sequences[handle].generated.append(token_id)

            token_logprobs = ()
            if (entry := previous.logprobs.get(index)) is not None:
                token_lp, top_ids, top_lps = entry
                pairs = tuple(zip(top_ids.tolist(), top_lps.tolist(), strict=True))
                token_logprobs = (
                    TokenLogprob(token=token_id, logprob=token_lp.item(), top=pairs),
                )
            results.append(
                NewTokens(
                    handle=handle,
                    tokens=(token_id,),
                    logprobs=token_logprobs,
                    is_done=is_done,
                )
            )
        return tuple(results)


@dataclasses.dataclass(eq=False, kw_only=True)
class LiveSequence:
    """State of one live sequence."""

    tokens: tuple[int, ...]
    sampler: sample_utils.Sampler
    processors: tuple[sample_utils.LogitsProcessor, ...]
    logprobs: int | None
    max_tokens: int | None
    checkpoints: dict[int, str]

    cache: ModelCache | None = None
    num_cached: int = 0
    num_prefilled: int = 0

    generated: list[int] = dataclasses.field(default_factory=list)
    token_buffer: sampling.TokenBuffer | None = None
    next_token: mx.array | None = None
    num_sampled: int = 0

    @property
    def cached_tokens(self) -> tuple[int, ...]:
        """The prompt plus every generated token the decode cache holds."""
        if not self.generated:
            return self.tokens
        return self.tokens + tuple(self.generated)


@dataclasses.dataclass(frozen=True, kw_only=True)
class FreedSequence:
    """A decode sequence that ended and waits to be kept and freed or reused."""

    index: int
    tokens: tuple[int, ...] | None


@dataclasses.dataclass(frozen=True, kw_only=True)
class Pending:
    """The previous step's async-evaluated decode output."""

    handles: tuple[int, ...]
    tokens: mx.array
    logprobs: dict[int, tuple[mx.array, mx.array, mx.array]]


def _agreed_all(flag: bool, *, group: mx.distributed.Group | None) -> bool:
    if group is None:
        return flag

    agreed = mx.distributed.all_min(mx.array(flag, dtype=mx.int32), group=group)
    return bool(agreed.item())


def _supports_batch(probe: ModelCache) -> bool:
    try:
        probe.allocate_sequences(num_sequences=2)
    except ValueError:
        return False
    return True


def _reserved_length(sequence: LiveSequence) -> int:
    """Slots to reserve for ``sequence``: its prompt plus bounded decode headroom."""
    decode = (
        _RESERVED_DECODE_TOKENS
        if sequence.max_tokens is None
        else min(sequence.max_tokens, _RESERVED_DECODE_TOKENS)
    )
    return len(sequence.tokens) + decode - 1


def _chunk_end(
    start: int,
    *,
    num_tokens: int,
    prompt_end: int,
    checkpoints: Mapping[int, str],
) -> int:
    limit = min(start + num_tokens, prompt_end)
    for position in checkpoints:
        if position > start:
            return min(limit, position)
    return limit
