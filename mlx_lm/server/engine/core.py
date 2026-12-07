# Copyright © 2026 Apple Inc.

import asyncio
import collections
import contextlib
import dataclasses
import enum
import functools
import itertools
import logging
import time
import weakref
from collections.abc import AsyncIterator
from concurrent import futures
from typing import assert_never, get_args

import mlx.core as mx
import mlx.nn as nn

from mlx_lm import generator, sample_utils, tokenizer_utils
from mlx_lm.cache import PrefixCache, make_token_storage
from mlx_lm.generate import TextState, TextStateMachine
from mlx_lm.server import settings
from mlx_lm.server.engine import distributed, errors, protocol

__all__ = ["Engine", "EngineStatus"]

_logger = logging.getLogger(__name__)
_WARMUP_TOKENS = 256


class EngineStatus(enum.StrEnum):
    """NEW until the warm-up ends, then OK until a close or a failure."""

    NEW = "new"
    OK = "ok"
    CLOSED = "closed"
    FAILED = "failed"


class Engine:
    """Generate for many requests at once.

    The engine runs on the event loop: ``start`` makes its step task. The task runs
    each step of the ``Worker`` on one thread that owns all MLX work, so the loop
    stays free while the GPU works. The two threads share only the command queue
    and the events that a step returns.

    With a group, each rank runs an engine on its part of the model. Rank 0 takes
    the requests and shares its commands every step; all ranks then run the same
    steps.
    """

    def __init__(
        self,
        model: nn.Module,
        tokenizer: tokenizer_utils.TokenizerWrapper,
        *,
        config: settings.EngineConfig = settings.EngineConfig(),
        group: mx.distributed.Group | None = None,
    ):
        self._model = model
        self.config = config
        self.error: BaseException | None = None

        # Set by the warm-up before the OK status; read-only after it.
        self._vocab_size = 0
        self._handles = itertools.count()
        self._status = EngineStatus.NEW
        self._task: asyncio.Task | None = None
        self._ready = asyncio.Event()
        self._wakeup = asyncio.Event()
        # The queue of each request that waits for its updates, by handle.
        self._queues: dict[int, asyncio.Queue[list[protocol.Event]]] = {}
        # The requests that have no end event yet, by handle.
        self._open: set[int] = set()
        # None while idle: the time idle is not a stall.
        self._last_step: float | None = None

        # The loop thread adds the commands, and the worker thread takes them.
        self._commands: collections.deque[Command] = collections.deque()
        self._executor = futures.ThreadPoolExecutor(1, "mlx-lm-engine")
        self._worker = Worker(
            model, tokenizer, config=config, group=group, commands=self._commands
        )

    async def start(self) -> None:
        """Warm up the model on the worker thread, then serve.

        Raises the warm-up error, and ``RuntimeError`` on a second start.
        """
        if self._task is not None:
            raise RuntimeError("An engine can start only once.")

        # Not only parameters: the worker thread cannot evaluate, e.g. RoPE.
        mx.eval(self._model.state)

        self._task = asyncio.create_task(self._run())
        await self._ready.wait()
        if self.status == EngineStatus.FAILED:
            raise self.error

    def submit(self, request: protocol.Request) -> int:
        """Check and queue a request; return its handle.

        Raises ``InvalidRequestError`` for a bad request, ``UnavailableError`` when the
        engine is not OK, and ``RuntimeError`` on a rank other than 0.
        """
        if self._worker.rank != 0:
            raise RuntimeError("Only rank 0 takes requests.")
        if (status := self._status) != EngineStatus.OK:
            raise errors.UnavailableError(status)
        _check_request(request, vocab_size=self._vocab_size)

        max_tokens = _context_max_tokens(
            request,
            default=self.config.max_tokens,
            context_length=self.config.context_length,
        )

        handle = next(self._handles)
        submission = Submit(handle=handle, request=request, max_tokens=max_tokens)
        self._queues[handle] = asyncio.Queue()
        self._open.add(handle)
        self._add_command(submission)
        return handle

    def updates(self, handle: int) -> AsyncIterator[protocol.Update]:
        """The updates of a request, each with its new events.

        They end with the request; closing or freeing them cancels it. Reading raises
        ``EngineError`` if the request fails, ``UnavailableError`` if the engine stops.
        """
        stream = self._updates(handle)
        loop = asyncio.get_running_loop()

        def leave_on_loop(*, request_handle: int) -> None:
            # The GC can call this on any thread, also after the loop closed. A closed
            # loop raises RuntimeError, and then no request is left to cancel.
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(self._leave, request_handle)

        # A generator that never started has no finally: leave when it is freed.
        weakref.finalize(stream, leave_on_loop, request_handle=handle)
        return stream

    def cancel(self, handle: int) -> None:
        """Stop a request; it ends with ``FinishReason.CANCELLED``."""
        if self._worker.rank != 0:
            raise RuntimeError("Only rank 0 takes requests.")
        # An engine that stops ends all its requests itself.
        if self._status == EngineStatus.OK:
            self._add_command(Cancel(handle))

    async def close(self) -> None:
        """End all requests with an error and stop the engine."""
        # A started engine stays NEW until its warm-up ends.
        is_open = self._status in (EngineStatus.NEW, EngineStatus.OK)
        if self._task is not None and is_open:
            if self._worker.rank != 0:
                raise RuntimeError("Only rank 0 can close a running engine.")
            self._status = EngineStatus.CLOSED
            # The last command: submit and cancel need the OK status.
            self._add_command(Close())

        await self.join()

    async def join(self) -> None:
        """Wait until the engine stops, e.g. on a rank without a server."""
        if self._task is not None:
            # A caller that stops waiting must not cancel the engine.
            await asyncio.shield(self._task)

    @property
    def status(self) -> EngineStatus:
        """Where the engine is in its life."""
        return self._status

    def seconds_since_step(self) -> float:
        """The time since the last step; zero while idle."""
        if (last_step := self._last_step) is None:
            return 0.0
        return time.monotonic() - last_step

    def _add_command(self, command: "Command") -> None:
        """Queue a command for the worker thread, and wake the step task."""
        self._commands.append(command)
        self._wakeup.set()

    async def _updates(self, handle: int) -> AsyncIterator[protocol.Update]:
        """The updates of a request. Raises the error of a failed request."""
        queue = self._queues[handle]
        ended = False
        try:
            while True:
                events = await queue.get()
                ended = bool(events) and isinstance(
                    events[-1], protocol.FinishedEvent | protocol.FailedEvent
                )
                yield protocol.Update.from_events(events)
                if ended:
                    return
        finally:
            # Also when the client disconnects: a request that ended needs no cancel.
            self._leave(handle, cancel=not ended)

    def _leave(self, handle: int, *, cancel: bool = True) -> None:
        """Drop the queue of a request, and cancel it if asked; safe to repeat."""
        if self._queues.pop(handle, None) is not None and cancel:
            self.cancel(handle)

    async def _run(self) -> None:
        """Warm up, serve until a close or a failure, then shut down."""
        loop = asyncio.get_running_loop()
        try:
            self._vocab_size = await loop.run_in_executor(
                self._executor, self._worker.warm_up
            )
            # A close during the warm-up stays.
            if self._status == EngineStatus.NEW:
                self._status = EngineStatus.OK
        except asyncio.CancelledError:
            self._status = EngineStatus.CLOSED
            # Run shut_down on the worker thread once warm_up finishes so any
            # created generator is released.
            self._executor.submit(self._worker.shut_down, self._status)
            self._executor.shutdown(wait=False)
            return
        except BaseException as e:
            _logger.exception("The engine failed to warm up.")
            # The traceback frames hold the arrays of the failed warm-up.
            self._fail(e.with_traceback(None))
            self._executor.shutdown(wait=False)
            return
        finally:
            self._ready.set()

        try:
            await self._steps()
            # Rank 0's close also closes the other ranks.
            self._status = EngineStatus.CLOSED
        except asyncio.CancelledError:
            self._status = EngineStatus.CLOSED
        except BaseException as e:
            _logger.exception("The engine failed.")
            # The traceback frames hold the arrays of the failed step.
            self._fail(e.with_traceback(None))

        try:
            events = await loop.run_in_executor(
                self._executor, self._worker.shut_down, self._status
            )
        except Exception:
            _logger.exception("The engine failed to shut down.")
            events = []

        self._dispatch(events)
        # End the requests that are left, e.g. one whose command a failed step lost.
        failures = []
        for handle in self._open:
            error = errors.UnavailableError(self._status)
            failures.append((handle, protocol.FailedEvent(error=error)))
        self._dispatch(failures)
        self._executor.shutdown()

    async def _steps(self) -> None:
        """Run the steps until a close, and send the events after each."""
        loop = asyncio.get_running_loop()
        idle = True
        while True:
            # The other ranks wait for rank 0 in the next step.
            if idle:
                if self._worker.rank == 0:
                    await self._wait_for_command()
                else:
                    self._last_step = None
            advance = loop.run_in_executor(self._executor, self._worker.advance)
            events, idle, closed = await advance

            self._last_step = time.monotonic()
            self._dispatch(events)
            if closed:
                return
            if idle and not self._commands:
                await loop.run_in_executor(self._executor, self._worker.clear_idle)

    async def _wait_for_command(self) -> None:
        """Wait for a command. Idle time is not a stall."""
        self._last_step = None
        while not self._commands:
            self._wakeup.clear()
            await self._wakeup.wait()
        self._last_step = time.monotonic()

    def _fail(self, error: BaseException) -> None:
        """Set the FAILED status and its error."""
        self._status = EngineStatus.FAILED
        self.error = error

    def _dispatch(self, events: "StepEvents") -> None:
        """Put the events of a step in the queues of their requests."""
        if not events:
            return

        by_handle = {}
        for handle, event in events:
            by_handle.setdefault(handle, []).append(event)

        for handle, request_events in by_handle.items():
            last = request_events[-1]
            if isinstance(last, protocol.FinishedEvent | protocol.FailedEvent):
                self._open.discard(handle)
            # A request that has left has no queue.
            if (queue := self._queues.get(handle)) is not None:
                queue.put_nowait(request_events)


@dataclasses.dataclass(frozen=True, eq=False, kw_only=True)
class Submit:
    """Queue a checked request."""

    handle: int
    request: protocol.Request
    # The token limit: the requested one, or the default within the context.
    max_tokens: int


@dataclasses.dataclass(frozen=True)
class Cancel:
    """End a request where it is."""

    handle: int


@dataclasses.dataclass(frozen=True)
class Close:
    """Stop the worker after the commands before it."""


# A message from the loop thread to the worker thread.
Command = Submit | Cancel | Close

# The events of a step, each with the handle of its request.
StepEvents = list[tuple[int, protocol.Event]]


@dataclasses.dataclass(eq=False, kw_only=True)
class Generation:
    """A request being generated: its counters, detokenizer, and stop readers."""

    handle: int
    request: protocol.Request
    # The token limit: the requested one, or the default within the context.
    max_tokens: int

    detokenizer: tokenizer_utils.StreamingDetokenizer
    # Splits the text into content, reasoning and tool calls.
    text_reader: TextStateMachine.Reader | None
    # Finds the stop strings in the content; None without them.
    stop_reader: TextStateMachine.Reader | None
    eos_token_ids: frozenset[int]

    num_cached: int = 0
    num_generated: int = 0

    @property
    def usage(self) -> protocol.Usage:
        """The token counts so far."""
        return protocol.Usage(
            prompt_tokens=len(self.request.tokens),
            cached_tokens=self.num_cached,
            completion_tokens=self.num_generated,
        )

    @property
    def stop_string(self) -> str | None:
        """The stop string that the text met; None if it met none."""
        return None if self.stop_reader is None else self.stop_reader.stop_word

    def read_token(
        self, token: int
    ) -> tuple[TextStateMachine.Delta, protocol.FinishReason | None]:
        """Count and read a new token: its parsed text, and the reason if it ends here.

        Advances the detokenizer and the readers, so read each token once.
        """
        self.num_generated += 1
        reason = self._finish_reason(token)
        final = reason is not None

        delta = self._read_text(token, final=final)
        if self.stop_reader is None:
            return delta, reason

        delta = self._cut_at_stop(delta, final=final)
        if self.stop_reader.stopped:
            return delta, protocol.FinishReason.STOP_STRING
        return delta, reason

    def _finish_reason(self, token: int) -> protocol.FinishReason | None:
        """Why this token ends the request: end of sequence or the token limit."""
        if token in self.eos_token_ids:
            return protocol.FinishReason.EOS
        if self.num_generated >= self.max_tokens:
            return protocol.FinishReason.LENGTH
        return None

    def _read_text(self, token: int, *, final: bool) -> TextStateMachine.Delta:
        """The text of a token, split into content, reasoning and tool calls."""
        # The text of an end-of-sequence token is not in the response.
        if token not in self.eos_token_ids:
            self.detokenizer.add_token(token)
        if final:
            self.detokenizer.finalize()
        text = self.detokenizer.last_segment

        if self.text_reader is None:
            return TextStateMachine.Delta(content=text)
        return self.text_reader.finish(text) if final else self.text_reader.feed(text)

    def _cut_at_stop(
        self, delta: TextStateMachine.Delta, *, final: bool
    ) -> TextStateMachine.Delta:
        """The delta without the content from a stop string on."""
        stop = self.stop_reader
        cut = stop.finish(delta.content) if final else stop.feed(delta.content)
        # A tool call that closes in this delta is complete: keep it on a stop too.
        return dataclasses.replace(delta, content=cut.content)


class Worker:
    """The state and the steps of an engine: all of it runs on the worker thread.

    The loop thread reads only ``rank``, and adds the commands to the queue.
    """

    def __init__(
        self,
        model: nn.Module,
        tokenizer: tokenizer_utils.TokenizerWrapper,
        *,
        config: settings.EngineConfig,
        group: mx.distributed.Group | None,
        commands: collections.deque[Command],
    ):
        self._model = model
        self._tokenizer = tokenizer
        self._config = config

        self._group = group
        self.rank = 0 if group is None else group.rank()
        self._commands = commands

        self._machine = TextStateMachine.from_tokenizer(tokenizer)
        self._no_tool_calls_machine = TextStateMachine.from_tokenizer(
            tokenizer, tool_calls=False
        )
        self._eos_token_ids = frozenset(tokenizer.eos_token_ids)
        self._xtc_special_tokens = (*tokenizer.encode("\n"), *tokenizer.eos_token_ids)

        # Every live request from its submit to its end, by handle.
        self._generations: dict[int, Generation] = {}
        self._generator: generator.Generator | None = None

        # The events of this step; the step returns them.
        self._events: StepEvents = []

    def warm_up(self) -> int:
        """Warm up the model, and make the generator and its prefix cache.

        Return the vocabulary size.
        """
        distributed.sync_seed(self._group)
        vocab_size = _probe_model(self._model)

        prefix_cache = None
        if self._config.prompt_cache_size > 0 and self._config.prompt_cache_bytes > 0:
            prefix_cache = PrefixCache(
                max_sequences=self._config.prompt_cache_size,
                max_bytes=self._config.prompt_cache_bytes,
                eviction_order=(
                    "assistant",
                    protocol.CheckpointKind.USER,
                    protocol.CheckpointKind.SYSTEM,
                ),
            )

        token_storage = make_token_storage(
            bits=self._config.kv_bits,
            group_size=self._config.kv_group_size,
            quantize_from=self._config.quantized_kv_start,
        )
        self._generator = generator.Generator(
            self._model,
            decode_concurrency=self._config.decode_concurrency,
            token_storage=token_storage,
            prefix_cache=prefix_cache,
            prefill_step_size=self._config.prefill_step_size,
            group=self._group,
        )
        return vocab_size

    def advance(self) -> tuple[StepEvents, bool, bool]:
        """Handle the commands and run a step.

        Return the events of the step, whether the engine is idle, and whether a
        close came.
        """
        if self._process_commands():
            return self._take_events(), True, True

        self._step()
        return self._take_events(), self._is_idle, False

    def clear_idle(self) -> None:
        """Free cached GPU buffers once queued work ends, if still idle."""
        if self._is_idle and not self._commands:
            mx.synchronize()
            mx.clear_cache()

    def shut_down(self, status: EngineStatus) -> StepEvents:
        """End the requests that are left, and free the memory; return the events."""
        try:
            # Queued submits stay in Engine._open and get FailedEvent there.
            self._take_queued_commands()
            for generation in list(self._generations.values()):
                failure = protocol.FailedEvent(error=errors.UnavailableError(status))
                self._finish(generation, event=failure)
        finally:
            # The caller can keep the engine after close.
            self._free_generator()
        return self._take_events()

    @property
    def _is_idle(self) -> bool:
        """Whether no request is live."""
        return not self._generations

    def _free_generator(self) -> None:
        """Close and free the generator and its caches."""
        if self._generator is not None:
            try:
                self._generator.close()
            except Exception:
                _logger.exception("Closing the generator failed.")

        self._generator = None
        mx.clear_cache()

    def _process_commands(self) -> bool:
        """Handle this step's commands. True after a close."""
        for command in self._next_commands():
            match command:
                case Submit():
                    self._submit(command)
                case Cancel(handle=handle):
                    self._cancel(handle)
                case Close():
                    return True
                case _:
                    assert_never(command)

        return False

    def _next_commands(self) -> list[Command]:
        """This step's commands: rank 0 takes its queue, and every rank gets them."""
        commands = []
        if self.rank == 0:
            commands = self._take_queued_commands()
        return distributed.share(self._group, commands)

    def _take_queued_commands(self) -> list[Command]:
        """Take the commands in the queue now, without waiting for more."""
        # Only this thread takes from the queue, so these commands are there.
        return [self._commands.popleft() for _ in range(len(self._commands))]

    def _submit(self, submission: Submit) -> None:
        """Make the generation of a new request, track it, and queue it."""
        generation = self._new_generation(submission)
        params = submission.request.params
        sampler, processors = _sampler_and_processors(
            params, xtc_special_tokens=self._xtc_special_tokens
        )
        checkpoints = _checkpoints_to_store(
            submission.request, slice_prefixes=self._generator.max_rollback is None
        )
        self._generator.add(
            submission.handle,
            tokens=submission.request.tokens,
            sampler=sampler,
            logits_processors=processors,
            logprobs=params.logprobs,
            max_tokens=submission.max_tokens,
            checkpoints=checkpoints,
        )
        self._generations[submission.handle] = generation

    def _new_generation(self, submission: Submit) -> Generation:
        """The generation of a new request, before its prefill."""
        request = submission.request
        machine = self._machine
        if not request.parse_tool_calls:
            machine = self._no_tool_calls_machine
        text_reader, stop_reader = _text_readers(machine, request)

        return Generation(
            handle=submission.handle,
            request=request,
            max_tokens=submission.max_tokens,
            detokenizer=self._tokenizer.detokenizer,
            text_reader=text_reader,
            stop_reader=stop_reader,
            eos_token_ids=self._eos_token_ids,
        )

    def _cancel(self, handle: int) -> None:
        """End the request with this handle, if it has not ended already."""
        if (generation := self._generations.get(handle)) is None:
            return

        self._generator.remove([handle])
        event = protocol.FinishedEvent(
            reason=protocol.FinishReason.CANCELLED, usage=generation.usage
        )
        self._finish(generation, event=event)

    def _step(self) -> None:
        """Run one generator step and read the new tokens."""
        step = self._generator.step()

        for handle, num_cached in step.cached.items():
            self._generations[handle].num_cached = num_cached

        remove_keep = []
        remove_drop = []
        for item in step.new_tokens:
            generation = self._generations[item.handle]
            end = None
            for index, token in enumerate(item.tokens):
                logprobs = (item.logprobs[index],) if item.logprobs else ()
                end = self._read_token(generation, token, logprobs=logprobs)
                if end is not None:
                    break

            # A done sequence has left the generator.
            if item.is_done:
                assert item.handle not in self._generations
                continue
            match end:
                case protocol.FinishedEvent():
                    remove_keep.append(item.handle)
                case protocol.FailedEvent():
                    remove_drop.append(item.handle)

        if remove_keep:
            self._generator.remove(remove_keep)
        if remove_drop:
            self._generator.remove(remove_drop, keep=False)

    def _read_token(
        self,
        generation: Generation,
        token: int,
        *,
        logprobs: tuple[protocol.TokenLogprob, ...],
    ) -> protocol.FinishedEvent | protocol.FailedEvent | None:
        """Send the text of a new token; return the end event, if any."""
        try:
            delta, reason = generation.read_token(token)
        except Exception as e:
            _logger.exception("Request %d failed.", generation.handle)
            # The traceback frames hold the arrays of the failed step.
            failed = _failure(e.with_traceback(None))
            self._finish(generation, event=failed)
            return failed

        event = protocol.TokensEvent(token_ids=(token,), delta=delta, logprobs=logprobs)
        self._add_event(generation, event)

        if reason is None:
            return None
        finished = protocol.FinishedEvent(
            reason=reason,
            usage=generation.usage,
            stop_string=generation.stop_string,
        )
        self._finish(generation, event=finished)
        return finished

    def _finish(
        self,
        generation: Generation,
        *,
        event: protocol.FinishedEvent | protocol.FailedEvent,
    ) -> None:
        """Drop a finished generation and queue its last event."""
        del self._generations[generation.handle]
        self._add_event(generation, event)

    def _add_event(self, generation: Generation, event: protocol.Event) -> None:
        """Keep an event for the end of the step; only rank 0 sends events."""
        if self.rank == 0:
            self._events.append((generation.handle, event))

    def _take_events(self) -> StepEvents:
        """Take the events of this step."""
        events, self._events = self._events, []
        return events


def _check_request(request: protocol.Request, *, vocab_size: int) -> None:
    """Check what GenerationParams cannot: the prompt, the vocabulary, the state."""
    tokens = request.tokens
    params = request.params
    text_state = request.text_state

    # A bool is an int, but MLX makes a bool array of it.
    if len(tokens) == 0 or not all(type(t) is int for t in tokens):
        raise errors.InvalidRequestError("The prompt must be a non-empty list of ints.")
    if min(tokens) < 0 or max(tokens) >= vocab_size:
        raise errors.InvalidRequestError(
            "The prompt has a token id that is not in the vocabulary."
        )

    if params.top_k >= vocab_size:
        raise errors.InvalidRequestError(f"top_k must be less than {vocab_size}.")
    if params.logit_bias and max(params.logit_bias) >= vocab_size:
        raise errors.InvalidRequestError(
            "logit_bias has a token id that is not in the vocabulary."
        )

    # The engine thread makes the parser: a bad state there would fail the engine.
    if text_state is not None and text_state not in get_args(TextState):
        raise errors.InvalidRequestError(f"Unknown text state {text_state!r}.")

    previous = 0
    for position, kind in request.checkpoints:
        if type(position) is not int:
            raise errors.InvalidRequestError(
                f"Checkpoint positions are ints, not {position!r}."
            )
        if not 0 < position < len(tokens) or position <= previous:
            raise errors.InvalidRequestError(
                "Checkpoints must strictly increase inside the prompt."
            )
        if kind not in tuple(protocol.CheckpointKind):
            raise errors.InvalidRequestError(f"Unknown checkpoint kind {kind!r}.")
        previous = position


def _context_max_tokens(
    request: protocol.Request, *, default: int, context_length: int | None
) -> int:
    """The new tokens that fit in the context. Raises if the request does not fit."""
    requested = request.params.max_tokens
    num_tokens = len(request.tokens)
    max_tokens = requested or default

    if context_length is None:
        return max_tokens

    if requested is None:
        # Without a limit, a request may fill the context.
        max_tokens = min(max_tokens, context_length - num_tokens)

    if (need := num_tokens + max(max_tokens, 1)) > context_length:
        raise errors.ContextLengthExceededError(
            f"The context length is {context_length} tokens, but the request needs "
            f"{need} ({num_tokens} in the prompt)."
        )

    return max_tokens


def _probe_model(model: nn.Module) -> int:
    """Run the model once; return its vocabulary size."""
    logits = model(mx.zeros((1, _WARMUP_TOKENS), mx.uint32))
    mx.eval(logits)
    return logits.shape[-1]


def _text_readers(
    machine: TextStateMachine, request: protocol.Request
) -> tuple[TextStateMachine.Reader | None, TextStateMachine.Reader | None]:
    """The parser of the generated text, and the finder of its stop strings."""
    # Without a state the text is plain: it is all content.
    text_reader = None
    if request.text_state is not None:
        text_reader = machine.reader(state=request.text_state)

    stop_reader = None
    if request.params.stop:
        stop_reader = TextStateMachine.from_stop_words(request.params.stop).reader()

    return text_reader, stop_reader


def _checkpoints_to_store(
    request: protocol.Request, *, slice_prefixes: bool
) -> tuple[tuple[int, protocol.CheckpointKind], ...]:
    """The checkpoints where prefill stores a copy of the prompt cache."""
    # If prefixes slice out of the final entry, it also serves user checkpoints.
    if slice_prefixes:
        system = protocol.CheckpointKind.SYSTEM
        return tuple((p, kind) for p, kind in request.checkpoints if kind == system)

    user = protocol.CheckpointKind.USER
    checkpoints = list(request.checkpoints)
    prompt_end = len(request.tokens) - 1
    if (
        prompt_end > 0
        and all(kind != user for _, kind in checkpoints)
        and (not checkpoints or checkpoints[-1][0] < prompt_end)
    ):
        checkpoints.append((prompt_end, user))
    return tuple(checkpoints)


def _sampler_and_processors(
    params: settings.GenerationParams, *, xtc_special_tokens: tuple[int, ...]
) -> tuple[sample_utils.Sampler, list[sample_utils.LogitsProcessor]]:
    """Build the cached sampler and per-request logits processors."""
    sampler = _cached_sampler(
        temperature=params.temperature,
        top_p=params.top_p,
        min_p=params.min_p,
        top_k=params.top_k,
        xtc_probability=params.xtc_probability,
        xtc_threshold=params.xtc_threshold,
        xtc_special_tokens=xtc_special_tokens,
    )
    processors = sample_utils.make_logits_processors(
        logit_bias=params.logit_bias,
        repetition_penalty=params.repetition_penalty,
        repetition_context_size=params.repetition_context_size,
        presence_penalty=params.presence_penalty,
        presence_context_size=params.presence_context_size,
        frequency_penalty=params.frequency_penalty,
        frequency_context_size=params.frequency_context_size,
    )
    return sampler, processors


@functools.lru_cache(maxsize=256)
def _cached_sampler(
    *,
    temperature: float,
    top_p: float,
    min_p: float,
    top_k: int,
    xtc_probability: float,
    xtc_threshold: float,
    xtc_special_tokens: tuple[int, ...],
) -> sample_utils.Sampler:
    return sample_utils.make_sampler(
        temperature,
        top_p=top_p,
        min_p=min_p,
        top_k=top_k,
        xtc_probability=xtc_probability,
        xtc_threshold=xtc_threshold,
        xtc_special_tokens=list(xtc_special_tokens),
    )


def _failure(error: Exception) -> protocol.FailedEvent:
    """The event of a request that failed inside the engine."""
    failure = errors.EngineError(f"{type(error).__name__}: {error}")
    failure.__cause__ = error
    return protocol.FailedEvent(error=failure)
