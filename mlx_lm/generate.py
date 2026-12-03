# Copyright © 2023 Apple Inc.

import argparse
import contextlib
import json
import sys
import time
from collections import deque
from dataclasses import dataclass
from typing import (
    Any,
    Callable,
    Generator,
    List,
    Literal,
    Optional,
    Sequence,
    Tuple,
    Union,
    get_args,
)

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_reduce
from transformers import PreTrainedTokenizer

from .cache import (
    ModelCache,
    load_sequence,
    make_token_storage,
    read_metadata,
)
from .generate_utils import BatchStats
from .generator import Generator as SequenceGenerator
from .processors import load_processor
from .sample_utils import LogitsProcessor, Sampler, greedy_sampler, make_sampler
from .tokenizer_utils import TokenizerWrapper
from .utils import (
    does_model_support_input_embeddings,
    load,
    maybe_set_recommended_wired_limit,
)

DEFAULT_PROMPT = "hello"
DEFAULT_MAX_TOKENS = 100
DEFAULT_TEMP = 0.0
DEFAULT_TOP_P = 1.0
DEFAULT_MIN_P = 0.0
DEFAULT_TOP_K = 0
DEFAULT_XTC_PROBABILITY = 0.0
DEFAULT_XTC_THRESHOLD = 0.1
DEFAULT_MIN_TOKENS_TO_KEEP = 1
DEFAULT_SEED = None
DEFAULT_MODEL = "mlx-community/Llama-3.2-3B-Instruct-4bit"
DEFAULT_QUANTIZED_KV_START = 5000
DEFAULT_PREFILL_STEP_SIZE = 2048
# The new tokens a generation reserves room for; longer outputs grow the caches.
_RESERVED_NEW_TOKENS = 4096


def str2bool(string):
    return string.lower() not in ["false", "f"]


def setup_arg_parser():
    """Set up and return the argument parser."""
    parser = argparse.ArgumentParser(description="LLM inference script")
    parser.add_argument(
        "--model",
        type=str,
        help=(
            "The path to the local model directory or Hugging Face repo. "
            f"If no model is specified, then {DEFAULT_MODEL} is used."
        ),
        default=None,
    )
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Enable trusting remote code for tokenizer",
    )
    parser.add_argument(
        "--adapter-path",
        type=str,
        help="Optional path for the trained adapter weights and config.",
    )
    parser.add_argument(
        "--extra-eos-token",
        type=str,
        default=(),
        nargs="+",
        help="Add tokens in the list of eos tokens that stop generation.",
    )
    parser.add_argument(
        "--system-prompt",
        default=None,
        help="System prompt to be used for the chat template",
    )
    parser.add_argument(
        "--prompt",
        "-p",
        default=DEFAULT_PROMPT,
        help="Message to be processed by the model ('-' reads from stdin)",
    )
    parser.add_argument(
        "--image",
        type=str,
        default=(),
        nargs="+",
        help="Image files for the image placeholders of the prompt, in order.",
    )
    parser.add_argument(
        "--prefill-response",
        default=None,
        help="Prefill response to be used for the chat template",
    )
    parser.add_argument(
        "--max-tokens",
        "-m",
        type=int,
        default=DEFAULT_MAX_TOKENS,
        help="Maximum number of tokens to generate",
    )
    parser.add_argument(
        "--temp", type=float, default=DEFAULT_TEMP, help="Sampling temperature"
    )
    parser.add_argument(
        "--top-p", type=float, default=DEFAULT_TOP_P, help="Sampling top-p"
    )
    parser.add_argument(
        "--min-p", type=float, default=DEFAULT_MIN_P, help="Sampling min-p"
    )
    parser.add_argument(
        "--top-k", type=int, default=DEFAULT_TOP_K, help="Sampling top-k"
    )
    parser.add_argument(
        "--xtc-probability",
        type=float,
        default=DEFAULT_XTC_PROBABILITY,
        help="Probability of XTC sampling to happen each next token",
    )
    parser.add_argument(
        "--xtc-threshold",
        type=float,
        default=DEFAULT_XTC_THRESHOLD,
        help="Threshold the probs of each next token candidate to be sampled by XTC",
    )
    parser.add_argument(
        "--min-tokens-to-keep",
        type=int,
        default=DEFAULT_MIN_TOKENS_TO_KEEP,
        help="Minimum tokens to keep for min-p sampling.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help="PRNG seed",
    )
    parser.add_argument(
        "--ignore-chat-template",
        action="store_true",
        help="Use the raw prompt without the tokenizer's chat template.",
    )
    parser.add_argument(
        "--use-default-chat-template",
        action="store_true",
        help="Use the default chat template",
    )
    parser.add_argument(
        "--chat-template-config",
        help="Additional config for `apply_chat_template`. Should be a dictionary of"
        " string keys to values represented as a JSON decodable string.",
        default=None,
    )
    parser.add_argument(
        "--verbose",
        type=str2bool,
        default=True,
        help="Log verbose output when 'True' or 'T' or only print the response when 'False' or 'F'",
    )
    parser.add_argument(
        "--max-kv-size",
        type=int,
        help="Set the maximum key-value cache size",
        default=None,
    )
    parser.add_argument(
        "--prefill-step-size",
        type=int,
        default=DEFAULT_PREFILL_STEP_SIZE,
        help="Number of prompt tokens to process at a time. Smaller values "
        f"lower peak memory during prefill (default: {DEFAULT_PREFILL_STEP_SIZE})",
    )
    parser.add_argument(
        "--prompt-cache-file",
        type=str,
        default=None,
        help="A file containing saved KV caches to avoid recomputing them",
    )
    parser.add_argument(
        "--quantize-activations",
        "-qa",
        action="store_true",
        help="Quantize activations using the same quantization config as the corresponding layer.",
    )
    parser.add_argument(
        "--kv-bits",
        type=int,
        help="Number of bits for KV cache quantization. Defaults to no quantization.",
        default=None,
    )
    parser.add_argument(
        "--kv-group-size",
        type=int,
        help="Group size for KV cache quantization.",
        default=64,
    )
    parser.add_argument(
        "--quantized-kv-start",
        help="When --kv-bits is set, start quantizing the KV cache "
        "from this step onwards.",
        type=int,
        default=DEFAULT_QUANTIZED_KV_START,
    )
    parser.add_argument(
        "--draft-model",
        type=str,
        help="A model to be used for speculative decoding.",
        default=None,
    )
    parser.add_argument(
        "--num-draft-tokens",
        type=int,
        help="Number of tokens to draft when using speculative decoding.",
        default=3,
    )
    return parser


# A stream on the default device just for generation
generation_stream = mx.new_thread_local_stream(mx.default_device())


@contextlib.contextmanager
def wired_limit(model: nn.Module, streams: Optional[List[mx.Stream]] = None):
    """
    A context manager to temporarily change the wired limit.

    Note, the wired limit should not be changed during an async eval.  If an
    async eval could be running pass in the streams to synchronize with prior
    to exiting the context manager.
    """
    old_limit = maybe_set_recommended_wired_limit()
    if old_limit is None:
        yield
        return

    model_bytes = tree_reduce(
        lambda acc, x: acc + x.nbytes if isinstance(x, mx.array) else acc, model, 0
    )
    max_rec_size = mx.device_info()["max_recommended_working_set_size"]
    if model_bytes > 0.9 * max_rec_size:
        model_mb = model_bytes // 2**20
        max_rec_mb = max_rec_size // 2**20
        print(
            f"[WARNING] Generating with a model that requires {model_mb} MB "
            f"which is close to the maximum recommended size of {max_rec_mb} "
            "MB. This can be slow. See the documentation for possible work-arounds: "
            "https://github.com/ml-explore/mlx-lm/tree/main#large-models"
        )
    try:
        yield
    finally:
        if streams is not None:
            for s in streams:
                mx.synchronize(s)
        else:
            mx.synchronize()
        mx.set_wired_limit(old_limit)


@dataclass
class GenerationResponse:
    """
    The output of :func:`stream_generate`.

    Args:
        text (str): The next segment of decoded text. This can be an empty string.
        token (int): The next token.
        from_draft (bool): Whether the token was generated by the draft model.
        logprobs (mx.array): A vector of log probabilities.
        prompt_tokens (int): The number of tokens in the prompt.
        prompt_tps (float): The prompt processing tokens-per-second.
        generation_tokens (int): The number of generated tokens.
        generation_tps (float): The tokens-per-second for generation.
        peak_memory (float): The peak memory used so far in GB.
        finish_reason (str): The reason the response is being sent: "length", "stop" or `None`
    """

    text: str
    token: int
    logprobs: mx.array
    from_draft: bool
    prompt_tokens: int
    prompt_tps: float
    generation_tokens: int
    generation_tps: float
    peak_memory: float
    finish_reason: Optional[str] = None


def _continue_one_sequence(prompt_cache: ModelCache) -> None:
    """Allocate the sequence generation continues, unless the cache holds it."""
    if prompt_cache.num_sequences == 0:
        prompt_cache.allocate_sequence()
    elif prompt_cache.num_sequences > 1:
        raise ValueError(
            "Generation continues one sequence, but the cache holds "
            f"{prompt_cache.num_sequences}."
        )


def _reserved_new_tokens(max_tokens: int) -> int:
    """How many new tokens to make room for up front; -1 sets no maximum."""
    if max_tokens < 0:
        return _RESERVED_NEW_TOKENS
    return min(max_tokens, _RESERVED_NEW_TOKENS)


def generate_step(
    prompt: mx.array,
    model: nn.Module,
    stream: mx.Stream | mx.ThreadLocalStream = generation_stream,
    *,
    max_tokens: int = 256,
    sampler: Optional[Sampler] = None,
    logits_processors: Optional[List[LogitsProcessor]] = None,
    max_kv_size: Optional[int] = None,
    prompt_cache: ModelCache | None = None,
    prefill_step_size: int = 2048,
    kv_bits: Optional[int] = None,
    kv_group_size: int = 64,
    quantized_kv_start: int = DEFAULT_QUANTIZED_KV_START,
    prompt_progress_callback: Optional[Callable[[int, int], None]] = None,
    input_embeddings: Optional[mx.array] = None,
) -> Generator[Tuple[mx.array, mx.array], None, None]:
    """
    A generator producing token ids based on the given prompt from the model.

    Args:
        prompt (mx.array): The input prompt.
        model (nn.Module): The model to use for generation.
        max_tokens (int): The maximum number of tokens. Use``-1`` for an infinite
          generator. Default: ``256``.
        sampler (Sampler, optional): A sampler for sampling a
          token from a vector of log probabilities. Default: ``None``.
        logits_processors (List[LogitsProcessor], optional):
          A list of functions that take tokens and logits and return the processed
          logits. Default: ``None``.
        max_kv_size (int, optional): Maximum size of the key-value cache. Old
          entries (except the first 4 tokens) will be overwritten.
        prompt_cache (ModelCache, optional): A pre-computed prompt cache,
          updated in place, holding no sequence or the one to continue.
          Default: a new cache with ``max_kv_size`` and ``kv_bits``; a given
          ``ModelCache`` has them from the token storage it was made with.
        prefill_step_size (int): Step size for processing the prompt.
        kv_bits (int, optional): Number of bits to use for KV cache quantization.
          None implies no cache quantization. Default: ``None``.
        kv_group_size (int): Group size for KV cache quantization. Default: ``64``.
        quantized_kv_start (int): Step to begin using a quantized KV cache.
           when ``kv_bits`` is non-None. Default: ``5000``.
        prompt_progress_callback (Callable[[int, int], None]): A call-back which takes the
           prompt tokens processed so far and the total number of prompt tokens.
        input_embeddings (mx.array, optional): Input embeddings to use instead of or in
          conjunction with prompt tokens. Default: ``None``.

    Yields:
        Tuple[mx.array, mx.array]: One token and a vector of log probabilities.
    """
    if input_embeddings is not None:
        if not does_model_support_input_embeddings(model):
            raise ValueError("Model does not support input embeddings.")
        elif len(prompt) > 0 and len(prompt) != len(input_embeddings):
            raise ValueError(
                f"When providing input_embeddings, their sequence length ({len(input_embeddings)}) "
                f"must match the sequence length of the prompt ({len(prompt)}), or the "
                "prompt must be empty."
            )
    elif len(prompt) == 0:
        raise ValueError(
            "Either input_embeddings or prompt (or both) must be provided."
        )

    tokens = None

    # A first forward that reads arrays made on another stream is slower.
    with mx.stream(stream):
        if prompt_cache is None:
            token_storage = make_token_storage(
                max_kv_size=max_kv_size,
                bits=kv_bits,
                group_size=kv_group_size,
                quantize_from=quantized_kv_start,
            )
            prompt_cache = model.create_cache(token_storage=token_storage)
        elif kv_bits is not None or max_kv_size is not None:
            raise ValueError(
                "A given ModelCache has its size cap and encoding from the "
                "token storage it was made with: give max_kv_size and kv_bits "
                "to that instead."
            )
        _continue_one_sequence(prompt_cache)
        num_prompt = (
            len(input_embeddings) if input_embeddings is not None else len(prompt)
        )
        # Room for the prompt and the first new tokens.
        num_new = _reserved_new_tokens(max_tokens)
        prompt_cache.reserve(prompt_cache.lengths[0] + num_prompt + num_new)

    prompt_progress_callback = prompt_progress_callback or (lambda *_: None)

    sampler = sampler or greedy_sampler

    def _model_call(input_tokens: mx.array, input_embeddings: Optional[mx.array]):
        num_tokens = input_tokens.shape[1]
        if input_embeddings is not None:
            num_tokens = input_embeddings.shape[1]
        cache = prompt_cache.allocate_tokens(num_tokens=num_tokens)
        if input_embeddings is not None:
            return model(input_tokens, cache=cache, input_embeddings=input_embeddings)
        else:
            return model(input_tokens, cache=cache)

    def _step(input_tokens: mx.array, input_embeddings: Optional[mx.array] = None):
        nonlocal tokens

        with mx.stream(stream):
            logits = _model_call(
                input_tokens=input_tokens[None],
                input_embeddings=(
                    input_embeddings[None] if input_embeddings is not None else None
                ),
            )

            logits = logits[:, -1, :]

            if logits_processors and len(input_tokens) > 0:
                tokens = (
                    mx.concat([tokens, input_tokens])
                    if tokens is not None
                    else input_tokens
                )
                for processor in logits_processors:
                    logits = processor(tokens, logits)

            logprobs = logits - mx.logsumexp(logits, keepdims=True)
            sampled = sampler(logprobs)
            return sampled, logprobs.squeeze(0)

    with mx.stream(stream):
        total_prompt_tokens = (
            len(input_embeddings) if input_embeddings is not None else len(prompt)
        )
        prompt_processed_tokens = 0
        prompt_progress_callback(prompt_processed_tokens, total_prompt_tokens)
        while total_prompt_tokens - prompt_processed_tokens > 1:
            remaining = (total_prompt_tokens - prompt_processed_tokens) - 1
            n_to_process = min(prefill_step_size, remaining)
            processed = prompt[:n_to_process]
            _model_call(
                input_tokens=processed[None],
                input_embeddings=(
                    input_embeddings[:n_to_process][None]
                    if input_embeddings is not None
                    else None
                ),
            )
            mx.eval(prompt_cache.state)
            if logits_processors and len(processed) > 0:
                tokens = (
                    mx.concat([tokens, processed]) if tokens is not None else processed
                )
            prompt_processed_tokens += n_to_process
            prompt_progress_callback(prompt_processed_tokens, total_prompt_tokens)
            prompt = prompt[n_to_process:]
            input_embeddings = (
                input_embeddings[n_to_process:]
                if input_embeddings is not None
                else input_embeddings
            )
            mx.clear_cache()

        y, logprobs = _step(input_tokens=prompt, input_embeddings=input_embeddings)
        mx.async_eval(y, logprobs)

        n = 0
        while True:
            if n != max_tokens:
                next_y, next_logprobs = _step(y)
                mx.async_eval(next_y, next_logprobs)
            if n == 0:
                mx.eval(y)
                prompt_progress_callback(total_prompt_tokens, total_prompt_tokens)
            if n == max_tokens:
                break
            yield y.item(), logprobs
            if n % 256 == 0:
                mx.clear_cache()
            y, logprobs = next_y, next_logprobs
            n += 1


def speculative_generate_step(
    prompt: mx.array,
    model: nn.Module,
    draft_model: nn.Module,
    stream: mx.Stream | mx.ThreadLocalStream = generation_stream,
    *,
    num_draft_tokens: int = 2,
    max_tokens: int = 256,
    sampler: Optional[Sampler] = None,
    logits_processors: Optional[List[LogitsProcessor]] = None,
    prompt_cache: ModelCache | None = None,
    draft_cache: ModelCache | None = None,
    prefill_step_size: int = 512,
    kv_bits: Optional[int] = None,
    kv_group_size: int = 64,
    quantized_kv_start: int = DEFAULT_QUANTIZED_KV_START,
) -> Generator[Tuple[mx.array, mx.array, bool], None, None]:
    """
    A generator producing token ids based on the given prompt from the model.

    Args:
        prompt (mx.array): The input prompt.
        model (nn.Module): The model to use for generation.
        draft_model (nn.Module): The draft model for speculative decoding.
        num_draft_tokens (int, optional): The number of draft tokens for
          speculative decoding. Default: ``2``.
        max_tokens (int): The maximum number of tokens. Use``-1`` for an infinite
          generator. Default: ``256``.
        sampler (Sampler, optional): A sampler for sampling a
          token from a vector of log probabilities. Default: ``None``.
        logits_processors (List[LogitsProcessor], optional):
          A list of functions that take tokens and logits and return the processed
          logits. Default: ``None``.
        prompt_cache (ModelCache, optional): The model's cache, as for
          :func:`generate_step`, able to roll back ``num_draft_tokens``.
          Default: a new ``ModelCache`` with ``kv_bits``.
        draft_cache (ModelCache, optional): The draft model's cache, able to
          roll back ``num_draft_tokens - 1`` and holding as many tokens as
          ``prompt_cache``. Default: a new ``ModelCache`` with ``kv_bits``.
        prefill_step_size (int): Step size for processing the prompt.
        kv_bits (int, optional): Number of bits to use for KV cache quantization,
          in the caches made here. None implies no cache quantization.
          Default: ``None``.
        kv_group_size (int): Group size for KV cache quantization. Default: ``64``.
        quantized_kv_start (int): Step to begin using a quantized KV cache.
           when ``kv_bits`` is non-None. Default: ``5000``.

    Yields:
        Tuple[mx.array, mx.array, bool]: One token, a vector of log probabilities,
          and a bool indicating if the token was generated by the draft model
    """

    y = prompt.astype(mx.uint32)
    prev_tokens = y[:-1] if logits_processors else None

    if kv_bits is not None and (prompt_cache is not None or draft_cache is not None):
        raise ValueError(
            "A given ModelCache has its encoding from the token storage it "
            "was made with: give kv_bits to that instead."
        )

    # The model drops up to every draft token, the drafter one fewer.
    model_rollback = num_draft_tokens
    draft_rollback = max(num_draft_tokens - 1, 0)
    storage_options = {
        "bits": kv_bits,
        "group_size": kv_group_size,
        "quantize_from": quantized_kv_start,
    }
    token_storage = make_token_storage(max_rollback=model_rollback, **storage_options)
    draft_storage = make_token_storage(max_rollback=draft_rollback, **storage_options)
    # A first forward that reads arrays made on another stream is slower.
    with mx.stream(stream):
        model_cache = (
            model.create_cache(token_storage=token_storage)
            if prompt_cache is None
            else prompt_cache
        )
        if draft_cache is None:
            draft_cache = draft_model.create_cache(token_storage=draft_storage)
        for cache in (model_cache, draft_cache):
            _continue_one_sequence(cache)
        if model_cache.lengths != draft_cache.lengths:
            raise ValueError(
                f"The prompt_cache holds {model_cache.lengths[0]} tokens and the "
                f"draft_cache {draft_cache.lengths[0]}: speculative decoding "
                "needs both to hold the same tokens."
            )

        needs = ((model_cache, model_rollback), (draft_cache, draft_rollback))
        # Room for the prompt, the first new tokens and the drafts past them.
        num_new = len(prompt) + _reserved_new_tokens(max_tokens) + num_draft_tokens
        for cache, needed in needs:
            limit = cache.max_rollback
            if limit is not None and limit < needed:
                raise ValueError(
                    f"Speculative decoding rolls back up to {needed} tokens, "
                    f"but the cache rolls back at most {limit}."
                )
            cache.reserve(cache.lengths[0] + num_new)

    sampler = sampler or greedy_sampler

    def _process_and_sample(tokens, logits):
        if logits_processors:
            for processor in logits_processors:
                logits = processor(tokens, logits)

        logprobs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        y = sampler(logprobs)
        return y, logprobs

    def _step(model, cache, y, n_predict=1):
        logits = model(y[None], cache=cache.allocate_tokens(num_tokens=y.size))
        logits = logits[:, -n_predict:, :]

        if logits_processors:
            nonlocal prev_tokens
            out_y, out_logprobs = [], []
            if n_predict > 1:
                y = y[: -(n_predict - 1)]
            for i in range(n_predict):
                prev_tokens = (
                    mx.concatenate([prev_tokens, y]) if prev_tokens is not None else y
                )
                y, logprobs = _process_and_sample(prev_tokens, logits[:, i, :])
                out_y.append(y)
                out_logprobs.append(logprobs)
            return mx.concatenate(out_y, axis=0), mx.concatenate(out_logprobs, axis=0)
        else:
            return _process_and_sample(None, logits.squeeze(0))

    def _prefill(model, cache, y):
        while y.size > 1:
            n_to_process = min(prefill_step_size, y.size - 1)
            model(
                y[:n_to_process][None],
                cache=cache.allocate_tokens(num_tokens=n_to_process),
            )
            mx.eval(cache.state)
            y = y[n_to_process:]
            mx.clear_cache()
        return y

    def _rewind_cache(num_draft, num_accept):
        model_cache.rollback((num_draft - num_accept,))
        draft_cache.rollback((max(num_draft - num_accept - 1, 0),))

    def _draft_generate(y, num_draft):
        if num_draft == 0:
            return mx.array([], mx.uint32)
        ys = []
        for _ in range(num_draft):
            y, _ = _step(draft_model, draft_cache, y)
            mx.async_eval(y)
            ys.append(y)
        return mx.concatenate(ys)

    with mx.stream(stream):
        draft_y = _prefill(draft_model, draft_cache, y)
        y = _prefill(model, model_cache, y)

        ntoks = 0
        # Set these so the finally block doesn't raise
        num_draft = 0
        n = 0
        try:
            while True:
                num_draft = min(max_tokens - ntoks, num_draft_tokens)
                draft_tokens = _draft_generate(draft_y, num_draft)
                if prev_tokens is not None:
                    prev_tokens = prev_tokens[
                        : prev_tokens.size - y.size - num_draft + 1
                    ]
                y = mx.concatenate([y, draft_tokens])
                tokens, logprobs = _step(model, model_cache, y, num_draft + 1)
                mx.eval(tokens, draft_tokens)
                draft_tokens = draft_tokens.tolist()
                tokens = tokens.tolist()
                n = 0
                while n < num_draft:
                    tn, dtn, lpn = tokens[n], draft_tokens[n], logprobs[n]
                    if tn != dtn:
                        break
                    n += 1
                    ntoks += 1
                    yield tn, lpn, True
                    if ntoks == max_tokens:
                        break
                if ntoks < max_tokens:
                    ntoks += 1
                    yield tokens[n], logprobs[n], False

                if ntoks == max_tokens:
                    break

                y = mx.array([tokens[n]], mx.uint32)
                draft_y = y

                # If we accepted all the draft tokens, include the last
                # draft token in the next draft step since it hasn't been
                # processed yet by the draft model
                if n == num_draft:
                    draft_y = mx.concatenate(
                        [mx.array(draft_tokens[-1:], mx.uint32), draft_y]
                    )

                if prev_tokens is not None and num_draft > 0:
                    prev_tokens = prev_tokens[: -max(num_draft - n, 1)]
                _rewind_cache(num_draft, n)
        finally:
            _rewind_cache(num_draft, n)


def stream_generate(
    model: nn.Module,
    tokenizer: Union[PreTrainedTokenizer, TokenizerWrapper],
    prompt: Union[str, mx.array, List[int]],
    max_tokens: int = 256,
    draft_model: Optional[nn.Module] = None,
    stream: mx.Stream | mx.ThreadLocalStream = generation_stream,
    **kwargs,
) -> Generator[GenerationResponse, None, None]:
    """
    A generator producing text based on the given prompt from the model.

    Args:
        model (nn.Module): The model to use for generation.
        tokenizer (PreTrainedTokenizer): The tokenizer.
        prompt (Union[str, mx.array, List[int]]): The input prompt string or
          integer tokens.
        max_tokens (int): The maximum number of tokens to generate.
          Default: ``256``.
        draft_model (Optional[nn.Module]): An optional draft model. If provided
          then speculative decoding is used. The draft model must use the same
          tokenizer as the main model. Default: ``None``.
        kwargs: The remaining options get passed to :func:`generate_step`.
          See :func:`generate_step` for more details.

    Yields:
        GenerationResponse: An instance containing the generated text segment and
            associated metadata. See :class:`GenerationResponse` for details.
    """
    if max_tokens == 0:
        raise ValueError(
            "Maximum number of tokens must be non-zero (use -1 for no limit)."
        )

    if not isinstance(tokenizer, TokenizerWrapper):
        tokenizer = TokenizerWrapper(tokenizer)

    if not isinstance(prompt, mx.array):
        if isinstance(prompt, str):
            # Try to infer if special tokens are needed
            add_special_tokens = tokenizer.bos_token is None or not prompt.startswith(
                tokenizer.bos_token
            )
            prompt = tokenizer.encode(prompt, add_special_tokens=add_special_tokens)
        prompt = mx.array(prompt)

    detokenizer = tokenizer.detokenizer

    kwargs["max_tokens"] = max_tokens

    if draft_model is None:
        kwargs.pop("num_draft_tokens", None)
        kwargs.pop("draft_cache", None)
        token_generator = generate_step(prompt, model, stream, **kwargs)
        # from_draft always false for non-speculative generation
        token_generator = (
            (token, logprobs, False) for token, logprobs in token_generator
        )
    else:
        kwargs.pop("max_kv_size", None)
        kwargs.pop("prompt_progress_callback", None)
        if kwargs.pop("input_embeddings", None) is not None:
            raise ValueError("Speculative decoding does not support input embeddings.")
        token_generator = speculative_generate_step(
            prompt, model, draft_model, stream, **kwargs
        )
    with wired_limit(model, [stream]):
        tic = time.perf_counter()
        for n, (token, logprobs, from_draft) in enumerate(token_generator):
            if n == 0:
                prompt_time = time.perf_counter() - tic
                prompt_tps = prompt.size / prompt_time
                tic = time.perf_counter()
            if token in tokenizer.eos_token_ids:
                break

            detokenizer.add_token(token)
            if (n + 1) == max_tokens:
                break

            yield GenerationResponse(
                text=detokenizer.last_segment,
                token=token,
                logprobs=logprobs,
                from_draft=from_draft,
                prompt_tokens=prompt.size,
                prompt_tps=prompt_tps,
                generation_tokens=n + 1,
                generation_tps=(n + 1) / (time.perf_counter() - tic),
                peak_memory=mx.get_peak_memory() / 1e9,
                finish_reason=None,
            )

        detokenizer.finalize()
        yield GenerationResponse(
            text=detokenizer.last_segment,
            token=token,
            logprobs=logprobs,
            from_draft=from_draft,
            prompt_tokens=prompt.size,
            prompt_tps=prompt_tps,
            generation_tokens=n + 1,
            generation_tps=(n + 1) / (time.perf_counter() - tic),
            peak_memory=mx.get_peak_memory() / 1e9,
            finish_reason="stop" if token in tokenizer.eos_token_ids else "length",
        )


def generate(
    model: nn.Module,
    tokenizer: Union[PreTrainedTokenizer, TokenizerWrapper],
    prompt: Union[str, List[int]],
    verbose: bool = False,
    **kwargs,
) -> str:
    """
    Generate a complete response from the model.

    Args:
       model (nn.Module): The language model.
       tokenizer (PreTrainedTokenizer): The tokenizer.
       prompt (Union[str, List[int]]): The input prompt string or integer tokens.
       verbose (bool): If ``True``, print tokens and timing information.
           Default: ``False``.
       kwargs: The remaining options get passed to :func:`stream_generate`.
          See :func:`stream_generate` for more details.
    """
    if verbose:
        print("=" * 10)

    text = ""
    for response in stream_generate(model, tokenizer, prompt, **kwargs):
        if verbose:
            print(response.text, end="", flush=True)
        text += response.text

    if verbose:
        print()
        print("=" * 10)
        if len(text) == 0:
            print("No text generated for this prompt")
            return
        print(
            f"Prompt: {response.prompt_tokens} tokens, "
            f"{response.prompt_tps:.3f} tokens-per-sec"
        )
        print(
            f"Generation: {response.generation_tokens} tokens, "
            f"{response.generation_tps:.3f} tokens-per-sec"
        )
        print(f"Peak memory: {response.peak_memory:.3f} GB")
    return text


def _build_trie(sequences: Sequence[Any]) -> dict:
    """Build an Aho-Corasick trie from the provided sequences

    See https://en.wikipedia.org/wiki/Aho–Corasick_algorithm . Nodes keep their
    depth in ``__depth__``.
    """
    trie = {}
    for idx, seq in enumerate(sequences):
        node = trie
        try:
            for depth, tok in enumerate(seq, 1):
                node = node.setdefault(tok, {"__depth__": depth})
            if node is trie:
                # An empty pattern would make the root match every token.
                continue
            node["__match__"] = (tuple(seq), idx)
        except TypeError:
            node = node.setdefault(seq, {"__depth__": 1})
            node["__match__"] = ((seq,), idx)

    # BFS to set failure links and propagate matches.
    queue = deque()
    for key, child in trie.items():
        if key == "__match__":
            continue
        child["__fail__"] = trie
        queue.append(child)
    while queue:
        parent = queue.popleft()
        for key, child in parent.items():
            if key in ("__fail__", "__match__", "__depth__"):
                continue
            queue.append(child)
            fail = parent["__fail__"]
            while key not in fail and fail is not trie:
                fail = fail["__fail__"]
            child["__fail__"] = fail[key] if key in fail else trie
            if "__match__" not in child and "__match__" in child["__fail__"]:
                child["__match__"] = child["__fail__"]["__match__"]
    return trie


class StopSequences:
    """An immutable Aho-Corasick automaton over stop sequences.

    Any matched sequence signals stop. A :class:`StopSequences.Matcher` holds
    one stream's position in it.
    """

    class Matcher:
        """A position in a :class:`StopSequences` automaton."""

        def __init__(self, root):
            self._root = root
            self._node = root

        def advance(self, token: int) -> bool:
            """Consume one token. Returns whether a stop sequence completed."""
            node = self._node
            # Fail back until the token continues a match, or we hit the root.
            while token not in node and node is not self._root:
                node = node["__fail__"]
            if token in node:
                node = node[token]
            self._node = node
            return node.get("__match__") is not None

    def __init__(self, stop_sequences: Optional[Sequence[Sequence[int]]] = None):
        self._root = _build_trie(stop_sequences) if stop_sequences else {}

    def matcher(self) -> "StopSequences.Matcher":
        """A fresh matcher at the start of this automaton."""
        return self.Matcher(self._root)


TextState = Literal["normal", "reasoning", "tool", "stop", "header"]


def _check_state(state: str) -> None:
    if state not in get_args(TextState):
        raise ValueError(f"Unknown state {state!r}.")


class TextStateMachine:
    """Split streamed text into content, reasoning and tool calls.

    ``transitions`` maps a state to its ``(marker, next_state)`` pairs, where a
    ``next_state`` of ``None`` returns to the previous state. Markers match on
    text, so a marker split over tokens still matches.

    ``normal`` text is the content, ``reasoning`` text the reasoning and each
    visit to ``tool`` one tool call. ``stop`` ends the text: the reader is
    then ``stopped``. The text of ``header``, for the headers of a response
    format, is dropped. So are the newlines after a reasoning block or a tool
    call.

    Example:

        sm = TextStateMachine(
            {
                "normal": [("<think>", "reasoning"), ("<tool_call>", "tool")],
                "reasoning": [("</think>", "normal")],
                "tool": [("</tool_call>", "normal")],
            }
        )
        reader = sm.reader(state="normal")
        reader.feed("<think>Hmm.</think>Hi<tool_call>{}</tool_call>")
        # Delta(content="Hi", reasoning="Hmm.", tool_calls=("{}",))
    """

    @dataclass(frozen=True)
    class Delta:
        """New response text, as in a chat completion delta."""

        content: str = ""
        reasoning: str = ""
        tool_calls: tuple[str, ...] = ()

        def __add__(self, other: "TextStateMachine.Delta") -> "TextStateMachine.Delta":
            return TextStateMachine.Delta(
                content=self.content + other.content,
                reasoning=self.reasoning + other.reasoning,
                tool_calls=self.tool_calls + other.tool_calls,
            )

    class Reader:
        """One stream's position in a :class:`TextStateMachine`."""

        def __init__(self, machine: "TextStateMachine", *, state: TextState):
            _check_state(state)
            self._states = machine._states
            self._held = ""
            self._tool = ""
            self._previous = state
            self._after_block = False
            self._stop_word: str | None = None
            self._enter(state)

        @property
        def stopped(self) -> bool:
            return self._state == "stop"

        @property
        def stop_word(self) -> str | None:
            """The marker that moved the reader to ``stop``; None before."""
            return self._stop_word

        def _enter(self, state: TextState) -> None:
            self._state = state
            self._root, self._next = self._states.get(state, ({}, []))
            self._node = self._root

        def _add(
            self, delta: "TextStateMachine.Delta", text: str
        ) -> "TextStateMachine.Delta":
            if self._state == "normal":
                if self._after_block:
                    text = text.lstrip("\r\n")
                    if text:
                        self._after_block = False
                return delta + TextStateMachine.Delta(content=text)
            if self._state == "reasoning":
                return delta + TextStateMachine.Delta(reasoning=text)
            if self._state == "tool":
                self._tool += text
            # Text after a stop is dropped.
            return delta

        def _move(
            self, delta: "TextStateMachine.Delta", state: TextState | None
        ) -> "TextStateMachine.Delta":
            """``None`` is the previous state. Leaving ``tool`` closes the call."""
            if state is None:
                state = self._previous
            if state != self._state:
                if self._state == "tool":
                    delta = self._close_tool_call(delta)
                blocks = ("reasoning", "tool")
                self._after_block = state == "normal" and self._state in blocks
                self._previous = self._state
            self._enter(state)
            return delta

        def _close_tool_call(
            self, delta: "TextStateMachine.Delta"
        ) -> "TextStateMachine.Delta":
            tool_call = self._tool.strip()
            self._tool = ""
            if tool_call:
                delta += TextStateMachine.Delta(tool_calls=(tool_call,))
            return delta

        def feed(self, text: str) -> "TextStateMachine.Delta":
            """Read a chunk. Text that can still start a marker is held back."""
            delta = TextStateMachine.Delta()
            start = len(self._held)
            text = self._held + text
            begin = 0
            for i in range(start, len(text)):
                ch = text[i]
                node = self._node
                while ch not in node and node is not self._root:
                    node = node["__fail__"]
                self._node = node.get(ch, self._root)
                match = self._node.get("__match__")
                if match is not None:
                    before = text[begin : i + 1 - len(match[0])]
                    delta = self._add(delta, before)
                    delta = self._move(delta, self._next[match[1]])
                    if self.stopped:
                        self._stop_word = "".join(match[0])
                    begin = i + 1
            end = len(text) - self._node.get("__depth__", 0)
            delta = self._add(delta, text[begin:end])
            self._held = text[end:]
            return delta

        def finish(self, text: str = "") -> "TextStateMachine.Delta":
            """Read the last chunk, release the held text and close a tool call."""
            delta = self.feed(text)
            delta = self._add(delta, self._held)
            self._held = ""
            self._node = self._root
            return self._close_tool_call(delta)

    def __init__(
        self, transitions: dict[TextState, Sequence[tuple[str, TextState | None]]]
    ):
        # Per state: its marker trie and next states.
        self._states = {}
        for state, edges in transitions.items():
            _check_state(state)
            for _, next_state in edges:
                if next_state is not None:
                    _check_state(next_state)
            markers = [marker for marker, _ in edges]
            self._states[state] = (_build_trie(markers), [dst for _, dst in edges])

    def reader(self, *, state: TextState = "normal") -> "TextStateMachine.Reader":
        """A fresh reader that starts in ``state``."""
        return self.Reader(self, state=state)

    @classmethod
    def from_stop_words(cls, stop_words: Sequence[str]) -> "TextStateMachine":
        """A TextStateMachine whose stop words end the text."""
        return cls({"normal": [(w, "stop") for w in stop_words]})

    @classmethod
    def from_tokenizer(
        cls, tokenizer: TokenizerWrapper, *, tool_calls: bool = True
    ) -> "TextStateMachine":
        """A TextStateMachine with the markers of a tokenizer.

        With ``tool_calls=False``, ``tool_call_start`` does not start a tool
        call, but the transitions of a response format still can.
        """
        transitions = {}

        if tokenizer.has_thinking:
            transitions.setdefault("normal", []).append(
                (tokenizer.think_start, "reasoning")
            )
            transitions["reasoning"] = [(tokenizer.think_end, "normal")]

        if tokenizer.has_tool_calling:
            # A response format that goes to "tool" decides where calls start.
            targets = set()
            for edges in tokenizer.response_transitions.values():
                targets.update(dst for _, dst in edges)
            if tool_calls and "tool" not in targets:
                transitions.setdefault("normal", []).append(
                    (tokenizer.tool_call_start, "tool")
                )
            if tool_calls and tokenizer.has_thinking:
                transitions["reasoning"].append((tokenizer.tool_call_start, "tool"))
            # Back to the state the tool call started in.
            transitions["tool"] = (
                [(tokenizer.tool_call_end, None)] if tokenizer.tool_call_end else []
            )

        if tokenizer.structural_markers:
            for w in tokenizer.structural_markers:
                transitions.setdefault("normal", []).append((w, "normal"))

        for state, edges in tokenizer.response_transitions.items():
            transitions.setdefault(state, []).extend(edges)

        return cls(transitions)


@dataclass
class BatchResponse:
    """
    A data object to hold a batch generation response.

    Args:
        texts (List[str]): The generated text for each prompt.
        stats (BatchStats): Statistics about the generation.
        token_ids (Optional[List[List[int]]]): The generated token IDs for each
            prompt. Only present when ``return_token_ids=True``.
        logprobs (Optional[List[List[float]]]): The per-token log-probabilities
            of the sampled tokens for each prompt. Only present when
            ``return_logprobs=True``.
    """

    texts: List[str]
    stats: BatchStats
    token_ids: Optional[List[List[int]]] = None
    logprobs: Optional[List[List[float]]] = None


def batch_generate(
    model,
    tokenizer,
    prompts: List[List[int]],
    max_tokens: Union[int, List[int]] = 128,
    verbose: bool = False,
    return_token_ids: bool = False,
    return_logprobs: bool = False,
    sampler: Optional[Sampler] = None,
    logits_processors: Optional[List[LogitsProcessor]] = None,
    max_kv_size: Optional[int] = None,
    **kwargs,
) -> BatchResponse:
    """
    Generate responses for the given batch of prompts.

    Args:
        model (nn.Module): The language model.
        tokenizer (PreTrainedTokenizer): The tokenizer.
        prompts (List[List[int]]): The input prompts.
        max_tokens (Union[int, List[int]]): Maximum number of output tokens.
            This can be per prompt if a list is provided.
        verbose (bool): If ``True``, print tokens and timing information.
            Default: ``False``.
        return_token_ids (bool): Return the generated token IDs in the batch
            responses. Default: ``False``.
        return_logprobs (bool): Return the per-token log-probability of the
            sampled token for each generated token. Default: ``False``.
        sampler (Sampler, optional): A sampler for sampling a token from log
            probabilities. Default: ``None``.
        logits_processors (List[LogitsProcessor], optional): Logits processors
            applied to every sequence. Default: ``None``.
        max_kv_size (int, optional): Maximum KV cache length. Default: ``None``.
        kwargs: The remaining options get passed to
            :class:`mlx_lm.generator.Generator`.
    """
    if max_kv_size is not None:
        if "token_storage" in kwargs:
            raise ValueError(
                "Give max_kv_size to token_storage instead of passing both."
            )
        kwargs["token_storage"] = make_token_storage(max_kv_size=max_kv_size)

    num_samples = len(prompts)
    if isinstance(max_tokens, int):
        max_tokens_list = [max_tokens] * num_samples
    else:
        max_tokens_list = list(max_tokens)
        if len(max_tokens_list) != num_samples:
            raise ValueError(
                f"max_tokens must have one entry per prompt: expected "
                f"{num_samples}, got {len(max_tokens_list)}."
            )

    if num_samples == 0:
        stats = BatchStats(peak_memory=mx.get_peak_memory() / 1e9)
        return BatchResponse(
            texts=[],
            stats=stats,
            token_ids=[] if return_token_ids else None,
            logprobs=[] if return_logprobs else None,
        )

    eos_token_ids = set(tokenizer.eos_token_ids)
    processors = tuple(logits_processors) if logits_processors else ()
    results = [[] for _ in range(num_samples)]
    logprob_results = [[] for _ in range(num_samples)] if return_logprobs else None

    fin = 0
    if verbose:
        print(f"[batch_generate] Finished processing 0/{num_samples} ...", end="\r")

    wall_start = time.perf_counter()
    prompt_tokens = sum(len(p) for p in prompts)
    prompt_time = 0.0
    generation_tokens = 0
    generation_steps = 0
    decode_time = 0.0
    prev_did_prefill = False

    with SequenceGenerator(model, **kwargs) as gen:
        for handle, (prompt, limit) in enumerate(
            zip(prompts, max_tokens_list, strict=True)
        ):
            add_kwargs = {
                "tokens": prompt,
                "logits_processors": processors,
                "logprobs": 0 if return_logprobs else None,
                "max_tokens": limit,
            }
            if sampler is not None:
                add_kwargs["sampler"] = sampler
            gen.add(handle, **add_kwargs)

        while len(gen) > 0:
            in_prefill = len(gen) - gen.num_waiting - gen.num_decoding > 0
            tic = time.perf_counter()
            step = gen.step()
            dt = time.perf_counter() - tic

            did_prefill = in_prefill or bool(step.cached)
            if step.cached:
                prompt_tokens -= sum(step.cached.values())
            # The async decode overlaps the previous step's prefill on GPU.
            if did_prefill or prev_did_prefill:
                prompt_time += dt
            elif step.new_tokens:
                decode_time += dt
            prev_did_prefill = did_prefill

            if not step.new_tokens:
                continue

            generation_steps += 1
            to_remove = []
            for item in step.new_tokens:
                generation_tokens += len(item.tokens)
                stopped = False
                for idx, token in enumerate(item.tokens):
                    if token in eos_token_ids:
                        stopped = True
                        break
                    results[item.handle].append(token)
                    if logprob_results is not None:
                        logprob_results[item.handle].append(item.logprobs[idx].logprob)
                if stopped and not item.is_done:
                    to_remove.append(item.handle)
                if stopped or item.is_done:
                    fin += 1
                    if verbose:
                        print(
                            f"[batch_generate] Finished processing {fin}/{num_samples} ...",
                            end="\r",
                        )
            if to_remove:
                gen.remove(to_remove)

    stats = BatchStats(
        prompt_tokens=prompt_tokens,
        prompt_time=prompt_time,
        generation_tokens=generation_tokens,
        generation_steps=generation_steps,
        decode_time=decode_time,
        wall_time=time.perf_counter() - wall_start,
        peak_memory=mx.get_peak_memory() / 1e9,
    )
    if verbose:
        print(f"[batch_generate] Finished processing {fin}/{num_samples}")

    texts = [tokenizer.decode(tokens) for tokens in results]
    token_ids = results if return_token_ids else None
    logprobs = logprob_results if return_logprobs else None
    if verbose:
        print(
            f"[batch_generate] Prompt: {stats.prompt_tokens} tokens, {stats.prompt_tps:.3f} tokens-per-sec"
        )
        print(
            f"[batch_generate] Generation: {stats.generation_tokens} tokens, "
            f"{stats.generation_tps:.3f} tokens-per-sec"
        )
        print(f"[batch_generate] Peak memory: {stats.peak_memory:.3f} GB")
    return BatchResponse(texts, stats, token_ids, logprobs)


def main():
    parser = setup_arg_parser()
    args = parser.parse_args()

    if args.seed is not None:
        mx.random.seed(args.seed)

    # The file names the model and tokenizer, which load next.
    using_cache = args.prompt_cache_file is not None
    if using_cache:
        if args.draft_model is not None:
            raise ValueError(
                "--prompt-cache-file holds the model's cache only; it does not "
                "go with --draft-model."
            )
        metadata = read_metadata(args.prompt_cache_file)
        if "token_storage" not in metadata:
            raise ValueError(
                f"{args.prompt_cache_file} wasn't saved by mlx_lm.cache_prompt."
            )
        storage_options = json.loads(metadata["token_storage"])
        stored_size = storage_options["max_kv_size"]
        if args.max_kv_size is not None and args.max_kv_size != stored_size:
            raise ValueError(
                f"The prompt cache was made with --max-kv-size {stored_size}, "
                f"not {args.max_kv_size}."
            )
        # Loading encodes the stored rows again, so the quantization may change.
        if args.kv_bits is not None:
            storage_options.update(
                bits=args.kv_bits,
                group_size=args.kv_group_size,
                quantize_from=args.quantized_kv_start,
            )

    # Building tokenizer_config
    tokenizer_config = (
        {} if not using_cache else json.loads(metadata["tokenizer_config"])
    )
    tokenizer_config["trust_remote_code"] = args.trust_remote_code

    model_path = args.model
    if using_cache:
        if model_path is None:
            model_path = metadata["model"]
        elif model_path != metadata["model"]:
            raise ValueError(
                f"Providing a different model ({model_path}) than that "
                f"used to create the prompt cache ({metadata['model']}) "
                "is an error."
            )
    model_path = model_path or DEFAULT_MODEL

    model, tokenizer, config = load(
        model_path,
        adapter_path=args.adapter_path,
        tokenizer_config=tokenizer_config,
        model_config={"quantize_activations": args.quantize_activations},
        return_config=True,
        trust_remote_code=args.trust_remote_code,
    )
    for eos_token in args.extra_eos_token:
        tokenizer.add_eos_token(eos_token)

    template_kwargs = {}
    if args.chat_template_config is not None:
        template_kwargs = json.loads(args.chat_template_config)

    prompt = args.prompt.replace("\\n", "\n").replace("\\t", "\t")
    prompt = sys.stdin.read() if prompt == "-" else prompt
    use_chat_template = not args.ignore_chat_template and tokenizer.has_chat_template
    if use_chat_template:
        if args.system_prompt is not None:
            messages = [{"role": "system", "content": args.system_prompt}]
        else:
            messages = []
        messages.append({"role": "user", "content": prompt})

        has_prefill = args.prefill_response is not None
        if has_prefill:
            messages.append({"role": "assistant", "content": args.prefill_response})
        prompt = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            continue_final_message=has_prefill,
            add_generation_prompt=not has_prefill,
            **template_kwargs,
        )

        # Treat the prompt as a suffix assuming that the prefix is in the
        # stored kv cache.
        if using_cache:
            messages[-1]["content"] = "<query>"
            test_prompt = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                continue_final_message=has_prefill,
                add_generation_prompt=not has_prefill,
            )
            prompt = prompt[test_prompt.index("<query>") :]

    if args.image:
        processor = load_processor(config)
        if processor is None:
            raise ValueError(f"The model {model_path} does not take images.")
        from PIL import Image

        images = [np.asarray(Image.open(f).convert("RGB")) for f in args.image]
        prompt, media_inputs = processor(prompt, images=images)
    else:
        media_inputs = {}
    prompt = tokenizer.encode(prompt, add_special_tokens=not use_chat_template)

    if media_inputs:
        input_embeddings = model.embed_inputs(mx.array(prompt), **media_inputs)
        # The prefill runs on another stream: compute the media rows first.
        mx.eval(input_embeddings)
    else:
        input_embeddings = None

    if args.draft_model is not None:
        draft_model, draft_tokenizer = load(args.draft_model)
        if draft_tokenizer.vocab_size != tokenizer.vocab_size:
            raise ValueError("Draft model tokenizer does not match model tokenizer.")
    else:
        draft_model = None
    sampler = make_sampler(
        args.temp,
        args.top_p,
        args.min_p,
        args.min_tokens_to_keep,
        top_k=args.top_k,
        xtc_probability=args.xtc_probability,
        xtc_threshold=args.xtc_threshold,
        xtc_special_tokens=tokenizer.encode("\n") + list(tokenizer.eos_token_ids),
    )
    # A loaded cache is stored as cache_prompt stored it, unless --kv-bits is given.
    prompt_cache = None
    if using_cache:
        token_storage = make_token_storage(**storage_options)
        with mx.stream(generation_stream):
            prompt_cache = model.create_cache(token_storage=token_storage)
            load_sequence(prompt_cache, args.prompt_cache_file)

    response = generate(
        model,
        tokenizer,
        prompt,
        max_tokens=args.max_tokens,
        verbose=args.verbose,
        sampler=sampler,
        max_kv_size=None if using_cache else args.max_kv_size,
        prefill_step_size=args.prefill_step_size,
        prompt_cache=prompt_cache,
        kv_bits=None if using_cache else args.kv_bits,
        kv_group_size=args.kv_group_size,
        quantized_kv_start=args.quantized_kv_start,
        draft_model=draft_model,
        num_draft_tokens=args.num_draft_tokens,
        input_embeddings=input_embeddings,
    )
    if not args.verbose:
        print(response)


if __name__ == "__main__":
    print(
        "Calling `python -m mlx_lm.generate...` directly is deprecated."
        " Use `mlx_lm.generate...` or `python -m mlx_lm generate ...` instead."
    )
    main()
