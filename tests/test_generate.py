# Copyright © 2024 Apple Inc.

import concurrent.futures
import functools
import importlib
import os
import tempfile
import unittest
from types import SimpleNamespace
from typing import List
from unittest import mock

import mlx.core as mx

from mlx_lm import cache_prompt
from mlx_lm.cache import DenseTokenStorage, ModelCache, PrefixCache, QuantizedEncoding
from mlx_lm.generate import (
    GenerationResponse,
    StopSequences,
    TextStateMachine,
    batch_generate,
    generate,
    generate_step,
    speculative_generate_step,
    stream_generate,
)
from mlx_lm.sample_utils import make_logits_processors, make_sampler
from mlx_lm.utils import load
from tests.test_cache import tiny_llama, tiny_qwen3_next


class TestGenerate(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.HF_MODEL_PATH = "mlx-community/Qwen1.5-0.5B-Chat-4bit"
        cls.model, cls.tokenizer = load(cls.HF_MODEL_PATH)
        cls.model.set_dtype(mx.float32)

    def test_generate(self):
        # Simple test that generation runs
        generate(self.model, self.tokenizer, "hello", max_tokens=5, verbose=False)

    def test_generate_step_processor_sees_prefilled_prompt(self):
        # prefill_step_size=2 over a 4-token prompt leaves one token for _step,
        # so the processor only sees the whole prompt if prefill contributes.
        prompt = mx.array([2, 5, 7, 9])
        histories = []

        def record_history(tokens, logits):
            histories.append(tokens.tolist())
            return logits

        list(
            generate_step(
                prompt,
                self.model,
                max_tokens=1,
                prefill_step_size=2,
                logits_processors=[record_history],
            )
        )

        self.assertEqual(histories[0], [2, 5, 7, 9])

    def test_generate_with_logit_bias(self):
        logit_bias = {0: 2000.0, 1: -20.0}
        text = generate(
            self.model,
            self.tokenizer,
            "hello",
            max_tokens=5,
            logits_processors=make_logits_processors(logit_bias),
            verbose=False,
        )
        self.assertEqual(text, "!!!!!")

    def test_stream_generate_max_tokens(self):
        prompt = self.tokenizer.apply_chat_template(
            [{"role": "user", "content": "Write a story about Einstein"}],
            tokenize=True,
            add_generation_prompt=True,
        )

        tokens = []
        for response in stream_generate(
            self.model,
            self.tokenizer,
            prompt,
            max_tokens=4,
        ):
            tokens.append(response.token)
        self.assertEqual(len(tokens), 4)

    def test_generate_with_processor(self):
        init_toks = self.tokenizer.encode("hello")

        all_toks = None

        def logits_processor(toks, logits):
            nonlocal all_toks
            all_toks = toks
            return logits

        generate(
            self.model,
            self.tokenizer,
            "hello",
            max_tokens=5,
            verbose=False,
            logits_processors=[logits_processor],
        )
        self.assertEqual(len(all_toks), len(init_toks) + 5)

    def test_stream_generate_speculative(self):
        # Use same model as draft model, this is not a speed test
        draft_model = self.model

        results: List[GenerationResponse] = []
        drafted: List[bool] = []

        # make a determinate sampler
        sampler = make_sampler(temp=0.0)
        messages = [{"role": "user", "content": "hello"}]
        prompt = self.tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
        )

        for generation_result in stream_generate(
            model=self.model,
            tokenizer=self.tokenizer,
            prompt=prompt,
            max_tokens=5,
            draft_model=draft_model,
            num_draft_tokens=2,
            sampler=sampler,
        ):
            drafted.append(generation_result.from_draft)
            results.append(generation_result)

        self.assertEqual(len(results), 5)
        # since num_draft_tokens is 2 and draft model is the same, the
        # first 2 generations should be drafts, the third should come
        # from the target model, and last two should be drafts
        self.assertEqual(drafted, [True, True, False, True, True])

    def test_speculative_processor_history_matches_generate_step(self):
        # The processor boosts a token picked by a hash of the history, so
        # the tokens match generate_step only if every history matches.
        def processor(tokens, logits):
            idx = hash(tuple(tokens.tolist())) % logits.shape[-1]
            return logits.at[:, idx].add(1000.0)

        model = self.model

        # Always proposes token 0, so the target rejects the drafts.
        class RejectedDraft:
            layers = model.layers

            def create_cache(self, *, token_storage=DenseTokenStorage):
                return model.create_cache(token_storage=token_storage)

            def __call__(self, inputs, cache=None):
                return model(inputs, cache=cache).at[..., 0].add(1e4)

        prompt = mx.array(self.tokenizer.encode("Write a story about Einstein"))
        kwargs = {"max_tokens": 16, "logits_processors": [processor]}
        expected = [t for t, _ in generate_step(prompt, model, **kwargs)]
        for draft in [model, RejectedDraft()]:
            for num_draft_tokens in [0, 2]:
                gen = speculative_generate_step(
                    prompt, model, draft, num_draft_tokens=num_draft_tokens, **kwargs
                )
                self.assertEqual([t for t, _, _ in gen], expected)

    def test_generate_step_with_a_model_cache(self):
        # Two turns in one ModelCache match one fresh turn over the full history.
        turns = [
            mx.array(self.tokenizer.encode("Write a story about Einstein")),
            mx.array(self.tokenizer.encode(" Now a poem about him.")),
        ]
        model_cache = self.model.create_cache()
        turn0 = [
            token
            for token, _ in generate_step(
                turns[0], self.model, max_tokens=8, prompt_cache=model_cache
            )
        ]
        turn1 = [
            token
            for token, _ in generate_step(
                turns[1], self.model, max_tokens=8, prompt_cache=model_cache
            )
        ]

        full_prompt = mx.concatenate([turns[0], mx.array(turn0), turns[1]])
        expected_turn1 = [
            token for token, _ in generate_step(full_prompt, self.model, max_tokens=8)
        ]
        self.assertEqual(turn1, expected_turn1)
        # Each turn's prompt and the 8 tokens generated after it.
        expected_length = sum(len(prompt) + 8 for prompt in turns)
        self.assertEqual(model_cache.lengths, (expected_length,))

    def test_speculative_with_model_caches(self):
        model = self.model

        # Always proposes token 0, so the model rejects the drafts and both
        # caches roll back.
        class RejectedDraft:
            def __call__(self, inputs, cache=None):
                return model(inputs, cache=cache).at[..., 0].add(1e4)

        prompt = mx.array(self.tokenizer.encode("Write a story about Einstein"))
        expected = [t for t, _ in generate_step(prompt, model, max_tokens=16)]
        for draft in [model, RejectedDraft()]:
            for num_draft_tokens in [0, 2]:
                token_storage = functools.partial(
                    DenseTokenStorage, max_rollback=num_draft_tokens
                )
                gen = speculative_generate_step(
                    prompt,
                    model,
                    draft,
                    num_draft_tokens=num_draft_tokens,
                    max_tokens=16,
                    prompt_cache=model.create_cache(token_storage=token_storage),
                    draft_cache=model.create_cache(token_storage=token_storage),
                )
                self.assertEqual([t for t, _, _ in gen], expected)

    def test_speculative_refuses_a_cache_that_cannot_roll_back(self):
        # Refused before the first forward: a state can't roll back yet.
        model = tiny_qwen3_next()
        gen = speculative_generate_step(
            mx.array([1, 2, 3]),
            model,
            model,
            num_draft_tokens=2,
            prompt_cache=model.create_cache(),
        )
        with self.assertRaises(ValueError):
            next(gen)

    def test_speculative_draft_rolls_back_one_fewer(self):
        # A drafter whose window holds one draft token fewer still fits.
        mx.random.seed(0)
        model = tiny_llama(sliding_window=4)
        draft = tiny_llama(sliding_window=2)
        mx.eval(model.parameters(), draft.parameters())
        prompt = mx.array([1, 2, 3, 4, 5])

        expected = [t for t, _ in generate_step(prompt, model, max_tokens=8)]
        gen = speculative_generate_step(
            prompt, model, draft, num_draft_tokens=3, max_tokens=8
        )
        self.assertEqual([t for t, _, _ in gen], expected)

    def test_model_cache_refusals(self):
        prompt = mx.array([1, 2, 3])
        two_sequences = self.model.create_cache()
        two_sequences.allocate_sequence()
        two_sequences.allocate_sequence()

        def holding_prompt() -> ModelCache:
            cache = self.model.create_cache()
            cache.allocate_sequence()
            self.model(prompt[None], cache=cache.allocate_tokens(num_tokens=3))
            return cache

        refused = [
            # Options a given cache has from its token storage.
            generate_step(
                prompt, self.model, prompt_cache=self.model.create_cache(), kv_bits=4
            ),
            generate_step(
                prompt,
                self.model,
                prompt_cache=self.model.create_cache(),
                max_kv_size=64,
            ),
            speculative_generate_step(
                prompt,
                self.model,
                self.model,
                draft_cache=self.model.create_cache(),
                kv_bits=4,
            ),
            # Generation continues one sequence.
            generate_step(prompt, self.model, prompt_cache=two_sequences),
            # Both models' caches hold the same tokens.
            speculative_generate_step(
                prompt,
                self.model,
                self.model,
                prompt_cache=holding_prompt(),
                draft_cache=self.model.create_cache(),
            ),
            speculative_generate_step(
                prompt, self.model, self.model, draft_cache=holding_prompt()
            ),
        ]
        for gen in refused:
            with self.assertRaises(ValueError):
                next(gen)

    def test_stream_generate_input_embeddings(self):
        sampler = make_sampler(temp=0.0)  # determinate sampler

        # get prompt embeddings
        messages = [{"role": "user", "content": "Say 'TEST' and nothing else"}]
        prompt = self.tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
        )
        prompt_embeddings = self.model.model.embed_tokens(prompt)

        response = ""
        for generation_result in stream_generate(
            model=self.model,
            tokenizer=self.tokenizer,
            prompt=prompt,
            max_tokens=5,
            sampler=sampler,
            input_embeddings=prompt_embeddings,
        ):
            response += generation_result.text

        self.assertEqual("TEST", response)

    def test_stream_generate_input_embeddings_prefill(self):
        sampler = make_sampler(temp=0.0)  # determinate sampler

        # get prompt embeddings
        messages = [{"role": "user", "content": "Say 'TEST' and nothing else"}]
        prompt = self.tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
        )
        prompt_embeddings = self.model.model.embed_tokens(prompt)

        # setup prompt progress callback to track batched prefill
        num_prompt_processing_callbacks = 0

        def progress_callback(processed: int, total: int) -> None:
            nonlocal num_prompt_processing_callbacks
            num_prompt_processing_callbacks += 1

        # generate
        prefill_step_size = 5
        response = ""
        for generation_result in stream_generate(
            model=self.model,
            tokenizer=self.tokenizer,
            prompt=prompt,
            max_tokens=5,
            sampler=sampler,
            input_embeddings=prompt_embeddings,
            prefill_step_size=prefill_step_size,
            prompt_progress_callback=progress_callback,
        ):
            response += generation_result.text

        self.assertEqual("TEST", response)
        num_embeddings = prompt_embeddings.shape[0]
        self.assertTrue(
            num_embeddings / prefill_step_size < num_prompt_processing_callbacks
        )

    def _chat_prompts(self):
        prompts = [
            "Write a story about Einstein",
            "Hi",
            "What time is it?",
            "How tall is Mt Everest?",
        ]
        return [
            self.tokenizer.apply_chat_template(
                [{"role": "user", "content": p}],
                tokenize=True,
                add_generation_prompt=True,
            )
            for p in prompts
        ]

    def test_batch_matches_single(self):
        prompts = self._chat_prompts()
        response = batch_generate(
            self.model,
            self.tokenizer,
            prompts,
            max_tokens=4,
            return_token_ids=True,
            return_logprobs=True,
        )

        for i, prompt in enumerate(prompts):
            single = [
                r
                for r in stream_generate(
                    self.model, self.tokenizer, prompt, max_tokens=4
                )
                if r.finish_reason != "stop"
            ]
            self.assertEqual(response.token_ids[i], [r.token for r in single])
            for got, r in zip(response.logprobs[i], single, strict=True):
                self.assertAlmostEqual(got, r.logprobs[r.token].item(), places=4)

    def test_many_batches(self):
        prompts = self._chat_prompts()
        response = batch_generate(
            self.model,
            self.tokenizer,
            prompts,
            max_tokens=4,
            decode_concurrency=2,
            prefill_step_size=8,
            return_token_ids=True,
        )

        for i, prompt in enumerate(prompts):
            expected = [
                r.token
                for r in stream_generate(
                    self.model, self.tokenizer, prompt, max_tokens=4
                )
                if r.finish_reason != "stop"
            ]
            self.assertEqual(response.token_ids[i], expected)

    def test_batch_unique_max_toks(self):
        prompts = self._chat_prompts()
        num_toks = [2, 3, 4, 5]
        response = batch_generate(
            self.model,
            self.tokenizer,
            prompts,
            max_tokens=num_toks,
            decode_concurrency=3,
            prefill_step_size=8,
            return_token_ids=True,
        )

        for i, prompt in enumerate(prompts):
            expected = [
                r.token
                for r in stream_generate(
                    self.model, self.tokenizer, prompt, max_tokens=num_toks[i]
                )
                if r.finish_reason != "stop"
            ]
            self.assertEqual(response.token_ids[i], expected)

    def test_batch_sliding_window(self):
        prompts = self._chat_prompts()
        response = batch_generate(
            self.model,
            self.tokenizer,
            prompts,
            max_tokens=10,
            max_kv_size=8,
            decode_concurrency=2,
            prefill_step_size=8,
            return_token_ids=True,
            return_logprobs=True,
        )

        for i, prompt in enumerate(prompts):
            single = [
                r
                for r in stream_generate(
                    self.model,
                    self.tokenizer,
                    prompt,
                    max_tokens=10,
                    max_kv_size=8,
                )
                if r.finish_reason != "stop"
            ]
            self.assertEqual(response.token_ids[i], [r.token for r in single])
            for got, r in zip(response.logprobs[i], single, strict=True):
                self.assertAlmostEqual(got, r.logprobs[r.token].item(), places=4)

    def test_batch_generate_function_with_logits_processors(self):
        """Test that batch_generate function with logits_processors produces correct results."""
        logit_bias = {0: 2000.0, 1: -2000.0}
        processors = make_logits_processors(logit_bias)

        prompts = [self.tokenizer.encode("hello")]
        response = batch_generate(
            self.model,
            self.tokenizer,
            prompts,
            max_tokens=1,
            logits_processors=processors,
        )
        self.assertEqual(len(response.texts), 1)
        generated_token = self.tokenizer.encode(response.texts[0])[0]
        self.assertEqual(generated_token, 0)

    def test_batch_generate_with_sampler(self):
        prompts = [self.tokenizer.encode("hello"), self.tokenizer.encode("hi")]
        response = batch_generate(
            self.model,
            self.tokenizer,
            prompts,
            max_tokens=2,
            sampler=lambda lp: mx.ones((lp.shape[0],), dtype=mx.uint32),
            return_token_ids=True,
        )
        self.assertEqual(response.token_ids, [[1, 1], [1, 1]])

    def test_batch_generate_prefix_cache(self):
        prompts = self._chat_prompts()
        prefix_cache = PrefixCache(max_sequences=len(prompts))

        first = batch_generate(
            self.model,
            self.tokenizer,
            prompts,
            max_tokens=4,
            prefix_cache=prefix_cache,
            return_token_ids=True,
        )
        second = batch_generate(
            self.model,
            self.tokenizer,
            prompts,
            max_tokens=4,
            prefix_cache=prefix_cache,
            return_token_ids=True,
        )
        self.assertEqual(first.token_ids, second.token_ids)
        self.assertLess(second.stats.prompt_tokens, first.stats.prompt_tokens)

    def test_batch_generate_return_logprobs(self):
        """Test that batch_generate returns per-token logprobs when requested."""
        prompts = [
            self.tokenizer.encode("hello"),
            self.tokenizer.encode("write a poem"),
        ]
        max_tokens = 5
        response = batch_generate(
            self.model,
            self.tokenizer,
            prompts,
            max_tokens=max_tokens,
            return_logprobs=True,
            return_token_ids=True,
        )

        # Check that logprobs and token_ids are returned
        self.assertIsNotNone(response.logprobs)
        self.assertIsNotNone(response.token_ids)
        self.assertEqual(len(response.logprobs), len(prompts))
        self.assertEqual(len(response.token_ids), len(prompts))

        for i in range(len(prompts)):
            # token_ids and logprobs should have same length
            self.assertEqual(len(response.token_ids[i]), len(response.logprobs[i]))
            # logprobs should be non-positive (log-probabilities)
            for lp in response.logprobs[i]:
                self.assertLessEqual(lp, 0.0)

    def test_batch_generate_no_logprobs_by_default(self):
        """Test that batch_generate does not return logprobs by default."""
        prompts = [self.tokenizer.encode("hello")]
        response = batch_generate(
            self.model,
            self.tokenizer,
            prompts,
            max_tokens=3,
        )
        self.assertIsNone(response.logprobs)
        self.assertIsNone(response.token_ids)

    def test_generate_step_worker_thread(self):
        """generate_step must not crash on a non-main thread.

        Servers like vllm-mlx run generation on worker threads.  The decode
        loop in generate_step calls mx.async_eval which needs a valid stream.
        Without the generation_stream context wrapping the decode loop, this
        crashes with ``RuntimeError: There is no Stream(gpu, N) in current
        thread`` because the thread-local default stream doesn't exist on the
        worker.
        """
        import mlx_lm.generate as gen_mod

        prompt = self.tokenizer.encode("hi")
        prompt = mx.array(prompt)

        def run_on_worker():
            new_stream = mx.new_stream(mx.default_device())
            mx.set_default_stream(new_stream)
            gen_mod.generation_stream = new_stream

            tokens = []
            for token, _ in generate_step(prompt, self.model, max_tokens=3):
                tokens.append(token)
            return tokens

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(run_on_worker)
            tokens = future.result(timeout=30)
        self.assertGreater(len(tokens), 0)

    def test_stream_generate_worker_thread(self):
        """stream_generate must not crash on a non-main thread."""
        import mlx_lm.generate as gen_mod

        def run_on_worker():
            new_stream = mx.new_stream(mx.default_device())
            mx.set_default_stream(new_stream)
            gen_mod.generation_stream = new_stream

            tokens = []
            for response in stream_generate(
                self.model, self.tokenizer, "hello", max_tokens=3
            ):
                tokens.append(response.token)
            return tokens

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(run_on_worker)
            tokens = future.result(timeout=30)
        self.assertGreater(len(tokens), 0)

    def test_stream_generate_rejects_zero_max_tokens(self):
        with self.assertRaises(ValueError):
            next(stream_generate(self.model, self.tokenizer, "hello", max_tokens=0))

        gen = stream_generate(self.model, self.tokenizer, "hello", max_tokens=-1)
        self.assertIsNotNone(next(gen).token)
        gen.close()

    def test_build_trie_ignores_empty_sequences(self):
        matcher = StopSequences([[], [7]]).matcher()

        self.assertFalse(matcher.advance(3))
        self.assertTrue(matcher.advance(7))

    def test_stop_sequences_matchers_are_independent(self):
        stop_sequences = StopSequences([[1, 2]])

        a = stop_sequences.matcher()
        b = stop_sequences.matcher()

        self.assertFalse(a.advance(1))
        # b is untouched, so a lone 2 is not a match for it.
        self.assertFalse(b.advance(2))
        self.assertTrue(a.advance(2))

    def test_stop_sequences_matcher_fails_back(self):
        matcher = StopSequences([[1, 1, 2]]).matcher()

        self.assertFalse(matcher.advance(1))
        self.assertFalse(matcher.advance(1))
        self.assertFalse(matcher.advance(1))
        self.assertFalse(matcher.advance(1))
        self.assertTrue(matcher.advance(2))

    def test_batch_generate_stats(self):
        empty = batch_generate(self.model, self.tokenizer, [], max_tokens=2)
        self.assertEqual(empty.texts, [])
        self.assertEqual(empty.stats.prompt_tps, 0.0)
        self.assertEqual(empty.stats.generation_tps, 0.0)
        self.assertEqual(empty.stats.decode_tps, 0.0)

        prompts = self._chat_prompts()[:1]
        response = batch_generate(self.model, self.tokenizer, prompts, max_tokens=4)
        stats = response.stats
        self.assertEqual(stats.prompt_tokens, len(prompts[0]))
        self.assertEqual(stats.generation_tokens, 4)
        self.assertGreater(stats.prompt_time, 0.0)
        self.assertGreater(stats.decode_time, 0.0)
        self.assertGreaterEqual(stats.overhead_time, 0.0)
        self.assertAlmostEqual(
            stats.prompt_time + stats.decode_time + stats.overhead_time,
            stats.wall_time,
            places=6,
        )

    def test_prompt_cache_file_round_trip(self):
        # The module, which the function mlx_lm.generate hides.
        generate_module = importlib.import_module("mlx_lm.generate")
        loaded = (self.model, self.tokenizer)
        with tempfile.TemporaryDirectory() as directory:
            file_name = os.path.join(directory, "prompt")
            argv = [
                "cache_prompt",
                "--prompt",
                "hello",
                "--prompt-cache-file",
                file_name,
            ]
            with (
                mock.patch.object(cache_prompt, "load", return_value=loaded),
                mock.patch("sys.argv", argv),
                mock.patch("builtins.print"),
            ):
                cache_prompt.main()

            # Rows cache_prompt kept as written load quantized.
            argv = [
                "generate",
                "--prompt-cache-file",
                file_name,
                "--prompt",
                " world",
                "--kv-bits",
                "8",
                "--quantized-kv-start",
                "0",
            ]
            with (
                mock.patch.object(generate_module, "load", return_value=(*loaded, {})),
                mock.patch.object(generate_module, "generate") as generate_text,
                mock.patch("sys.argv", argv),
            ):
                generate_module.main()
            prompt_cache = generate_text.call_args.kwargs["prompt_cache"]
            for part in prompt_cache.read_sequence(0):
                self.assertEqual(
                    part.encoding, QuantizedEncoding(bits=8, group_size=64)
                )

            # A cap keeps other positions than the file holds.
            argv = ["generate", "--prompt-cache-file", file_name, "--max-kv-size", "16"]
            with mock.patch("sys.argv", argv), self.assertRaises(ValueError):
                generate_module.main()


TOOL_CALLS = {
    "normal": [("<tool_call>", "tool")],
    "tool": [("</tool_call>", "normal")],
}


class TestTextStateMachine(unittest.TestCase):
    """Test the TextStateMachine buffering and stripping behavior."""

    def test_strips_control_sequences(self):
        reader = TextStateMachine(TOOL_CALLS).reader()
        self.assertEqual(
            reader.feed("hi <tool_call>a</tool_call><tool_call>b</tool_call> bye"),
            TextStateMachine.Delta(content="hi  bye", tool_calls=("a", "b")),
        )

    def test_finish_releases_held_text(self):
        # "</" can start "</tool_call>".
        reader = TextStateMachine(TOOL_CALLS).reader()
        reader.feed("<tool_call>body</")
        self.assertEqual(
            reader.finish(), TextStateMachine.Delta(tool_calls=("body</",))
        )

    def test_empty_tool_calls_are_dropped(self):
        reader = TextStateMachine(TOOL_CALLS).reader()
        self.assertEqual(
            reader.feed("a<tool_call></tool_call>b<tool_call>\n"),
            TextStateMachine.Delta(content="ab"),
        )
        self.assertEqual(reader.finish(), TextStateMachine.Delta())

    def test_holds_only_what_can_start_a_marker(self):
        reader = TextStateMachine(TOOL_CALLS).reader()
        self.assertEqual(reader.feed("a <<"), TextStateMachine.Delta(content="a <"))

    def test_held_text_is_read_once(self):
        # A marker split over two chunks.
        reader = TextStateMachine({"normal": [("##", "normal")]}).reader()
        self.assertEqual(reader.feed("a #"), TextStateMachine.Delta(content="a "))
        self.assertEqual(reader.feed("# b"), TextStateMachine.Delta(content=" b"))

    def test_held_text_keeps_its_state(self):
        sm = TextStateMachine({**TOOL_CALLS, "reasoning": [("</think>", "normal")]})
        reader = sm.reader(state="reasoning")
        self.assertEqual(
            reader.feed("hmm</think>Hi <"),
            TextStateMachine.Delta(content="Hi ", reasoning="hmm"),
        )
        self.assertEqual(
            reader.feed("<tool_call>{}"), TextStateMachine.Delta(content="<")
        )

    def test_tool_call_inside_reasoning(self):
        tokenizer = SimpleNamespace(
            has_thinking=True,
            think_start="<think>",
            think_end="</think>",
            has_tool_calling=True,
            tool_call_start="<tool_call>",
            tool_call_end="</tool_call>",
            structural_markers=(),
            response_transitions={},
        )
        reader = TextStateMachine.from_tokenizer(tokenizer).reader(state="reasoning")
        self.assertEqual(
            reader.feed("a<tool_call>b</tool_call>c</think>d"),
            TextStateMachine.Delta(content="d", reasoning="ac", tool_calls=("b",)),
        )
        # Without tool calls, the markers stay text.
        sm = TextStateMachine.from_tokenizer(tokenizer, tool_calls=False)
        call = "<tool_call>b</tool_call>"
        self.assertEqual(
            sm.reader(state="reasoning").feed(f"a{call}</think>c{call}"),
            TextStateMachine.Delta(content="c" + call, reasoning="a" + call),
        )

    def test_tool_call_without_end_marker(self):
        tokenizer = SimpleNamespace(
            has_thinking=False,
            has_tool_calling=True,
            tool_call_start="[TOOL_CALLS]",
            tool_call_end="",
            structural_markers=(),
            response_transitions={},
        )
        reader = TextStateMachine.from_tokenizer(tokenizer).reader()
        self.assertEqual(
            reader.feed("hello[TOOL_CALLS]body"),
            TextStateMachine.Delta(content="hello"),
        )
        self.assertEqual(reader.finish(), TextStateMachine.Delta(tool_calls=("body",)))

    def test_deltas_add(self):
        a = TextStateMachine.Delta(content="a", tool_calls=("x",))
        b = TextStateMachine.Delta(reasoning="r", tool_calls=("y",))
        self.assertEqual(
            a + b,
            TextStateMachine.Delta(content="a", reasoning="r", tool_calls=("x", "y")),
        )

    def test_unknown_state_raises(self):
        with self.assertRaises(ValueError):
            TextStateMachine({"normal": [("<x>", "other")]})
        with self.assertRaises(ValueError):
            TextStateMachine({}).reader(state="other")

    def test_stop_word(self):
        reader = TextStateMachine.from_stop_words(["end", "##"]).reader()
        self.assertEqual(reader.feed("a #"), TextStateMachine.Delta(content="a "))
        self.assertIsNone(reader.stop_word)
        self.assertEqual(reader.feed("# end"), TextStateMachine.Delta())
        self.assertEqual((reader.stopped, reader.stop_word), (True, "##"))

    def test_newlines_after_a_block(self):
        transitions = {**TOOL_CALLS, "reasoning": [("</think>", "normal")]}
        sm = TextStateMachine({**transitions, "header": [("|", "normal")]})
        text = "a</think>\n\nb\n<tool_call>c</tool_call>\nd"
        self.assertEqual(
            sm.reader(state="reasoning").feed(text),
            TextStateMachine.Delta(content="b\nd", reasoning="a", tool_calls=("c",)),
        )
        # A header is not a block.
        self.assertEqual(sm.reader(state="header").feed("h|\nb").content, "\nb")


if __name__ == "__main__":
    unittest.main()
