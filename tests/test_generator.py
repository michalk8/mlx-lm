# Copyright © 2026 Apple Inc.

import unittest
from unittest import mock

import mlx.core as mx

from mlx_lm import sample_utils
from mlx_lm.cache import ModelCache, PrefixCache, make_token_storage
from mlx_lm.generate import generate_step
from mlx_lm.generator import Generator, TokenLogprob
from mlx_lm.models import deepseek_v41, llama, qwen3_next
from tests.test_cache import tiny_llama


def _tiny_llama() -> llama.Model:
    args = llama.ModelArgs(
        model_type="llama",
        hidden_size=64,
        num_hidden_layers=2,
        intermediate_size=64,
        num_attention_heads=2,
        num_key_value_heads=2,
        vocab_size=64,
        rms_norm_eps=1e-5,
    )
    return llama.Model(args)


def _tiny_qwen3_next() -> qwen3_next.Model:
    args = qwen3_next.ModelArgs(
        model_type="qwen3_next",
        hidden_size=32,
        num_hidden_layers=2,
        intermediate_size=64,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=16,
        vocab_size=64,
        rms_norm_eps=1e-5,
        linear_num_value_heads=2,
        linear_num_key_heads=2,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_conv_kernel_dim=4,
        num_experts=2,
        num_experts_per_tok=1,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
        full_attention_interval=2,
        decoder_sparse_step=1,
        mlp_only_layers=[],
        rope_theta=10000.0,
        partial_rotary_factor=0.5,
        max_position_embeddings=128,
    )
    return qwen3_next.Model(args)


def _tiny_deepseek_v41() -> deepseek_v41.Model:
    args = deepseek_v41.ModelArgs(
        vocab_size=64,
        hidden_size=64,
        num_hidden_layers=6,
        num_attention_heads=4,
        head_dim=32,
        q_lora_rank=32,
        qk_rope_head_dim=8,
        o_groups=2,
        o_lora_rank=16,
        moe_intermediate_size=32,
        n_routed_experts=8,
        num_experts_per_tok=2,
        sliding_window=4,
        compress_ratios=(0, 2, 2, 2, 1, 1),
        kv_source_layer_ids=(1, 4),
        index_source_layer_ids=(1, 2, 4, 5),
        index_n_heads=4,
        index_head_dim=32,
        index_topk=3,
        candidate_source_layer_id=4,
        candidate_topk_blocks=2,
        candidate_block_size=2,
    )
    return deepseek_v41.Model(args)


def _reference_tokens(
    model, prompt: list[int], max_tokens: int
) -> list[tuple[int, mx.array]]:
    return list(
        generate_step(mx.array(prompt, dtype=mx.uint32), model, max_tokens=max_tokens)
    )


def _run_until(
    generator: Generator, limits: dict[int, int], *, keep: bool = True
) -> tuple[
    dict[int, list[tuple[int, tuple[TokenLogprob, ...]]]],
    dict[int, int],
]:
    outputs = {handle: [] for handle in limits}
    cached = {}
    while len(generator) > 0:
        step = generator.step()
        cached.update(step.cached)
        done = []
        for item in step.new_tokens:
            outputs[item.handle].append((item.tokens[0], item.logprobs))
            if len(outputs[item.handle]) >= limits[item.handle] and not item.is_done:
                done.append(item.handle)
        if done:
            generator.remove(done, keep=keep)
    return outputs, cached


class TestGenerator(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        mx.random.seed(0)
        cls.llama = _tiny_llama()
        cls.qwen3_next = _tiny_qwen3_next()
        cls.deepseek = _tiny_deepseek_v41()
        mx.eval(
            cls.llama.parameters(),
            cls.qwen3_next.parameters(),
            cls.deepseek.parameters(),
        )

    def test_single_sequence_matches_generate_step(self) -> None:
        cases = (
            ("llama", self.llama, make_token_storage(), True),
            ("qwen3_next", self.qwen3_next, make_token_storage(), True),
            (
                "llama_q8",
                self.llama,
                make_token_storage(bits=8, group_size=32, quantize_from=0),
                False,
            ),
        )
        for name, model, token_storage, check_exact in cases:
            store = PrefixCache()
            with Generator(
                model,
                token_storage=token_storage,
                prefix_cache=store,
                prefill_step_size=3,
            ) as generator:
                for handle, (prompt, max_tokens, top_lp) in enumerate(
                    (
                        ([5], 1, 0),
                        ([1, 2, 3, 4, 5, 6], 1, 3),
                        ([1, 2, 3, 4, 5, 6, 7, 8], 5, 3),
                    )
                ):
                    with self.subTest(
                        model=name, prompt_len=len(prompt), max_tokens=max_tokens
                    ):
                        generator.add(
                            handle,
                            tokens=prompt,
                            logprobs=top_lp,
                            max_tokens=max_tokens,
                        )
                        outputs, _ = _run_until(generator, {handle: max_tokens})
                        got = outputs[handle]

                        self.assertEqual(len(got), max_tokens)
                        self.assertEqual(generator.num_decoding, 0)
                        self.assertEqual(generator.nbytes, 0)

                        if check_exact:
                            ref = _reference_tokens(model, prompt, max_tokens)
                            self.assertEqual(
                                [token for token, _ in got],
                                [token for token, _ in ref],
                            )
                            for (token, lps), (ref_token, ref_lp) in zip(
                                got, ref, strict=True
                            ):
                                self.assertEqual(len(lps), 1)
                                self.assertEqual(lps[0].token, token)
                                self.assertAlmostEqual(
                                    lps[0].logprob, ref_lp[ref_token].item(), places=4
                                )
                                self.assertEqual(len(lps[0].top), top_lp)

    def test_batch_checkpoints_concurrency_and_row_reuse(self) -> None:
        store = PrefixCache()
        system = [1, 2, 3, 4, 5, 6]
        prompt1 = system + [10, 11, 12, 13]
        prompt2 = system + [20, 21, 22, 23]
        prompt3 = system + [30, 31, 32, 33]

        with Generator(
            self.llama, decode_concurrency=2, prefix_cache=store, prefill_step_size=5
        ) as generator:
            generator.add(1, tokens=prompt1, checkpoints=[(6, "system")])
            generator.add(2, tokens=prompt2, checkpoints=[(6, "system")])
            generator.add(3, tokens=prompt3)

            outputs, cached = _run_until(generator, {1: 3, 2: 5, 3: 3})
            self.assertEqual(cached[2], 6)
            self.assertEqual(cached[3], 6)

            for handle, prompt, count in (
                (1, prompt1, 3),
                (2, prompt2, 5),
                (3, prompt3, 3),
            ):
                ref = [
                    token for token, _ in _reference_tokens(self.llama, prompt, count)
                ]
                self.assertEqual([t for t, _ in outputs[handle]], ref)

    def test_full_prefix_hit_restores_directly_into_decode_cache(self) -> None:
        store = PrefixCache()
        prompt = [1, 2, 3, 4, 5, 6, 7, 8]
        with Generator(self.llama, prefix_cache=store) as generator:
            generator.add(1, tokens=prompt)
            _run_until(generator, {1: 2})

            # Handle 2's prompt[:-1] is a 100% hit: restores straight into decode
            # without creating a throwaway prefill cache.
            create_cache = mock.Mock(wraps=self.llama.create_cache)
            with mock.patch.object(self.llama, "create_cache", create_cache):
                generator.add(2, tokens=prompt)
                step = generator.step()
                self.assertEqual(step.cached[2], len(prompt) - 1)
                self.assertEqual(create_cache.call_count, 0)
                generator.remove([2], keep=False)

    def test_remove_across_all_lifecycle_states(self) -> None:
        store = PrefixCache()
        with Generator(
            self.llama, decode_concurrency=1, prefix_cache=store, prefill_step_size=3
        ) as generator:
            # Waiting behind an active prefill
            generator.add(1, tokens=[1, 2, 3, 4, 5, 6, 7, 8])
            generator.add(2, tokens=[1, 2, 3, 4])
            generator.step()
            self.assertEqual(generator.num_waiting, 1)
            generator.remove([2], keep=False)
            self.assertEqual(generator.num_waiting, 0)

            # Prefilling (keep=True stores computed prefix)
            generator.remove([1], keep=True)
            self.assertEqual(len(generator), 0)
            self.assertEqual(len(store), 1)
            self.assertEqual(generator.nbytes, 0)

            # Decoding last sequence: remove(keep=True) keeps & frees immediately
            generator.add(3, tokens=[2, 3, 4, 5])
            generator.step()
            step2 = generator.step()
            self.assertEqual(len(step2.new_tokens), 1)
            generator.remove([3], keep=True)
            self.assertEqual(len(generator), 0)
            self.assertEqual(len(store), 2)
            self.assertEqual(generator.nbytes, 0)
            self.assertEqual(generator.step().new_tokens, ())

    def test_sliding_window_checkpoints_and_restore(self) -> None:
        mx.random.seed(0)
        model = tiny_llama(sliding_window=4)
        mx.eval(model.parameters())

        store = PrefixCache()
        system = [1, 2, 3, 4, 5, 6, 7, 8]
        first_prompt = system + [10, 11, 12, 13]
        second_prompt = system + [20, 21, 22, 23]
        with Generator(model, prefix_cache=store, prefill_step_size=5) as generator:
            generator.add(
                1, tokens=first_prompt, max_tokens=3, checkpoints=[(8, "system")]
            )
            first_outputs, _ = _run_until(generator, {1: 3})
            generator.add(2, tokens=second_prompt, max_tokens=3)
            second_outputs, second_cached = _run_until(generator, {2: 3})

        self.assertEqual(second_cached[2], 8)
        for prompt, got in (
            (first_prompt, first_outputs[1]),
            (second_prompt, second_outputs[2]),
        ):
            reference = [t for t, _ in _reference_tokens(model, prompt, 3)]
            self.assertEqual([t for t, _ in got], reference)

    def test_remove_mid_batch_and_followup_prefix_hit(self) -> None:
        store = PrefixCache()
        first_prompt = [1, 2, 3, 4, 5, 6]
        second_prompt = [7, 8, 9, 10, 11, 12]
        third_prompt = [13, 14, 15, 16, 17, 18]
        with Generator(self.llama, prefix_cache=store) as generator:
            generator.add(1, tokens=first_prompt, max_tokens=5)
            generator.add(2, tokens=second_prompt, max_tokens=5)
            generator.add(3, tokens=third_prompt, max_tokens=5)
            generator.step()

            outputs = {1: [], 2: [], 3: []}
            for _ in range(2):
                for item in generator.step().new_tokens:
                    outputs[item.handle].extend(item.tokens)
            # Removing handle 1 moves handle 3 into its slot.
            generator.remove([1], keep=True)

            while len(generator) > 0:
                for item in generator.step().new_tokens:
                    self.assertNotEqual(item.handle, 1)
                    outputs[item.handle].extend(item.tokens)

            for handle, prompt in ((2, second_prompt), (3, third_prompt)):
                reference = [t for t, _ in _reference_tokens(self.llama, prompt, 5)]
                self.assertEqual(outputs[handle], reference)

            # A follow-up turn reuses both the prompt and handle 1's kept tokens.
            followup = first_prompt + outputs[1] + [25, 26]
            generator.add(4, tokens=followup, max_tokens=3)
            followup_outputs, followup_cached = _run_until(generator, {4: 3})
            self.assertEqual(followup_cached[4], len(first_prompt) + len(outputs[1]))
            followup_reference = [
                t for t, _ in _reference_tokens(self.llama, followup, 3)
            ]
            self.assertEqual([t for t, _ in followup_outputs[4]], followup_reference)

    def test_max_tokens_stops_without_extra_decode(self) -> None:
        store = PrefixCache()
        prompt = [1, 2, 3, 4, 5]
        calls = 0
        orig_call = llama.Model.__call__

        def counting_call(model, *args, **kwargs):
            nonlocal calls
            calls += 1
            return orig_call(model, *args, **kwargs)

        with (
            mock.patch.object(llama.Model, "__call__", counting_call),
            Generator(self.llama, prefix_cache=store) as generator,
        ):
            generator.add(1, tokens=prompt, max_tokens=1)
            step1 = generator.step()
            self.assertEqual(step1.new_tokens, ())
            self.assertEqual(calls, 2)  # 1 prefill + 1 decode

            step2 = generator.step()
            self.assertEqual(len(step2.new_tokens), 1)
            self.assertTrue(step2.new_tokens[0].is_done)
            self.assertEqual(calls, 2)  # no wasted second decode
            self.assertEqual(len(generator), 0)
            self.assertEqual(generator.nbytes, 0)
            self.assertEqual(len(store), 1)

    def test_checkpoints_stored_literally(self) -> None:
        prompt = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        store = PrefixCache(eviction_order=("low", "mid", "high"))
        with Generator(self.llama, prefix_cache=store) as generator:
            generator.add(
                1,
                tokens=prompt,
                max_tokens=1,
                checkpoints=[(4, "high"), (7, "mid")],
            )
            _run_until(generator, {1: 1})
        self.assertEqual(len(store), 3)  # high(4) + mid(7) + low(10)

    def test_logits_processors_and_mixed_samplers(self) -> None:
        prompt = [1, 2, 3, 4, 5]

        def force_sequence(tokens: mx.array, logits: mx.array) -> mx.array:
            target = 17 if len(tokens) == len(prompt) else 23
            mask = mx.full(logits.shape, -1e9, dtype=logits.dtype)
            mask[:, target] = 0.0
            return logits + mask

        with Generator(self.llama) as generator:
            generator.add(
                1,
                tokens=prompt,
                logits_processors=sample_utils.make_logits_processors(
                    logit_bias={42: 100.0}
                ),
                max_tokens=2,
            )
            generator.add(
                2,
                tokens=prompt,
                sampler=sample_utils.make_sampler(temp=0.8),
                logits_processors=sample_utils.make_logits_processors(
                    repetition_penalty=1.5
                ),
                max_tokens=2,
            )
            generator.add(
                3,
                tokens=prompt,
                max_tokens=2,
                logits_processors=[force_sequence],
            )
            outputs, _ = _run_until(generator, {1: 2, 2: 2, 3: 2})
            self.assertEqual([t for t, _ in outputs[1]], [42, 42])
            self.assertEqual(len(outputs[2]), 2)
            self.assertEqual([t for t, _ in outputs[3]], [17, 23])

    def test_single_sequence_model_queues_and_reuses_sequence(self) -> None:
        # DeepSeek-V4.1 holds one sequence: decode_concurrency clamps to 1.
        with self.assertLogs("mlx_lm.generator.core", level="WARNING"):
            generator = Generator(self.deepseek, decode_concurrency=4)
        with generator:
            generator.add(1, tokens=[1, 2, 3, 4])
            generator.add(2, tokens=[5, 6, 7, 8])
            outputs, _ = _run_until(generator, {1: 2, 2: 2})
            self.assertEqual(len(outputs[1]), 2)
            self.assertEqual(len(outputs[2]), 2)

    def test_state_cache_batch_reuses_and_compacts_rows(self) -> None:
        # The third takes the first's row, then leaves while the second decodes.
        prompts = {1: [1, 2, 3, 4, 5], 2: [6, 7, 8], 3: [9, 10, 11, 12]}
        limits = {1: 2, 2: 6, 3: 3}
        with Generator(self.qwen3_next, decode_concurrency=2) as generator:
            for handle, prompt in prompts.items():
                generator.add(handle, tokens=prompt, max_tokens=limits[handle])
            outputs, _ = _run_until(generator, limits)

        for handle, prompt in prompts.items():
            ref = _reference_tokens(self.qwen3_next, prompt, limits[handle])
            self.assertEqual([t for t, _ in outputs[handle]], [t for t, _ in ref])

    def test_one_token_prompt_joins_a_decoding_batch(self) -> None:
        prompts = {1: [1, 2, 3, 4], 2: [5]}
        limits = {1: 6, 2: 3}
        with Generator(self.llama, decode_concurrency=2) as generator:
            generator.add(1, tokens=prompts[1], max_tokens=limits[1])
            generator.step()
            generator.add(2, tokens=prompts[2], max_tokens=limits[2])
            outputs, _ = _run_until(generator, limits)

        for handle, prompt in prompts.items():
            ref = _reference_tokens(self.llama, prompt, limits[handle])
            self.assertEqual([t for t, _ in outputs[handle]], [t for t, _ in ref])

    def test_idle_prefill_adopts_cache_without_copy(self) -> None:
        prompt = [1, 2, 3, 4, 5, 6]
        with (
            mock.patch.object(
                ModelCache,
                "replace_sequences",
                autospec=True,
                wraps=ModelCache.replace_sequences,
            ) as replace,
            Generator(self.llama) as generator,
        ):
            generator.add(1, tokens=prompt, max_tokens=2)
            outputs, _ = _run_until(generator, {1: 2})
            self.assertEqual(len(outputs[1]), 2)
            self.assertEqual(replace.call_count, 0)

    def test_decode_cache_shrinks_once_a_long_sequence_leaves(self) -> None:
        with Generator(self.llama, decode_concurrency=2) as generator:
            generator.add(1, tokens=[1] * 1100, max_tokens=2)
            generator.add(2, tokens=[1, 2, 3, 4], max_tokens=40)
            peak = 0
            is_long_done = False
            while not is_long_done:
                step = generator.step()
                peak = max(peak, generator.nbytes)
                is_long_done = any(
                    item.handle == 1 and item.is_done for item in step.new_tokens
                )
            self.assertLess(4 * generator.nbytes, peak)

    def test_failed_step_poisons_generator(self) -> None:
        with Generator(self.llama) as generator:
            generator.add(1, tokens=[1, 2, 3], max_tokens=2)
            with mock.patch.object(
                llama.Model, "__call__", side_effect=RuntimeError("boom")
            ):
                with self.assertRaisesRegex(RuntimeError, "boom"):
                    generator.step()
            with self.assertRaisesRegex(RuntimeError, "RuntimeError: boom"):
                generator.step()
            with self.assertRaisesRegex(RuntimeError, "RuntimeError: boom"):
                generator.add(2, tokens=[1, 2])

    def test_failed_removal_poisons_generator(self) -> None:
        with Generator(self.llama, prefix_cache=PrefixCache()) as generator:
            generator.add(1, tokens=[1, 2, 3], max_tokens=4)
            generator.step()
            with mock.patch.object(
                PrefixCache, "keep", side_effect=RuntimeError("boom")
            ):
                with self.assertRaisesRegex(RuntimeError, "boom"):
                    generator.remove([1])
            with self.assertRaisesRegex(RuntimeError, "RuntimeError: boom"):
                generator.step()

    def test_validation_and_close(self) -> None:
        with self.assertRaises(ValueError):
            Generator(self.llama, decode_concurrency=0)
        with self.assertRaises(ValueError):
            Generator(self.llama, prefill_step_size=0)
        with Generator(self.llama) as no_cache:
            for checkpoints in (
                [(0, "system")],
                [(4, "system")],
                [(2, "system"), (2, "user")],
                [(2.5, "system")],
            ):
                with (
                    self.subTest(checkpoints=checkpoints),
                    self.assertRaises(ValueError),
                ):
                    no_cache.add(0, tokens=[1, 2, 3, 4], checkpoints=checkpoints)

        generator = Generator(self.llama, prefix_cache=PrefixCache())
        with self.assertRaises(ValueError):
            generator.add(0, tokens=())
        with self.assertRaises(ValueError):
            generator.add(0, tokens=[1, 2], max_tokens=0)
        with self.assertRaises(ValueError):
            generator.add(0, tokens=[1, 2], logprobs=-1)
        for checkpoints in (
            [(0, "system")],
            [(4, "system")],
            [(2, "system"), (2, "user")],
            [(2, "unknown")],
        ):
            with (
                self.subTest(checkpoints=checkpoints),
                self.assertRaises(ValueError),
            ):
                generator.add(0, tokens=[1, 2, 3, 4], checkpoints=checkpoints)

        generator.add(0, tokens=[1, 2, 3, 4])
        with self.assertRaises(ValueError):
            generator.add(0, tokens=[1, 2, 3, 4])
        # remove is idempotent on unknown or already-ended handles.
        generator.remove([999])
        generator.remove([0, 0], keep=False)
        generator.remove([0], keep=False)

        generator.close()
        generator.close()  # idempotent
        with self.assertRaises(ValueError):
            generator.add(1, tokens=[1, 2])

        # close() releases caches even if synchronize raises.
        generator = Generator(self.llama)
        generator.add(1, tokens=[1, 2, 3, 4], max_tokens=2)
        generator.step()
        with mock.patch("mlx.core.synchronize", side_effect=RuntimeError("gpu fault")):
            with self.assertRaisesRegex(RuntimeError, "gpu fault"):
                generator.close()
        self.assertEqual(len(generator), 0)
        self.assertEqual(generator.nbytes, 0)


if __name__ == "__main__":
    unittest.main()
