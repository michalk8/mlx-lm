# Copyright © 2026 Apple Inc.

import unittest
from unittest import mock

import mlx.core as mx

from mlx_lm.cache import PrefixCache, make_token_storage
from mlx_lm.generate import generate_step
from mlx_lm.models import deepseek_v41, llama, qwen3_next
from mlx_lm.server_v2 import settings
from mlx_lm.server_v2.engine import protocol
from mlx_lm.server_v2.engine.generator import Generator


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
    dict[int, list[tuple[int, tuple[protocol.TokenLogprob, ...]]]],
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
            if len(outputs[item.handle]) >= limits[item.handle]:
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
                        params = settings.GenerationParams(logprobs=top_lp)
                        generator.add(handle, tokens=prompt, params=params)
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

    def test_logits_processors_and_mixed_samplers(self) -> None:
        prompt = [1, 2, 3, 4, 5]
        with Generator(self.llama) as generator:
            generator.add(
                1,
                tokens=prompt,
                params=settings.GenerationParams(logit_bias={42: 100.0}),
            )
            generator.add(
                2,
                tokens=prompt,
                params=settings.GenerationParams(
                    repetition_penalty=1.5, temperature=0.8
                ),
            )
            outputs, _ = _run_until(generator, {1: 2, 2: 2})
            self.assertEqual([t for t, _ in outputs[1]], [42, 42])
            self.assertEqual(len(outputs[2]), 2)

    def test_single_sequence_model_queues_and_reuses_sequence(self) -> None:
        # DeepSeek-V4.1 holds one sequence: decode_concurrency clamps to 1.
        with Generator(self.deepseek, decode_concurrency=4) as generator:
            generator.add(1, tokens=[1, 2, 3, 4])
            generator.add(2, tokens=[5, 6, 7, 8])
            outputs, _ = _run_until(generator, {1: 2, 2: 2})
            self.assertEqual(len(outputs[1]), 2)
            self.assertEqual(len(outputs[2]), 2)

    def test_validation_and_close(self) -> None:
        with self.assertRaises(ValueError):
            Generator(self.llama, decode_concurrency=0)
        with self.assertRaises(ValueError):
            Generator(self.llama, prefill_step_size=0)
        with self.assertRaises(ValueError):
            Generator(
                self.llama, prefix_cache=PrefixCache(eviction_order=("user", "system"))
            )

        with (
            mock.patch(
                "mlx_lm.utils.maybe_set_recommended_wired_limit", return_value=123
            ),
            mock.patch("mlx.core.set_wired_limit") as set_limit,
        ):
            generator = Generator(self.llama, prefix_cache=PrefixCache())
            with self.assertRaises(ValueError):
                generator.add(0, tokens=())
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
            with self.assertRaises(ValueError):
                generator.remove([999], keep=False)

            generator.close()
            generator.close()  # idempotent
            set_limit.assert_called_once_with(123)
            with self.assertRaises(ValueError):
                generator.add(1, tokens=[1, 2])


if __name__ == "__main__":
    unittest.main()
