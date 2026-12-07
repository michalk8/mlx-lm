# Copyright © 2025 Apple Inc.

import mlx.core as mx
import mlx.nn as nn

from mlx_lm.cache import (
    ModelCacheHandle,
    ShapeDtype,
    StateCache,
    StateCacheHandle,
    TokenStorageFactory,
)
from mlx_lm.layers.common import swiglu
from mlx_lm.layers.recurrent import ssm_update
from mlx_lm.models.mamba2.config import ModelArgs

__all__ = [
    "Mamba2",
    "Mamba2Block",
    "MambaRMSNormGated",
    "ResidualBlock",
]


class MambaRMSNormGated(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = mx.ones(hidden_size)

    def __call__(self, hidden_states: mx.array, gate: mx.array = None) -> mx.array:
        if gate is not None:
            hidden_states = swiglu(gate, hidden_states)
        return mx.fast.rms_norm(hidden_states, self.weight, self.eps)


class Mamba2Block(nn.Module):
    def __init__(self, args: ModelArgs, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.num_heads = args.num_heads
        self.hidden_size = args.hidden_size
        self.ssm_state_size = args.ssm_state_size
        self.conv_kernel_size = args.conv_kernel
        self.intermediate_size = args.num_heads * args.head_dim
        self.use_conv_bias = args.use_conv_bias
        self.n_groups = args.n_groups
        self.head_dim = args.head_dim
        self.time_step_limit = args.time_step_limit
        self.heads_per_group = self.num_heads // self.n_groups
        self.use_bias = args.use_bias

        self.conv_dim = self.intermediate_size + 2 * self.n_groups * self.ssm_state_size

        self.conv1d = nn.Conv1d(
            in_channels=self.conv_dim,
            out_channels=self.conv_dim,
            kernel_size=args.conv_kernel,
            padding=0,
            groups=self.conv_dim,
            bias=args.use_conv_bias,
        )

        projection_size = self.intermediate_size + self.conv_dim + self.num_heads
        self.in_proj = nn.Linear(self.hidden_size, projection_size, bias=args.use_bias)

        self.dt_bias = mx.ones(self.num_heads)
        self.A_log = mx.log(mx.arange(1, self.num_heads + 1, dtype=mx.float32))
        self.D = mx.ones(self.num_heads)

        self.norm = MambaRMSNormGated(
            self.intermediate_size, eps=args.layer_norm_epsilon
        )
        self.out_proj = nn.Linear(
            self.intermediate_size, self.hidden_size, bias=args.use_bias
        )

    def __call__(self, hidden_states: mx.array, *, cache: StateCacheHandle) -> mx.array:
        projected = self.in_proj(hidden_states)
        gate, conv_input, dt = mx.split(
            projected,
            [self.intermediate_size, self.intermediate_size + self.conv_dim],
            axis=-1,
        )
        conv_output = self._conv(conv_input, cache=cache)
        hidden_states, B, C = mx.split(
            conv_output,
            [
                self.intermediate_size,
                self.intermediate_size + self.n_groups * self.ssm_state_size,
            ],
            axis=-1,
        )
        y = self._ssm(hidden_states, B, C, dt, cache=cache)
        y = self.norm(y, gate)
        return self.out_proj(y)

    def _conv(self, conv_input: mx.array, *, cache: StateCacheHandle) -> mx.array:
        padded_input = mx.concatenate([cache[0], conv_input], axis=1)
        n_keep = self.conv_kernel_size - 1
        cache[0] = padded_input[:, -n_keep:, :]

        conv_output = self.conv1d(padded_input)
        return nn.silu(conv_output)

    def _ssm(
        self,
        hidden_states: mx.array,
        B: mx.array,
        C: mx.array,
        dt: mx.array,
        *,
        cache: StateCacheHandle,
    ) -> mx.array:
        batch_size, seq_len, _ = hidden_states.shape
        hidden_states = hidden_states.reshape(
            batch_size, seq_len, self.num_heads, self.head_dim
        )
        B = B.reshape(batch_size, seq_len, self.n_groups, self.ssm_state_size)
        C = C.reshape(batch_size, seq_len, self.n_groups, self.ssm_state_size)

        y, state = ssm_update(
            hidden_states,
            self.A_log,
            B,
            C,
            self.D,
            dt,
            self.dt_bias,
            cache[1],
            self.time_step_limit,
        )
        cache[1] = state
        return y.reshape(batch_size, seq_len, self.intermediate_size)


class ResidualBlock(nn.Module):
    def __init__(self, args: ModelArgs, layer_idx: int):
        super().__init__()
        self.mixer = Mamba2Block(args, layer_idx)
        self.norm = nn.RMSNorm(args.hidden_size)

    def __call__(self, x: mx.array, *, cache: StateCacheHandle) -> mx.array:
        output = self.mixer(self.norm(x), cache=cache)
        return output + x

    def layer_cache(
        self, *, dtype: mx.Dtype, token_storage: TokenStorageFactory
    ) -> StateCache:
        del token_storage
        conv_window = (self.mixer.conv_kernel_size - 1, self.mixer.conv_dim)
        ssm_state = (
            self.mixer.num_heads,
            self.mixer.head_dim,
            self.mixer.ssm_state_size,
        )
        return StateCache(
            (
                ShapeDtype(conv_window, dtype=dtype),
                ShapeDtype(ssm_state, dtype=mx.float32),
            )
        )


class Mamba2(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.embeddings = nn.Embedding(args.vocab_size, args.hidden_size)
        self.layers = [ResidualBlock(args, i) for i in range(args.num_hidden_layers)]
        self.norm_f = nn.RMSNorm(args.hidden_size, eps=args.layer_norm_epsilon)

    def __call__(self, inputs: mx.array, *, cache: ModelCacheHandle) -> mx.array:
        hidden = self.embeddings(inputs)

        for layer, c in zip(self.layers, cache):
            hidden = layer(hidden, cache=c)

        return self.norm_f(hidden)
