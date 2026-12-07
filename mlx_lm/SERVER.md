# HTTP Model Server

> [!NOTE]
> The MLX LM server is not recommended for production as it only implements
> basic security checks.

`mlx_lm.server` is an OpenAI- and Anthropic-compatible server. Start it with:

```shell
pip install mlx-lm
mlx_lm.server --model mlx-community/Qwen3-4B-Instruct-2507-4bit
```

It serves the model given with `--model` at `/v1/chat/completions`,
`/v1/completions`, `/v1/models` and `/health`, with errors in the OpenAI
format. `/health` returns 200 with `{"status": "ok"}`, else 503 with the
status, e.g. `"stalled"`. For all options, run `mlx_lm.server --help`.

If the `generation_config.json` of the model sets `do_sample`, its temperature
(1.0 if it has none), top-p, top-k, min-p and repetition penalty are the
sampling defaults; else decoding is greedy. The flags `--temp`, `--top-p`,
`--top-k` and `--min-p` replace these defaults. A `generation_config.json`
with a bad value is ignored, with a warning. A request without `max_tokens`
generates at most `--max-tokens` tokens (default: 8192), within the context
length.

The decode batch pads each request to the longest one, so with long prompts,
lower `--decode-concurrency` to use less memory. Paged attention, which does
not pad, will be explored in the future.

With `--kv-bits`, the KV cache takes less memory: once a request holds
`--quantized-kv-start` tokens (default: 5000), its cache and that of the
requests decoding with it are quantized to that many bits, in groups of
`--kv-group-size` (default: 64). The decode batch stays quantized, for the
requests that join it too, until it empties. Models whose layers read their
keys and values themselves, such as DeepSeek-V3 and Gemma 2, refuse it at
startup.

A system message after the first becomes user text if the chat template refuses
or drops it. User text after a tool result joins that result if the template
refuses it, as Mistral templates do.

Requests also take `top_k`, `min_p`, `xtc_probability`, `xtc_threshold`,
`repetition_penalty`, the penalties' `*_context_size` (default: 20) and, for
chat, `chat_template_kwargs` and `reasoning_effort`.

A request gets a 400 error if its prompt and `max_tokens` do not fit in the
context length, if `n` is not 1, if a `/v1/completions` prompt is not a string,
or if `stop` has more than 16 strings or a string longer than 256 characters.
So does an option the server does not support, such as a non-text
`response_format` or `tool_choice: "required"`. Another `model` gets a 404.

With `mlx.launch`, it serves one model from several machines, and rank 0 serves
HTTP. The ranks split the tensors of each layer, or the layers with
`--pipeline`.

These differ from the previous `mlx_lm.server`:

- `--max-tokens` is 8192 (was 512), and `--prefill-step-size` is 512 (was 2048)
- CORS is off until `--allowed-origins` sets the origins, `'*'` for any (was `*`)
- `/v1/models` lists the served model only, and `default_model` doesn't name it
- Reasoning is sent as `reasoning` and also as `reasoning_content`
- The fields above that get a 400 were ignored

These features are not supported yet:

- Speculative decoding (`--draft-model`)
- Images
- A model, adapter or draft model in the request
- Models without a chat template (`role_mapping`)
- `seed` with a temperature above 0

## Anthropic Messages API

The server also serves `/v1/messages` and `/v1/messages/count_tokens`, with
errors in the Anthropic format. `thinking` and `output_config.effort` go to the
chat template as `enable_thinking` and `reasoning_effort`. A request without
`thinking` gets the template default, or no reasoning with
`--chat-template-args '{"enable_thinking": false}'`. Images, documents, server
tools, `tool_choice` `any` or `tool`, `output_config.format` and a last
assistant message (prefill) are not supported. The request `model` is ignored.
A `max_tokens` that does not fit is cut to the room left in the context.

For Claude Code, set `ANTHROPIC_BASE_URL=http://127.0.0.1:8080`, any
`ANTHROPIC_AUTH_TOKEN`, and `CLAUDE_CODE_DISABLE_STRUCTURED_OUTPUTS=1`.
