# Copyright © 2025 Apple Inc.

from mlx_lm import batch_generate, load
from mlx_lm.cache import PrefixCache

# Specify the checkpoint
checkpoint = "mlx-community/Llama-3.2-3B-Instruct-4bit"

# Load the corresponding model and tokenizer
model, tokenizer = load(path_or_hf_repo=checkpoint)

# A batch of conversations
conversations = [
    [{"role": "user", "content": p}]
    for p in [
        "Write a story about Einstein.",
        "Why is the sky blue?",
        "What time is it?",
        "How tall is Mt Everest?",
    ]
]
prompts = [
    tokenizer.apply_chat_template(c, add_generation_prompt=True) for c in conversations
]

# Reuse KV prefixes across turns with a shared PrefixCache
prefix_cache = PrefixCache(max_sequences=len(prompts))

# Set `verbose=True` to see generation statistics
result = batch_generate(
    model,
    tokenizer,
    prompts,
    verbose=False,
    prefix_cache=prefix_cache,
    max_tokens=2048,
)
print(result.texts[-1])

follow_ups = [
    "Could you summarize that?",
    "And what about the sea?",
    "Try again?",
    "And Mt Olympus?",
]
for conversation, reply, follow_up in zip(
    conversations, result.texts, follow_ups, strict=True
):
    conversation.append({"role": "assistant", "content": reply})
    conversation.append({"role": "user", "content": follow_up})

prompts = [
    tokenizer.apply_chat_template(c, add_generation_prompt=True) for c in conversations
]
result = batch_generate(
    model,
    tokenizer,
    prompts,
    verbose=False,
    prefix_cache=prefix_cache,
)
print(result.texts[-1])
