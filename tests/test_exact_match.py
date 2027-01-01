# tests/test_exact_match.py
import os
import pytest
import torch

from src.greedy import greedy_cached
from src.speculative import speculative_decode
from src.utils import get_device, load_model_and_tokenizer

TARGET_ID = "Qwen/Qwen2.5-1.5B-Instruct"
DRAFT_ID = "Qwen/Qwen2.5-0.5B-Instruct"
MAX_NEW_TOKENS = 64
K = 4

PROMPTS = [
    "Explain how a hash table handles collisions, with a short Python example.",
    "Write a Python function to check if a string is a valid palindrome.",
    "What is the difference between TCP and UDP? Keep it concise.",
    "Implement binary search in Python with type hints.",
    "Why is a KV cache useful during autoregressive LLM decoding?",
    "Summarize the water cycle in three bullet points.",
    "Write a SQL query to find the second highest salary in an employees table.",
    "Explain recursion to a 12-year-old using a concrete analogy.",
    "Convert the decimal number 42 into binary step by step.",
    "What are the main causes of memory leaks in Python?",
    "Write a Python decorator that measures function execution time.",
    "Compare B-trees and LSM-trees for database indexing.",
    "List five common HTTP status codes and what each one means.",
    "Explain the bias-variance tradeoff in machine learning.",
    "Write a short regex to validate an email address and explain each part.",
    "What happens when you type a URL into a browser and press Enter?",
    "Implement a simple LRU cache class in Python using OrderedDict.",
    "Why does cosine similarity ignore vector magnitude?",
    "Give three practical tips for debugging a slow PostgreSQL query.",
    "Write a Python generator that yields Fibonacci numbers indefinitely.",
]


@pytest.fixture(scope="module")
def models():
    device = get_device()
    # Set SPEC_DTYPE=float32 in env to compare float32 vs float16 if fp16 drifts
    dtype_env = os.environ.get("SPEC_DTYPE", "float16")
    if device == "cpu" or dtype_env == "float32":
        dtype = torch.float32
    elif dtype_env == "bfloat16":
        dtype = torch.bfloat16
    else:
        dtype = torch.float16

    tokenizer, target = load_model_and_tokenizer(TARGET_ID, device, dtype)
    _, draft = load_model_and_tokenizer(DRAFT_ID, device, dtype)
    return device, dtype, tokenizer, target, draft


@pytest.mark.parametrize("prompt_idx,prompt", list(enumerate(PROMPTS)))
def test_speculative_matches_greedy_exact(models, prompt_idx, prompt):
    device, dtype, tokenizer, target, draft = models
    input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)
    eos_id = tokenizer.eos_token_id

    greedy_ids = greedy_cached(target, input_ids, MAX_NEW_TOKENS, eos_token_id=eos_id)
    spec_res = speculative_decode(
        target, draft, input_ids, MAX_NEW_TOKENS, k=K, eos_token_id=eos_id
    )

    if greedy_ids != spec_res.tokens:
        first_diff = next(
            (i for i, (a, b) in enumerate(zip(greedy_ids, spec_res.tokens)) if a != b),
            min(len(greedy_ids), len(spec_res.tokens)),
        )
        g_tok = greedy_ids[first_diff] if first_diff < len(greedy_ids) else None
        s_tok = spec_res.tokens[first_diff] if first_diff < len(spec_res.tokens) else None
        pytest.fail(
            f"Prompt #{prompt_idx} diverged at step {first_diff} (dtype={dtype}): "
            f"greedy={g_tok} ({tokenizer.decode([g_tok]) if g_tok is not None else 'END'!r}) vs "
            f"spec={s_tok} ({tokenizer.decode([s_tok]) if s_tok is not None else 'END'!r})"
        )
