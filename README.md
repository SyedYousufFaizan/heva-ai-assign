# Speculative Decoding from Scratch

Greedy decoding (no cache and KV cache) and greedy speculative decoding written directly on top of `model(...)` forward passes and `transformers.DynamicCache`. No `model.generate()`, no Hugging Face assisted generation, and no hosted APIs.

## 1. Hardware, Setup, and Results

- Hardware: Apple M4, 16 GB unified memory, PyTorch MPS (`mps`), Python 3.12 (`uv`), `transformers` 5.27.1
- Models: Target `Qwen/Qwen2.5-1.5B-Instruct`, Draft `Qwen/Qwen2.5-0.5B-Instruct` (shared tokenizer), `torch.float16` on GPU/MPS (`torch.float32` on CPU)

### Repo Layout and Commands

```text
src/
  utils.py              # Device detection (cuda/mps/cpu), GPU clock sync, model loader
  greedy.py             # Part 1: greedy_nocache and greedy_cached (DynamicCache)
  speculative.py        # Part 2: speculative_decode and rewind_cache rollback helper
tests/
  test_exact_match.py   # Part 3: 20-prompt exact token-ID match test (pytest)
benchmarks/
  bench_greedy.py       # Part 1 benchmark: no-cache vs KV-cache at 256 tokens
  bench_speculative.py  # Part 4 benchmark: k=2, 4, 8 across 10 prompts
  bench_code_vs_chat.py # Optional benchmark: code completion vs open chat (10 prompts each)
```

```bash
uv sync
uv run pytest -v                               # 20-prompt exact token-ID match test (k=4)
uv run python -m benchmarks.bench_greedy       # Part 1: no-cache vs KV-cache at 256 tokens
uv run python -m benchmarks.bench_speculative  # Part 4: k=2, 4, 8 across 10 prompts
uv run python -m benchmarks.bench_code_vs_chat # Optional: code completion vs open chat
```

To force `float32` in the exact-match test:

```bash
SPEC_DTYPE=float32 uv run pytest -v
```

### Part 1: Greedy Decoding, No Cache vs KV Cache (`Qwen2.5-1.5B-Instruct`, 256 output tokens, median of 3 runs)

| Mode | Median Time | Throughput | Speedup | Exact Token Match |
| :--- | ---: | ---: | ---: | :---: |
| No KV Cache | 45.21s | 5.66 tok/s | 1.00x | True |
| With KV Cache | 8.39s | 30.51 tok/s | 5.39x | True |

### Part 3: Exact Equality Test (`tests/test_exact_match.py`)

All 20 prompts passed (`91.58s`) comparing `greedy_cached` against `speculative_decode(..., k=4)` at `max_new_tokens=64` in `float16` on M4 MPS.

No float16 divergence showed up across the 20 prompts here. Because 1-token greedy decode (matrix-vector) and `k+1`-token verification (matrix-matrix) can still round differently on near-tied logits on other GPUs or longer outputs, the test prints the exact first step and token ID if a mismatch happens, and supports `SPEC_DTYPE=float32` to separate float rounding from cache bugs.

### Part 4: Speculative Decoding Benchmark (10 prompts x 128 fixed tokens = 1,280 tokens/run, median of 3 runs)

Both models are warmed up before timing, `sync_device()` (`torch.mps.synchronize()` / `torch.cuda.synchronize()`) runs right before starting and stopping `time.perf_counter()`, and `eos_token_id=None` keeps every mode at the same 1,280 generated tokens.

| Mode | Median Time | Throughput | Speedup vs Greedy | Acceptance Rate | Avg Tokens / Round |
| :--- | ---: | ---: | ---: | ---: | ---: |
| KV-Cached Greedy | 44.57s | 28.72 tok/s | 1.00x | - | 1.00 |
| Speculative (`k=2`) | 33.28s | 38.46 tok/s | 1.34x | 71.9% | 2.44 |
| Speculative (`k=4`) | 34.01s | 37.64 tok/s | 1.31x | 57.7% | 3.31 |
| Speculative (`k=8`) | 42.39s | 30.20 tok/s | 1.05x | 39.5% | 4.16 |

#### Optional: Code Completion vs Open Chat (10 prompts each x 128 tokens, median of 3 runs)

| Mode | Code: Speedup (tok/s) | Code: Accept | Open Chat: Speedup (tok/s) | Open Chat: Accept |
| :--- | ---: | ---: | ---: | ---: |
| KV-Cached Greedy | 1.00x (28.38) | - | 1.00x (28.56) | - |
| Speculative (`k=2`) | 1.41x (39.91) | 87.3% | 1.25x (35.80) | 63.4% |
| Speculative (`k=4`) | 1.43x (40.54) | 80.3% | 1.18x (33.81) | 48.4% |
| Speculative (`k=8`) | 1.55x (44.11) | 68.8% | 0.88x (25.12) | 31.3% |

`Qwen2.5-0.5B` (24 layers) vs `1.5B` (28 layers) is only a 3x size gap, and eager PyTorch on MPS pays Python + Metal launch overhead on every serial draft call. On code completion, predictable syntax keeps acceptance high (`68.8%` even at `k=8`), so `k=8` hits `1.55x`. On open chat, the `0.5B` model diverges quickly (`31.3%` acceptance at `k=8`), making `k=8` slower than plain cached greedy (`0.88x`), while `k=2` stays fastest (`1.25x`). On the mixed prompt set, `k=2` and `k=4` are the sweet spot.

## 2. Choices Made and Alternatives Considered

- Kept both caches aligned to `prefix_len` (excluding `last_token`) at the start of every loop iteration. That lets verification (`[last_token, d_0, ..., d_{steps-1}]`) and rollback (`new_cache_len = prefix_len + 1 + n_accepted`) use the same formula for both rejections and full acceptance.
- When all `k` draft tokens are accepted, `draft_cache` is 1 token behind `target_cache` because the draft never ran a forward pass on `d_{k-1}`. Instead of spending an extra forward pass just to catch up `draft_cache`, the next round feeds `[d_{k-1}, bonus_token]` together in one call.
- Used `DynamicCache` in-place updates with a small `rewind_cache()` helper instead of passing raw `(k, v)` tuples manually across 28 layers each step.
- Used real `eos_token_id` stopping in tests, and `eos_token_id=None` in benchmarks so all modes generate the exact same number of tokens (256 in Part 1, 1,280 in Part 4) for fair timing comparisons.
- Built the optional code-vs-chat comparison (`bench_code_vs_chat.py`), and skipped `temperature=0.8` rejection sampling and `batch_size > 1` given the 48-hour window.

## 3. What Did Not Work / Bugs Hit

- `DynamicCache.crop()` breaking change in `transformers` v5: calling `cache.crop(new_cache_len)` (the v4 absolute-length API) raised `ValueError: Calling crop with a positive value (12) is not supported. Please use a negative integer to remove that number of tokens from the cache instead.` Checked `transformers/cache_utils.py` and added `rewind_cache(cache, target_len)` passing `-(cache.get_seq_length() - target_len)`.
- Off-by-one bug in `greedy_cached`: my first decode loop ran `range(max_new_tokens)` after prefill had already emitted token 1, generating 257 tokens instead of 256 (`pair[1` vs `pair[1]`) and failing exact match. Fixed to `range(max_new_tokens - 1)`.
- Async GPU timer bug: originally placed `sync_device(device)` after `time.perf_counter() - t0` instead of before stopping the clock. Moved it strictly before both start and stop reads.
- Swapped unpack order: `load_model_and_tokenizer` returned `(tokenizer, model)` while `bench_greedy.py` unpacked `model, tokenizer`, passing the prompt string into `Qwen2ForCausalLM.forward`.
- `transformers` v5 prints a `FutureWarning` that `past_key_values` will be renamed to `cache` in v5.40.0. Left `past_key_values` in place so it stays compatible with older versions too.

## 4. What Would Break First at Multi-User Scale (and What I Would Change)

1. Ragged acceptance lengths across a batch: with `batch_size > 1`, one user might accept 4 tokens while another accepts 0. Dense tensors cannot crop individual rows to different lengths without heavy padding and masking overhead. I would move to paged per-request KV blocks (PagedAttention, like vLLM/SGLang) with continuous iteration-level batching so each request advances and rolls back independently.
2. KV cache memory fragmentation and OOM: `DynamicCache` grows by concatenating contiguous tensors per request, which fragments memory quickly across many concurrent prompts. I would switch to a pre-allocated fixed-size KV block pool plus prefix caching for shared system prompts.
3. Compute-bound crossover at high batch sizes: speculative decoding helps when single-request decode is memory-bandwidth bound. At larger batch sizes `B`, verifying `B * (k + 1)` tokens becomes compute-bound and can run slower than standard decoding (similar to how `k=8` already dropped to `0.88x` on open chat). I would add an adaptive `k` scheduler that lowers or disables `k` based on active batch size and rolling acceptance rate, plus `torch.compile` / CUDA Graphs to remove Python kernel-launch overhead.

## 5. Tools Used (Including AI)

- Python 3.12, `uv`, PyTorch (MPS), Hugging Face `transformers`, and `pytest` for running Qwen2.5 locally, KV caching, tests, and benchmarks.
- Hand-written core setup and greedy decoding: I wrote the model setup, both greedy decoding loops (`greedy_nocache` and `greedy_cached`), and the initial benchmark code by hand first to actually build my understanding of forward passes, logits, and KV caching (which is part of why I ran short on time for the video).
- Antigravity (Gemini): used for research on speculative decoding and KV-cache rollback, helping put together the speculative loop, pytest suite, and benchmark scripts, running and analyzing the benchmark results, and debugging the `transformers` v5 `crop()` error, prefill off-by-one bug, and GPU sync ordering. All tests and benchmarks ran locally on my Apple M4.

## Missing Item

- 5-10 minute walkthrough video: ran out of time before the 48-hour window to record it. All required code, tests (20/20 passing), benchmarks (including the optional code-vs-chat split), and this README are complete here, and I will follow up with the video link soon.
