# Speculative Decoding from Scratch

Manual greedy decoding (with and without KV cache) and greedy speculative decoding built directly on top of `model(...)` forward passes and `transformers.DynamicCache`. No `model.generate()`, no assisted generation, and no hosted APIs.

## 1. Hardware, Setup, and Results

- **Hardware:** Apple M4, 16 GB unified memory, PyTorch MPS (`mps`), Python 3.12 (`uv`), `transformers` 5.27.1.
- **Models:** Target `Qwen/Qwen2.5-1.5B-Instruct`, Draft `Qwen/Qwen2.5-0.5B-Instruct` (shared tokenizer), `torch.float16` on GPU/MPS (`torch.float32` on CPU).

### Setup and Run

```text
src/
  utils.py             # Device auto-detect (cuda/mps/cpu), GPU clock sync, model loader
  greedy.py            # Part 1: greedy_nocache and greedy_cached (DynamicCache)
  speculative.py       # Part 2: speculative_decode + rewind_cache rollback helper
tests/
  test_exact_match.py  # Part 3: 20-prompt exact token-ID match test (pytest)
benchmarks/
  bench_greedy.py      # Part 1 benchmark: no-cache vs KV-cache at 256 tokens
  bench_speculative.py # Part 4 benchmark: k=2, 4, 8 across 10 prompts
  bench_code_vs_chat.py# Optional benchmark: code completion vs open chat (10 prompts each)
```

```bash
uv sync
uv run pytest -v                               # 20-prompt exact token-ID match test (k=4)
uv run python -m benchmarks.bench_greedy       # Part 1: no-cache vs KV-cache at 256 tokens
uv run python -m benchmarks.bench_speculative  # Part 4: k=2, 4, 8 across 10 prompts
uv run python -m benchmarks.bench_code_vs_chat # Optional: code completion vs open chat
```

To force `float32` in the exact-match test (e.g. if testing float drift on another GPU):

```bash
SPEC_DTYPE=float32 uv run pytest -v
```

### Part 1: Greedy Decoding, No Cache vs KV Cache (`Qwen2.5-1.5B-Instruct`, 256 output tokens, median of 3 runs)

| Mode | Median Time | Throughput | Speedup | Exact Token Match |
| :--- | ---: | ---: | ---: | :---: |
| No KV Cache | 45.21s | 5.66 tok/s | 1.00x | True |
| With KV Cache | 8.39s | 30.51 tok/s | 5.39x | True |

### Part 3: Exact Equality Test (`tests/test_exact_match.py`)

- **Result:** **20/20 PASSED** (`91.58s`) comparing `greedy_cached` against `speculative_decode(..., k=4)` at `max_new_tokens=64` in `float16` on M4 MPS.
- **Floating-point note:** Zero token divergence occurred across all 20 prompts in `float16`. Even so, GEMV (1-token greedy) vs GEMM (`k+1`-token verification) can still flip `argmax` on near-tied logits on longer sequences or other accelerators, so the test logs the exact first divergent step/token on failure and supports `SPEC_DTYPE=float32` to isolate precision drift from logic bugs.

### Part 4: Speculative Decoding Benchmark (10 prompts x 128 fixed tokens = 1,280 tokens/run, median of 3 runs)

Warmup runs execute before timing, `sync_device()` (`torch.mps.synchronize()` / `torch.cuda.synchronize()`) runs immediately before starting and stopping `time.perf_counter()`, and `eos_token_id=None` keeps every mode at an identical 1,280 generated tokens.

| Mode | Median Time | Throughput | Speedup vs Greedy | Acceptance Rate | Avg Tokens / Round |
| :--- | ---: | ---: | ---: | ---: | ---: |
| KV-Cached Greedy | 44.57s | 28.72 tok/s | 1.00x | - | 1.00 |
| Speculative (`k=2`) | 33.28s | 38.46 tok/s | **1.34x** | 71.9% | 2.44 |
| Speculative (`k=4`) | 34.01s | 37.64 tok/s | 1.31x | 57.7% | 3.31 |
| Speculative (`k=8`) | 42.39s | 30.20 tok/s | 1.05x | 39.5% | 4.16 |

#### Optional: Code Completion vs Open Chat (10 prompts each x 128 tokens, median of 3 runs)

| Mode | Code: Speedup (tok/s) | Code: Accept | Open Chat: Speedup (tok/s) | Open Chat: Accept |
| :--- | ---: | ---: | ---: | ---: |
| KV-Cached Greedy | 1.00x (28.38) | - | 1.00x (28.56) | - |
| Speculative (`k=2`) | 1.41x (39.91) | 87.3% | **1.25x** (35.80) | 63.4% |
| Speculative (`k=4`) | 1.43x (40.54) | 80.3% | 1.18x (33.81) | 48.4% |
| Speculative (`k=8`) | **1.55x** (44.11) | 68.8% | **0.88x** (25.12) | 31.3% |

**Why optimal `k` flips by workload:** `Qwen2.5-0.5B` (24 layers) vs `1.5B` (28 layers) is only a 3x parameter gap, and eager PyTorch on MPS pays Python + Metal launch overhead on every serial draft step. On structured **code completion**, predictable syntax keeps acceptance high (`68.8%` even at `k=8`), pushing speedup up to **1.55x**. On **open chat**, `0.5B` diverges quickly (`31.3%` acceptance at `k=8`), so 8 serial draft calls actually make `k=8` **slower than greedy (`0.88x`)**, while `k=2` stays fastest (`1.25x`). On mixed prompts, `k=2..4` is the sweet spot.

## 2. Design Choices and Alternatives Considered

- **Single cache invariant (`prefix_len` excludes `last_token`):** Keeping both `target_cache` and `draft_cache` aligned to `prefix_len` at the start of every round makes verification (`verify_input = [last_token, d_0, ..., d_{steps-1}]`) and rollback (`new_cache_len = prefix_len + 1 + n_accepted`) simple and uniform for both partial rejection and full acceptance.
- **Zero-extra-pass draft catchup on 100% acceptance:** When all `k` draft tokens are accepted, `draft_cache` is 1 token behind `target_cache` because the draft model never ran a forward pass on `d_{k-1}`. Instead of running an extra single-token forward pass just to sync `draft_cache`, we pass `[d_{k-1}, bonus_token]` together on the next round's first draft call.
- **`DynamicCache` in-place updates + `rewind_cache()` vs manual KV tuples:** `DynamicCache` avoids re-allocating Python tuples across 28 layers on every step while still giving clean truncation via `crop()`.
- **Fixed token budget (`eos_token_id=None`) in benchmarks vs early EOS stopping:** Used `eos_token_id=tokenizer.eos_token_id` in tests (realistic generation) and `eos_token_id=None` in benchmarks so all modes generate exactly 256 (Part 1) or 1,280 (Part 4) tokens for clean wall-clock comparisons.
- **Optional items:** Implemented the separate code-completion vs open-chat benchmark (`bench_code_vs_chat.py`); left out `temperature=0.8` rejection sampling and `batch_size > 1` to stay focused on core correctness and clean benchmarks within the 48-hour window.

## 3. What Did Not Work / Bugs Hit Along the Way

- **`transformers` v5 `DynamicCache.crop()` breaking change:** Calling `cache.crop(new_cache_len)` (the `transformers` v4 absolute-length API) raised `ValueError: Calling crop with a positive value (12) is not supported. Please use a negative integer to remove that number of tokens from the cache instead.` Inspected `transformers/cache_utils.py` and wrote `rewind_cache(cache, target_len)` to compute `-(cache.get_seq_length() - target_len)`.
- **Off-by-one prefill bug in `greedy_cached`:** First version ran `for _ in range(max_new_tokens):` after prefill had already emitted token #1, producing 257 tokens instead of 256 (`pair[1` vs `pair[1]`) and failing exact match. Fixed to `range(max_new_tokens - 1)`.
- **Async GPU timing order bug:** Initially called `sync_device(device)` *after* computing `time.perf_counter() - t0` instead of before stopping the timer, which under-counted GPU latency. Fixed to sync strictly before both start and stop reads.
- **Swapped return unpack order:** `load_model_and_tokenizer` returned `(tokenizer, model)` while `bench_greedy.py` initially unpacked `model, tokenizer`, feeding a prompt string into `Qwen2ForCausalLM.forward`.
- **`transformers` v5 deprecation note:** `Qwen2ForCausalLM.forward` emits a `FutureWarning` that `past_key_values` will be renamed to `cache` in v5.40.0; kept `past_key_values` for backward compatibility with older `transformers` versions.

## 4. What Would Break First at Multi-User Scale (and What I Would Change)

1. **Ragged acceptance lengths across a batch:** At `batch_size > 1`, user A may accept 4 draft tokens while user B accepts 0. Dense tensor batching cannot crop different rows of a single KV tensor to different lengths without heavy masking/padding waste. **Fix:** Move to per-sequence paged KV blocks (PagedAttention, as in vLLM/SGLang) with continuous (iteration-level) batching so each request advances and rolls back independently.
2. **KV cache memory fragmentation and OOM:** `DynamicCache` grows by concatenating contiguous tensors per request. Serving dozens of concurrent long prompts causes memory fragmentation and OOM. **Fix:** Pre-allocate fixed-size KV blocks in a shared block pool + prefix caching for shared system prompts.
3. **Compute-bound crossover (speculative decoding can become *slower*):** Speculative decoding wins at low batch sizes when decode is memory-bandwidth bound. At high concurrent batch sizes `B`, verifying `B * (k + 1)` tokens saturates GPU FLOPs and makes speculative verification slower than normal decoding. **Fix:** Adaptive `k` scheduler that shrinks `k` (or disables speculation) as active batch size rises, plus `torch.compile` / CUDA Graphs to eliminate the Python kernel-launch overhead that hurt `k=8` here.

## 5. Tools Used (Including AI)

- **Python 3.12, `uv`, PyTorch (MPS), Hugging Face `transformers`, `pytest`** for running Qwen2.5 locally, KV caching, exact-match testing, and benchmarking.
- **Hand-written core setup & greedy decoding:** Wrote the model setup, greedy decoding loops (`greedy_nocache` and `greedy_cached`), and initial benchmark code by hand first to actually build intuition for how `model(...)` forward passes, logits, and KV caching work underneath (which is part of why the timeline got tight before recording the video).
- **Antigravity (Gemini):** Used for conceptual research on speculative decoding and KV-cache rollback, helping structure the speculative decoding loop, pytest suite, and benchmark/eval scripts, running and analyzing the benchmark results, and debugging (`transformers` v5 `crop()` negative-offset error, prefill off-by-one bug, and GPU sync ordering). All tests and benchmarks ran and were verified locally on my Apple M4.

## Missing Item

- **5-10 minute walkthrough video:** Not recorded before the 48-hour cutoff; all required code, tests (20/20 passing), benchmarks (including the optional code-vs-chat split), and this README are complete here, and I will follow up with the video link shortly.
