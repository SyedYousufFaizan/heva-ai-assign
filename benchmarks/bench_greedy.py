import statistics
import time
import torch

from src.greedy import greedy_cached, greedy_nocache
from src.utils import get_device, load_model_and_tokenizer, sync_device

MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
PROMPT = "Explain how a hash table handles collisions, with a concrete example in Python."
MAX_NEW_TOKENS = 256
RUNS = 3


def time_fn(fn, device: str) -> tuple[list[int], float]:
    sync_device(device)
    t0 = time.perf_counter()
    tokens = fn()
    sync_device(device)
    elapsed_time = time.perf_counter() - t0
    return tokens, elapsed_time


def main():
    device = get_device()
    dtype = torch.float16 if device != "cpu" else torch.float32
    print(f"Device: {device} | Dtype: {dtype} | Model: {MODEL_ID}")

    tokenizer, model = load_model_and_tokenizer(MODEL_ID, device, dtype)
    input_ids = tokenizer(PROMPT, return_tensors="pt").input_ids.to(device)

    # Warmup before timing so Metal/CUDA kernels compile first
    _ = greedy_nocache(model=model, input_ids=input_ids, max_new_tokens=8)
    _ = greedy_cached(model=model, input_ids=input_ids, max_new_tokens=8)
    sync_device(device)

    no_cache_times, kv_cache_times = [], []
    no_cache_out, kv_cache_out = None, None

    for i in range(RUNS):
        no_cache_out, time_no = time_fn(
            lambda: greedy_nocache(model, input_ids, MAX_NEW_TOKENS), device
        )
        kv_cache_out, time_kv = time_fn(
            lambda: greedy_cached(model, input_ids, MAX_NEW_TOKENS), device
        )
        no_cache_times.append(time_no)
        kv_cache_times.append(time_kv)
        print(
            f"Run {i+1}: no_cache={time_no:.2f}s ({MAX_NEW_TOKENS / time_no:.1f} tok/s) | "
            f"kv_cache={time_kv:.2f}s ({MAX_NEW_TOKENS / time_kv:.1f} tok/s)"
        )

    exact_match = no_cache_out == kv_cache_out
    med_no = statistics.median(no_cache_times)
    med_kv = statistics.median(kv_cache_times)

    print(f"\n--- Summary ({MAX_NEW_TOKENS} output tokens, median of {RUNS} runs) ---")
    print(f"Exact token match: {exact_match}")
    print(f"No-cache: {MAX_NEW_TOKENS / med_no:.2f} tok/s ({med_no:.2f}s)")
    print(f"KV-cache: {MAX_NEW_TOKENS / med_kv:.2f} tok/s ({med_kv:.2f}s)")
    print(f"Speedup:  {med_no / med_kv:.2f}x")


if __name__ == "__main__":
    main()
