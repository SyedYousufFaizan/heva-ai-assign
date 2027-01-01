# benchmarks/bench_speculative.py
import statistics
import time
import torch

from src.greedy import greedy_cached
from src.speculative import speculative_decode
from src.utils import get_device, load_model_and_tokenizer, sync_device

TARGET_ID = "Qwen/Qwen2.5-1.5B-Instruct"
DRAFT_ID = "Qwen/Qwen2.5-0.5B-Instruct"
MAX_NEW_TOKENS = 128
K_VALUES = [2, 4, 8]
RUNS = 3

PROMPTS = [
    "Explain how a hash table handles collisions, with a short Python example.",
    "Write a Python function to implement merge sort with comments.",
    "What is the difference between a process and a thread in operating systems?",
    "Implement a binary search tree insert and search method in Python.",
    "Explain how attention works in a Transformer model in plain English.",
    "Write a SQL query to find duplicate emails in a users table and delete them.",
    "Describe the CAP theorem and give a real-world database example for each tradeoff.",
    "Write a Python class for a thread-safe ring buffer.",
    "How does HTTPS use both asymmetric and symmetric encryption?",
    "Implement Dijkstra's shortest path algorithm in Python using heapq.",
]


def benchmark_mode(run_one_prompt, encoded_prompts, device: str):
    run_times = []
    acceptance_rates = []
    total_tokens_per_run = len(encoded_prompts) * MAX_NEW_TOKENS

    for r in range(RUNS):
        total_proposed = 0
        total_accepted = 0
        sync_device(device)
        t0 = time.perf_counter()

        for input_ids in encoded_prompts:
            res = run_one_prompt(input_ids)
            if hasattr(res, "total_proposed"):
                total_proposed += res.total_proposed
                total_accepted += res.total_accepted

        sync_device(device)
        elapsed = time.perf_counter() - t0
        run_times.append(elapsed)
        if total_proposed > 0:
            acceptance_rates.append(total_accepted / total_proposed)
        print(f"  Run {r+1}/{RUNS}: {elapsed:.2f}s ({total_tokens_per_run / elapsed:.2f} tok/s)")

    med_time = statistics.median(run_times)
    med_tps = total_tokens_per_run / med_time
    med_acc = statistics.median(acceptance_rates) if acceptance_rates else None
    return med_time, med_tps, med_acc


def main():
    device = get_device()
    dtype = torch.float16 if device != "cpu" else torch.float32
    print(f"Device: {device} | Dtype: {dtype} | Target: {TARGET_ID} | Draft: {DRAFT_ID}")
    print(f"Prompts: {len(PROMPTS)} | Output tokens/prompt: {MAX_NEW_TOKENS} | Runs: {RUNS}\n")

    tokenizer, target = load_model_and_tokenizer(TARGET_ID, device, dtype)
    _, draft = load_model_and_tokenizer(DRAFT_ID, device, dtype)
    encoded = [tokenizer(p, return_tensors="pt").input_ids.to(device) for p in PROMPTS]

    # Warmup both models
    print("Warming up...")
    _ = greedy_cached(target, encoded[0], max_new_tokens=16)
    _ = speculative_decode(target, draft, encoded[0], max_new_tokens=16, k=4)
    sync_device(device)

    print("\nBenchmarking Cached Greedy (baseline)...")
    base_time, base_tps, _ = benchmark_mode(
        lambda ids: greedy_cached(target, ids, MAX_NEW_TOKENS, eos_token_id=None),
        encoded,
        device,
    )

    rows = [("KV-Cached Greedy", base_time, base_tps, 1.0, None)]

    for k in K_VALUES:
        print(f"\nBenchmarking Speculative Decoding (k={k})...")
        t, tps, acc = benchmark_mode(
            lambda ids, k=k: speculative_decode(
                target, draft, ids, MAX_NEW_TOKENS, k=k, eos_token_id=None
            ),
            encoded,
            device,
        )
        rows.append((f"Speculative (k={k})", t, tps, base_time / t, acc))

    print("\n--- Summary (10 prompts x 128 tokens, median of 3 runs) ---")
    print("| Mode | Median Time (s) | Throughput (tok/s) | Speedup vs Greedy | Acceptance Rate |")
    print("| :--- | ---: | ---: | ---: | ---: |")
    for name, t, tps, sp, acc in rows:
        acc_str = f"{acc:.1%}" if acc is not None else "—"
        print(f"| {name} | {t:.2f}s | {tps:.2f} | {sp:.2f}x | {acc_str} |")


if __name__ == "__main__":
    main()
