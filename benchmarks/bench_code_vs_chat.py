# benchmarks/bench_code_vs_chat.py
import torch

from benchmarks.bench_speculative import (
    DRAFT_ID,
    K_VALUES,
    MAX_NEW_TOKENS,
    RUNS,
    TARGET_ID,
    benchmark_mode,
)
from src.greedy import greedy_cached
from src.speculative import speculative_decode
from src.utils import get_device, load_model_and_tokenizer, sync_device

CODE_PROMPTS = [
    "```python\ndef binary_search(nums: list[int], target: int) -> int:\n    left, right = 0, len(nums) - 1\n",
    "```python\nclass LRUCache:\n    def __init__(self, capacity: int):\n        self.capacity = capacity\n",
    "```python\ndef merge_sort(arr: list[int]) -> list[int]:\n    if len(arr) <= 1:\n        return arr\n",
    "```python\ndef is_valid_parentheses(s: str) -> bool:\n    stack = []\n    pairs = {')': '(', ']': '[', '}': '{'}\n",
    "```python\nimport heapq\n\ndef dijkstra(graph: dict[str, list[tuple[str, int]]], start: str) -> dict[str, int]:\n",
    "```python\nfrom dataclasses import dataclass\n\n@dataclass\nclass Node:\n    val: int\n    next: 'Node | None' = None\n\ndef reverse_list(head: Node | None) -> Node | None:\n",
    "```python\ndef top_k_frequent(nums: list[int], k: int) -> list[int]:\n    counts: dict[int, int] = {}\n",
    "```sql\n-- Find the top 3 highest-paid employees in each department\nSELECT department_id, employee_name, salary\nFROM (\n",
    "```python\nasync def fetch_with_retry(client, url: str, retries: int = 3):\n    for attempt in range(retries):\n",
    "```python\ndef flatten_dict(d: dict, parent_key: str = '', sep: str = '.') -> dict:\n    items = []\n",
]

CHAT_PROMPTS = [
    "I just moved to a new city where I don't know anyone. What are some practical ways to make friends as an adult?",
    "Give me a realistic 3-day itinerary for a first-time visitor to Kyoto on a modest budget.",
    "Why do some great books fail to translate well into movies? Use a couple of concrete angles.",
    "I'm thinking about switching from freelancing to joining an early-stage startup. What tradeoffs should I weigh?",
    "Describe what a rainy late evening at a quiet roadside tea stall feels like.",
    "What are three unpopular opinions about modern productivity advice that actually make sense?",
    "Help me brainstorm five fun weekend hobbies that don't involve looking at a screen.",
    "Explain why people tend to underestimate how long creative projects take to finish.",
    "If you had to redesign how high schools teach personal finance, what would you include first?",
    "Write a short, friendly email politely declining a freelance project because my schedule is full.",
]


def run_suite(name: str, prompts: list[str], tokenizer, target, draft, device: str):
    encoded = [tokenizer(p, return_tensors="pt").input_ids.to(device) for p in prompts]

    print(f"\n=== Suite: {name} ({len(prompts)} prompts x {MAX_NEW_TOKENS} tokens, {RUNS} runs) ===")
    print("Benchmarking Cached Greedy (baseline)...")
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

    return rows


def print_table(title: str, rows):
    print(f"\n--- {title} ---")
    print("| Mode | Median Time (s) | Throughput (tok/s) | Speedup vs Greedy | Acceptance Rate |")
    print("| :--- | ---: | ---: | ---: | ---: |")
    for name, t, tps, sp, acc in rows:
        acc_str = f"{acc:.1%}" if acc is not None else "-"
        print(f"| {name} | {t:.2f}s | {tps:.2f} | {sp:.2f}x | {acc_str} |")


def main():
    device = get_device()
    dtype = torch.float16 if device != "cpu" else torch.float32
    print(f"Device: {device} | Dtype: {dtype} | Target: {TARGET_ID} | Draft: {DRAFT_ID}")

    tokenizer, target = load_model_and_tokenizer(TARGET_ID, device, dtype)
    _, draft = load_model_and_tokenizer(DRAFT_ID, device, dtype)

    # Warmup both models
    sample = tokenizer(CODE_PROMPTS[0], return_tensors="pt").input_ids.to(device)
    print("Warming up...")
    _ = greedy_cached(target, sample, max_new_tokens=16)
    _ = speculative_decode(target, draft, sample, max_new_tokens=16, k=4)
    sync_device(device)

    code_rows = run_suite("Code Completion", CODE_PROMPTS, tokenizer, target, draft, device)
    chat_rows = run_suite("Open Chat", CHAT_PROMPTS, tokenizer, target, draft, device)

    print_table("Code Completion (10 prompts x 128 tokens, median of 3 runs)", code_rows)
    print_table("Open Chat (10 prompts x 128 tokens, median of 3 runs)", chat_rows)


if __name__ == "__main__":
    main()
