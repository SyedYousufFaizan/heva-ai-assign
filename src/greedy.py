import torch
from transformers import DynamicCache


@torch.inference_mode()
def greedy_nocache(
    model,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    eos_token_id: int | None = None,
) -> list[int]:
    """Greedy decoding without a KV cache: re-runs the full sequence every step."""
    seq = input_ids.clone()
    generated: list[int] = []

    for _ in range(max_new_tokens):
        outputs = model(input_ids=seq, use_cache=False)
        # outputs.logits has shape (batch, seq_len, vocab_size); take the last position
        next_token = outputs.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        token_id = int(next_token.item())
        generated.append(token_id)

        if eos_token_id is not None and token_id == eos_token_id:
            break

        seq = torch.cat([seq, next_token], dim=1)

    return generated


@torch.inference_mode()
def greedy_cached(
    model,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    eos_token_id: int | None = None,
) -> list[int]:
    """Greedy decoding with a KV cache: prefill prompt once, then 1 token per step."""
    if max_new_tokens <= 0:
        return []

    cache = DynamicCache()
    generated: list[int] = []

    # Prefill: process the entire prompt once to populate K/V states
    output = model(input_ids=input_ids, past_key_values=cache, use_cache=True)
    next_token = output.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    next_token_id = int(next_token.item())
    generated.append(next_token_id)

    if eos_token_id is not None and next_token_id == eos_token_id:
        return generated

    # Decode: pass only the single newest token each step
    for _ in range(max_new_tokens - 1):
        output = model(input_ids=next_token, past_key_values=cache, use_cache=True)
        next_token = output.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        next_token_id = int(next_token.item())
        generated.append(next_token_id)

        if eos_token_id is not None and next_token_id == eos_token_id:
            break

    return generated
