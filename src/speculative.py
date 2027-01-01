# src/speculative.py
from dataclasses import dataclass
import torch
from transformers import DynamicCache


@dataclass
class SpeculativeResult:
    tokens: list[int]
    total_proposed: int
    total_accepted: int

    @property
    def acceptance_rate(self) -> float:
        return self.total_accepted / self.total_proposed if self.total_proposed > 0 else 0.0

def rewind_cache(cache: DynamicCache, target_len: int) -> None:
    """Truncate DynamicCache back to target_len tokens (transformers v5 API)."""
    to_remove = cache.get_seq_length() - target_len
    if to_remove > 0:
        cache.crop(-to_remove)

@torch.inference_mode()
def speculative_decode(
    target_model,
    draft_model,
    input_ids: torch.Tensor,
    max_new_tokens: int,
    k: int = 4,
    eos_token_id: int | None = None,
) -> SpeculativeResult:
    if max_new_tokens <= 0:
        return SpeculativeResult([], 0, 0)

    target_cache = DynamicCache()
    draft_cache = DynamicCache()

    # 1. Prefill both models on the prompt
    t_out = target_model(input_ids=input_ids, past_key_values=target_cache, use_cache=True)
    _ = draft_model(input_ids=input_ids, past_key_values=draft_cache, use_cache=True)

    last_token = t_out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    generated = [int(last_token.item())]

    if eos_token_id is not None and generated[-1] == eos_token_id:
        return SpeculativeResult(generated, 0, 0)

    prefix_len = input_ids.shape[1]  # current cache length (excludes last_token)
    draft_next_input = last_token    # 1 token normally; 2 tokens after full acceptance
    total_proposed = 0
    total_accepted = 0

    while len(generated) < max_new_tokens:
        remaining = max_new_tokens - len(generated)
        steps = min(k, remaining)

        # 2. Draft proposes `steps` tokens
        draft_tokens: list[torch.Tensor] = []
        d_in = draft_next_input
        for _ in range(steps):
            d_out = draft_model(input_ids=d_in, past_key_values=draft_cache, use_cache=True)
            d_tok = d_out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            draft_tokens.append(d_tok)
            d_in = d_tok
        total_proposed += steps

        # 3. Target scores [last_token, d_0, ..., d_{steps-1}] in ONE forward pass
        verify_input = torch.cat([last_token] + draft_tokens, dim=1)
        t_out = target_model(input_ids=verify_input, past_key_values=target_cache, use_cache=True)
        target_preds = t_out.logits[0].argmax(dim=-1)  # length: steps + 1

        # 4. Find longest matching prefix
        n_accepted = 0
        for i in range(steps):
            if int(draft_tokens[i].item()) == int(target_preds[i].item()):
                n_accepted += 1
            else:
                break
        total_accepted += n_accepted

        # 5. Append accepted draft tokens + target's next token (correction or bonus)
        new_tokens = [int(draft_tokens[i].item()) for i in range(n_accepted)]
        next_target_tok = target_preds[n_accepted].view(1, 1)
        new_tokens.append(int(next_target_tok.item()))

        hit_eos = False
        for tok in new_tokens:
            if len(generated) >= max_new_tokens:
                break
            generated.append(tok)
            if eos_token_id is not None and tok == eos_token_id:
                hit_eos = True
                break
        if hit_eos or len(generated) >= max_new_tokens:
            break

        # 6. Roll back both KV caches to `prefix_len + 1 + n_accepted`
        new_cache_len = prefix_len + 1 + n_accepted
        rewind_cache(target_cache, new_cache_len)

        if n_accepted < steps:
            rewind_cache(draft_cache, new_cache_len)
            draft_next_input = next_target_tok
        else:
            # All `steps` accepted: draft_cache is 1 token behind (missing draft_tokens[-1])
            draft_next_input = torch.cat([draft_tokens[-1], next_target_tok], dim=1)

        last_token = next_target_tok
        prefix_len = new_cache_len

    return SpeculativeResult(generated, total_proposed, total_accepted)
