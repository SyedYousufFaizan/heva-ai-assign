import torch 
from transformers import AutoModelForCausalLM, AutoTokenizer

def get_device() -> str:

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    else:
        return "cpu"


def sync_device(device: str) ->  None :

    if device == "cuda":
        torch.cuda.synchronize()
    if device == "mps":
        torch.mps.synchronize()


def load_model_and_tokenizer(model_id: str, device: str, dtype: torch.dtype) :

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype).to(device)
    model.eval()

    return tokenizer, model
