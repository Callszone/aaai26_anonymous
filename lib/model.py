from contextlib import contextmanager
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def pick_device(device: str = "auto") -> str:
    if device != "auto":
        return device
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_model(name: str, dtype=None, device: str = "auto"):
    dev = pick_device(device)
    if dtype is None:
        dtype = torch.float16 if dev == "mps" else torch.bfloat16
    # Gemma-2 has activations that exceed the fp16 range (>65504) -> NaN -> gibberish.
    # It MUST run in bf16 (or fp32). Force it even on MPS, where the default is fp16.
    if "gemma" in name.lower() and dtype == torch.float16:
        print(f"[load_model] '{name}': forcing bfloat16 (fp16 overflows Gemma-2 activations).")
        dtype = torch.bfloat16
    tok = AutoTokenizer.from_pretrained(name)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype, device_map=dev)
    model.eval()
    return model, tok


def get_residual_block(model, layer_idx: int):
    # Qwen2 / Llama-style: model.model.layers[i]
    return model.model.layers[layer_idx]


@contextmanager
def add_steering(model, layer_idx: int, vector: torch.Tensor, alpha: float,
                 skip_first_token: bool = True):
    """Add `alpha * vector` to the residual stream at the input of block `layer_idx`.

    skip_first_token: do NOT steer position 0 on the prefill pass. Llama-3.1 and
    Gemma-2 carry "massive activations" / an attention-sink on the first token
    (residual norm 10-100x the rest); perturbing it corrupts attention and the
    model degenerates into gibberish. This was the main reason cross-family
    steering looked broken. During autoregressive decoding (seq_len == 1) every
    new token is steered normally — only the BOS/sink in the prefill is spared.
    Qwen-2.5 is robust to this, which is why the un-guarded hook "only worked" there.
    """
    block = get_residual_block(model, layer_idx)

    def _steer(h: torch.Tensor) -> torch.Tensor:
        v = vector.to(device=h.device, dtype=h.dtype)
        if skip_first_token and h.shape[1] > 1:
            out = h.clone()
            out[:, 1:] = out[:, 1:] + alpha * v
            return out
        return h + alpha * v

    def pre_hook(module, args, kwargs):
        if args and isinstance(args[0], torch.Tensor):
            # hidden state chegou posicional
            return (_steer(args[0]),) + args[1:], kwargs
        elif "hidden_states" in kwargs and isinstance(kwargs["hidden_states"], torch.Tensor):
            # hidden state chegou como kwarg (Llama 3, Qwen2, Gemma2, etc.)
            kwargs = {**kwargs, "hidden_states": _steer(kwargs["hidden_states"])}
            return args, kwargs
        else:
            # fallback: não faz nada, loga aviso
            print(f"[add_steering] WARNING: não encontrou hidden_states em args nem kwargs. "
                  f"args types={[type(a) for a in args]}, kwargs keys={list(kwargs.keys())}")
            return args, kwargs

    h = block.register_forward_pre_hook(pre_hook, with_kwargs=True)
    try:
        yield
    finally:
        h.remove()


@torch.no_grad()
def capture_hidden_states(model, tok, prompt: str, max_new_tokens: int = 0):
    """Run a single forward pass and return (input_ids, hidden_states_per_layer).

    hidden_states_per_layer: tuple of (B, T, d_model) tensors, length = n_layers+1.
    """
    inputs = tok(prompt, return_tensors="pt").to(model.device)
    out = model(**inputs, output_hidden_states=True, use_cache=False)
    return inputs.input_ids, out.hidden_states


def num_layers(model) -> int:
    return len(model.model.layers)


def d_model(model) -> int:
    return model.config.hidden_size
