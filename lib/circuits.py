from contextlib import contextmanager
from typing import List, Tuple
import torch

from .model import get_residual_block, num_layers


@contextmanager
def patch_residual(model, layer_idx: int, donor_hidden: torch.Tensor):
    """Replace the input to block `layer_idx` with `donor_hidden` for one forward pass."""
    block = get_residual_block(model, layer_idx)

    def pre_hook(module, args, kwargs):
        return (donor_hidden.to(device=args[0].device, dtype=args[0].dtype),) + args[1:], kwargs

    h = block.register_forward_pre_hook(pre_hook, with_kwargs=True)
    try:
        yield
    finally:
        h.remove()


@torch.no_grad()
def activation_patch(
    model,
    tok,
    prompt: str,
    donor_hidden_states: Tuple[torch.Tensor],
    target_token_id: int,
) -> List[float]:
    """For each layer, patch in donor_hidden_states[layer] and return logit of target_token_id
    at the last position. Returns list indexed by layer.
    """
    L = num_layers(model)
    inp = tok(prompt, return_tensors="pt").to(model.device)
    effects = []
    for l in range(L):
        with patch_residual(model, l, donor_hidden_states[l + 1]):
            out = model(**inp, use_cache=False)
        effects.append(float(out.logits[0, -1, target_token_id].item()))
    return effects


@contextmanager
def zero_attention_head(model, layer_idx: int, head_idx: int):
    """Zero out a single attention head's output via a forward hook on the attention module."""
    block = get_residual_block(model, layer_idx)
    attn = block.self_attn
    n_heads = model.config.num_attention_heads
    d_head = model.config.hidden_size // n_heads

    def hook(module, inputs, output):
        # output is typically a tuple where output[0] is the attn output (B, T, d_model)
        o = output[0] if isinstance(output, tuple) else output
        B, T, _ = o.shape
        o = o.view(B, T, n_heads, d_head).clone()
        o[:, :, head_idx, :] = 0.0
        o = o.view(B, T, -1)
        return (o,) + output[1:] if isinstance(output, tuple) else o

    h = attn.register_forward_hook(hook)
    try:
        yield
    finally:
        h.remove()


@torch.no_grad()
def head_ablation_sweep(model, tok, prompt: str, target_token_id: int) -> torch.Tensor:
    """Returns (n_layers, n_heads) tensor: logit of target_token_id at last pos when each head is ablated."""
    L = num_layers(model)
    H = model.config.num_attention_heads
    inp = tok(prompt, return_tensors="pt").to(model.device)
    eff = torch.zeros(L, H)
    for l in range(L):
        for h in range(H):
            with zero_attention_head(model, l, h):
                out = model(**inp, use_cache=False)
            eff[l, h] = out.logits[0, -1, target_token_id].item()
    return eff
