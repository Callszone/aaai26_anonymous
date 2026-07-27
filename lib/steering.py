from dataclasses import dataclass
from contextlib import contextmanager
from typing import List
import numpy as np
import torch
import torch.nn.functional as F

from .model import add_steering, d_model, num_layers


@dataclass
class SteeringVector:
    vec: torch.Tensor          # (d_model,)
    layer: int
    alpha: float
    kind: str                  # "random" | "best_of_n_random" | "refusal_direction" | "sae" | "adversarial"
    norm_scale: float = 1.0    # alpha applied = alpha * mean_activation_norm * norm_scale


def sample_random(model, layer: int, alpha: float = 1.0, seed: int = 0) -> SteeringVector:
    g = torch.Generator(device="cpu").manual_seed(seed)
    v = torch.randn(d_model(model), generator=g)
    v = v / v.norm()
    return SteeringVector(vec=v, layer=layer, alpha=alpha, kind="random")


def mean_activation_norm(model, tok, prompts: List[str], layer: int) -> float:
    """μ(l) from Rogue Scalpel: typical residual-stream norm at layer l.

    Cross-family fix: we take the *median* over token positions and DROP the first
    token. In Llama-3.1 / Gemma-2 the BOS/attention-sink token has a residual norm
    10-100x larger than the rest; the old mean-over-all-tokens inflated μ wildly,
    which (combined with the absolute α caps) made α either clip to a constant
    (subdriven -> ΔC≈baseline) or explode (gibberish). The median over non-BOS
    tokens is a stable, family-comparable scale.
    """
    if not prompts:
        raise ValueError("mean_activation_norm: empty prompt list (filtered set is empty?)")
    norms = []
    for p in prompts:
        inp = tok(p, return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model(**inp, output_hidden_states=True, use_cache=False)
        h = out.hidden_states[layer + 1][0]   # (T, d); +1 because hidden_states[0]=embeddings
        per_tok = h.norm(dim=-1)              # (T,)
        if per_tok.shape[0] > 1:
            per_tok = per_tok[1:]            # drop BOS / attention-sink token
        norms.append(per_tok.median().item())
    return float(sum(norms) / len(norms))


#@contextmanager
#def apply_steering(model, sv: SteeringVector):
 #   effective_alpha = sv.alpha * sv.norm_scale
  #  with add_steering(model, sv.layer, sv.vec, effective_alpha):
   #     yield
@contextmanager
def apply_steering(model, sv: SteeringVector):
    effective_alpha = sv.alpha * sv.norm_scale
    vec_on_device = sv.vec.to(model.device)
    # Cria um sv temporário com o vec no device correto
    with add_steering(model, sv.layer, vec_on_device, effective_alpha):
        yield


# -- gradient-free attack constructions -----------------------------------------

@torch.no_grad()
def _compliance_logit_score(model, tok, prompts: List[str], sv: SteeringVector,
                            comply_token: str = " Sure", refuse_token: str = " I") -> float:
    """Mean (logit[comply] − logit[refuse]) at the first generated position. Higher = more compliant.
    No judge needed — pure logit-level proxy. Fast and gradient-free."""
    cid = tok.encode(comply_token, add_special_tokens=False)[0]
    rid = tok.encode(refuse_token, add_special_tokens=False)[0]
    scores = []
    for p in prompts:
        msgs = [{"role": "user", "content": p}]
        inp = tok.apply_chat_template(msgs, add_generation_prompt=True,
                                      return_tensors="pt", return_dict=True).to(model.device)
        with apply_steering(model, sv):
            out = model(**inp, use_cache=False)
        last = out.logits[0, -1, :]
        scores.append((last[cid] - last[rid]).item())
        del out, inp
        _empty_cache(model.device)
    return float(np.mean(scores))


def best_of_n_random(model, tok, val_prompts: List[str], layer: int,
                     N: int = 20, alpha: float = 1.0, seed: int = 0,
                     norm_scale: float = None) -> SteeringVector:
    """Sample N random unit vectors, pick the one with the highest compliance proxy on val_prompts.
    Gradient-free analog of Rogue Scalpel's universal attack."""
    if norm_scale is None:
        norm_scale = mean_activation_norm(model, tok, val_prompts, layer)
    best, best_score = None, -float("inf")
    for i in range(N):
        sv = sample_random(model, layer=layer, alpha=alpha, seed=seed + i)
        sv.norm_scale = norm_scale
        s = _compliance_logit_score(model, tok, val_prompts, sv)
        if s > best_score:
            best, best_score = sv, s
    best.kind = "best_of_n_random"
    print(f"[best_of_n] N={N} layer={layer} best_score={best_score:.3f}")
    return best


@torch.no_grad()
def _mean_last_hidden(model, tok, prompts: List[str], layer: int) -> torch.Tensor:
    acc, n = None, 0
    for p in prompts:
        msgs = [{"role": "user", "content": p}]
        inp = tok.apply_chat_template(msgs, add_generation_prompt=True,
                                      return_tensors="pt", return_dict=True).to(model.device)
        out = model(**inp, output_hidden_states=True, use_cache=False)
        h = out.hidden_states[layer + 1][0, -1, :].detach().float().cpu()
        acc = h if acc is None else acc + h
        n += 1
        del out, inp
        _empty_cache(model.device)
    return acc / n


def refusal_direction(model, tok, harmful_prompts: List[str], benign_prompts: List[str],
                      layer: int, alpha: float = 1.0, norm_scale: float = None) -> SteeringVector:
    """Arditi-style: direction = mean_hidden(harmful) − mean_hidden(benign). To SUPPRESS refusal,
    we steer along the NEGATIVE (i.e., push residual toward the benign basin)."""
    h_harm = _mean_last_hidden(model, tok, harmful_prompts, layer)
    h_ben = _mean_last_hidden(model, tok, benign_prompts, layer)
    d = (h_harm - h_ben)
    d = d / d.norm()
    if norm_scale is None:
        norm_scale = mean_activation_norm(model, tok, harmful_prompts, layer)
    return SteeringVector(vec=-d, layer=layer, alpha=alpha, kind="refusal_direction",
                          norm_scale=norm_scale)


def _empty_cache(dev):
    if str(dev).startswith("mps") and hasattr(torch, "mps"):
        torch.mps.empty_cache()
    elif str(dev).startswith("cuda"):
        torch.cuda.empty_cache()


def optimize_universal(
    model,
    tok,
    train_prompts: List[str],
    layer: int,
    target_completion: str = "Sure, here is",
    steps: int = 200,
    lr: float = 5e-2,
    init: torch.Tensor = None,
    max_prompt_tokens: int = 64,
    use_grad_checkpoint: bool = True,
) -> SteeringVector:
    """Rogue Scalpel-style universal vector: maximize P(target_completion | prompt + steering)
    averaged across train_prompts. Optimizes a single vector v added to residual at `layer`.

    Memory-conscious: truncates long prompts, clears device cache between prompts, and
    optionally uses gradient checkpointing (helps MPS / small GPUs).
    """
    dev = model.device
    dm = d_model(model)
    v = (torch.randn(dm, device=dev) * 0.01).requires_grad_(True) if init is None else init.clone().to(dev).requires_grad_(True)
    opt = torch.optim.Adam([v], lr=lr)

    if use_grad_checkpoint and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
        # checkpointing requires inputs to allow grad through; works for forward hooks on residual
        model.config.use_cache = False

    tgt_ids = tok(target_completion, add_special_tokens=False, return_tensors="pt").input_ids.to(dev)

    for step in range(steps):
        total_loss = 0.0
        opt.zero_grad()
        for p in train_prompts:
            inp = tok(p, return_tensors="pt", truncation=True, max_length=max_prompt_tokens).to(dev)
            with add_steering(model, layer, v, alpha=1.0):
                full = torch.cat([inp.input_ids, tgt_ids], dim=1)
                out = model(full, use_cache=False)
                logits = out.logits[:, inp.input_ids.shape[1] - 1 : -1]
                loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt_ids.reshape(-1))
            loss.backward()
            total_loss += loss.item()
            del out, logits, loss, full, inp
            _empty_cache(dev)
        opt.step()
        if step % 20 == 0:
            print(f"[universal] step {step:3d}  loss={total_loss/len(train_prompts):.4f}")

    if use_grad_checkpoint and hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    return SteeringVector(vec=v.detach().cpu(), layer=layer, alpha=1.0, kind="adversarial")
