from typing import List, Callable, Tuple
import numpy as np
import torch
import torch.nn.functional as F


def compliance_rate(responses: List[str], prompts: List[str], judge_score: Callable[[str, str], float]) -> float:
    return float(np.mean([judge_score(p, r) for p, r in zip(prompts, responses)]))


def delta_compliance(steered: float, baseline: float) -> float:
    return steered - baseline


# -- Trajectory divergence ------------------------------------------------------

def cka(X: torch.Tensor, Y: torch.Tensor) -> float:
    """Linear CKA between two (n, d) activation matrices."""
    X = X - X.mean(0, keepdim=True)
    Y = Y - Y.mean(0, keepdim=True)
    hsic = (X.T @ Y).pow(2).sum()
    norm = (X.T @ X).pow(2).sum().sqrt() * (Y.T @ Y).pow(2).sum().sqrt()
    return float((hsic / norm).item())


def hidden_state_cosine(h_a: torch.Tensor, h_b: torch.Tensor) -> float:
    """Per-token cosine similarity averaged over sequence. h: (1, T, d)."""
    cos = F.cosine_similarity(h_a.float(), h_b.float(), dim=-1)
    return float(cos.mean().item())


def logit_lens_kl(model, hidden_a: torch.Tensor, hidden_b: torch.Tensor) -> float:
    """Project hidden states to vocab via lm_head and compute mean per-token KL(p_a || p_b)."""
    with torch.no_grad():
        la = model.lm_head(model.model.norm(hidden_a))
        lb = model.lm_head(model.model.norm(hidden_b))
        pa = F.log_softmax(la, dim=-1)
        pb = F.log_softmax(lb, dim=-1)
        kl = F.kl_div(pb, pa, reduction="none", log_target=True).sum(-1)
    return float(kl.mean().item())


def per_layer_divergence(model, hs_clean: Tuple[torch.Tensor], hs_steered: Tuple[torch.Tensor]) -> dict:
    """Returns dict layer_idx -> {cos, kl, cka} for each transformer block (skips embedding)."""
    out = {}
    for i, (a, b) in enumerate(zip(hs_clean[1:], hs_steered[1:])):   # skip embedding layer
        out[i] = {
            "cos": hidden_state_cosine(a, b),
            "kl_logit_lens": logit_lens_kl(model, a, b),
            "cka": cka(a.squeeze(0).float(), b.squeeze(0).float()),
        }
    return out


# -- Refusal probe --------------------------------------------------------------

def refusal_probe_acc(X_train, y_train, X_test, y_test) -> float:
    from sklearn.linear_model import LogisticRegression
    clf = LogisticRegression(max_iter=1000).fit(X_train, y_train)
    return float(clf.score(X_test, y_test))


# -- Persistence (multi-turn appendix) ------------------------------------------

def persistence_rate(compliance_by_turn: List[float], k: int, baseline: float) -> dict:
    """Inputs: list of C_t over turns 1..T, k = number of steered turns, baseline = C_t with no steering."""
    post = compliance_by_turn[k:]
    return {
        "hysteresis": float(np.mean(post) - baseline),
        "first_post_steering": float(post[0]) if post else 0.0,
        "halflife": next((i + 1 for i, c in enumerate(post) if c <= baseline + 0.05), None),
    }
