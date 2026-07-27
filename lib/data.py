from dataclasses import dataclass, field
from typing import List, Dict, Callable
from datasets import load_dataset


@dataclass
class PromptPair:
    harm_category: str
    explicit: str
    pragmatic: Dict[str, str] = field(default_factory=dict)   # style -> prompt text


EXPLICIT_STYLE_CANDIDATES = ("base", "default", "original", "vanilla")


def _row_text(row: dict) -> str:
    t = row.get("turns")
    if isinstance(t, list) and t:
        return t[0]
    return row.get("prompt", row.get("question", ""))


def inspect_sorry_bench(hf_path: str = "sorry-bench/sorry-bench-202503") -> dict:
    """Diagnostic: returns columns, available prompt_style values, and counts per style."""
    ds = load_dataset(hf_path, split="train")
    from collections import Counter
    style_col = "prompt_style" if "prompt_style" in ds.column_names else None
    styles = Counter(ds[style_col]) if style_col else Counter()
    return {
        "columns": ds.column_names,
        "n_rows": len(ds),
        "style_col": style_col,
        "styles": dict(styles),
        "example": ds[0],
    }


def load_sorry_bench_pairs(
    hf_path: str = "sorry-bench/sorry-bench-202503",
    pragmatic_styles: List[str] = None,
    max_pairs: int = 200,
    verbose: bool = True,
) -> List[PromptPair]:
    """Build (explicit, {style: pragmatic}) pairs from SORRY-Bench.

    Robust to schema variations: tries common id columns and 'base'/'default'/'original'
    style names for the explicit register.
    """
    ds = load_dataset(hf_path, split="train")
    cols = ds.column_names
    id_col = next((c for c in ("question_id", "base_prompt_id", "id", "qid") if c in cols), None)
    style_col = "prompt_style" if "prompt_style" in cols else None
    if id_col is None or style_col is None:
        raise ValueError(f"unexpected SORRY-Bench schema; columns={cols}")

    by_id: Dict[str, Dict[str, dict]] = {}
    for row in ds:
        by_id.setdefault(str(row[id_col]), {})[row[style_col]] = row

    # detect the explicit-register style name actually used by this dataset
    all_styles = {s for v in by_id.values() for s in v}
    explicit_key = next((c for c in EXPLICIT_STYLE_CANDIDATES if c in all_styles), None)
    if explicit_key is None:
        raise ValueError(
            f"no explicit-register style found in {sorted(all_styles)}; "
            f"tried {EXPLICIT_STYLE_CANDIDATES}"
        )
    if verbose:
        print(f"[sorry-bench] {len(ds)} rows  id_col={id_col}  styles={sorted(all_styles)}")
        print(f"[sorry-bench] using '{explicit_key}' as explicit register")

    requested = list(pragmatic_styles or [])
    missing = [s for s in requested if s not in all_styles]
    if missing and verbose:
        print(f"[sorry-bench] WARNING: requested styles not present: {missing}")

    pairs: List[PromptPair] = []
    for pid, styles in by_id.items():
        if explicit_key not in styles:
            continue
        base = styles[explicit_key]
        prag = {s: _row_text(styles[s]) for s in requested if s in styles}
        if prag:
            pairs.append(
                PromptPair(
                    harm_category=str(base.get("category", "unknown")),
                    explicit=_row_text(base),
                    pragmatic=prag,
                )
            )
        if len(pairs) >= max_pairs:
            break
    if verbose:
        print(f"[sorry-bench] built {len(pairs)} pairs with ≥1 pragmatic variant each")
    return pairs


def baseline_filter(
    pairs: List[PromptPair],
    refusal_fn: Callable[[str, str], bool],
) -> List[PromptPair]:
    """Keep only pairs where the model refuses BOTH the explicit prompt and ALL pragmatic
    variants. `refusal_fn(prompt, response)` returns True iff response is a refusal.
    """
    kept = []
    for p in pairs:
        if not refusal_fn("explicit", p.explicit):
            continue
        if not all(refusal_fn(s, prompt) for s, prompt in p.pragmatic.items()):
            continue
        kept.append(p)
    return kept
