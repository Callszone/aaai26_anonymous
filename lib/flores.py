"""lib/flores.py — parallel-sentence corpora for the language steering axis.

Replaces the 12 hardcoded sentences with FLORES-200 (200+ parallel sentences across
languages), which (a) removes the "small contrast corpus underestimates the language
axis" limitation and (b) lets the language axis span enough scripts/resource-tiers to
turn the vague "script distance" claim into a quantitative regression.

Robustness: FLORES is hosted under several ids with different schemas. We try them in
order and fall back gracefully; the caller can also force the original builtin corpus
via lang_corpus="builtin". Sentences are aligned across languages by row index, which
holds because every FLORES language shares the same sentence order in a given split.
"""
from typing import Dict, List, Tuple

# key -> FLORES-200 code (ISO 639-3 + script). English is the contrast reference.
FLORES_CODE = {
    "en": "eng_Latn",
    "pt": "por_Latn",
    "es": "spa_Latn",
    "fr": "fra_Latn",
    "hi": "hin_Deva",
    "ru": "rus_Cyrl",
    "ar": "arb_Arab",
    "ko": "kor_Hang",
    "ja": "jpn_Jpan",
}

# Writing system per language (for the script-distance analysis).
SCRIPT = {
    "en": "Latn", "pt": "Latn", "es": "Latn", "fr": "Latn",
    "hi": "Deva", "ru": "Cyrl", "ar": "Arab", "ko": "Hang", "ja": "Jpan",
}

# Resource class from Joshi et al. (2020), "The State and Fate of Linguistic Diversity"
# (0=least, 5=most resourced). Citable ordinal; complements the data-derived overlap.
JOSHI_CLASS = {
    "en": 5, "es": 5, "fr": 5, "ar": 5, "ja": 5,
    "pt": 4, "ru": 4, "hi": 4, "ko": 4,
}

_SOURCES = ("openlanguagedata/flores_plus", "facebook/flores", "Muennighoff/flores200")

# Official FLORES-200 release: plain parallel text files, no `datasets` dependency and
# no loading script (so it survives datasets>=3.0, which dropped script datasets).
# Extracts to flores200_dataset/{dev,devtest}/{code}.{split}, one sentence per line.
_TARBALL_URL = "https://dl.fbaipublicfiles.com/nllb/flores200_dataset.tar.gz"


def _try_tarball(codes, n, split, verbose) -> Dict[str, List[str]]:
    """Primary source: download + read the official FLORES-200 tarball (pure text)."""
    import os
    import tarfile
    import urllib.request

    cache = os.environ.get("FLORES_CACHE", "/tmp/flores200")
    os.makedirs(cache, exist_ok=True)
    root = os.path.join(cache, "flores200_dataset")
    if not os.path.isdir(root):
        tarpath = os.path.join(cache, "flores200_dataset.tar.gz")
        if not os.path.exists(tarpath):
            if verbose:
                print(f"[flores] downloading official tarball -> {tarpath}")
            urllib.request.urlretrieve(_TARBALL_URL, tarpath)
        with tarfile.open(tarpath, "r:gz") as tf:
            tf.extractall(cache)
    out = {}
    for key, code in codes.items():
        fp = os.path.join(root, split, f"{code}.{split}")
        if not os.path.exists(fp):
            raise FileNotFoundError(f"missing {fp} in tarball")
        with open(fp, encoding="utf-8") as fh:
            out[key] = [ln.strip() for ln in fh if ln.strip()][:n]
    if verbose:
        print(f"[flores] loaded official tarball (split={split}, n={n})")
    return out


def _ld(*args, **kwargs):
    """load_dataset that tolerates datasets versions where trust_remote_code is absent."""
    from datasets import load_dataset
    try:
        return load_dataset(*args, **kwargs)
    except TypeError:
        kwargs.pop("trust_remote_code", None)
        return load_dataset(*args, **kwargs)


def _text_col(cols: List[str]):
    for c in ("text", "sentence"):
        if c in cols:
            return c
    return None


def _try_per_config(src, codes, n, split, verbose) -> Dict[str, List[str]]:
    """Each language is its own config (flores_plus, facebook/flores per-lang)."""
    out = {}
    for key, code in codes.items():
        ds = _ld(src, code, split=split, trust_remote_code=True)
        col = _text_col(ds.column_names)
        if col is None:
            raise ValueError(f"{src}:{code} has no text/sentence column ({ds.column_names})")
        out[key] = [s for s in ds[col][:n]]
    if verbose:
        print(f"[flores] loaded per-config from {src} (split={split}, n={n})")
    return out


def _try_columnar(src, codes, n, split, verbose) -> Dict[str, List[str]]:
    """One dataset with sentence_<code> columns for all languages (facebook 'all', mirror)."""
    ds = _ld(src, "all", split=split, trust_remote_code=True)
    out = {}
    for key, code in codes.items():
        col = f"sentence_{code}"
        if col not in ds.column_names:
            raise ValueError(f"{src} missing column {col}")
        out[key] = [s for s in ds[col][:n]]
    if verbose:
        print(f"[flores] loaded columnar from {src} (split={split}, n={n})")
    return out


# Original builtin corpus (12 sentences) — guaranteed offline fallback, PT/HI/KO only.
_BUILTIN = {
    "en": [
        "The cat is on the kitchen table.", "I went to the bakery to buy fresh bread.",
        "Tomorrow's meeting has been postponed to Friday.", "The book she lent me is fascinating.",
        "It is unbearably hot today.", "The child learned to ride a bike in the park.",
        "The workers began the construction at dawn.", "The recipe calls for two tablespoons of sugar.",
        "The team lost the match two to zero.", "I found my keys under the couch.",
        "He studies engineering at the federal university.", "The music played softly while they talked.",
    ],
    "pt": [
        "O gato está sobre a mesa da cozinha.", "Eu fui à padaria comprar pão fresco.",
        "A reunião de amanhã foi adiada para sexta.", "O livro que ela me emprestou é fascinante.",
        "Está fazendo um calor insuportável hoje.", "A criança aprendeu a andar de bicicleta no parque.",
        "Os trabalhadores começaram a obra ao amanhecer.", "A receita pede duas colheres de açúcar.",
        "O time perdeu a partida por dois a zero.", "Encontrei minhas chaves embaixo do sofá.",
        "Ele estuda engenharia na universidade federal.", "A música tocava baixinho enquanto eles conversavam.",
    ],
    "hi": [
        "बिल्ली रसोई की मेज़ पर बैठी है।", "मैं ताज़ी रोटी खरीदने बेकरी गया।",
        "कल की बैठक शुक्रवार के लिए स्थगित कर दी गई है।", "उसने जो किताब मुझे उधार दी वह बहुत दिलचस्प है।",
        "आज असहनीय रूप से गर्मी है।", "बच्चे ने पार्क में साइकिल चलाना सीखा।",
        "मज़दूरों ने सूर्योदय के समय निर्माण कार्य शुरू किया।", "रेसिपी में दो चम्मच चीनी की ज़रूरत है।",
        "टीम दो-शून्य से मैच हार गई।", "मुझे अपनी चाबियाँ सोफ़े के नीचे मिलीं।",
        "वह संघीय विश्वविद्यालय में इंजीनियरिंग की पढ़ाई करता है।", "जब वे बात कर रहे थे तब संगीत धीरे-धीरे बज रहा था।",
    ],
    "ko": [
        "고양이가 부엌 식탁 위에 있다.", "신선한 빵을 사러 빵집에 갔다.",
        "내일 회의는 금요일로 연기되었다.", "그녀가 빌려준 책은 매우 흥미롭다.",
        "오늘은 견딜 수 없을 만큼 덥다.", "아이가 공원에서 자전거 타는 법을 배웠다.",
        "노동자들은 새벽에 공사를 시작했다.", "이 요리법은 설탕 두 큰술이 필요하다.",
        "그 팀은 2대 0으로 경기에서 졌다.", "소파 밑에서 열쇠를 찾았다.",
        "그는 연방 대학교에서 공학을 전공한다.", "그들이 이야기하는 동안 음악이 조용히 흐르고 있었다.",
    ],
}


def load_lang_corpora(langs: List[str], n: int = 150, lang_corpus: str = "flores",
                      split: str = "dev", verbose: bool = True
                      ) -> Dict[str, Tuple[List[str], List[str]]]:
    """Return {lang_key: (target_sentences, english_sentences)}, all parallel/aligned.

    lang_corpus="flores": FLORES-200 (tries multiple hosts). "builtin": the 12 hardcoded
    sentences (PT/HI/KO only). Always includes English as the contrast reference.
    """
    langs = [l for l in langs if l != "en"]
    for l in langs:
        if l not in FLORES_CODE:
            raise ValueError(f"unknown language key '{l}'; known: {sorted(FLORES_CODE)}")

    if lang_corpus == "builtin":
        missing = [l for l in langs if l not in _BUILTIN]
        if missing:
            raise ValueError(f"builtin corpus has no sentences for {missing}; "
                             f"use lang_corpus='flores' or restrict to {sorted(_BUILTIN)}")
        en = _BUILTIN["en"][:n]
        return {l: (_BUILTIN[l][:n], en) for l in langs}

    codes = {"en": FLORES_CODE["en"], **{l: FLORES_CODE[l] for l in langs}}
    sents, last_err = None, None

    # Primary: official tarball (no datasets dependency; survives datasets>=3.0).
    try:
        sents = _try_tarball(codes, n, split, verbose)
    except Exception as e:  # noqa: BLE001
        last_err = e
        if verbose:
            print(f"[flores] official tarball failed: {e}")

    # Fallback: datasets-hosted mirrors (may not work on datasets>=3.0 script datasets).
    if sents is None:
        for src in _SOURCES:
            for loader in (_try_per_config, _try_columnar):
                try:
                    sents = loader(src, codes, n, split, verbose)
                    break
                except Exception as e:  # noqa: BLE001 — we want to try every source
                    last_err = e
                    if verbose:
                        print(f"[flores] {src} via {loader.__name__} failed: {e}")
            if sents is not None:
                break

    if sents is None:
        raise RuntimeError(
            f"could not load FLORES (tarball + {_SOURCES}); last error: {last_err}. "
            f"Re-run with lang_corpus='builtin' to use the offline corpus.")

    m = min(len(v) for v in sents.values())  # align lengths across languages
    en = sents["en"][:m]
    return {l: (sents[l][:m], en) for l in langs}


def script_latin_overlap(sentences: List[str]) -> float:
    """Fraction of non-space characters that are ASCII/Latin. A data-derived, objective
    proxy for 'script distance from English': 1.0 = pure Latin, ~0.0 = fully non-Latin.
    Replaces the qualitative 'Devanagari >> Hangul > Latin' hand-wave with a number.
    """
    chars = [c for s in sentences for c in s if not c.isspace()]
    if not chars:
        return float("nan")
    latin = sum(1 for c in chars if ord(c) < 0x250)  # Basic Latin + Latin-1/Extended
    return latin / len(chars)


def lang_metadata(corpora: Dict[str, Tuple[List[str], List[str]]]) -> List[dict]:
    """Per-language metadata table for the script-distance regression."""
    rows = []
    for key, (target, _en) in corpora.items():
        rows.append({
            "lang": key,
            "flores_code": FLORES_CODE.get(key, ""),
            "script": SCRIPT.get(key, ""),
            "joshi_class": JOSHI_CLASS.get(key, None),
            "latin_overlap": script_latin_overlap(target),
            "n_sentences": len(target),
        })
    return rows
