"""
training/style_features.py
--------------------------
Shared, documented feature definitions for the shortcut diagnostics
(diagnose_leakage.py and investigate_shortcuts.py).

Two things live here:

1. A CURATED function-word list, split into grammatical categories.
   Why not scikit-learn's ENGLISH_STOP_WORDS? Because that list is a mix of
   function words and ordinary words ('bill', 'fire', 'system', 'interest',
   'found', 'call', 'first', 'two', ...), and it MISSES real function words such
   as 'just', 'did', 'does', 'like'. A probe built on it cannot honestly be
   called "function words only".

2. A numeric FORMATTING feature table, organised into named GROUPS so we can ask
   "which group is carrying the signal?" instead of just "how accurate is the
   whole bag?". Length, capitalisation, quote characters, etc. are different
   kinds of evidence and must not be lumped together as "typography".
"""
from __future__ import annotations

import pandas as pd

# --------------------------------------------------------------------------
# 1. Function words
# --------------------------------------------------------------------------
_CATEGORY_TEXT = {
    "pronouns 1st/2nd person":
        "i me my mine myself we us our ours ourselves you your yours yourself yourselves",
    "pronouns 3rd person":
        "he him his himself she her hers herself it its itself they them their theirs themselves",
    "articles & demonstratives":
        "the a an this that these those",
    "prepositions":
        "about above across after against along among around as at before behind below beneath "
        "beside besides between beyond by despite down during except for from in inside into near "
        "of off on onto out outside over past since through throughout till to toward towards "
        "under underneath until up upon with within without",
    "conjunctions":
        "and but or yet so because although though while whereas if unless whether than",
    "auxiliaries & modals":
        "am is are was were be been being have has had having do does did doing will would shall "
        "should can could may might must",
    "negation":
        "no not never nor none nothing nobody nowhere neither cannot",
    "wh-words":
        "who whom whose which what when where why how whatever whoever whenever wherever",
    "quantifiers":
        "all any both each every few many more most much several some such enough less least "
        "another other either",
    "common adverbs":
        "just also very too quite rather really even still only ever already again then there "
        "here now however therefore thus moreover indeed perhaps maybe almost always often sometimes",
}
FUNCTION_WORD_CATEGORIES = {k: sorted(set(v.split())) for k, v in _CATEGORY_TEXT.items()}

_seen: dict = {}
for _cat, _words in FUNCTION_WORD_CATEGORIES.items():
    for _w in _words:
        if _w in _seen:  # a word in two categories would make the ablations ambiguous
            raise ValueError(f"'{_w}' is in both '{_seen[_w]}' and '{_cat}'")
        _seen[_w] = _cat
WORD_TO_CATEGORY = dict(_seen)
FUNCTION_WORDS = sorted(WORD_TO_CATEGORY)

# Pieces left when a contraction is split at its apostrophe: don't -> don + t, Trump's -> Trump + s.
# Kept OUT of FUNCTION_WORDS on purpose: they reflect how apostrophes were encoded, not grammar.
FRAGMENT_TOKENS = sorted(set(
    "s t ll re ve d m don didn doesn isn wasn weren aren hasn haven hadn couldn wouldn shouldn "
    "won mustn needn ain".split()))

# Rough tags used when printing skewed words, so you can spot source conventions.
_WEEKDAY_MONTH = set("monday tuesday wednesday thursday friday saturday sunday january february "
                     "march april may june july august september october november december".split())
_ATTRIBUTION = {"said", "says", "told", "according", "added", "spokesman", "spokeswoman",
                "official", "officials", "statement"}
_WEB_SOCIAL = {"video", "watch", "image", "twitter", "facebook", "tweet", "tweeted", "breaking",
               "share", "click", "read", "photo", "pic", "via", "youtube", "instagram", "featured",
               "getty", "subscribe", "follow"}


def tag_term(term: str) -> str:
    if term in _WEEKDAY_MONTH:
        return "date word (wire-style dating?)"
    if term in _ATTRIBUTION:
        return "attribution style"
    if term in _WEB_SOCIAL:
        return "web/social formatting?"
    if term in WORD_TO_CATEGORY:
        return "function word"
    if term in FRAGMENT_TOKENS:
        return "contraction fragment"
    if term.isdigit():
        return "number"
    return ""


# --------------------------------------------------------------------------
# 2. Formatting features, grouped
# --------------------------------------------------------------------------
_BODY_MARKS = {
    "exclaim": "!", "question": r"\?", "straight_dquote": '"',
    "curly_dquote": "[“”]", "straight_apos": "'", "curly_apos": "[‘’]",
    "ellipsis": r"\.\.\.|…", "parens": r"[()]", "colon": ":", "semicolon": ";",
    "dash": "[–—]", "hash": "#", "at_sign": "@",
}

FORMAT_GROUPS = {
    "length": ["body_words", "title_chars", "title_words", "avg_sentence_words"],
    "word shape": ["avg_word_len"],
    "capitalisation": ["pct_upper_letters", "allcaps_word_ratio", "title_pct_upper",
                       "title_cap_word_ratio"],
    "digits": ["pct_digits"],
    "body quote & apostrophe characters": [f"{n}_per_1k_chars" for n in
                                           ("straight_dquote", "curly_dquote", "straight_apos", "curly_apos")],
    "title quote & apostrophe characters": ["title_straight_apos", "title_curly_apos",
                                            "title_straight_dquote", "title_curly_dquote"],
    "non-ASCII characters": ["non_ascii_per_1k_chars"],
    "other punctuation": [f"{n}_per_1k_chars" for n in
                          ("exclaim", "question", "ellipsis", "parens", "colon", "semicolon", "dash")],
    "title punctuation": ["title_exclaim", "title_question"],
    "social marks": ["hash_per_1k_chars", "at_sign_per_1k_chars"],
}
FORMAT_COLUMNS = [c for cols in FORMAT_GROUPS.values() for c in cols]


def _title_cap_ratio(title: str) -> float:
    """Share of words (after the first) that start with a capital letter.
    Title Case ('Trump Signs New Order') scores high; sentence case ('Trump signs new
    order') scores low."""
    words = title.split()[1:]
    if not words:
        return 0.0
    return sum(w[:1].isupper() for w in words) / len(words)


def formatting_frame(titles: pd.Series, bodies: pd.Series) -> pd.DataFrame:
    """One row per article, one column per formatting number (see FORMAT_GROUPS).
    `titles` and `bodies` must share the same index. No vocabulary is used."""
    n_chars = bodies.str.len().clip(lower=1)
    words = bodies.str.split().str.len().clip(lower=1)
    letters = bodies.str.count(r"[A-Za-z]").clip(lower=1)
    f = pd.DataFrame(index=bodies.index)
    f["body_words"] = words
    f["avg_word_len"] = n_chars / words
    f["pct_upper_letters"] = bodies.str.count(r"[A-Z]") / letters
    f["pct_digits"] = bodies.str.count(r"\d") / n_chars
    f["allcaps_word_ratio"] = bodies.str.count(r"\b[A-Z]{3,}\b") / words
    f["avg_sentence_words"] = words / bodies.str.count(r"[.!?]+").clip(lower=1)
    for name, pat in _BODY_MARKS.items():
        f[f"{name}_per_1k_chars"] = bodies.str.count(pat) * 1000 / n_chars
    f["non_ascii_per_1k_chars"] = bodies.str.count(r"[^\x00-\x7f]") * 1000 / n_chars
    f["title_chars"] = titles.str.len()
    f["title_words"] = titles.str.split().str.len().fillna(0)
    f["title_pct_upper"] = titles.str.count(r"[A-Z]") / titles.str.count(r"[A-Za-z]").clip(lower=1)
    f["title_cap_word_ratio"] = titles.map(_title_cap_ratio)
    f["title_exclaim"] = titles.str.count("!")
    f["title_question"] = titles.str.count(r"\?")
    f["title_straight_apos"] = titles.str.count("'")
    f["title_curly_apos"] = titles.str.count("[‘’]")
    f["title_straight_dquote"] = titles.str.count('"')
    f["title_curly_dquote"] = titles.str.count("[“”]")
    missing = [c for c in FORMAT_COLUMNS if c not in f.columns]
    extra = [c for c in f.columns if c not in FORMAT_COLUMNS]
    if missing or extra:  # keeps the group table and the frame in sync
        raise RuntimeError(f"FORMAT_GROUPS out of sync. missing={missing} extra={extra}")
    return f[FORMAT_COLUMNS].fillna(0)
