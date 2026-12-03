"""
training/investigate_shortcuts.py
---------------------------------
Phase 3A+: a measured investigation of WHY simple probes still separate Real from Fake
after cleaning. Run it AFTER check_setup.py and BEFORE train_models.py:

    python training/investigate_shortcuts.py                 (full run, several minutes)
    python training/investigate_shortcuts.py --skip-cv       (skips the slower S6 CV comparison)
    python training/investigate_shortcuts.py --only S1,S2    (just some sections)
    python training/investigate_shortcuts.py --smoke         (tiny sample, code check only)

Sections
  S1  Formatting numbers: which GROUP (length, capitals, quote characters, digits ...) carries the signal?
  S2  Function words: which grammatical categories and which words separate the classes?
  S3  Character census on RAW vs CLEANED text (nbsp, curly/straight apostrophes, Title Case, ...)
  S4  Residual markers: words/phrases (anywhere, at the start, at the end) that almost only one class uses
  S5  Cleaning audit: what each cleaning step removes, per class, with real examples;
      residual-signature scan; de-duplication audit (identical copies vs merely similar articles)
  S6  Method checks: split determinism, subject/date not in model text, train/test overlap,
      random-CV vs group-aware-CV, date-only probe
  S7  Cleaning-level ablation: the same probes on level-1 vs level-2 cleaned text
  S8  Findings generated from the numbers above (measured facts only)

Rules
  * Only the TRAINING portion of the 80/20 split is used for every probe (with an inner 80/20 split).
  * The locked test set is never scored, never used to choose anything. S6 reads test TEXT only to
    count duplicate overlaps (same as diagnose_leakage.py Part A).
  * Nothing here selects or tunes a model. It decides whether the DATA needs more care.
  * Every number printed is computed on your data. Nothing is hard-coded or adjusted.
Output: data/shortcut_investigation.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
import traceback
import warnings
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from data_utils import (
    CLEANING_LEVEL, CLEANING_PATTERNS, DATA_DIR, RANDOM_SEED, canonicalise_characters, clean_text,
    clean_text_with_trace, combine_title_body, configure_console, dataset_file_info, fuzzy_clusters,
    group_split, load_prepared_data, normalise, parse_dates, split_train_test,
)
from model_defs import get_specs, build_pipeline, make_vectorizer
from style_features import (
    FORMAT_COLUMNS, FORMAT_GROUPS, FRAGMENT_TOKENS, FUNCTION_WORD_CATEGORIES, FUNCTION_WORDS,
    WORD_TO_CATEGORY, formatting_frame, tag_term,
)

warnings.filterwarnings("ignore", message="This pattern is interpreted as a regular expression")
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 40)
pd.set_option("display.max_colwidth", 70)

TOKEN = r"(?u)\b\w+\b"
SAMPLE_PER_CLASS_AUDIT = 6000


# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------
def banner(title: str) -> None:
    print("\n" + "=" * 100 + f"\n{title}\n" + "=" * 100)


def short(s: str, n: int = 110) -> str:
    s = re.sub(r"\s+", " ", str(s))
    return s if len(s) <= n else s[: n - 3] + "..."


def score(y_true, y_pred) -> dict:
    return {"accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
            "macro_f1": round(float(f1_score(y_true, y_pred, average="macro")), 4)}


def hgb_score(Ftr, Fva, ytr, yva, max_iter=100) -> dict:
    m = HistGradientBoostingClassifier(max_iter=max_iter, random_state=RANDOM_SEED).fit(Ftr, ytr)
    return score(yva, m.predict(Fva))


def lr_text(vec, Xtr_text, Xva_text, ytr, yva):
    """Fit vectorizer + Logistic Regression on the inner-train rows; return (scores, pipeline) or (None, None)."""
    pipe = Pipeline([("vec", vec), ("clf", LogisticRegression(
        solver="liblinear", max_iter=1000, random_state=RANDOM_SEED))])
    try:
        pipe.fit(Xtr_text, ytr)
    except ValueError as exc:
        return {"skipped": str(exc)}, None
    return score(yva, pipe.predict(Xva_text)), pipe


def words_vec():
    return TfidfVectorizer(max_features=30000, min_df=3, sublinear_tf=True, stop_words="english",
                           dtype=np.float32)


def pct(mask) -> float:
    return round(100 * float(np.mean(mask)), 2) if len(mask) else 0.0


def inner_split(train_df: pd.DataFrame):
    return group_split(train_df, n_splits=5)   # near-duplicate groups stay on one side


def style_frame(df: pd.DataFrame) -> pd.DataFrame:
    return formatting_frame(df["clean_title"], df["clean_body"])


# ==========================================================================
# S1  formatting groups
# ==========================================================================
def s1_formatting(tr, va) -> dict:
    banner("S1. FORMATTING NUMBERS: WHICH GROUP CARRIES THE SIGNAL?")
    print("The earlier 'typography/numbers only' probe fed ONE gradient-boosting model a mixture of\n"
          "article length, title length, capitals, digits and quote/apostrophe CHARACTERS. A high score\n"
          "therefore says only that the mixture separates the classes, not which part. Here every group\n"
          "is tested alone, and also removed from the full set (leave-one-group-out).\n")
    ytr, yva = tr["label"], va["label"]
    Ftr, Fva = style_frame(tr), style_frame(va)
    full = hgb_score(Ftr, Fva, ytr, yva)
    print(f"All {len(FORMAT_COLUMNS)} formatting numbers together: accuracy={full['accuracy']:.4f}  "
          f"macro-F1={full['macro_f1']:.4f}\n")
    rows = []
    for g, cols in FORMAT_GROUPS.items():
        rest = [c for c in FORMAT_COLUMNS if c not in cols]
        alone = hgb_score(Ftr[cols], Fva[cols], ytr, yva)
        without = hgb_score(Ftr[rest], Fva[rest], ytr, yva)
        rows.append({"group": g, "n_cols": len(cols), "ALONE accuracy": alone["accuracy"],
                     "WITHOUT it accuracy": without["accuracy"],
                     "drop when removed": round(full["accuracy"] - without["accuracy"], 4)})
    gdf = pd.DataFrame(rows).sort_values("ALONE accuracy", ascending=False)
    print(gdf.to_string(index=False))

    print("\nBest SINGLE number (a one-split decision stump on each column):")
    stump_rows = []
    for c in FORMAT_COLUMNS:
        st = DecisionTreeClassifier(max_depth=1, random_state=RANDOM_SEED).fit(Ftr[[c]], ytr)
        stump_rows.append({"column": c, "accuracy": round(float(accuracy_score(yva, st.predict(Fva[[c]]))), 4)})
    sdf = pd.DataFrame(stump_rows).sort_values("accuracy", ascending=False)
    top_cols = sdf.head(10)["column"].tolist()
    means = Ftr.groupby(ytr.to_numpy())[top_cols].mean().T.round(3)
    med = Ftr.groupby(ytr.to_numpy())[top_cols].median().T.round(3)
    show = pd.concat([sdf.head(10).set_index("column"),
                      means.add_prefix("mean "), med.add_prefix("median ")], axis=1)
    print(show.to_string())
    print("\nMajority-class baseline for reference: "
          f"{round(float(yva.value_counts(normalize=True).max()), 4)}")
    return {"all_formatting": full, "groups": rows, "single_column_stumps": stump_rows,
            "top_columns_by_class": {"mean": means.to_dict(), "median": med.to_dict()}}


# ==========================================================================
# S2  function words
# ==========================================================================
def s2_function_words(tr, va) -> dict:
    banner("S2. FUNCTION WORDS: WHICH CATEGORIES AND WORDS SEPARATE THE CLASSES?")
    print(f"Curated list: {len(FUNCTION_WORDS)} words in {len(FUNCTION_WORD_CATEGORIES)} grammatical categories "
          "(style_features.py). Logistic Regression on TF-IDF of ONLY these words.\n")
    ytr, yva = tr["label"], va["label"]
    vec = TfidfVectorizer(vocabulary=FUNCTION_WORDS, sublinear_tf=True, token_pattern=TOKEN,
                          dtype=np.float32)
    Xtr = vec.fit_transform(tr["clean_text"])
    Xva = vec.transform(va["clean_text"])
    idx = vec.vocabulary_

    def fit(cols):
        clf = LogisticRegression(solver="liblinear", max_iter=1000, random_state=RANDOM_SEED)
        clf.fit(Xtr[:, cols], ytr)
        return score(yva, clf.predict(Xva[:, cols])), clf

    all_cols = list(range(len(FUNCTION_WORDS)))
    full, clf_all = fit(all_cols)
    print(f"All function words: accuracy={full['accuracy']:.4f}  macro-F1={full['macro_f1']:.4f}\n")
    rows = []
    for cat, words in FUNCTION_WORD_CATEGORIES.items():
        cols = [idx[w] for w in words]
        rest = [i for i in all_cols if i not in set(cols)]
        a, _ = fit(cols)
        b, _ = fit(rest)
        rows.append({"category": cat, "n_words": len(words), "ALONE accuracy": a["accuracy"],
                     "WITHOUT it accuracy": b["accuracy"],
                     "drop when removed": round(full["accuracy"] - b["accuracy"], 4)})
    cdf = pd.DataFrame(rows).sort_values("ALONE accuracy", ascending=False)
    print(cdf.to_string(index=False))

    # strongest words, with document frequency and rate per 1000 words per class
    cv = CountVectorizer(vocabulary=FUNCTION_WORDS, token_pattern=TOKEN, dtype=np.int32)
    Ctr = cv.transform(tr["clean_text"])
    n_words = tr["clean_text"].str.split().str.len().clip(lower=1).to_numpy()
    classes = list(clf_all.classes_)
    masks = {c: (ytr == c).to_numpy() for c in classes}
    df_pct = {c: np.asarray((Ctr[m] > 0).mean(axis=0)).ravel() * 100 for c, m in masks.items()}
    rate = {c: np.asarray(Ctr[m].sum(axis=0)).ravel() / n_words[m].sum() * 1000 for c, m in masks.items()}
    names = np.array(vec.get_feature_names_out())
    used = np.where(np.maximum(df_pct[classes[0]], df_pct[classes[1]]) >= 1.0)[0]  # ignore ~never-used words
    order = used[np.argsort(clf_all.coef_[0][used])]
    table = []
    for cls, ids in ((classes[0], order[:15]), (classes[1], order[::-1][:15])):
        for i in ids:
            table.append({"pushes toward": cls, "word": names[i], "category": WORD_TO_CATEGORY[names[i]],
                          **{f"% articles {c}": round(df_pct[c][i], 1) for c in classes},
                          **{f"per 1k words {c}": round(rate[c][i], 2) for c in classes}})
    print("\nStrongest function words (full list in the JSON):")
    print(pd.DataFrame(table).to_string(index=False))

    cat_rate = []
    for cat, words in FUNCTION_WORD_CATEGORIES.items():
        cols = [idx[w] for w in words]
        cat_rate.append({"category": cat, **{f"per 1k words {c}": round(
            float(np.asarray(Ctr[m][:, cols].sum()).sum() / n_words[m].sum() * 1000), 1)
            for c, m in masks.items()}})
    print("\nHow often each category is used (tokens per 1000 words):")
    print(pd.DataFrame(cat_rate).to_string(index=False))
    print("\nNote: the real model uses TfidfVectorizer(stop_words='english') (model_defs.py), so most of these\n"
          "words are DROPPED before training. This probe asks 'is the grammar different?'; the model's own\n"
          "features are examined by S4 and by the top-word table in diagnose_leakage.py.")
    return {"all_function_words": full, "categories": rows, "top_words": table,
            "category_rates": cat_rate}


# ==========================================================================
# S3  character census, raw vs cleaned
# ==========================================================================
_CHECKS = [
    # (name, where, regex, flags)
    ("non-breaking / unicode space", "body", r"[   -   　]", 0),
    ("zero-width / soft-hyphen char", "body", r"[​-‏⁠﻿­]", 0),
    ("curly apostrophe", "body", r"[‘’]", 0),
    ("straight apostrophe", "body", r"'", 0),
    ("apostrophe between letters", "body", r"(?<=[A-Za-z])['’](?=[A-Za-z])", 0),
    ("curly double quote", "body", r"[“”]", 0),
    ("straight double quote", "body", r'"', 0),
    ("ellipsis char", "body", "…", 0),
    ("en/em dash", "body", r"[–—]", 0),
    ("ANY non-ASCII char", "body", r"[^\x00-\x7f]", 0),
    ("newline in body", "body", r"\n", 0),
    ("double space", "body", r"  ", 0),
    ("leading/trailing whitespace", "body", r"^\s|\s$", 0),
    ("starts with lowercase letter", "body", r"^[a-z]", 0),
    ("ends WITHOUT . ! ? or quote", "body", r"[^.!?\"'”’)]\s*$", 0),
    ("contains 'Reuters'", "body", r"Reuters", 0),
    ("contains URL", "body", r"https?://|www\.", 0),
    ("contains pic.twitter / twitter handle", "body", r"pic\.twitter|@\w+", 0),
    ("contains 'via' + capital", "body", r"\bvia [A-Z@]", 0),
    ("starts 'CITY (' or 'CITY -' dateline", "body", r"^[A-Z][A-Z .,'/-]{2,40}\s*(\(|[-–—])", 0),
    ("title: curly apostrophe", "title", r"[‘’]", 0),
    ("title: straight apostrophe", "title", r"'", 0),
    ("title: any double quote", "title", r"[\"“”]", 0),
    ("title: ALL CAPS", "title", None, 0),
    ("title: Title Case (>=80% capitalised words)", "title", None, 0),
    ("title: contains digit", "title", r"\d", 0),
    ("title: ends with '...'", "title", r"(\.\.\.|…)\s*$", 0),
    ("title: has VIDEO/WATCH/BREAKING", "title", r"\b(VIDEO|WATCH|BREAKING)\b", re.IGNORECASE),
    ("title: contains ':' or '|'", "title", r"[:|]", 0),
]


def _flag(series: pd.Series, name: str, rx, flags) -> np.ndarray:
    if name == "title: ALL CAPS":
        return series.map(lambda t: bool(re.search(r"[A-Za-z]", t)) and t == t.upper()).to_numpy()
    if name.startswith("title: Title Case"):
        def tc(t):
            w = t.split()[1:]
            return len(w) >= 2 and sum(x[:1].isupper() for x in w) / len(w) >= 0.8
        return series.map(tc).to_numpy()
    return series.str.contains(re.compile(rx, flags), regex=True).to_numpy()


def s3_census(tr) -> dict:
    banner("S3. CHARACTER / FORMAT CENSUS: RAW vs CLEANED (percent of articles in each class)")
    print("Training portion only. 'gap' = Real% - Fake%. Anything with |gap| >= 10 points AFTER cleaning\n"
          "is marked <<< : it is a property of the source/scraper, not of the story.\n")
    y = tr["label"].to_numpy()
    real, fake = y == "Real", y == "Fake"
    out_rows = []
    for name, where, rx, flags in _CHECKS:
        if where == "body":
            raw_s, cl_s = tr["text"], tr["clean_body"]
        else:
            raw_s, cl_s = tr["title"], tr["clean_title"]
        fr, fc = _flag(raw_s, name, rx, flags), _flag(cl_s, name, rx, flags)
        row = {"check": name,
               "RAW Real%": pct(fr[real]), "RAW Fake%": pct(fr[fake]),
               "CLEAN Real%": pct(fc[real]), "CLEAN Fake%": pct(fc[fake])}
        row["RAW gap"] = round(row["RAW Real%"] - row["RAW Fake%"], 1)
        row["CLEAN gap"] = round(row["CLEAN Real%"] - row["CLEAN Fake%"], 1)
        row["flag"] = "<<<" if abs(row["CLEAN gap"]) >= 10 else ""
        out_rows.append(row)
    cdf = pd.DataFrame(out_rows)
    print(cdf.to_string(index=False))

    print("\nWhat Real and Fake articles look like (5 random openings and endings of the CLEANED body per class):")
    rng = np.random.RandomState(RANDOM_SEED)
    for lab in ("Real", "Fake"):
        sub = tr[tr["label"] == lab]
        pick = sub.iloc[rng.choice(len(sub), size=min(5, len(sub)), replace=False)]
        print(f"\n  [{lab}]")
        for _, r in pick.iterrows():
            print(f"    start: {short(r['clean_body'][:100])!r}")
            print(f"    end  : {short(r['clean_body'][-100:])!r}")
    return {"census": out_rows}


# ==========================================================================
# S4  residual markers
# ==========================================================================
def find_markers(tr_texts, ytr, va_texts, yva, ngram, min_rate=0.01, purity=0.97):
    classes = sorted(set(ytr))
    if len(classes) != 2:
        return None
    ytr_a, yva_a = np.asarray(ytr), np.asarray(yva)
    min_n = int(min((ytr_a == c).sum() for c in classes))
    cv = CountVectorizer(binary=True, ngram_range=ngram, token_pattern=TOKEN,
                         min_df=max(3, int(min_rate * min_n)), dtype=np.int32)
    try:
        X = cv.fit_transform(tr_texts)
    except ValueError:
        return {"markers": [], "coverage": {}}
    rate = {c: np.asarray(X[ytr_a == c].mean(axis=0)).ravel() for c in classes}
    a, b = classes
    tot = rate[a] + rate[b] + 1e-12
    names = np.array(cv.get_feature_names_out())
    markers = []
    for cls, other in ((a, b), (b, a)):
        pur = rate[cls] / tot
        ok = np.where((rate[cls] >= min_rate) & (pur >= purity))[0]
        ok = ok[np.argsort(-rate[cls][ok])]
        for i in ok:
            markers.append({"term": names[i], "class": cls, "pct_in_class": round(100 * rate[cls][i], 2),
                            "pct_in_other": round(100 * rate[other][i], 3), "tag": tag_term(names[i])})
    Xva = cv.transform(va_texts)
    vocab = cv.vocabulary_
    coverage = {}
    for cls in classes:
        cols = [vocab[m["term"]] for m in markers if m["class"] == cls]
        if not cols:
            coverage[cls] = {"n_markers": 0}
            continue
        hit = np.asarray(Xva[:, cols].sum(axis=1)).ravel() > 0
        coverage[cls] = {"n_markers": len(cols),
                         "pct_of_own_class_containing_one": pct(hit[yva_a == cls]),
                         "pct_of_other_class_containing_one": pct(hit[yva_a != cls])}
    return {"markers": markers, "coverage": coverage}


def s4_markers(tr, va) -> dict:
    banner("S4. RESIDUAL MARKERS: TERMS THAT (ALMOST) ONLY ONE CLASS USES")
    print("A 'marker' appears in >=1% of one class's articles and its usage is >=97% concentrated in that\n"
          "class (found on the inner-train rows, coverage measured on the inner-validation rows).\n"
          "Genuine topic words (e.g. a country, a politician) can qualify too. The tags and the lists let YOU\n"
          "decide which are source habits (wire phrases, web/social words, date formats) and which are topics.\n")
    ytr, yva = tr["label"], va["label"]
    results = {}
    views = {
        "anywhere (single words)": (tr["clean_text"], va["clean_text"], (1, 1)),
        "first 6 words of body (1-2 grams)": (tr["clean_body"].map(lambda s: " ".join(s.split()[:6])),
                                              va["clean_body"].map(lambda s: " ".join(s.split()[:6])), (1, 2)),
        "last 6 words of body (1-2 grams)": (tr["clean_body"].map(lambda s: " ".join(s.split()[-6:])),
                                             va["clean_body"].map(lambda s: " ".join(s.split()[-6:])), (1, 2)),
    }
    for view, (ttr, tva, ng) in views.items():
        res = find_markers(ttr, ytr, tva, yva, ng)
        results[view] = res
        print(f"--- {view}")
        if not res or not res["markers"]:
            print("    no term meets the thresholds\n")
            continue
        mdf = pd.DataFrame(res["markers"])
        for cls in sorted(mdf["class"].unique()):
            part = mdf[mdf["class"] == cls].head(15)
            print(f"  class '{cls}': {len(mdf[mdf['class'] == cls])} markers; top by coverage:")
            print(part.drop(columns="class").to_string(index=False))
        print(f"  coverage on validation rows: {json.dumps(res['coverage'])}\n")
    print("Reading guide: if a large share of one class contains a marker that the other class almost never\n"
          "has, a model can score well by looking for it. Wire/web/date/formatting markers are source\n"
          "habits. Names of people and places are topic. Neither is evidence about truth.")
    return {k: v for k, v in results.items()}


# ==========================================================================
# S5  cleaning audit
# ==========================================================================
_RESIDUAL = [
    ("Reuters / Thomson / Trust Principles", r"Reuters|Thomson|Trust Principles"),
    ("'Featured image'", r"Featured image"),
    ("image/photo credit", r"\b(image|photo|picture)s? (via|by|from|credit)\b"),
    ("pic.twitter / twitter handle", r"pic\.twitter|@\w+"),
    ("URL", r"https?://|www\."),
    ("Getty / 21st Century Wire", r"Getty|21st Century Wire|21WIRE"),
    ("leading 'CITY -' or 'CITY (' dateline", r"^[A-Z][A-Z .,'/-]{2,40}\s*(\(|[-–—])"),
    ("'VIDEO' / 'WATCH'", r"\b(VIDEO|WATCH)\b"),
    ("'Read more' / 'Click here' / 'Share this'", r"(?i)read more|click here|share this|subscribe"),
    ("'Source:' / 'Copyright' / 'All rights reserved'", r"(?i)\bsource:|copyright|all rights reserved"),
    ("'Follow us' / 'Follow @'", r"(?i)follow (us|@)"),
]


def s5_cleaning(train_df, removed, steps) -> dict:
    banner("S5. CLEANING AUDIT: WHAT IS REMOVED, FROM WHICH CLASS, AND WHAT SURVIVES")
    out: dict = {"cleaning_level": CLEANING_LEVEL}
    print(f"Cleaning level in use: {CLEANING_LEVEL}  (1 = pattern removal; 2 = + character canonicalisation)\n")

    # ---- 5a: per-step removal statistics on raw bodies (training portion, <=6000 per class)
    agg: dict = {}
    examples: dict = {}
    reuters_ctx = {"Real": Counter(), "Fake": Counter()}
    sampled, raw_chars, patt_chars, canon_changed, big_removal = (Counter() for _ in range(5))
    for lab, sub in train_df.groupby("label"):
        sub = sub.sample(n=min(len(sub), SAMPLE_PER_CLASS_AUDIT), random_state=RANDOM_SEED)
        for raw in sub["text"]:
            sampled[lab] += 1
            raw_chars[lab] += len(raw)
            if CLEANING_LEVEL >= 2 and canonicalise_characters(raw) != raw:
                canon_changed[lab] += 1
            _, trace = clean_text_with_trace(raw)
            removed_here = 0
            for name, n_match, n_chars, snips in trace:
                a = agg.setdefault((lab, name), {"articles": 0, "matches": 0, "chars": 0})
                a["articles"] += 1
                a["matches"] += n_match
                a["chars"] += n_chars
                removed_here += n_chars
                ex = examples.setdefault((name, lab), [])
                if len(ex) < 2:
                    ex.append(snips[0])
                if name.startswith("bare word"):
                    for s in snips:
                        m = re.search(r"(\S+\s+\S+)\s*$", s[:50])
                        if m:
                            reuters_ctx[lab][m.group(1).lower()] += 1
            patt_chars[lab] += removed_here
            if raw and removed_here / max(1, len(raw)) > 0.25:
                big_removal[lab] += 1
    rows = []
    for (lab, name), a in sorted(agg.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        rows.append({"step": name, "class": lab,
                     "% articles affected": round(100 * a["articles"] / sampled[lab], 2),
                     "mean chars removed (affected)": round(a["chars"] / a["articles"], 1)})
    print("5a. What each pattern step removes (bodies; up to 6,000 sampled per class):")
    print(pd.DataFrame(rows).to_string(index=False))
    summ = []
    for lab in sorted(sampled):
        summ.append({"class": lab, "articles": sampled[lab],
                     "% of characters removed by patterns": round(100 * patt_chars[lab] / max(1, raw_chars[lab]), 2),
                     "% articles changed by character canonicalisation": round(100 * canon_changed[lab] / sampled[lab], 2),
                     "% articles with >25% of text removed": round(100 * big_removal[lab] / sampled[lab], 2)})
    print("\nPer class:")
    print(pd.DataFrame(summ).to_string(index=False))
    print("\nExamples (context around what was removed):")
    for (name, lab), ex in sorted(examples.items()):
        for s in ex[:1]:
            print(f"  [{lab}] {name}: ...{short(s, 140)}...")
    print("\nPhrases before the bare word 'Reuters' (is real CONTENT being removed, e.g. 'according to Reuters'?):")
    for lab in ("Real", "Fake"):
        print(f"  {lab}: {reuters_ctx[lab].most_common(8) or 'none'}")
    out.update({"per_step": rows, "per_class": summ,
                "reuters_contexts": {k: v.most_common(15) for k, v in reuters_ctx.items()}})

    # ---- 5b: residual signature scan on the CLEANED bodies
    y = train_df["label"].to_numpy()
    real, fake = y == "Real", y == "Fake"
    body = train_df["clean_body"]
    res_rows = []
    for name, rx in _RESIDUAL:
        f = body.str.contains(re.compile(rx), regex=True).to_numpy()
        row = {"signature still present after cleaning": name, "Real%": pct(f[real]), "Fake%": pct(f[fake])}
        row["gap"] = round(row["Real%"] - row["Fake%"], 2)
        row["flag"] = "<<<" if abs(row["gap"]) >= 5 else ""
        res_rows.append(row)
    print("\n5b. Residual-signature scan on CLEANED bodies (training portion):")
    print(pd.DataFrame(res_rows).to_string(index=False))
    out["residual_scan"] = res_rows

    # ---- 5c: de-duplication audit
    print("\n5c. De-duplication audit (whole dataset, before the split; no model involved):")
    if removed is None or len(removed) == 0:
        print("  nothing was removed")
        out["dedup"] = {}
        return out
    tab = removed.groupby(["removed_by", "label"]).size().unstack(fill_value=0)
    tab["total"] = tab.sum(axis=1)
    dup = removed[removed["removed_by"].isin(["exact duplicate", "body duplicate"])]
    ident = dup.groupby("removed_by")["identical_body"].agg(["sum", "count"])
    ident["% with IDENTICAL cleaned body"] = (100 * ident["sum"] / ident["count"]).round(1)
    print(tab.to_string())
    print("\n  For duplicate-removal steps: how many removed rows were word-for-word copies of the row that was kept?")
    print(ident[["count", "% with IDENTICAL cleaned body"]].to_string())
    out["dedup"] = {"removed_by_step_and_class": tab.to_dict(),
                    "identical_share": ident[["count", "% with IDENTICAL cleaned body"]].to_dict()}
    nonid = dup[~dup["identical_body"]]
    print(f"\n  Removed duplicates that were NOT identical to the kept article: {len(nonid):,} of {len(dup):,}")
    if len(nonid):
        samp = nonid.sample(n=min(5, len(nonid)), random_state=RANDOM_SEED)
        for _, r in samp.iterrows():
            print(f"    [{r['removed_by']}] removed ({r['label']}): {short(r['title'], 60)!r}")
            print(f"                     kept    ({r['rep_label']}): {short(r['rep_title'], 60)!r}")
        print("  (Only exact-title+body and identical-body copies are removed now; near-duplicates are kept\n"
              "  and grouped. See audit_data_quality.py section D for the review of those groups.)")
    return out


# ==========================================================================
# S6  method checks
# ==========================================================================
def s6_method(prepared, train_df, test_df, tr, va, skip_cv: bool) -> dict:
    banner("S6. METHODOLOGY CHECKS")
    out: dict = {}

    # a) split determinism and balance
    a1, b1 = split_train_test(prepared)
    a2, b2 = split_train_test(prepared)
    same = bool(a1["title"].equals(a2["title"]) and b1["title"].equals(b2["title"]))
    sig = hashlib.sha256("\n".join(sorted(b1["clean_text"].map(normalise))).encode("utf-8")).hexdigest()[:16]
    print(f"a) Split is deterministic (two calls identical): {same}. Test-set fingerprint: {sig}")
    for nm, d in (("train", train_df), ("test", test_df)):
        print(f"   {nm}: {len(d):,} articles, Real share {100 * (d['label'] == 'Real').mean():.2f}%")
    out["split"] = {"deterministic": same, "test_fingerprint": sig,
                    "train_rows": int(len(train_df)), "test_rows": int(len(test_df))}

    # b) model text contains only title+body (no subject / date)
    rebuilt = [combine_title_body(t, b) for t, b in zip(train_df["clean_title"], train_df["clean_body"])]
    same_text = bool(all(x == y for x, y in zip(rebuilt, train_df["clean_text"])))
    print(f"b) clean_text == combine_title_body(clean_title, clean_body) for every training row: {same_text}")
    print("   'subject' and 'date' are never part of the model text (they are only used to build the\n"
          "   section/time experiments in evaluate_generalization.py).")
    out["model_text_is_title_plus_body"] = same_text
    try:
        spec = get_specs(smoke=True)[0]
        pipe = build_pipeline(spec.name, spec.grid[0], True)
        print(f"   Pipeline steps for {spec.name}: {[n for n, _ in pipe.steps]} (vectorizer is INSIDE the pipeline,\n"
              "   so it is fitted on training folds only).")
        out["pipeline_steps"] = [n for n, _ in pipe.steps]
    except Exception as exc:  # noqa: BLE001
        print(f"   (could not inspect pipeline: {exc})")

    # c) train/test overlap (text used only for set membership)
    tr_keys = set(train_df["clean_text"].map(normalise))
    exact = sum(normalise(t) in tr_keys for t in test_df["clean_text"])
    tr_open = set(train_df["clean_body"].map(lambda s: normalise(s)[:300]))
    opening = sum(normalise(s)[:300] in tr_open for s in test_df["clean_body"])
    tr_title = set(train_df["clean_title"].map(normalise))
    titles = sum(normalise(t) in tr_title for t in test_df["clean_title"])
    print(f"c) Test articles identical to a training article: {exact}; same 300-char opening: {opening}; "
          f"same title: {titles} ({100 * titles / max(1, len(test_df)):.2f}%)")
    out["train_test_overlap"] = {"exact": int(exact), "same_opening": int(opening), "same_title": int(titles)}

    # d) date-only probe
    print("d) Dates as a shortcut (is the publication period different between classes?)")
    dt_tr, dt_va = parse_dates(tr["date"]), parse_dates(va["date"])
    ok_tr, ok_va = dt_tr.notna().to_numpy(), dt_va.notna().to_numpy()
    if ok_tr.sum() > 50 and ok_va.sum() > 50:
        for lab in sorted(tr["label"].unique()):
            s = dt_tr[(tr["label"] == lab).to_numpy() & ok_tr]
            if len(s):
                print(f"   {lab}: {s.min().date()} -> {s.max().date()}  median {s.median().date()}  ({len(s):,} dated)")
        Ftr = (dt_tr[ok_tr].astype("int64") // 86_400_000_000_000).to_frame("day")
        Fva = (dt_va[ok_va].astype("int64") // 86_400_000_000_000).to_frame("day")
        d_res = hgb_score(Ftr, Fva, tr["label"][ok_tr], va["label"][ok_va], max_iter=60)
        print(f"   publication DATE alone (one number per article): accuracy={d_res['accuracy']:.4f}")
        print("   If this is far above the majority baseline, the classes were collected in different periods:\n"
              "   topics/events are then tied to the label. Dates are NOT used as features by train_models.py.")
        out["date_only_probe"] = d_res
    else:
        print("   too few parsable dates - skipped")

    # e) random vs group-aware CV
    if skip_cv:
        print("e) random vs group-aware CV: skipped (--skip-cv)")
        return out
    print("\ne) Random CV vs group-aware CV (articles that share a story are kept in the SAME fold)")
    t0 = time.time()
    texts = train_df["clean_body"].tolist()
    y = train_df["label"].to_numpy()
    X_text = train_df["clean_text"].to_numpy()
    comp, largest = fuzzy_clusters(texts, 0.60)
    n_groups = len(set(comp))
    print(f"   similarity groups at cosine >= 0.60: {n_groups:,} groups for {len(texts):,} articles; "
          f"largest group = {largest}")
    folds = 5

    def cv_run(splitter, groups=None):
        f1s = []
        for tri, tei in splitter.split(X_text, y, groups):
            pipe = Pipeline([("vec", make_vectorizer()), ("clf", LogisticRegression(
                solver="liblinear", max_iter=1000, random_state=RANDOM_SEED))])
            pipe.fit(X_text[tri], y[tri])
            f1s.append(f1_score(y[tei], pipe.predict(X_text[tei]), average="macro"))
        return round(float(np.mean(f1s)), 4), round(float(np.std(f1s)), 4)

    rnd = cv_run(StratifiedKFold(folds, shuffle=True, random_state=RANDOM_SEED))
    grp = cv_run(StratifiedGroupKFold(folds, shuffle=True, random_state=RANDOM_SEED), comp)
    print(f"   Logistic Regression macro-F1, random 5-fold      : {rnd[0]:.4f} +/- {rnd[1]:.4f}")
    print(f"   Logistic Regression macro-F1, group-aware 5-fold : {grp[0]:.4f} +/- {grp[1]:.4f}")
    print(f"   difference (random - group) = {rnd[0] - grp[0]:+.4f}   ({time.time() - t0:.0f}s)")
    print("   A clearly lower group-aware score means story families spread across folds were inflating the\n"
          "   random CV. A near-zero difference means near-duplicate stories are not the issue.\n"
          "   (This is a diagnostic on the TRAINING portion; it does not select a model.)")
    out["cv_random_vs_group"] = {"groups": int(n_groups), "largest_group": int(largest),
                                 "random_macro_f1": rnd, "group_macro_f1": grp}
    return out


# ==========================================================================
# S7  cleaning-level ablation
# ==========================================================================
def s7_levels(tr, va) -> dict:
    banner("S7. CLEANING-LEVEL ABLATION (same rows, same split, same probes)")
    print("Level 1 = remove wire/boilerplate patterns only.  Level 2 = level 1 + canonical characters\n"
          "(curly->straight quotes, nbsp->space, invisible characters removed, intra-word apostrophe -> space).\n")
    ytr, yva = tr["label"], va["label"]
    out = {}
    rows = []
    for level in (1, 2):
        def build(df):
            t = df["title"].map(lambda s: clean_text(s, level))
            b = df["text"].map(lambda s: clean_text(s, level))
            return t, b, pd.Series([combine_title_body(x, y) for x, y in zip(t, b)], index=df.index)

        ttr, btr, ctr = build(tr)
        tva, bva, cva = build(va)
        res = {}
        res["full text (LR)"], _ = lr_text(words_vec(), ctr, cva, ytr, yva)
        res["first 80 chars (LR)"], _ = lr_text(words_vec(), btr.str[:80], bva.str[:80], ytr, yva)
        res["function words (LR)"], _ = lr_text(
            TfidfVectorizer(vocabulary=FUNCTION_WORDS, sublinear_tf=True, token_pattern=TOKEN, dtype=np.float32),
            ctr, cva, ytr, yva)
        res["contraction fragments (LR)"], _ = lr_text(
            TfidfVectorizer(vocabulary=FRAGMENT_TOKENS, sublinear_tf=True, token_pattern=TOKEN, dtype=np.float32),
            ctr, cva, ytr, yva)
        res["formatting numbers (HGB)"] = hgb_score(formatting_frame(ttr, btr), formatting_frame(tva, bva), ytr, yva)
        out[f"level {level}"] = res
        for k, v in res.items():
            rows.append({"probe": k, "level": level, "accuracy": v.get("accuracy", "skipped"),
                         "macro_f1": v.get("macro_f1", "skipped")})
    pv = pd.DataFrame(rows).pivot(index="probe", columns="level", values="accuracy")
    pv["change (2 - 1)"] = [round(float(b) - float(a), 4) if not isinstance(a, str) and not isinstance(b, str)
                            else "n/a" for a, b in zip(pv[1], pv[2])]
    pv.columns = ["level 1 accuracy", "level 2 accuracy", "change (2 - 1)"]
    print(pv.to_string())
    print("\nA drop from level 1 to level 2 means the character encoding itself was a shortcut that level 2\n"
          "removes WITHOUT deleting any words. No change means that artefact was not present in your data.")
    return out


# ==========================================================================
# S8  generated findings
# ==========================================================================
def s8_findings(report: dict) -> list:
    banner("S8. FINDINGS GENERATED FROM THE NUMBERS ABOVE")
    f = []
    s1 = report.get("S1")
    if s1:
        full = s1["all_formatting"]["accuracy"]
        grp = sorted(s1["groups"], key=lambda r: -r["ALONE accuracy"])[0]
        f.append(f"Formatting numbers together reach {full:.4f}. Strongest single group: '{grp['group']}' "
                 f"alone = {grp['ALONE accuracy']:.4f}; removing it changes accuracy by {-grp['drop when removed']:+.4f}.")
        best = sorted(s1["single_column_stumps"], key=lambda r: -r["accuracy"])[0]
        f.append(f"Best single formatting column: {best['column']} (one threshold) = {best['accuracy']:.4f}.")
    s2 = report.get("S2")
    if s2:
        c = sorted(s2["categories"], key=lambda r: -r["ALONE accuracy"])[0]
        f.append(f"All {len(FUNCTION_WORDS)} curated function words reach {s2['all_function_words']['accuracy']:.4f}; "
                 f"strongest category alone: '{c['category']}' = {c['ALONE accuracy']:.4f}.")
    s4 = report.get("S4")
    if s4:
        for view, res in s4.items():
            if not res:
                continue
            for cls, cov in res.get("coverage", {}).items():
                if cov.get("n_markers"):
                    f.append(f"Markers ({view}), class {cls}: {cov['n_markers']} terms; "
                             f"{cov['pct_of_own_class_containing_one']}% of {cls} validation articles contain at "
                             f"least one, versus {cov['pct_of_other_class_containing_one']}% of the other class.")
    s5 = report.get("S5")
    if s5 and s5.get("dedup", {}).get("identical_share"):
        for step, v in s5["dedup"]["identical_share"]["% with IDENTICAL cleaned body"].items():
            f.append(f"De-duplication '{step}': {v}% of removed rows were word-for-word copies of the kept one.")
    s6 = report.get("S6", {})
    if "cv_random_vs_group" in s6:
        c = s6["cv_random_vs_group"]
        f.append(f"Random CV macro-F1 {c['random_macro_f1'][0]:.4f} vs group-aware {c['group_macro_f1'][0]:.4f} "
                 f"(difference {c['random_macro_f1'][0] - c['group_macro_f1'][0]:+.4f}).")
    if "date_only_probe" in s6:
        f.append(f"Publication date alone reaches accuracy {s6['date_only_probe']['accuracy']:.4f}.")
    s7 = report.get("S7")
    if s7:
        for k in s7["level 1"]:
            a = s7["level 1"][k].get("accuracy")
            b = s7["level 2"][k].get("accuracy")
            if a is not None and b is not None:
                f.append(f"Cleaning level 1 -> 2, {k}: {a:.4f} -> {b:.4f} ({b - a:+.4f}).")
    for line in f:
        print(" - " + line)
    print("""
WHAT THESE NUMBERS CAN AND CANNOT SAY
 * They describe how separable these two sets of articles are by style, formatting and topic.
 * ISOT's Real class comes from one news agency and its Fake class from many unreliable sites, so
   'source and register' is expected to be learnable. That is a property of the data collection.
 * None of this shows that a model detects whether a claim is TRUE. TruthLens's ML output should be
   described as 'resemblance to the writing of the training sources'; factual checking needs the
   evidence/retrieval part of the system.
 * Do not tune cleaning until accuracy hits a target. Change cleaning only where a step is justified
   independently of the score (an encoding artefact, a boilerplate line, a leaked source name).""")
    return f


# ==========================================================================
SECTIONS = ["S1", "S2", "S3", "S4", "S5", "S6", "S7", "S8"]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="tiny sample, code check only")
    ap.add_argument("--skip-cv", action="store_true", help="skip the random vs group-aware CV in S6")
    ap.add_argument("--only", default="", help="comma list of sections, e.g. S1,S2")
    args = ap.parse_args()
    configure_console()
    only = {s.strip().upper() for s in args.only.split(",") if s.strip()} or set(SECTIONS)
    unknown = only - set(SECTIONS)
    if unknown:
        raise SystemExit(f"unknown section(s) {sorted(unknown)}; choose from {SECTIONS}")

    t0 = time.time()
    print("Preparing data (cleaning + de-duplication, with audit) ...")
    prepared, steps, removed = load_prepared_data(smoke=args.smoke, audit=True)
    print(f"Prepared dataset: {len(prepared):,} articles "
          f"({(prepared['label'] == 'Real').sum():,} Real, {(prepared['label'] == 'Fake').sum():,} Fake)")
    train_df, test_df = split_train_test(prepared)
    tr, va = inner_split(train_df)
    print(f"Training portion {len(train_df):,} -> inner-train {len(tr):,} / inner-validation {len(va):,}. "
          "The locked test set is not used for any probe.")

    out_path = DATA_DIR / ("shortcut_investigation_smoke.json" if args.smoke else "shortcut_investigation.json")
    report: dict = {"smoke_mode": args.smoke, "cleaning_level": CLEANING_LEVEL,
                    "source_files": dataset_file_info(), "cleaning_log": steps}

    def run(key, fn, *a):
        if key not in only:
            return
        t1 = time.time()
        try:
            report[key] = fn(*a)
        except Exception as exc:  # noqa: BLE001  keep going; earlier sections are already saved
            traceback.print_exc()
            report[key] = {"error": f"{type(exc).__name__}: {exc}"}
        print(f"   [{key} took {time.time() - t1:.0f}s]")
        out_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")

    run("S1", s1_formatting, tr, va)
    run("S2", s2_function_words, tr, va)
    run("S3", s3_census, train_df)
    run("S4", s4_markers, tr, va)
    run("S5", s5_cleaning, train_df, removed, steps)
    run("S6", s6_method, prepared, train_df, test_df, tr, va, args.skip_cv)
    run("S7", s7_levels, tr, va)
    if "S8" in only:
        try:
            report["S8_findings"] = s8_findings(report)
        except Exception as exc:  # noqa: BLE001
            traceback.print_exc()
            report["S8_findings"] = [f"error: {exc}"]
    out_path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(f"\nSaved {out_path}\nTotal time: {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
