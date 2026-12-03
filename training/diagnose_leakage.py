"""
training/diagnose_leakage.py
----------------------------
Phase 3A: answer two questions BEFORE any model is trained or selected.

  Part A  Can duplicate / near-duplicate articles sit in BOTH the training and
          the test set?  (exact, same opening, same title, and content-similar)
  Part B  Why is accuracy still high after cleaning? Is it TOPIC, SOURCE or
          WRITING STYLE?  (a set of "what can a model do with only X?" probes)

Run from the project root:
    python training/diagnose_leakage.py

Rules this script follows
  * Part A looks at test-set TEXT only to find overlaps. No labels are scored
    and no model is trained on or evaluated against the test set.
  * Part B uses ONLY the training portion (with its own inner 80/20 split).
  * Nothing here selects a model. It only tells you whether data_utils.py needs
    more cleaning BEFORE you run train_models.py.
"""
from __future__ import annotations

import argparse
import json
import re
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from data_utils import (
    CLEANING_LEVEL, DATA_DIR, FUZZY_THRESHOLD, RANDOM_SEED, configure_console, dataset_file_info,
    group_split, load_prepared_data, nearest_neighbour, normalise, rare_term_fit, split_train_test,
)
from style_features import FRAGMENT_TOKENS, FUNCTION_WORDS, formatting_frame, tag_term

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)


def banner(title: str) -> None:
    print("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78)


# ==========================================================================
# PART A: duplicates across train and test
# ==========================================================================
def part_a(train_df: pd.DataFrame, test_df: pd.DataFrame) -> dict:
    banner("PART A. DUPLICATES BETWEEN TRAINING AND TEST SETS")
    print(f"Training articles: {len(train_df):,}   Test articles: {len(test_df):,}\n")
    out: dict = {"train_rows": int(len(train_df)), "test_rows": int(len(test_df))}

    # 1) exact copies of the cleaned model text
    tr_keys = set(train_df["clean_text"].map(normalise))
    exact = int(sum(k in tr_keys for k in test_df["clean_text"].map(normalise)))
    # 2) same opening (first 300 normalised characters of the body)
    tr_open = set(train_df["clean_body"].map(lambda s: normalise(s)[:300]))
    opening = int(sum(normalise(s)[:300] in tr_open for s in test_df["clean_body"]))
    # 3) same title (can be legitimate: templated headlines)
    tr_titles = set(train_df["clean_title"].map(normalise))
    titles = int(sum(normalise(t) in tr_titles for t in test_df["clean_title"]))
    print(f"Test articles whose cleaned text is IDENTICAL to a training article : {exact:,}")
    print(f"Test articles with the same 300-char opening as a training article  : {opening:,}")
    print(f"Test articles whose TITLE also appears in the training set          : {titles:,}"
          f"  ({100 * titles / len(test_df):.2f}%)")
    out.update({"exact_cleaned_text_overlap": exact, "same_opening_overlap": opening,
                "same_title_overlap": titles})

    # 4) content similarity: nearest training article for every test article
    print("\nContent similarity (rare-word TF-IDF cosine; fitted on TRAINING text only) ...")
    vec, Xtr = rare_term_fit(train_df["clean_body"].tolist())
    if vec is None:
        print("  corpus too small for this analysis - skipped")
        out["fuzzy"] = None
        return out
    Xte = vec.transform(test_df["clean_body"].tolist())
    max_sim, nn_idx = nearest_neighbour(Xte, Xtr)
    same_label = train_df["label"].to_numpy()[nn_idx] == test_df["label"].to_numpy()

    rows = []
    for thr in (0.95, 0.90, 0.80, 0.70, 0.60, 0.50):
        n = int((max_sim >= thr).sum())
        rows.append({"nearest training article is at least": f"{thr:.2f} similar",
                     "test articles": n, "% of test set": round(100 * n / len(test_df), 2)})
    print(pd.DataFrame(rows).to_string(index=False))

    bins = [(0.0, 0.3), (0.3, 0.5), (0.5, 0.7), (0.7, 0.9), (0.9, 1.01)]
    bin_rows = []
    for lo, hi in bins:
        m = (max_sim >= lo) & (max_sim < hi)
        if m.sum():
            bin_rows.append({"similarity to nearest train article": f"{lo:.1f} - {min(hi, 1.0):.1f}",
                             "test articles": int(m.sum()),
                             "nearest neighbour has SAME label (%)": round(100 * same_label[m].mean(), 1)})
    print("\nDoes the nearest training article share the test article's label?")
    print(pd.DataFrame(bin_rows).to_string(index=False))
    overall = 100 * same_label.mean()
    print(f"\nOverall 1-nearest-neighbour label agreement: {overall:.1f}%")
    print("-> Near-duplicates (cosine >= %.2f) are grouped by prepare_dataset and the split keeps each" % FUZZY_THRESHOLD)
    print("   group on one side, so almost nothing at or above that level should appear here (this check")
    print("   fits its vocabulary on the training text only, so a few borderline pairs can differ).")
    print("   Moderate similarity (0.5-0.9) means")
    print("   'same event / same story family', which a random split cannot avoid. A high")
    print("   agreement there means topic/event coverage is tied to the label.")

    # show the closest pairs so you can read them yourself
    print("\nFive most similar (test, train) pairs:")
    for i in np.argsort(-max_sim)[:5]:
        j = nn_idx[i]
        print(f"  sim={max_sim[i]:.3f}  test[{test_df['label'][i]}] {test_df['clean_title'][i][:60]!r}"
              f"\n            train[{train_df['label'][j]}] {train_df['clean_title'][j][:60]!r}")

    out["fuzzy"] = {
        "thresholds": rows, "label_agreement_by_similarity": bin_rows,
        "one_nn_label_agreement_pct": round(float(overall), 2),
        "max_similarity": round(float(max_sim.max()), 4),
        "median_similarity": round(float(np.median(max_sim)), 4),
    }
    return out


# ==========================================================================
# PART B: why is accuracy still high? topic vs source vs style
# ==========================================================================
_CAP_WORD = re.compile(r"\b[A-Z][a-zA-Z]{2,}\b")


def entity_tokens(text: str):
    """Capitalised words that are not stop words: a crude proxy for the
    names / places / organisations an article talks about (= TOPIC)."""
    return [t for t in _CAP_WORD.findall(text) if t.lower() not in ENGLISH_STOP_WORDS]


def style_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Formatting numbers only (no vocabulary). Definition lives in style_features.py so
    diagnose_leakage.py and investigate_shortcuts.py always measure the same thing."""
    return formatting_frame(df["clean_title"], df["clean_body"])


def score(y_true, y_pred) -> dict:
    return {"accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
            "macro_f1": round(float(f1_score(y_true, y_pred, average="macro")), 4)}


def text_probe(name, vec, X_tr, X_va, y_tr, y_va, results, show_top=0):
    t0 = time.time()
    pipe = Pipeline([("vec", vec), ("clf", LogisticRegression(
        solver="liblinear", max_iter=1000, random_state=RANDOM_SEED))])
    try:
        pipe.fit(X_tr, y_tr)
    except ValueError as exc:          # e.g. empty vocabulary: report and move on
        results[name] = {"skipped": str(exc)}
        print(f"  {name:<46} SKIPPED ({exc})")
        return None
    res = score(y_va, pipe.predict(X_va))
    res["seconds"] = round(time.time() - t0, 1)
    if show_top:
        res["top_terms"] = top_terms(pipe, show_top)
    results[name] = res
    print(f"  {name:<46} accuracy={res['accuracy']:.4f}  macro-F1={res['macro_f1']:.4f}  ({res['seconds']}s)")
    if show_top:
        for cls, terms in res["top_terms"].items():
            print(f"        strongest '{cls}' terms: {', '.join(terms)}")
    return pipe


def top_terms(pipe, k: int) -> dict:
    names = np.array(pipe.named_steps["vec"].get_feature_names_out())
    clf = pipe.named_steps["clf"]
    order = np.argsort(clf.coef_[0])
    return {clf.classes_[0]: names[order[:k]].tolist(),
            clf.classes_[1]: names[order[::-1][:k]].tolist()}


def part_b(train_df: pd.DataFrame) -> dict:
    banner("PART B. WHY IS ACCURACY STILL HIGH AFTER CLEANING? TOPIC vs SOURCE vs STYLE")
    print("Each probe trains a Logistic Regression on 80% of the TRAINING portion and scores it")
    print("on the other 20%. Same rows and split for every probe. The test set is not used.\n")
    inner_tr, inner_va = group_split(train_df, n_splits=5)   # near-duplicate groups stay together
    y_tr, y_va = inner_tr["label"], inner_va["label"]
    results: dict = {}

    def words_vec(**kw):
        return TfidfVectorizer(max_features=30000, min_df=3, sublinear_tf=True,
                               stop_words="english", dtype=np.float32, **kw)

    print("Reference")
    base = text_probe("cleaned title+body (the real model input)", words_vec(),
                      inner_tr["clean_text"], inner_va["clean_text"], y_tr, y_va, results, show_top=15)

    print("\nWhat carries the signal? (title vs body vs beginning vs end)")
    text_probe("title only", words_vec(), inner_tr["clean_title"], inner_va["clean_title"],
               y_tr, y_va, results)
    text_probe("body only (no title)", words_vec(), inner_tr["clean_body"], inner_va["clean_body"],
               y_tr, y_va, results)
    text_probe("first 80 chars of body", words_vec(), inner_tr["clean_body"].str[:80],
               inner_va["clean_body"].str[:80], y_tr, y_va, results, show_top=12)
    text_probe("last 80 chars of body", words_vec(), inner_tr["clean_body"].str[-80:],
               inner_va["clean_body"].str[-80:], y_tr, y_va, results, show_top=12)

    print("\nSTYLE only (no topic words)")
    fw_vec = TfidfVectorizer(vocabulary=FUNCTION_WORDS, sublinear_tf=True,
                             token_pattern=r"(?u)\b\w+\b", dtype=np.float32)
    text_probe("function words only (curated, 199 words)", fw_vec, inner_tr["clean_text"],
               inner_va["clean_text"], y_tr, y_va, results, show_top=12)
    # The old probe used scikit-learn's stop-word list. That list contains ordinary content
    # words (bill, fire, system, interest, first, two ...) and misses real function words
    # (just, did, does ...), so it is kept ONLY as a comparison and labelled honestly.
    sk_vec = TfidfVectorizer(vocabulary=sorted(ENGLISH_STOP_WORDS), sublinear_tf=True,
                             token_pattern=r"(?u)\b\w+\b", dtype=np.float32)
    text_probe("sklearn stop-word list (INCLUDES content words)", sk_vec, inner_tr["clean_text"],
               inner_va["clean_text"], y_tr, y_va, results)
    frag_vec = TfidfVectorizer(vocabulary=FRAGMENT_TOKENS, sublinear_tf=True,
                               token_pattern=r"(?u)\b\w+\b", dtype=np.float32)
    text_probe("contraction fragments only (don/t/s/ll ...)", frag_vec, inner_tr["clean_text"],
               inner_va["clean_text"], y_tr, y_va, results, show_top=8)
    t0 = time.time()
    Str, Sva = style_frame(inner_tr), style_frame(inner_va)
    hgb = HistGradientBoostingClassifier(max_iter=150, random_state=RANDOM_SEED).fit(Str, y_tr)
    res = score(y_va, hgb.predict(Sva))
    res["seconds"] = round(time.time() - t0, 1)
    key = "formatting numbers only (length, capitals, quote chars, digits ...)"
    results[key] = res
    print(f"  {key[:46]:<46} accuracy={res['accuracy']:.4f}  "
          f"macro-F1={res['macro_f1']:.4f}  ({res['seconds']}s)")
    print("        MIXED bag: article/title LENGTH + capitals + quote/apostrophe characters + digits.")
    print("        Run investigate_shortcuts.py to see which group carries the signal.")

    print("\nTOPIC / SOURCE proxy (who and what is mentioned)")
    ent_vec = TfidfVectorizer(tokenizer=entity_tokens, token_pattern=None, lowercase=False,
                              min_df=3, max_features=30000, sublinear_tf=True, dtype=np.float32)
    text_probe("capitalised names/places only", ent_vec, inner_tr["clean_text"],
               inner_va["clean_text"], y_tr, y_va, results, show_top=12)

    # ---- what the main model leans on: does each top word also look like a leftover marker? ----
    print("\nTop 20 words per class in the reference model, with how often each appears in each class:")
    vec, clf = base.named_steps["vec"], base.named_steps["clf"]
    names = np.array(vec.get_feature_names_out())
    Xb = vec.transform(inner_tr["clean_text"]) > 0
    is_real = (y_tr == "Real").to_numpy()
    df_real = np.asarray(Xb[is_real].mean(axis=0)).ravel() * 100
    df_fake = np.asarray(Xb[~is_real].mean(axis=0)).ravel() * 100
    order = np.argsort(clf.coef_[0])
    table = []
    for cls, idxs in ((clf.classes_[0], order[:20]), (clf.classes_[1], order[::-1][:20])):
        for i in idxs:
            table.append({"pushes toward": cls, "word": names[i], "% Real articles": round(df_real[i], 1),
                          "% Fake articles": round(df_fake[i], 1), "note": tag_term(names[i])})
    tdf = pd.DataFrame(table)
    print(tdf.to_string(index=False))
    results["_top_word_table"] = table

    # ---- plain-language reading guide with the real numbers filled in ----
    banner("HOW TO READ PART B")
    def acc(key):
        v = results.get(key, {}).get("accuracy")
        return f"{v:.4f}" if v is not None else "skipped"
    print(f"Reference accuracy (full cleaned text)          : {acc('cleaned title+body (the real model input)')}")
    print(f"Function words only (curated list, no topic)    : {acc('function words only (curated, 199 words)')}")
    print(f"sklearn stop-word list (includes content words) : {acc('sklearn stop-word list (INCLUDES content words)')}")
    print(f"Contraction fragments only (don / t / s ...)    : {acc('contraction fragments only (don/t/s/ll ...)')}")
    print(f"Formatting numbers only (mixed bag, no words)   : {acc('formatting numbers only (length, capitals, quote chars, digits ...)')}")
    print(f"Capitalised names/places only (topic proxy)     : {acc('capitalised names/places only')}")
    print(f"First 80 characters of the body only            : {acc('first 80 chars of body')}")
    print("""
 * Function-word or formatting accuracy far above 50% means the two classes are written
   differently (register / source house-style), independent of what they are about.
   That is a STYLE difference between these sources; it is not evidence of truth or lies.
 * Name/place accuracy far above 50% means the classes cover different people and
   events (topic), which is partly a property of when and where each source was scraped.
 * The first 80 characters should not be enough to judge an article. If they are, look at
   the strongest terms printed above: weekday/month words, attribution verbs ('said') or
   web/social words are signs of source-specific conventions that survived cleaning.
 * None of these probes means the model detects LIES. It detects the style/topic mix of
   these specific sources. Say this clearly in your report and viva.
 * If you find a clear leftover signature, add it to the patterns in data_utils.py NOW
   (before train_models.py), then re-run this script. The test set has not been used.""")
    return results


# ==========================================================================
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="tiny sample, for a quick code check")
    args = ap.parse_args()
    configure_console()

    t0 = time.time()
    print("Preparing data (cleaning + de-duplication) ...")
    prepared, steps = load_prepared_data(smoke=args.smoke)
    print(f"Prepared dataset: {len(prepared):,} articles "
          f"({(prepared['label'] == 'Real').sum():,} Real, {(prepared['label'] == 'Fake').sum():,} Fake)")
    train_df, test_df = split_train_test(prepared)

    report = {"smoke_mode": args.smoke, "cleaning_level": CLEANING_LEVEL,
              "source_files": dataset_file_info(),
              "cleaning_log": steps,
              "part_a_train_test_overlap": part_a(train_df, test_df),
              "part_b_probes": part_b(train_df)}

    out = DATA_DIR / ("diagnostics_report_smoke.json" if args.smoke else "diagnostics_report.json")
    out.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(f"\nSaved {out}\nTotal time: {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
