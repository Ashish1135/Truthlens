"""
training/audit_data_quality.py
------------------------------
Four measured audits that decide HOW the training data is prepared. Run it after
check_setup.py and before train_models.py:

    python -X utf8 training\\audit_data_quality.py                (several minutes)
    python -X utf8 training\\audit_data_quality.py --only F,D     (some sections)
    python -X utf8 training\\audit_data_quality.py --skip-cv      (skips section T)
    python -X utf8 training\\audit_data_quality.py --smoke        (tiny code check only)

  F  FORMATTING LEAKAGE. Why do formatting numbers (capitals, lengths, quote marks ...) predict the
     label? Label-shuffle control, title-vs-body split, per-column thresholds, real examples.
  D  NEAR-DUPLICATE REVIEW. Are the grouped near-duplicates really the same story? Word 5-gram
     overlap for each pair, a CSV for you to read, and the same check for "same opening" pairs.
  S  SHORT ARTICLES. Who are the excluded short-body articles, how sensitive is the class balance to
     the length threshold, and what happens to a model trained with and without them?
  T  TEXT-ONLY MODEL VARIANTS. Title+body (deployed), body only, title only, and a case-sensitive
     variant (diagnostic only), compared by group-aware cross-validation on the training portion.

Rules: only the TRAINING portion of the locked 80/20 split is used for any model or probe. The test
set is not scored here. Nothing in this file selects the final model. Every number is measured on
your data; nothing is hard-coded. The original ISOT csv files are only read. Outputs are NEW files in
data\\: data_quality_audit.json and duplicate_review_sample.csv.
"""
from __future__ import annotations

import argparse
import json
import re
import time
import traceback
import warnings
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from data_utils import (
    CLEANING_LEVEL, DATA_DIR, MIN_BODY_CHARS, RANDOM_SEED, combine_title_body, configure_console,
    dataset_file_info, group_split, load_prepared_data, normalise, split_train_test,
)
from model_defs import TFIDF_PARAMS
from style_features import FORMAT_COLUMNS, FORMAT_GROUPS, formatting_frame

warnings.filterwarnings("ignore", message="This pattern is interpreted as a regular expression")
pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 40)
pd.set_option("display.max_colwidth", 80)


def banner(title: str) -> None:
    print("\n" + "=" * 100 + f"\n{title}\n" + "=" * 100)


def short(s, n=100) -> str:
    s = re.sub(r"\s+", " ", str(s))
    return s if len(s) <= n else s[: n - 3] + "..."


def acc_f1(y_true, y_pred) -> dict:
    return {"accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
            "macro_f1": round(float(f1_score(y_true, y_pred, average="macro")), 4)}


def hgb(Ftr, Fva, ytr, yva, max_iter=100) -> dict:
    m = HistGradientBoostingClassifier(max_iter=max_iter, random_state=RANDOM_SEED).fit(Ftr, ytr)
    return acc_f1(yva, m.predict(Fva))


def lr_pipe(vec) -> Pipeline:
    return Pipeline([("tfidf", vec), ("clf", LogisticRegression(
        solver="liblinear", C=5.0, max_iter=1000, random_state=RANDOM_SEED))])


# ==========================================================================
# F  formatting leakage
# ==========================================================================
def section_f(train_df: pd.DataFrame) -> dict:
    banner("F. FORMATTING LEAKAGE: WHY DO FORMATTING NUMBERS PREDICT THE LABEL?")
    print("These probes are DIAGNOSTICS. The deployed model never sees these numbers: it is a TF-IDF model\n"
          "on lowercased words (see train_models.py 'input audit').\n")
    tr, va = group_split(train_df, 5)
    ytr, yva = tr["label"].to_numpy(), va["label"].to_numpy()
    Ftr = formatting_frame(tr["clean_title"], tr["clean_body"])
    Fva = formatting_frame(va["clean_title"], va["clean_body"])
    out: dict = {}

    base = float(pd.Series(yva).value_counts(normalize=True).max())
    full = hgb(Ftr, Fva, ytr, yva)
    print(f"Majority-class baseline: {base:.4f}")
    print(f"All {len(FORMAT_COLUMNS)} formatting numbers (HistGradientBoosting): {full}")

    # --- control 1: shuffled labels. If features or row order leaked the label, this would stay high.
    ctrl = []
    for k in range(3):
        y_shuf = np.random.RandomState(RANDOM_SEED + k).permutation(ytr)
        ctrl.append(hgb(Ftr, Fva, y_shuf, yva)["accuracy"])
    print(f"CONTROL, labels shuffled in training (3 runs): accuracy {ctrl}  (expect about 0.5)")
    out["all_formatting"], out["baseline"], out["label_shuffle_control_accuracy"] = full, round(base, 4), ctrl

    # --- title vs body
    title_cols = [c for c in FORMAT_COLUMNS if c.startswith("title_")]
    body_cols = [c for c in FORMAT_COLUMNS if c not in title_cols]
    cap = FORMAT_GROUPS["capitalisation"]
    cap_title = [c for c in cap if c.startswith("title_")]
    cap_body = [c for c in cap if not c.startswith("title_")]
    probes = {
        "TITLE formatting only": title_cols,
        "BODY formatting only": body_cols,
        "capitalisation: TITLE columns": cap_title,
        "capitalisation: BODY columns": cap_body,
        "everything EXCEPT title columns": body_cols,
        "everything EXCEPT capitalisation": [c for c in FORMAT_COLUMNS if c not in cap],
        "length group only": FORMAT_GROUPS["length"],
    }
    rows = []
    for name, cols in probes.items():
        r = hgb(Ftr[cols], Fva[cols], ytr, yva)
        rows.append({"probe": name, "columns": ", ".join(cols)[:70], **r})
    print("\nWhere does the signal live?")
    print(pd.DataFrame(rows).to_string(index=False))
    out["probes"] = rows

    # --- one column at a time: threshold, AUC, class medians
    classes = sorted(set(ytr))
    pos = classes[-1]
    col_rows = []
    for c in FORMAT_COLUMNS:
        st = DecisionTreeClassifier(max_depth=1, random_state=RANDOM_SEED).fit(Ftr[[c]], ytr)
        a = float(accuracy_score(yva, st.predict(Fva[[c]])))
        try:
            auc = float(roc_auc_score(yva == pos, Fva[c]))
            auc = max(auc, 1 - auc)
        except ValueError:
            auc = float("nan")
        thr = float(st.tree_.threshold[0]) if st.tree_.node_count > 1 else float("nan")
        row = {"column": c, "one-threshold accuracy": round(a, 4), "AUC": round(auc, 4),
               "threshold": round(thr, 4)}
        for cl in classes:
            row[f"median {cl}"] = round(float(Ftr.loc[ytr == cl, c].median()), 4)
        col_rows.append(row)
    cdf = pd.DataFrame(col_rows).sort_values("AUC", ascending=False)
    print("\nEvery formatting column on its own (training portion, best first):")
    print(cdf.head(14).to_string(index=False))
    out["columns"] = col_rows

    # --- what do the titles and the capitalised words look like?
    rng = np.random.RandomState(RANDOM_SEED)
    print("\nRaw titles (6 random per class) with the share of capitalised words:")
    for cl in classes:
        sub = tr[tr["label"] == cl]
        pick = sub.iloc[rng.choice(len(sub), size=min(6, len(sub)), replace=False)]
        print(f"  [{cl}]")
        for _, r in pick.iterrows():
            ratio = float(formatting_frame(pd.Series([r["clean_title"]]), pd.Series([r["clean_body"]]))
                          ["title_cap_word_ratio"].iloc[0])
            print(f"    cap-word share {ratio:4.2f}  {short(r['title'], 95)!r}")
    tc = {}
    for cl in classes:
        mask = ytr == cl
        tc[cl] = {
            "share_titles_80pct_words_capitalised": round(float((Ftr.loc[mask, "title_cap_word_ratio"] >= 0.8).mean()) * 100, 2),
            "median_title_pct_upper_letters": round(float(Ftr.loc[mask, "title_pct_upper"].median()), 4),
            "median_body_pct_upper_letters": round(float(Ftr.loc[mask, "pct_upper_letters"].median()), 4),
            "median_allcaps_words_per_100_words": round(100 * float(Ftr.loc[mask, "allcaps_word_ratio"].median()), 3),
        }
    print("\nCapitalisation summary per class:")
    print(pd.DataFrame(tc).T.to_string())
    out["capitalisation_summary"] = tc
    for cl in classes:
        sub = tr[tr["label"] == cl].sample(n=min(3000, int((tr["label"] == cl).sum())), random_state=RANDOM_SEED)
        cnt = Counter(w for t in sub["clean_body"] for w in re.findall(r"\b[A-Z]{3,}\b", t))
        print(f"  most common ALL-CAPS words in {cl} bodies: {cnt.most_common(10)}")
    print("""
How to read F
 * Label-shuffle control near 0.5 => the features themselves do not contain the label (no leakage
   through row order, index or the label column). A high formatting score is therefore a REAL
   difference between how the two groups of articles are typed, not a coding mistake.
 * 'TITLE' vs 'BODY' rows show whether the difference is headline style or body style.
 * Title Case / ALL-CAPS headlines versus sentence-case headlines are house styles of publishers.
   They identify the SOURCE; they say nothing about whether an article is true.
 * The deployed model lowercases everything and ignores punctuation and length, so it cannot use
   these numbers. It can still learn source habits through WORD choice (see train_models input audit).""")
    return out


# ==========================================================================
# D  near-duplicate review
# ==========================================================================
def shingles(text: str, k: int = 5) -> set:
    w = normalise(text).split()
    if len(w) < k:
        return {tuple(w)} if w else set()
    return {tuple(w[i:i + k]) for i in range(len(w) - k + 1)}


def jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / max(1, len(a | b))


def pair_table(df: pd.DataFrame, groups: dict, cap: int = 6000) -> pd.DataFrame:
    """Compare every member of each multi-article group with the group's first member."""
    rng = np.random.RandomState(RANDOM_SEED)
    pairs = [(idx[0], j) for idx in groups.values() if len(idx) > 1 for j in idx[1:]]
    if len(pairs) > cap:
        pairs = [pairs[i] for i in rng.choice(len(pairs), size=cap, replace=False)]
    cache: dict = {}

    def sh(i):
        if i not in cache:
            cache[i] = shingles(df.at[i, "clean_body"])
        return cache[i]

    rows = []
    for a, b in pairs:
        la, lb = len(df.at[a, "clean_body"]), len(df.at[b, "clean_body"])
        rows.append({
            "a": a, "b": b, "jaccard": jaccard(sh(a), sh(b)),
            "word_overlap": jaccard(set(normalise(df.at[a, "clean_body"]).split()),
                                    set(normalise(df.at[b, "clean_body"]).split())),
            "length_ratio": min(la, lb) / max(1, max(la, lb)),
            "same_title": normalise(df.at[a, "clean_title"]) == normalise(df.at[b, "clean_title"]),
            "label_a": df.at[a, "label"], "label_b": df.at[b, "label"],
            "subject_a": df.at[a, "subject"], "subject_b": df.at[b, "subject"],
        })
    return pd.DataFrame(rows)


BINS = [(0.9, 1.01, "0.90+ (near-identical text)"), (0.7, 0.9, "0.70-0.90"),
        (0.5, 0.7, "0.50-0.70"), (0.2, 0.5, "0.20-0.50"), (0.0, 0.2, "below 0.20 (little shared wording)")]


def bin_summary(pt: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for lo, hi, name in BINS:
        m = (pt["jaccard"] >= lo) & (pt["jaccard"] < hi)
        rows.append({"word-5-gram overlap with kept twin": name, "pairs": int(m.sum()),
                     "% of pairs": round(100 * float(m.mean()), 1) if len(pt) else 0.0,
                     "same title %": round(100 * float(pt.loc[m, "same_title"].mean()), 1) if m.any() else 0.0,
                     "labels differ %": round(100 * float((pt.loc[m, "label_a"] != pt.loc[m, "label_b"]).mean()), 1) if m.any() else 0.0})
    return pd.DataFrame(rows)


def section_d(prepared: pd.DataFrame, steps: list, smoke: bool) -> dict:
    banner("D. NEAR-DUPLICATE REVIEW: ARE THE GROUPED ARTICLES REALLY THE SAME STORY?")
    out: dict = {}
    info = [s for s in steps if "near-duplicate groups" in s["step"]]
    if info:
        i = info[0]
        print(f"Groups (cosine >= 0.90, kept, never split across train/test): "
              f"{i['groups_with_2plus_articles']:,} groups containing {i['articles_in_such_groups']:,} articles; "
              f"largest group {i['largest_group']}; groups spanning BOTH labels: {i['groups_spanning_both_labels']}")
        out["groups"] = i
    df = prepared.reset_index(drop=True)
    groups = {g: idx for g, idx in df.groupby("dup_group").indices.items() if len(idx) > 1}
    pt = pair_table(df, groups)
    print(f"\nPairs examined (each member vs the first article of its group): {len(pt):,}")
    if len(pt):
        tab = bin_summary(pt)
        print(tab.to_string(index=False))
        out["fuzzy_group_pairs"] = tab.to_dict(orient="records")
        for lab in sorted(df["label"].unique()):
            m = pt["label_b"] == lab
            if m.any():
                print(f"   class {lab}: median 5-gram overlap {pt.loc[m, 'jaccard'].median():.2f}, "
                  f"median vocabulary overlap {pt.loc[m, 'word_overlap'].median():.2f} over {int(m.sum()):,} pairs")
        cross = pt[pt["label_a"] != pt["label_b"]]
        print(f"   pairs whose two articles carry DIFFERENT labels: {len(cross):,}")
        if len(cross):
            for _, r in cross.head(3).iterrows():
                print(f"     {r['label_a']}: {short(df.at[r['a'], 'title'], 60)!r}  <->  "
                      f"{r['label_b']}: {short(df.at[r['b'], 'title'], 60)!r}  (overlap {r['jaccard']:.2f})")
        # review file: up to 12 pairs per overlap bin
        samp = []
        for lo, hi, name in BINS:
            part = pt[(pt["jaccard"] >= lo) & (pt["jaccard"] < hi)]
            if len(part):
                samp.append(part.sample(n=min(12, len(part)), random_state=RANDOM_SEED).assign(bin=name))
        if samp:
            s = pd.concat(samp)
            review = pd.DataFrame({
                "bin": s["bin"].to_numpy(), "word_5gram_overlap": s["jaccard"].round(3).to_numpy(),
                "vocabulary_overlap": s["word_overlap"].round(3).to_numpy(),
                "label_a": s["label_a"].to_numpy(), "label_b": s["label_b"].to_numpy(),
                "title_a": [df.at[i, "title"] for i in s["a"]], "title_b": [df.at[i, "title"] for i in s["b"]],
                "start_a": [short(df.at[i, "clean_body"][:300], 300) for i in s["a"]],
                "start_b": [short(df.at[i, "clean_body"][:300], 300) for i in s["b"]],
                "end_a": [short(df.at[i, "clean_body"][-160:], 160) for i in s["a"]],
                "end_b": [short(df.at[i, "clean_body"][-160:], 160) for i in s["b"]],
                "YOUR_VERDICT (same story / different story)": "",
            })
            path = DATA_DIR / ("duplicate_review_sample_smoke.csv" if smoke else "duplicate_review_sample.csv")
            review.to_csv(path, index=False, encoding="utf-8-sig")
            print(f"\nReview file for you to read (open in Excel): {path}")
            out["review_csv"] = str(path)

    # --- the old 'same opening' rule: how often does a shared opening mean a different article?
    print("\nSame-OPENING check (first 300 normalised characters): the rule that was REMOVED from the pipeline")
    df["_open"] = df["clean_body"].map(lambda s: normalise(s)[:300])
    og = {g: idx for g, idx in df.groupby("_open").indices.items() if len(idx) > 1}
    print(f"Articles that share an opening with another kept article: {sum(len(v) for v in og.values()):,} "
          f"in {len(og):,} groups")
    if og:
        pt2 = pair_table(df, og)
        tab2 = bin_summary(pt2)
        print(tab2.to_string(index=False))
        low = int((pt2["jaccard"] < 0.5).sum())
        print(f"   {low:,} of {len(pt2):,} pairs ({100 * low / max(1, len(pt2)):.1f}%) share an opening but have <50% "
              "overlap in 5-word phrases: removing them for sharing an opening would delete different articles.")
        out["same_opening_pairs"] = tab2.to_dict(orient="records")
    print("""
How to read D
 * 5-gram overlap is a harsh measure: ONE changed word breaks five phrases, so lightly edited copies of
   the same story can score 0.4-0.7. High overlap (>=0.7) means near-identical text. Middle values need
   your eyes: read the CSV. Vocabulary overlap is the more forgiving companion number.
 * Grouped articles stay on ONE side of the split whatever their overlap, so nothing leaks. Removal is
   only defensible where the text really is the same article; a shared opening or a similar vocabulary
   alone is not enough.
 * Open the CSV and fill the last column for ~20 rows. A mistake rate you can state is stronger
   evidence than any threshold I could pick.""")
    return out


# ==========================================================================
# S  short articles
# ==========================================================================
def section_s(prepared: pd.DataFrame, removed: pd.DataFrame, train_df: pd.DataFrame) -> dict:
    banner(f"S. SHORT ARTICLES (cleaned body shorter than {MIN_BODY_CHARS} characters)")
    out: dict = {}
    shorts = removed[removed["removed_by"] == "short body"].copy()
    if len(shorts) == 0:
        print("No articles were excluded for short bodies.")
        return {"n_short": 0}
    shorts["clean_text"] = [combine_title_body(t, b) for t, b in zip(shorts["clean_title"], shorts["clean_body"])]
    shorts["raw_len"] = shorts["text"].str.len()
    shorts["clean_len"] = shorts["clean_body"].str.len()

    desc = []
    for lab in sorted(shorts["label"].unique()):
        s = shorts[shorts["label"] == lab]
        desc.append({"class": lab, "articles": len(s),
                     "raw body empty": int((s["text"].str.strip() == "").sum()),
                     "empty AFTER cleaning": int((s["clean_len"] == 0).sum()),
                     "median raw chars": float(s["raw_len"].median()),
                     "median clean chars": float(s["clean_len"].median())})
    print("What the excluded articles look like:")
    print(pd.DataFrame(desc).to_string(index=False))
    print("\nBy 'subject' (class / subject / count):")
    print(shorts.groupby(["label", "subject"]).size().to_string())
    out["description"] = desc
    for lab in sorted(shorts["label"].unique()):
        s = shorts[shorts["label"] == lab]
        print(f"\n  examples [{lab}] (title | raw body start):")
        for _, r in s.sample(n=min(6, len(s)), random_state=RANDOM_SEED).iterrows():
            print(f"    {short(r['title'], 60)!r} | {short(r['text'], 70)!r}")

    # --- threshold sensitivity on ALL articles (kept + excluded)
    lens = pd.concat([prepared[["label", "clean_body"]].assign(n=prepared["clean_body"].str.len()),
                      shorts[["label", "clean_body"]].assign(n=shorts["clean_len"])])
    tot = lens["label"].value_counts()
    rows = []
    for thr in (1, 10, 25, 50, 100, 200, 300):
        row = {"threshold (chars)": thr}
        for lab in sorted(tot.index):
            k = int(((lens["label"] == lab) & (lens["n"] < thr)).sum())
            row[f"{lab} below"] = k
            row[f"{lab} %"] = round(100 * k / tot[lab], 2)
        rows.append(row)
    print("\nHow many articles each possible length threshold would exclude (before de-duplication of shorts):")
    print(pd.DataFrame(rows).to_string(index=False))
    out["threshold_sensitivity"] = rows

    # --- remove duplicates among the shorts themselves (same rule as the main data)
    shorts["_k"] = (shorts["title"] + " " + shorts["text"]).map(normalise)
    both = shorts.groupby("_k")["label"].transform("nunique") > 1
    n_both = int(both.sum())
    shorts = shorts[~both].drop_duplicates("_k")
    print(f"\nShort articles after the same exact-duplicate rule: {len(shorts):,} "
          f"({n_both} dropped for conflicting labels)")
    print(shorts["label"].value_counts().to_string())
    out["n_short_after_dedup"] = {k: int(v) for k, v in shorts["label"].value_counts().items()}

    # --- study: with vs without short articles (TRAINING portion + shorts only; test set untouched)
    if len(shorts) < 40 or shorts["label"].nunique() < 1:
        print("\nToo few short articles for the comparison - skipped.")
        return out
    inner_tr, inner_va = group_split(train_df, 5)
    strat = shorts["label"] if shorts["label"].value_counts().min() >= 2 else None
    s_tr, s_va = train_test_split(shorts, test_size=0.2, random_state=RANDOM_SEED, stratify=strat)
    print(f"\nStudy split: normal articles inner-train {len(inner_tr):,} / inner-validation {len(inner_va):,}; "
          f"short articles train {len(s_tr):,} / validation {len(s_va):,} "
          f"{s_va['label'].value_counts().to_dict()}")

    def fit(df):
        p = lr_pipe(TfidfVectorizer(**TFIDF_PARAMS))
        p.fit(df["clean_text"], df["label"])
        return p

    A = fit(inner_tr)
    B = fit(pd.concat([inner_tr[["clean_text", "label"]], s_tr[["clean_text", "label"]]],
                      ignore_index=True))
    pooled = pd.concat([inner_va[["clean_text", "label"]], s_va[["clean_text", "label"]]], ignore_index=True)

    def evaluate(model, df):
        pred = model.predict(df["clean_text"])
        res = {"n": int(len(df)), "accuracy": round(float(accuracy_score(df["label"], pred)), 4)}
        if df["label"].nunique() > 1:
            res["macro_f1"] = round(float(f1_score(df["label"], pred, average="macro")), 4)
        for lab in sorted(df["label"].unique()):
            res[f"recall {lab}"] = round(float(recall_score(df["label"] == lab, pred == lab)), 4)
        return res

    table = []
    for name, model in (("A: trained WITHOUT short articles", A), ("B: trained WITH short articles", B)):
        for subset, d in (("normal articles (inner-validation)", inner_va), ("short articles only", s_va),
                          ("both pooled", pooled)):
            table.append({"model": name, "evaluated on": subset, **evaluate(model, d)})
    tdf = pd.DataFrame(table)
    print("\nLogistic Regression (C=5, not tuned). Training portion only; the locked test set is not used:")
    print(tdf.to_string(index=False))
    out["with_vs_without_short_articles"] = table
    print(f"""
How to read S
 * 'short articles only' has almost no articles of one class, so macro-F1 is undefined there: its
   accuracy is the recall of the class that is present.
 * Compare the rows 'normal articles': do the short articles change performance on real articles?
 * A short article has little or no body. A model can only use its title. If many short articles
   are Fake and almost none are Real, 'no body' is a property of how those sites published, and
   scoring a model on them mostly measures that property.
 * Decision used in the pipeline: they are EXCLUDED from training and the locked test set, listed in
   data\\excluded_articles.csv with the reason, and this comparison is documented. To change it, edit
   MIN_BODY_CHARS in data_utils.py (one place) and re-run everything.""")
    return out


# ==========================================================================
# T  text-only variants
# ==========================================================================
def section_t(train_df: pd.DataFrame) -> dict:
    banner("T. TEXT-ONLY MODEL VARIANTS (group-aware 3-fold CV on the training portion)")
    print("Logistic Regression C=5, TF-IDF fitted inside every fold. None of these uses formatting numbers.\n")
    y = train_df["label"].to_numpy()
    groups = train_df["dup_group"].to_numpy()
    cs = StratifiedGroupKFold(3, shuffle=True, random_state=RANDOM_SEED)
    variants = {
        "title + body, lowercase  (the DEPLOYED input)": (train_df["clean_text"].to_numpy(), {}),
        "body only (no title)": (train_df["clean_body"].to_numpy(), {}),
        "title only": (train_df["clean_title"].to_numpy(), {}),
        "title + body, CASE-SENSITIVE (diagnostic only, not deployable)": (train_df["clean_text"].to_numpy(),
                                                                           {"lowercase": False}),
    }
    rows = []
    for name, (X, extra) in variants.items():
        t0 = time.time()
        f1s, accs = [], []
        for tri, tei in cs.split(X, y, groups):
            p = lr_pipe(TfidfVectorizer(**{**TFIDF_PARAMS, **extra}))
            p.fit(X[tri], y[tri])
            pred = p.predict(X[tei])
            f1s.append(f1_score(y[tei], pred, average="macro"))
            accs.append(accuracy_score(y[tei], pred))
        rows.append({"variant": name, "macro-F1 mean": round(float(np.mean(f1s)), 4),
                     "macro-F1 std": round(float(np.std(f1s)), 4), "accuracy mean": round(float(np.mean(accs)), 4),
                     "seconds": round(time.time() - t0)})
    print(pd.DataFrame(rows).to_string(index=False))
    print("""
How to read T
 * The first row is what the deployed model sees. Capitalisation, punctuation and length are not inputs.
 * If 'case-sensitive' is clearly higher, capitalisation carries extra source information that the
   deployed model deliberately does not use.
 * 'title only' / 'body only' show whether the headline or the article text carries the separation.
   All of these still measure resemblance to the ISOT sources, not factual truth.""")
    return {"variants": rows}


# ==========================================================================
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--only", default="")
    ap.add_argument("--skip-cv", action="store_true", help="skip section T")
    args = ap.parse_args()
    configure_console()
    only = {s.strip().upper() for s in args.only.split(",") if s.strip()} or {"F", "D", "S", "T"}
    if args.skip_cv:
        only.discard("T")
    t0 = time.time()
    print("Preparing data ...")
    prepared, steps, removed = load_prepared_data(smoke=args.smoke, audit=True)
    train_df, test_df = split_train_test(prepared)
    print(f"Prepared {len(prepared):,} articles; training portion {len(train_df):,} "
          f"(the locked test set of {len(test_df):,} is not used here)")
    report = {"smoke_mode": args.smoke, "cleaning_level": CLEANING_LEVEL, "min_body_chars": MIN_BODY_CHARS,
              "source_files": dataset_file_info(), "cleaning_log": steps}
    path = DATA_DIR / ("data_quality_audit_smoke.json" if args.smoke else "data_quality_audit.json")

    def run(key, fn, *a):
        if key not in only:
            return
        t1 = time.time()
        try:
            report[key] = fn(*a)
        except Exception as exc:  # noqa: BLE001 - keep earlier sections
            traceback.print_exc()
            report[key] = {"error": f"{type(exc).__name__}: {exc}"}
        print(f"   [{key} took {time.time() - t1:.0f}s]")
        path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")

    run("F", section_f, train_df)
    run("D", section_d, prepared, steps, args.smoke)
    run("S", section_s, prepared, removed, train_df)
    run("T", section_t, train_df)
    path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(f"\nSaved {path}\nTotal time: {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
