"""
training/inspect_dataset.py
---------------------------
Phase 2: inspect the ISOT dataset BEFORE training anything.

Run from the project root:
    python training/inspect_dataset.py

What it does
  1. Overview, class balance, missing/empty values
  2. Label-mapping sanity check (random samples to read yourself)
  3. Duplicates (exact, by text, across classes)
  4. 'subject' and 'date' columns (metadata leakage)
  5. Article length per class
  6. Source-pattern markers BEFORE vs AFTER cleaning
  7. Cleaning + de-duplication log
  8. Leakage probe: how well does a simple model do on raw vs cleaned text,
     on only the first 80 characters, and on 'subject' alone?
  9. Saves everything to data/inspection_report.json

IMPORTANT: the final 20% test set is split off first and is NOT used here.
The probe only uses the training portion (with its own inner split).
"""
from __future__ import annotations

import json
import re
import time

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from data_utils import (
    DATA_DIR, MIN_BODY_CHARS, NEAR_DUP_PREFIX, RANDOM_SEED, TEST_SIZE,
    fill_text_columns, load_isot, normalise, prepare_dataset, split_train_test,
)

CLASSES = ("Real", "Fake")
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)


def banner(title: str) -> None:
    print("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78)


# --------------------------------------------------------------------------
# Source-pattern markers: "what fraction of each class contains this pattern?"
# --------------------------------------------------------------------------
def rx(pattern: str, flags: int = re.I):
    compiled = re.compile(pattern, flags)
    return lambda s: compiled.search(s) is not None


MARKERS = {
    "'(Reuters)' dateline": rx(r"\(reuters\)"),
    "word 'reuters' anywhere": rx(r"reuters"),
    "'Reporting/Editing by' credit": rx(r"\b(Reporting|Editing|Writing) by\b", 0),
    "'21st Century Wire'": rx(r"21st\s*century\s*wire|21wire"),
    "'Featured image' / 'image via'": rx(r"featured image|image via|photo by"),
    "'Getty Images'": rx(r"getty images"),
    "pic.twitter.com link": rx(r"pic\.twitter\.com"),
    "URL (http / www)": rx(r"https?://|www\."),
    "@handle": rx(r"@\w+", 0),
    "contains '!'": lambda s: "!" in s,
    ">= 3 ALL-CAPS words": lambda s: len(re.findall(r"\b[A-Z]{4,}\b", s)) >= 3,
}


def marker_prevalence(texts: pd.Series, labels: pd.Series) -> dict:
    out = {}
    for name, fn in MARKERS.items():
        hit = texts.map(fn).astype(bool)
        out[name] = {c: round(100 * float(hit[labels == c].mean()), 1) for c in CLASSES}
    return out


# --------------------------------------------------------------------------
# Sections
# --------------------------------------------------------------------------
def section_overview(df: pd.DataFrame) -> dict:
    banner("1. OVERVIEW AND CLASS BALANCE")
    print(f"Rows: {len(df):,}   Columns: {list(df.columns)}")
    counts = df["label"].value_counts()
    pct = (100 * counts / len(df)).round(1)
    print(pd.DataFrame({"count": counts, "percent": pct}).to_string())
    ratio = counts.max() / counts.min()
    print(f"\nImbalance ratio (larger/smaller class): {ratio:.2f}")
    print("Label mapping used: True.csv -> Real, Fake.csv -> Fake (taken from the file name).")
    return {"rows": int(len(df)), "class_counts": {k: int(v) for k, v in counts.items()},
            "imbalance_ratio": round(float(ratio), 3)}


def section_missing(raw: pd.DataFrame) -> dict:
    banner("2. MISSING AND EMPTY VALUES")
    report = {}
    rows = []
    for col in ("title", "text", "subject", "date"):
        for c in CLASSES:
            part = raw[raw["label"] == c][col]
            nan = int(part.isna().sum())
            empty = int((part.fillna("").astype(str).str.strip() == "").sum())
            rows.append({"column": col, "class": c, "NaN": nan, "empty_or_blank": empty})
            report[f"{col}_{c}"] = {"nan": nan, "empty_or_blank": empty}
    print(pd.DataFrame(rows).to_string(index=False))
    print("\nNote: an empty 'text' with only a title is a formatting habit of some sources,")
    print("not real information. We drop such rows later (see section 7).")
    return report


def section_samples(df: pd.DataFrame) -> None:
    banner("3. LABEL-MAPPING SANITY CHECK (read these yourself!)")
    for c in CLASSES:
        print(f"\n--- 3 random '{c}' articles ---")
        sample = df[df["label"] == c].sample(3, random_state=RANDOM_SEED)
        for _, r in sample.iterrows():
            body = re.sub(r"\s+", " ", r["text"])[:170]
            print(f"  TITLE: {r['title'][:95]}\n  TEXT : {body}\n")
    print("Check: do the 'Real' samples look like wire-style reporting and the 'Fake' samples")
    print("like hyper-partisan / clickbait pieces? If they look swapped, STOP and tell me.")


def section_duplicates(df: pd.DataFrame) -> dict:
    banner("4. DUPLICATES (on the data as loaded)")
    key = (df["title"] + " " + df["text"]).map(normalise)
    exact = int(key.duplicated().sum())
    by_text = int(df["text"].map(normalise).duplicated().sum())
    by_title = int(df["title"].map(normalise).duplicated().sum())
    labels_per_key = df.assign(k=key).groupby("k")["label"].nunique()
    cross = int((labels_per_key > 1).sum())
    print(f"Exact duplicate rows (title+text) : {exact:,}")
    print(f"Duplicate 'text' only             : {by_text:,}")
    print(f"Duplicate 'title' only            : {by_title:,}  (titles can repeat legitimately)")
    print(f"Articles appearing under BOTH labels: {cross:,}")
    print("\nWhy it matters: if the same article lands in train AND test, the model is graded on")
    print("something it already memorised. We remove duplicates BEFORE splitting.")
    return {"exact_duplicate_rows": exact, "duplicate_text": by_text,
            "duplicate_title": by_title, "articles_in_both_classes": cross}


def _parse_dates(series: pd.Series) -> pd.Series:
    cleaned = series.str.strip()
    try:
        return pd.to_datetime(cleaned, errors="coerce", format="mixed")
    except (TypeError, ValueError):  # older pandas without format="mixed"
        return pd.to_datetime(cleaned, errors="coerce")


def section_metadata(df: pd.DataFrame) -> dict:
    banner("5. METADATA COLUMNS: 'subject' AND 'date'")
    ct = pd.crosstab(df["subject"], df["label"])
    print("subject x label (row counts):")
    print(ct.to_string())
    exclusive = [s for s, row in ct.iterrows() if (row > 0).sum() == 1]
    print(f"\nSubjects that occur in ONLY ONE class: {exclusive}")
    print("-> 'subject' alone can reveal the label. It is NOT article content, so we never")
    print("   use it as a feature (the leakage probe below measures how bad it would be).")

    dates = _parse_dates(df["date"])
    unparsable = df.assign(bad=dates.isna()).groupby("label")["bad"].sum()
    print("\nDates that could not be parsed, per class:")
    print(unparsable.to_string())
    for c in CLASSES:
        d = dates[df["label"] == c].dropna()
        if len(d):
            print(f"  {c}: {d.min().date()} -> {d.max().date()}")
    print("-> Real and Fake cover different time spans and date formats, so 'date' is also")
    print("   dropped. (A model must not learn 'older = fake'.)")
    return {"subject_by_label": {s: {c: int(ct.loc[s, c]) if c in ct.columns else 0 for c in CLASSES}
                                 for s in ct.index},
            "subjects_in_only_one_class": exclusive,
            "unparsable_dates": {k: int(v) for k, v in unparsable.items()}}


def section_lengths(df: pd.DataFrame) -> dict:
    banner("6. ARTICLE LENGTH (words) PER CLASS")
    words = df["text"].str.split().str.len()
    desc = words.groupby(df["label"]).describe(percentiles=[0.05, 0.5, 0.95]).round(0)
    print(desc.to_string())
    print("\nA large length gap between classes is another shortcut a model can learn.")
    return {c: {"median_words": float(words[df["label"] == c].median()),
                "mean_words": round(float(words[df["label"] == c].mean()), 1)} for c in CLASSES}


# --------------------------------------------------------------------------
# Leakage probe
# --------------------------------------------------------------------------
def text_pipeline() -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(max_features=30000, min_df=3, sublinear_tf=True,
                                  stop_words="english", dtype=np.float32)),
        ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_SEED)),
    ])


def subject_pipeline() -> Pipeline:
    return Pipeline([
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_SEED)),
    ])


def top_features(pipe: Pipeline, k: int = 12) -> dict:
    names = np.array(pipe.named_steps["tfidf"].get_feature_names_out())
    clf = pipe.named_steps["clf"]
    order = np.argsort(clf.coef_[0])
    # coef > 0 pushes toward classes_[1], coef < 0 toward classes_[0] (read from the model)
    return {clf.classes_[0]: names[order[:k]].tolist(),
            clf.classes_[1]: names[order[::-1][:k]].tolist()}


def run_probe(name, X_tr, y_tr, X_va, y_va, pipe, with_features=True) -> dict:
    t0 = time.time()
    pipe.fit(X_tr, y_tr)
    pred = pipe.predict(X_va)
    rep = classification_report(y_va, pred, output_dict=True, zero_division=0)
    result = {
        "accuracy": round(float(accuracy_score(y_va, pred)), 4),
        "macro_f1": round(float(f1_score(y_va, pred, average="macro")), 4),
        "recall_real": round(float(rep["Real"]["recall"]), 4),
        "recall_fake": round(float(rep["Fake"]["recall"]), 4),
        "n_train": int(len(y_tr)), "n_val": int(len(y_va)),
        "seconds": round(time.time() - t0, 1),
    }
    if with_features:
        result["top_features"] = top_features(pipe)
    print(f"  [{name}] accuracy={result['accuracy']:.4f}  macro-F1={result['macro_f1']:.4f}  "
          f"({result['seconds']}s)")
    if with_features:
        for cls, feats in result["top_features"].items():
            print(f"      top '{cls}' words: {', '.join(feats)}")
    return result


def section_probe(train_df: pd.DataFrame) -> dict:
    banner("8. LEAKAGE PROBE (diagnostic only - NOT the final model evaluation)")
    print("A simple Logistic Regression + TF-IDF is trained on 80% of the TRAINING portion and")
    print("scored on the other 20% of it. The locked test set is never touched.")
    print("Same rows, same split for every variant, so the comparison is fair.\n")

    inner_tr, inner_va = train_test_split(
        train_df, test_size=0.2, random_state=RANDOM_SEED, stratify=train_df["label"])
    y_tr, y_va = inner_tr["label"], inner_va["label"]

    variants = {
        "RAW full text": ("raw_text", inner_tr["raw_text"], inner_va["raw_text"]),
        "CLEANED full text": ("clean_text", inner_tr["clean_text"], inner_va["clean_text"]),
        "RAW first 80 chars of body": ("head", inner_tr["text"].str[:80], inner_va["text"].str[:80]),
        "CLEANED first 80 chars of body": ("head", inner_tr["clean_body"].str[:80],
                                           inner_va["clean_body"].str[:80]),
    }
    results = {}
    for name, (_, X_tr, X_va) in variants.items():
        results[name] = run_probe(name, X_tr, y_tr, X_va, y_va, text_pipeline())

    results["'subject' column only"] = run_probe(
        "'subject' column only", inner_tr[["subject"]], y_tr, inner_va[["subject"]], y_va,
        subject_pipeline(), with_features=False)
    return results


def print_probe_summary(results: dict) -> None:
    banner("9. LEAKAGE COMPARISON: BEFORE vs AFTER CLEANING")
    table = pd.DataFrame(results).T[["accuracy", "macro_f1", "recall_real", "recall_fake"]]
    print(table.to_string())
    raw, clean = results["RAW full text"], results["CLEANED full text"]
    print(f"\nFull text  : accuracy change after cleaning = "
          f"{100 * (clean['accuracy'] - raw['accuracy']):+.2f} percentage points")
    rh, ch = results["RAW first 80 chars of body"], results["CLEANED first 80 chars of body"]
    print(f"First 80ch : accuracy change after cleaning = "
          f"{100 * (ch['accuracy'] - rh['accuracy']):+.2f} percentage points")
    print("\nHow to read this:")
    print(" * 'first 80 chars' should NOT be enough to judge an article. If it scores very high,")
    print("   the opening characters contain a source signature (e.g. 'WASHINGTON (Reuters) -').")
    print(" * A big drop from RAW to CLEANED = the model was relying on dataset-specific patterns.")
    print(" * A small drop = the shortcuts were not the main driver, BUT a high score can still")
    print("   come from other dataset-specific writing styles that cleaning cannot remove.")
    print(" * 'subject only' being high = metadata leakage; that is why subject is excluded.")
    print(" * Whatever remains is still 'style of these specific sources', not 'truth'.")


# --------------------------------------------------------------------------
def main() -> None:
    t0 = time.time()
    raw = load_isot(fill=False)
    report: dict = {"settings": {"random_seed": RANDOM_SEED, "test_size": TEST_SIZE,
                                 "min_body_chars": MIN_BODY_CHARS,
                                 "near_dup_prefix_chars": NEAR_DUP_PREFIX}}
    report["missing_values"] = section_missing(raw)
    df = fill_text_columns(raw)

    report["overview"] = section_overview(df)
    section_samples(df)
    report["duplicates"] = section_duplicates(df)
    report["metadata"] = section_metadata(df)
    report["lengths"] = section_lengths(df)

    # ---- source-pattern markers before/after (on the SAME prepared rows) ----
    prepared, steps = prepare_dataset(df)

    banner("7. SOURCE-PATTERN MARKERS AND CLEANING LOG")
    loaded_markers = marker_prevalence((df["title"] + " " + df["text"]), df["label"])
    print("(a) % of each class containing the pattern, ORIGINAL data as loaded:")
    print(pd.DataFrame({n: {f"{c} %": v[c] for c in CLASSES} for n, v in loaded_markers.items()}).T.to_string())

    print("\n(b) Cleaning / de-duplication log:")
    print(pd.DataFrame(steps).to_string(index=False))
    print(f"\nFinal usable dataset: {len(prepared):,} rows "
          f"({(prepared['label'] == 'Real').sum():,} Real, {(prepared['label'] == 'Fake').sum():,} Fake)")

    before = marker_prevalence(prepared["raw_text"], prepared["label"])
    after = marker_prevalence(prepared["clean_text"], prepared["label"])
    print("\n(c) Same prepared rows, BEFORE vs AFTER text cleaning (% of class containing pattern):")
    cmp_table = pd.DataFrame({
        n: {"Real raw": before[n]["Real"], "Fake raw": before[n]["Fake"],
            "Real clean": after[n]["Real"], "Fake clean": after[n]["Fake"]}
        for n in MARKERS}).T
    print(cmp_table.to_string())
    print("\nPatterns still showing a big Real/Fake gap after cleaning ('!', ALL-CAPS, '@handle')")
    print("are WRITING-STYLE differences. We keep them: they are genuine style signals, but we")
    print("will state in the report that they are dataset-specific.")

    report["cleaning_log"] = steps
    report["markers_loaded"] = loaded_markers
    report["markers_before_cleaning"] = before
    report["markers_after_cleaning"] = after

    # ---- lock away the test set, probe on training portion only ----
    train_df, test_df = split_train_test(prepared)
    print(f"\nTest set locked away: {len(test_df):,} rows (not used in this script). "
          f"Probing on the {len(train_df):,}-row training portion only.")
    report["split"] = {"train_rows": int(len(train_df)), "test_rows": int(len(test_df))}

    probe = section_probe(train_df)
    print_probe_summary(probe)
    report["leakage_probe"] = probe

    out = DATA_DIR / "inspection_report.json"
    out.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(f"\nSaved full report to {out}")
    print(f"Total time: {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
