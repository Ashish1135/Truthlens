"""
training/evaluate_generalization.py
-----------------------------------
Phase 3C: how well does the SELECTED model cope when the test data differs from
the training data? Run it AFTER train_models.py. Results are kept in their own
file (models/generalization_results.json) and never mix with the primary test.

    python training/evaluate_generalization.py

Experiment 1  TIME-AWARE: train on older articles, test on newer ones
              ("train on the past, predict the future").
Experiment 2  SECTION-HELD-OUT (a source/topic-shift proxy): every article of one
              ISOT 'subject' (e.g. 'worldnews' or 'left-news') is removed from
              training and used as test data. The model has never seen that
              section's topics or house style.

Near-duplicate groups (data_utils.dup_group) are respected: any test article whose group also
appears in the training part of an experiment is dropped from that experiment's test set (the
count is printed and saved), so a re-worded copy cannot make a shifted split look easier.

Each experiment re-trains the selected model configuration from scratch, so
nothing here can influence the model that was already selected and saved.
'subject' and 'date' are used ONLY to build these splits, never as features.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_recall_fscore_support

from data_utils import (
    PROJECT_ROOT, configure_console, dataset_file_info, drop_group_overlap, group_split,
    load_prepared_data, parse_dates,
)
from model_defs import build_pipeline

MIN_GROUP = 200  # smallest train/test group we are willing to report on


def banner(title: str) -> None:
    print("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78)


def fit_and_score(name, params, train_df, test_df, smoke):
    t0 = time.time()
    pipe = build_pipeline(name, params, smoke)
    pipe.fit(train_df["clean_text"].to_numpy(), train_df["label"].to_numpy())
    pred = pipe.predict(test_df["clean_text"].to_numpy())
    y = test_df["label"].to_numpy()
    classes = sorted(set(train_df["label"]) | set(y))
    p, r, f, s = precision_recall_fscore_support(y, pred, labels=classes, zero_division=0)
    return {
        "n_train": int(len(train_df)), "n_test": int(len(test_df)),
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro")),
        "per_class": {c: {"precision": float(p[i]), "recall": float(r[i]),
                          "f1": float(f[i]), "support": int(s[i])} for i, c in enumerate(classes)},
        "confusion_matrix": {"labels": classes,
                             "matrix": confusion_matrix(y, pred, labels=classes).tolist(),
                             "note": "rows = true class, columns = predicted class"},
        "seconds": round(time.time() - t0, 1),
    }


def time_aware(prepared, name, params, smoke):
    banner("EXPERIMENT 1. TIME-AWARE SPLIT (train on older, test on newer)")
    dates = parse_dates(prepared["date"])
    ok = dates.notna()
    d = prepared[ok].assign(_date=dates[ok])
    print(f"Articles with a parsable date: {len(d):,} of {len(prepared):,}")
    for c in sorted(d["label"].unique()):
        sub = d[d["label"] == c]["_date"]
        print(f"  {c}: {sub.min().date()} -> {sub.max().date()}  ({len(sub):,} articles)")

    cutoff = d["_date"].quantile(0.8)
    train, test = d[d["_date"] < cutoff], d[d["_date"] >= cutoff]
    mode = "single global cutoff"
    counts_ok = all((test["label"] == c).sum() >= MIN_GROUP and (train["label"] == c).sum() >= MIN_GROUP
                    for c in d["label"].unique())
    if not counts_ok:  # one class does not extend to the later period: cut within each class
        mode = "per-class cutoff (fallback: one class has too few late articles)"
        tr_parts, te_parts = [], []
        for c, sub in d.groupby("label"):
            cut = sub["_date"].quantile(0.8)
            tr_parts.append(sub[sub["_date"] < cut])
            te_parts.append(sub[sub["_date"] >= cut])
        train, test = pd.concat(tr_parts), pd.concat(te_parts)
    test, n_dropped = drop_group_overlap(train, test)
    print(f"\nDropped {n_dropped:,} test articles that share a near-duplicate group with training")
    print(f"Split mode: {mode}")
    for c in sorted(d["label"].unique()):
        tr_c, te_c = train[train["label"] == c]["_date"], test[test["label"] == c]["_date"]
        print(f"  {c}: train {len(tr_c):,} ({tr_c.min().date()} -> {tr_c.max().date()}) | "
              f"test {len(te_c):,} ({te_c.min().date()} -> {te_c.max().date()})")
    res = fit_and_score(name, params, train, test, smoke)
    res["split_mode"] = mode
    res["test_articles_dropped_for_group_overlap"] = n_dropped
    res["cutoff_date"] = str(cutoff.date())
    print_result(res)
    return res


def section_held_out(prepared, name, params, smoke):
    banner("EXPERIMENT 2. SECTION-HELD-OUT (a never-seen subject becomes the test set)")
    groups = (prepared.groupby(["label", "subject"]).size().rename("n").reset_index())
    print("Sections available (label / subject / articles):")
    print(groups.to_string(index=False))
    rest_tr_all, rest_te_all = group_split(prepared, n_splits=5)
    results = {}
    for _, g in groups.iterrows():
        label, subject, n = g["label"], g["subject"], int(g["n"])
        if n < MIN_GROUP:
            continue
        other = "Fake" if label == "Real" else "Real"
        held = prepared[(prepared["label"] == label) & (prepared["subject"] == subject)]
        train = rest_tr_all[~((rest_tr_all["label"] == label) & (rest_tr_all["subject"] == subject))]
        test = pd.concat([held, rest_te_all[rest_te_all["label"] == other]])
        test, n_dropped = drop_group_overlap(train, test)
        key = f"hold out {label} / {subject}"
        print(f"\n>>> {key}: {n:,} held-out articles; trained on {len(train):,}")
        res = fit_and_score(name, params, train, test, smoke)
        res["held_out_class"], res["held_out_subject"] = label, subject
        res["test_articles_dropped_for_group_overlap"] = n_dropped
        res["held_out_class_recall"] = res["per_class"][label]["recall"]
        res["other_class_recall"] = res["per_class"][other]["recall"]
        print(f"    recall on the held-out section ('{label}' correctly recognised): "
              f"{res['held_out_class_recall']:.4f}")
        print(f"    recall on the other class ('{other}', ordinary test articles): "
              f"{res['other_class_recall']:.4f}")
        results[key] = res
    return results


def print_result(res):
    print(f"\n  train {res['n_train']:,} | test {res['n_test']:,} | accuracy {res['accuracy']:.4f} "
          f"| macro-F1 {res['macro_f1']:.4f}")
    for c, m in res["per_class"].items():
        print(f"    {c}: precision {m['precision']:.4f}  recall {m['recall']:.4f}  "
              f"f1 {m['f1']:.4f}  support {m['support']:,}")
    print(f"    confusion matrix {res['confusion_matrix']['labels']} (rows=true):")
    print("   ", np.array(res["confusion_matrix"]["matrix"]).tolist())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    configure_console()
    out_dir = PROJECT_ROOT / ("models_smoke" if args.smoke else "models")
    sel_path = out_dir / "model_selection.json"
    if not sel_path.exists() or not (out_dir / "evaluation_results.json").exists():
        raise SystemExit("model_selection.json / evaluation_results.json not found in "
                         f"{out_dir}. Run train_models.py to completion first: the model must "
                         "be selected and evaluated BEFORE these extra experiments are run, "
                         "and nothing here may be used to re-select it.")
    sel = json.loads(sel_path.read_text(encoding="utf-8"))
    name, params = sel["selected_model"], sel["best_params"]
    print(f"Selected model from model_selection.json: {name} {params}")

    prepared, _ = load_prepared_data(smoke=args.smoke)
    report = {"selected_model": name, "params": params, "smoke_mode": args.smoke,
              "source_files": dataset_file_info(),
              "note": "Separate from the primary test set. Re-trains the selected configuration "
                      "on shifted splits; subject/date used only to build splits."}
    report["time_aware"] = time_aware(prepared, name, params, args.smoke)
    report["section_held_out"] = section_held_out(prepared, name, params, args.smoke)

    primary = None
    eval_path = out_dir / "evaluation_results.json"
    if eval_path.exists():
        primary = json.loads(eval_path.read_text(encoding="utf-8"))["test_evaluation"][name]["macro_f1"]
        report["primary_test_macro_f1_for_comparison"] = primary

    banner("SUMMARY: generalization vs the primary random test split")
    rows = [{"experiment": "primary random test split", "macro-F1": primary, "accuracy": None}]
    rows.append({"experiment": "time-aware (newer articles)", "macro-F1": report["time_aware"]["macro_f1"],
                 "accuracy": report["time_aware"]["accuracy"]})
    for k, r in report["section_held_out"].items():
        rows.append({"experiment": k, "macro-F1": r["macro_f1"], "accuracy": r["accuracy"],
                     "held-out recall": r["held_out_class_recall"]})
    print(pd.DataFrame(rows).round(4).to_string(index=False))
    print("""
How to read this:
 * A big drop versus the primary split means the model was relying on topics, events or
   source habits that exist only in its training sections / period.
 * 'held-out recall' is the share of the unseen section that the model labels correctly.
 * These numbers are the honest answer to "will it work on news from somewhere new?".
   Put them next to the primary result in your report; do not replace one with the other.""")

    out = out_dir / "generalization_results.json"
    out.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
