"""
training/train_models.py
------------------------
Phase 3B: train, compare, select and evaluate the four models.

Run from the project root:
    python training/train_models.py            # real run
    python training/train_models.py --smoke    # tiny code check, writes to models_smoke/

The script runs in a fixed order so the test set can never influence a decision:

  1. Prepare data with data_utils.py (same cleaning as everywhere) and split 80/20.
     The split is stratified AND group-aware: re-worded copies of one story stay together.
  2. 5-fold group-aware cross-validation ON THE TRAINING SET ONLY. In every fold the TF-IDF
     vectorizer is fitted on that fold's training part only. Each model's small
     hyper-parameter grid is compared by mean macro-F1.
  3. Fit each model's best configuration on the full training set; measure file
     size, memory when loaded, and prediction speed (deployment checks).
  4. Apply the selection rule and WRITE IT TO DISK (models/model_selection.json).
     ---- the test set has not been looked at up to here ----
  5. Evaluate all four models ONCE on the test set (report only, never selection).
  6. Save: best_model.pkl, tfidf_vectorizer.pkl, evaluation_results.json,
     confusion-matrix PNGs.

If you change settings after seeing test results, the test set is no longer clean.
"""
from __future__ import annotations

import argparse
import json
import pickle
import platform
import sys
import tempfile
import time
import tracemalloc
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")  # draw to files, no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix, f1_score, log_loss,
    precision_recall_fscore_support,
)
from sklearn.model_selection import StratifiedGroupKFold

from data_utils import (
    CLEANING_LEVEL, DATA_DIR, MIN_BODY_CHARS, PROJECT_ROOT, RANDOM_SEED, TEST_SIZE,
    configure_console, dataset_file_info, file_sha256, load_prepared_data, normalise,
    save_exclusion_audit, split_train_test,
)
from model_defs import TFIDF_PARAMS, build_pipeline, get_specs, make_vectorizer

# ---- selection rule constants (decided BEFORE seeing any result) ------------
TOLERANCE = 0.005          # models within 0.5 macro-F1 points of the best count as tied
MAX_LOAD_MEMORY_MB = 200   # peak Python memory while loading the model (Render free: 512 MB total)
MAX_LATENCY_MS = 500       # per-article prediction time (TF-IDF + model)

HERE = Path(__file__).resolve().parent


def banner(title: str) -> None:
    print("\n" + "=" * 78 + f"\n{title}\n" + "=" * 78)


def jsonable(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(f"Cannot serialise {type(o)}")


def write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=2, default=jsonable), encoding="utf-8")


# --------------------------------------------------------------------------
# Step 2: cross-validation on the training set
# --------------------------------------------------------------------------
def run_cross_validation(train_df, specs, n_folds):
    texts = train_df["clean_text"].to_numpy()
    y = train_df["label"].to_numpy()
    groups = train_df["dup_group"].to_numpy()   # near-duplicates never straddle two folds
    skf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=RANDOM_SEED)
    rec = {(s.name, i): {"macro_f1": [], "accuracy": [], "log_loss": [], "fit_seconds": []}
           for s in specs for i in range(len(s.grid))}

    for fold, (tr, va) in enumerate(skf.split(texts, y, groups), start=1):
        t0 = time.time()
        vec = make_vectorizer()                      # fitted on THIS fold's training part only
        Xtr = vec.fit_transform(texts[tr])
        Xva = vec.transform(texts[va])
        print(f"\nFold {fold}/{n_folds}: TF-IDF fitted on {len(tr):,} docs, "
              f"validating on {len(va):,} ({time.time() - t0:.0f}s)")
        for spec in specs:
            for i, params in enumerate(spec.grid):
                est = spec.factory(params)
                t1 = time.time()
                est.fit(Xtr, y[tr])
                fit_s = time.time() - t1
                pred = est.predict(Xva)
                r = rec[(spec.name, i)]
                r["macro_f1"].append(f1_score(y[va], pred, average="macro"))
                r["accuracy"].append(accuracy_score(y[va], pred))
                r["fit_seconds"].append(fit_s)
                if hasattr(est, "predict_proba"):
                    r["log_loss"].append(log_loss(y[va], est.predict_proba(Xva),
                                                  labels=list(est.classes_)))
                print(f"   {spec.name:<24} {str(params):<16} macro-F1={r['macro_f1'][-1]:.4f}  ({fit_s:.0f}s)")
    return rec


def summarise_cv(specs, rec, n_folds):
    ddof = 1 if n_folds > 1 else 0
    summary = {}
    for spec in specs:
        configs = []
        for i, params in enumerate(spec.grid):
            r = rec[(spec.name, i)]
            configs.append({
                "params": params,
                "macro_f1_mean": float(np.mean(r["macro_f1"])),
                "macro_f1_std": float(np.std(r["macro_f1"], ddof=ddof)),
                "accuracy_mean": float(np.mean(r["accuracy"])),
                "log_loss_mean": float(np.mean(r["log_loss"])) if r["log_loss"] else None,
                "fit_seconds_mean": float(np.mean(r["fit_seconds"])),
                "macro_f1_per_fold": [float(v) for v in r["macro_f1"]],
            })
        best_i = int(np.argmax([c["macro_f1_mean"] for c in configs]))  # first max wins ties
        summary[spec.name] = {"configs": configs, "best_index": best_i,
                              "best_params": configs[best_i]["params"],
                              "best": configs[best_i]}
    return summary


# --------------------------------------------------------------------------
# Step 3: deployment checks
# --------------------------------------------------------------------------
def measure_deployment(pipe, samples):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "model.pkl"
        joblib.dump(pipe, path, compress=3)
        file_mb = path.stat().st_size / 1e6
        raw_mb = len(pickle.dumps(pipe, protocol=pickle.HIGHEST_PROTOCOL)) / 1e6
        tracemalloc.start()
        loaded = joblib.load(path)
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
    has_proba = hasattr(loaded, "predict_proba")
    loaded.predict(samples[:1])                      # warm-up
    t0 = time.perf_counter()
    for s in samples:
        loaded.predict([s])
        if has_proba:
            loaded.predict_proba([s])
    latency_ms = (time.perf_counter() - t0) / len(samples) * 1000
    return {"file_size_mb_compressed": round(file_mb, 3),
            "pickle_size_mb_uncompressed": round(raw_mb, 3),
            "peak_load_memory_mb": round(peak / 1e6, 1),
            "latency_ms_per_article": round(latency_ms, 1),
            "supports_predict_proba": bool(has_proba)}


# --------------------------------------------------------------------------
# Step 4: the selection rule
# --------------------------------------------------------------------------
def select_model(cv_summary, deploy, n_folds):
    names = list(cv_summary)
    cv = {n: cv_summary[n]["best"]["macro_f1_mean"] for n in names}
    ll = {n: cv_summary[n]["best"]["log_loss_mean"] for n in names}
    notes, gate_ok = {}, {}
    for n in names:
        d = deploy[n]
        problems = []
        if d["peak_load_memory_mb"] > MAX_LOAD_MEMORY_MB:
            problems.append(f"load memory {d['peak_load_memory_mb']} MB > {MAX_LOAD_MEMORY_MB} MB")
        if d["latency_ms_per_article"] > MAX_LATENCY_MS:
            problems.append(f"latency {d['latency_ms_per_article']} ms > {MAX_LATENCY_MS} ms")
        gate_ok[n] = not problems
        if problems:
            notes[n] = "EXCLUDED by deployment gate: " + "; ".join(problems)

    eligible = [n for n in names if gate_ok[n]]
    fallback = False
    if not eligible:                                  # nothing passes: do not hide it
        eligible, fallback = names, True
    best_cv = max(cv[n] for n in eligible)
    tied = [n for n in eligible if cv[n] >= best_cv - TOLERANCE]
    for n in eligible:
        if n not in tied:
            notes[n] = (f"not selected: CV macro-F1 {cv[n]:.4f} is more than {TOLERANCE} "
                        f"below the best eligible ({best_cv:.4f})")
    # inside the near-tie: prefer a model that outputs probabilities (the app shows a
    # score), then the lower CV log-loss (better probabilities), then lower memory
    tied.sort(key=lambda n: (not deploy[n]["supports_predict_proba"],
                             ll[n] if ll[n] is not None else float("inf"),
                             deploy[n]["peak_load_memory_mb"]))
    chosen = tied[0]
    for rank, n in enumerate(tied):
        notes[n] = ("SELECTED" if rank == 0 else
                    f"within tolerance of the best but ranked #{rank + 1} on probability support / "
                    f"log-loss / memory")
    return {
        "rule": [
            f"1. Compare models by mean {n_folds}-fold CV macro-F1 (training set only).",
            f"2. Deployment gates: peak load memory <= {MAX_LOAD_MEMORY_MB} MB and "
            f"<= {MAX_LATENCY_MS} ms per article.",
            f"3. Among models passing the gates, keep those within {TOLERANCE} macro-F1 of the best.",
            "4. Among those, prefer a model that outputs class probabilities (the app shows a "
            "prediction score), then the lowest CV log-loss, then the smallest memory.",
        ],
        "gate_fallback_used": fallback,
        "chosen": chosen,
        "per_model": {n: {"cv_macro_f1": cv[n], "passes_gates": gate_ok[n], "outcome": notes[n]}
                      for n in names},
    }


# --------------------------------------------------------------------------
# Step 5: test-set evaluation
# --------------------------------------------------------------------------
def evaluate(pipe, texts, y, classes):
    pred = pipe.predict(texts)
    p, r, f, s = precision_recall_fscore_support(y, pred, labels=classes, zero_division=0)
    cm = confusion_matrix(y, pred, labels=classes)
    out = {
        "n_samples": int(len(y)),
        "accuracy": float(accuracy_score(y, pred)),
        "macro_precision": float(p.mean()), "macro_recall": float(r.mean()),
        "macro_f1": float(f1_score(y, pred, average="macro")),
        "weighted_f1": float(f1_score(y, pred, average="weighted")),
        "per_class": {c: {"precision": float(p[i]), "recall": float(r[i]),
                          "f1": float(f[i]), "support": int(s[i])} for i, c in enumerate(classes)},
        "confusion_matrix": {"labels": classes, "matrix": cm.tolist(),
                             "note": "rows = true class, columns = predicted class"},
        "classification_report": classification_report(y, pred, labels=classes,
                                                       output_dict=True, zero_division=0),
        "classification_report_text": classification_report(y, pred, labels=classes,
                                                            digits=4, zero_division=0),
    }
    if hasattr(pipe, "predict_proba"):
        out["log_loss"] = float(log_loss(y, pipe.predict_proba(texts), labels=list(pipe.classes_)))
    return out, cm


def save_confusion_png(cm, classes, title, path):
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.2))
    row_pct = cm / cm.sum(axis=1, keepdims=True)
    for ax, data, fmt, sub in ((axes[0], cm, "d", "Counts"),
                               (axes[1], row_pct, ".1%", "Row-normalised (per-class recall)")):
        ax.imshow(data, cmap="Purples", vmin=0)
        ax.set_xticks(range(len(classes)), classes)
        ax.set_yticks(range(len(classes)), classes)
        ax.set_xlabel("Predicted class")
        ax.set_ylabel("True class")
        ax.set_title(sub, fontsize=10)
        for i in range(len(classes)):
            for j in range(len(classes)):
                ax.text(j, i, format(data[i, j], fmt), ha="center", va="center",
                        color="white" if data[i, j] > data.max() / 2 else "black")
    fig.suptitle(title, fontweight="bold")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def top_features(pipe, k=20):
    vec, clf = pipe.named_steps["tfidf"], pipe.named_steps["clf"]
    names = np.array(vec.get_feature_names_out())
    if hasattr(clf, "coef_"):
        score = clf.coef_[0]
    elif hasattr(clf, "feature_log_prob_"):
        score = clf.feature_log_prob_[1] - clf.feature_log_prob_[0]
    elif hasattr(clf, "feature_importances_"):
        order = np.argsort(clf.feature_importances_)[::-1][:k]
        return {"most_important_overall (no class direction)": names[order].tolist()}
    else:
        return {}
    order = np.argsort(score)
    return {str(clf.classes_[0]): names[order[:k]].tolist(),
            str(clf.classes_[1]): names[order[::-1][:k]].tolist()}


# --------------------------------------------------------------------------
# Input audit: the deployed model is a TEXT-ONLY model
# --------------------------------------------------------------------------
def input_audit(pipe, texts):
    """Show that capitalisation and punctuation are not model inputs. Uses TRAINING texts
    only and no labels: it asks whether predictions change when only the formatting changes."""
    import re
    sample = list(texts[: min(500, len(texts))])
    base = pipe.predict(sample)
    variants = {
        "UPPERCASE": [t.upper() for t in sample],
        "lowercase": [t.lower() for t in sample],
        "Title Case Words": [t.title() for t in sample],
        "punctuation removed": [re.sub(r"[^\w\s]", " ", t) for t in sample],
        "extra spaces/newlines": [re.sub(r" ", "  \n", t) for t in sample],
    }
    agree = {k: round(float(np.mean(pipe.predict(v) == base)) * 100, 2) for k, v in variants.items()}
    vec = pipe.named_steps["tfidf"]
    return {
        "inputs": "cleaned title + body words only (TF-IDF). No length, capitalisation, punctuation, "
                  "quote-character, date or subject columns.",
        "tfidf_lowercase": bool(vec.lowercase),
        "prediction_agreement_percent_when_only_formatting_changes": agree,
        "sample_size": len(sample),
        "note": "100% agreement for case and spacing is guaranteed by construction (lowercase TF-IDF). "
                "Word choice, however, can still carry source style and topic.",
    }


# --------------------------------------------------------------------------
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="tiny code check; output to models_smoke/")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--skip-random-forest", action="store_true",
                    help="leave Random Forest out entirely (slowest model; usually fails the size gate)")
    args = ap.parse_args()
    configure_console()
    n_folds = 3 if args.smoke else args.folds
    out_dir = PROJECT_ROOT / ("models_smoke" if args.smoke else "models")
    cm_dir = out_dir / "confusion_matrices"
    cm_dir.mkdir(parents=True, exist_ok=True)
    specs = get_specs(args.smoke)
    if args.skip_random_forest:
        specs = [sp for sp in specs if sp.name != "Random Forest"]
    t_start = time.time()
    if args.smoke:
        print("*** SMOKE MODE: tiny sample, results are NOT meaningful ***")

    # ---- Step 1: data -------------------------------------------------------
    banner("STEP 1. DATA (same cleaning as every other script) AND 80/20 SPLIT")
    prepared, cleaning_log, removed = load_prepared_data(smoke=args.smoke, audit=True)
    excl_path = save_exclusion_audit(
        removed, DATA_DIR / ("excluded_articles_smoke.csv" if args.smoke else "excluded_articles.csv"))
    excl_counts = (removed.groupby(["removed_by", "label"]).size().unstack(fill_value=0)
                   .to_dict(orient="index") if len(removed) else {})
    print(f"Every excluded article (with its reason) is listed in {excl_path}")
    train_df, test_df = split_train_test(prepared)
    # The only things looked at in the test split before Step 5 are its size, its class
    # counts and a TEXT-ONLY duplicate check against the training texts. Test labels and
    # test texts are not bound to any variable that Steps 2-4 could use: they are only
    # extracted inside Step 5, after the selection has been written to disk.
    train_keys = set(train_df["clean_text"].map(normalise))
    overlap = sum(k in train_keys for k in test_df["clean_text"].map(normalise))
    if overlap:
        raise RuntimeError(f"{overlap} test articles are identical to training articles - "
                           "fix the duplicate removal before training")
    shared_groups = set(train_df["dup_group"]) & set(test_df["dup_group"])
    if shared_groups:
        raise RuntimeError(f"{len(shared_groups)} near-duplicate groups span train and test")
    print(f"Near-duplicate groups shared by train and test: 0 (group-aware split)")
    classes = sorted(prepared["label"].unique())
    y_train = train_df["label"].to_numpy()
    train_texts = train_df["clean_text"].to_numpy()
    print(f"Train: {len(train_df):,}  {train_df['label'].value_counts().to_dict()}")
    print(f"Test : {len(test_df):,}  {test_df['label'].value_counts().to_dict()}  "
          "(class counts only; scoring is locked until Step 5)")
    print(f"Class order used everywhere: {classes}")

    # ---- Step 2: cross-validation ---------------------------------------------
    banner(f"STEP 2. {n_folds}-FOLD CROSS-VALIDATION ON THE TRAINING SET ONLY")
    print("(This is the slow step. Random Forest is the slowest model.)")
    cv_records = run_cross_validation(train_df, specs, n_folds)
    cv_summary = summarise_cv(specs, cv_records, n_folds)
    rows = []
    for spec in specs:
        for i, c in enumerate(cv_summary[spec.name]["configs"]):
            rows.append({"model": spec.name, "params": str(c["params"]),
                         "CV macro-F1": f"{c['macro_f1_mean']:.4f} +/- {c['macro_f1_std']:.4f}",
                         "CV accuracy": f"{c['accuracy_mean']:.4f}",
                         "best for model": "*" if i == cv_summary[spec.name]["best_index"] else ""})
    print("\nAll configurations compared (mean +/- std across folds):")
    print(pd.DataFrame(rows).to_string(index=False))
    for spec in specs:
        bi, n_cfg = cv_summary[spec.name]["best_index"], len(spec.grid)
        if n_cfg > 1 and bi in (0, n_cfg - 1):
            print(f"NOTE: {spec.name}: the best setting {spec.grid[bi]} is at the EDGE of the grid, "
                  "so an even better value may exist outside it (report this honestly).")

    # ---- Step 3: fit best configs on full training set + deployment checks -----
    banner("STEP 3. FIT EACH MODEL'S BEST CONFIG ON THE FULL TRAINING SET + DEPLOYMENT CHECKS")
    latency_samples = train_df["clean_text"].sample(min(30, len(train_df)),
                                                    random_state=RANDOM_SEED).tolist()
    fitted, deploy = {}, {}
    for spec in specs:
        params = cv_summary[spec.name]["best_params"]
        pipe = build_pipeline(spec.name, params, args.smoke)
        t0 = time.time()
        pipe.fit(train_texts, y_train)
        fit_s = time.time() - t0
        if hasattr(pipe.named_steps["clf"], "n_jobs"):
            pipe.named_steps["clf"].set_params(n_jobs=1)   # serving: no thread overhead
        deploy[spec.name] = measure_deployment(pipe, latency_samples)
        deploy[spec.name]["full_train_fit_seconds"] = round(fit_s, 1)
        fitted[spec.name] = pipe
        d = deploy[spec.name]
        print(f"{spec.name:<24} fit {fit_s:5.0f}s | file {d['file_size_mb_compressed']:7.2f} MB | "
              f"load memory {d['peak_load_memory_mb']:7.1f} MB | {d['latency_ms_per_article']:6.1f} ms/article | "
              f"proba={d['supports_predict_proba']}")
    print("\nNote: 'load memory' is the model only. Python + Flask + gunicorn add roughly "
          "100-150 MB on top (not measured here).")

    # ---- Step 4: selection, frozen to disk BEFORE the test set is touched ------
    banner("STEP 4. SELECTION (written to disk BEFORE the test set is evaluated)")
    selection = select_model(cv_summary, deploy, n_folds)
    chosen = selection["chosen"]
    selection_record = {
        "selected_model": chosen,
        "best_params": cv_summary[chosen]["best_params"],
        "frozen_before_test_evaluation": True,
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
        **selection,
    }
    write_json(out_dir / "model_selection.json", selection_record)
    for line in selection["rule"]:
        print("  " + line)
    print()
    for n, info in selection["per_model"].items():
        print(f"  {n:<24} CV macro-F1={info['cv_macro_f1']:.4f}  -> {info['outcome']}")
    print(f"\nSELECTED: {chosen}   (saved to {out_dir / 'model_selection.json'})")
    audit_in = input_audit(fitted[chosen], train_texts)
    print("\nInput audit (training texts only): prediction agreement when ONLY the formatting changes:")
    for k, v in audit_in["prediction_agreement_percent_when_only_formatting_changes"].items():
        print(f"   {k:<24} {v:6.2f}%")
    if selection["gate_fallback_used"]:
        print("WARNING: no model passed the deployment gates; the best CV model was used.")

    # ---- Step 5: one-time test evaluation of all four models -------------------
    banner("STEP 5. TEST-SET EVALUATION (report only; the selection above is already frozen)")
    test_scoring_started_at = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
    y_test = test_df["label"].to_numpy()          # first and only place test labels are read
    test_texts = test_df["clean_text"].to_numpy()
    test_results = {}
    for spec in specs:
        pipe = fitted[spec.name]
        res, cm = evaluate(pipe, test_texts, y_test, classes)
        tr_pred = pipe.predict(train_texts)      # training-set score: overfitting check ONLY
        res["training_set_accuracy_overfit_check_only"] = float(accuracy_score(y_train, tr_pred))
        res["training_set_macro_f1_overfit_check_only"] = float(f1_score(y_train, tr_pred, average="macro"))
        res["cv_macro_f1_mean"] = cv_summary[spec.name]["best"]["macro_f1_mean"]
        res["best_params"] = cv_summary[spec.name]["best_params"]
        res["full_train_fit_seconds"] = deploy[spec.name]["full_train_fit_seconds"]
        res["top_features"] = top_features(pipe)
        png = cm_dir / f"{spec.slug}.png"
        save_confusion_png(cm, classes, f"{spec.name} - test set (n={len(y_test):,})", png)
        res["confusion_matrix_png"] = str(png.relative_to(PROJECT_ROOT)).replace("\\", "/")
        test_results[spec.name] = res
        print(f"\n--- {spec.name}  (params {res['best_params']}) ---")
        print(f"Test size {res['n_samples']:,} | accuracy {res['accuracy']:.4f} | macro-F1 {res['macro_f1']:.4f}"
              f" | CV macro-F1 was {res['cv_macro_f1_mean']:.4f} | training accuracy {res['training_set_accuracy_overfit_check_only']:.4f}")
        print(res["classification_report_text"])
        print(f"Confusion matrix (rows=true, cols=predicted, order {classes}):\n{cm}")

    summary_rows = [{"model": n, "accuracy": r["accuracy"], "macro precision": r["macro_precision"],
                     "macro recall": r["macro_recall"], "macro F1": r["macro_f1"],
                     "CV macro F1": r["cv_macro_f1_mean"], "selected": "<==" if n == chosen else ""}
                    for n, r in test_results.items()]
    print("\nSUMMARY (test set):")
    print(pd.DataFrame(summary_rows).round(4).to_string(index=False))

    # ---- Step 6: save artefacts -------------------------------------------------
    banner("STEP 6. SAVING ARTEFACTS")
    best_pipe = fitted[chosen]
    joblib.dump(best_pipe, out_dir / "best_model.pkl", compress=3)
    joblib.dump(best_pipe.named_steps["tfidf"], out_dir / "tfidf_vectorizer.pkl", compress=3)

    reloaded = joblib.load(out_dir / "best_model.pkl")      # round-trip check
    probe = test_texts[:25]
    if not np.array_equal(reloaded.predict(probe), best_pipe.predict(probe)):
        raise RuntimeError("Saved model does not reproduce predictions - do not use it")
    print("Round-trip check passed: the reloaded model gives identical predictions.")

    overlap_audit = None
    diag_path = DATA_DIR / ("diagnostics_report_smoke.json" if args.smoke else "diagnostics_report.json")
    if diag_path.exists():
        overlap_audit = json.loads(diag_path.read_text(encoding="utf-8")).get("part_a_train_test_overlap")

    results = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "smoke_mode": args.smoke,
        "total_runtime_seconds": round(time.time() - t_start),
        "environment": {"python": platform.python_version(), "scikit_learn": sklearn.__version__,
                        "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__,
                        "joblib": joblib.__version__, "platform": platform.platform()},
        "test_set_audit": {
            "selection_frozen_at_utc": selection_record["frozen_at_utc"],
            "test_scoring_started_at_utc": test_scoring_started_at,
            "statement": "Cross-validation, tuning, deployment checks and model selection used the "
                         "training split only. Test labels were first read in Step 5, after "
                         "model_selection.json had been written.",
        },
        "what_this_measures": [
            "These metrics measure how well a text classifier separates the Real (Reuters-sourced) "
            "and Fake (unreliable-site) articles of the ISOT dataset: i.e. resemblance to those "
            "sources' writing and topics.",
            "They do NOT measure whether a news claim is factually true, and they are not an estimate "
            "of accuracy on news from other publishers or periods (see generalization_results.json).",
            "In TruthLens the ML prediction is one separate output; the Groq analysis and the "
            "evidence check are separate outputs and must not be merged into it.",
        ],
        "input_audit": audit_in,
        "data": {"dataset": "ISOT Fake News Dataset (True.csv = Real, Fake.csv = Fake)",
                 "cleaning_level": CLEANING_LEVEL, "min_body_chars": MIN_BODY_CHARS,
                 "duplicate_policy": {
                     "removed": ["same title+body under both labels", "exact title+body copies",
                                 "identical body under both labels", "identical body, different title"],
                     "kept_but_grouped": "near-duplicates (TF-IDF cosine >= 0.90) share dup_group; "
                                         "split and CV never separate a group",
                     "not_used": "same-opening (first 300 characters) removal"},
                 "excluded_articles_csv": str(excl_path),
                 "excluded_by_reason_and_class": excl_counts,
                 "source_files": dataset_file_info(),
                 "cleaning_log": cleaning_log, "prepared_rows": int(len(prepared)),
                 "train_rows": int(len(train_df)), "test_rows": int(len(test_df)),
                 "test_fraction": TEST_SIZE, "random_seed": RANDOM_SEED,
                 "class_labels": classes,
                 "class_counts_train": {k: int(v) for k, v in train_df["label"].value_counts().items()},
                 "class_counts_test": {k: int(v) for k, v in test_df["label"].value_counts().items()},
                 "exact_overlap_train_test": int(overlap)},
        "preprocessing": {
            "model_input": "data_utils.build_model_text(title, body) = cleaned title + '. ' + cleaned body",
            "tfidf_params": {k: (str(v) if k == "dtype" else v) for k, v in TFIDF_PARAMS.items()},
            "vectorizer_fitted_on": "training split only (inside the Pipeline / each CV fold)",
            "data_utils_sha256": file_sha256(HERE / "data_utils.py"),
            "columns_not_used_as_features": ["subject", "date"]},
        "cross_validation": {"folds": n_folds, "scoring": "macro F1", "stratified": True,
                             "shuffle_seed": RANDOM_SEED, "data": "training split only",
                             "models": cv_summary},
        "deployment_checks": deploy,
        "selection": selection_record,
        "test_evaluation": test_results,
        "train_test_overlap_audit_from_diagnose_leakage": overlap_audit,
        "notes": [
            "Test metrics were computed once, after the selection was frozen.",
            "Prediction confidence is NOT accuracy; accuracy here is measured on the held-out test set only.",
            "Models learn the style/topic of these specific sources; they do not verify facts.",
            "Pickles require the same scikit-learn version at serving time (see environment).",
        ],
    }
    write_json(out_dir / "evaluation_results.json", results)

    for p in sorted(out_dir.rglob("*")):
        if p.is_file():
            print(f"  {p.relative_to(PROJECT_ROOT)}  ({p.stat().st_size / 1e6:.2f} MB)")

    # ---- sanity warnings (honest reporting, never adjustment) --------------------
    sel = test_results[chosen]
    print("\nSANITY CHECKS")
    gap = abs(sel["macro_f1"] - sel["cv_macro_f1_mean"])
    print(f"  |test macro-F1 - CV macro-F1| for the selected model = {gap:.4f}"
          + ("   <-- larger than 0.02, investigate" if gap > 0.02 else "   (consistent)"))
    if sel["accuracy"] >= 0.995:
        print("  Accuracy >= 99.5%: treat with suspicion; this usually means the data is easy for "
              "dataset-specific reasons (see diagnose_leakage.py), not that the problem is solved.")
    print(f"\nDone in {(time.time() - t_start) / 60:.1f} min. "
          f"Keep scikit-learn=={sklearn.__version__} when deploying.")


if __name__ == "__main__":
    sys.exit(main())
