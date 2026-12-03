"""
training/test_phase3_synthetic.py
---------------------------------
Fast, deterministic unit/integration tests on SYNTHETIC data only.
Does NOT read data/True.csv or data/Fake.csv and does NOT write to models/ or data/.

Run from the project root:
    python training/test_phase3_synthetic.py
"""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

# Allow importing sibling modules regardless of working directory
HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import data_utils
import model_defs
import train_models


def _make_synthetic_df() -> pd.DataFrame:
    """Build a small synthetic dataset exercising cleaning, short bodies, exact/body/conflicting
    duplicates, near-duplicates, and group-aware splitting."""
    rows = []
    # 1. Cleanable Real & Fake articles (30 each so 5-fold StratifiedGroupKFold works)
    real_vocab = [
        "senate budget committee approved infrastructure legislation tuesday",
        "central bank officials discussed inflation outlook monetary policy",
        "trade ministry reported quarterly export growth manufacturing sector",
        "parliamentary panel reviewed healthcare funding bill wednesday",
        "supreme court heard oral arguments interstate commerce dispute",
        "energy regulators published annual grid reliability assessment report",
    ]
    fake_vocab = [
        "shocking secret insiders reveal unbelievable conspiracy exposed today",
        "bombshell leaked memo proves outrage scandal mainstream media hides",
        "watch viral meltdown exposes corrupt establishment plot tonight",
        "breaking exclusive patriots furious over outrageous coverup scheme",
        "miracle cure doctors hate exposed shocking truth revealed online",
        "unbelievable hoax busted viral video shows massive betrayal now",
    ]
    for i in range(65):
        base_r = real_vocab[i % len(real_vocab)]
        rows.append({
            "title": f"Policy update {i}: Senate reviews measure {i}",
            "text": (
                f"WASHINGTON (Reuters) - {base_r} with detailed analysis item {i} "
                f"and committee testimony continuing through afternoon session {i}. "
                f"Reporting by Jane Doe; Editing by John Smith."
            ),
            "subject": "politicsNews",
            "date": f"2017-0{(i % 9) + 1}-15",
            "label": "Real",
        })
        base_f = fake_vocab[i % len(fake_vocab)]
        rows.append({
            "title": f"SHOCKING Alert {i}: You Won't Believe Story {i} [VIDEO]",
            "text": (
                f"{base_f} item {i} spreading rapidly across social feeds {i} "
                f"read the full outrageous details below {i}! "
                f"Featured image via Getty Images https://example.com/post/{i}"
            ),
            "subject": "politics",
            "date": f"2016-0{(i % 9) + 1}-10",
            "label": "Fake",
        })

    # 2. Short-body rows (< 50 chars after cleaning) -> should be excluded
    rows.append({
        "title": "WATCH: Short video post",
        "text": "   ",
        "subject": "politics",
        "date": "2017-01-01",
        "label": "Fake",
    })
    rows.append({
        "title": "Graphic roundup",
        "text": "WASHINGTON (Reuters) - ",
        "subject": "politicsNews",
        "date": "2017-01-02",
        "label": "Real",
    })

    # 3. Exact duplicate of row 0 -> 1 copy should be dropped
    rows.append(dict(rows[0]))

    # 4. Identical body, different title -> 1 copy should be dropped
    alt_title = dict(rows[2])
    alt_title["title"] = "Completely different synthetic headline for identical body"
    rows.append(alt_title)

    # 5. Conflicting label exact duplicate -> BOTH copies should be dropped
    conflict_a = {
        "title": "Ambiguous verbatim statement",
        "text": "This exact synthetic statement appears verbatim under both labels with enough length to pass filter.",
        "subject": "News",
        "date": "2017-03-01",
        "label": "Fake",
    }
    conflict_b = dict(conflict_a, label="Real", subject="politicsNews")
    rows.extend([conflict_a, conflict_b])

    # 6. Near-duplicate pair (differ by a few words, cosine >= 0.90 when rare words repeat)
    # Give them distinct rare tokens shared between the pair so rare_term_fit groups them.
    rare_pair_text = (
        "zxqvorb plimtrak legislation passed committee hearing with unanimous "
        "bipartisan endorsement after extended floor debate on Tuesday afternoon"
    )
    rows.append({
        "title": "Near duplicate A",
        "text": rare_pair_text + " version alpha.",
        "subject": "politicsNews",
        "date": "2017-05-01",
        "label": "Real",
    })
    rows.append({
        "title": "Near duplicate B",
        "text": rare_pair_text + " version beta.",
        "subject": "politicsNews",
        "date": "2017-05-02",
        "label": "Real",
    })

    return pd.DataFrame(rows)


class Phase3SyntheticTests(unittest.TestCase):
    def test_cleaning_removes_source_artefacts(self) -> None:
        raw = (
            "LONDON (Reuters) - Officials met on Monday. (Reuters) "
            "Featured Image: John Doe/Getty Images "
            "21st Century Wire https://example.com/a pic.twitter.com/xyz "
            "Reporting by Alice; Editing by Bob."
        )
        cleaned = data_utils.clean_text(raw)
        low = cleaned.lower()
        for forbidden in ("reuters", "featured image", "getty", "21st century wire", "https://", "pic.twitter.com", "reporting by"):
            self.assertNotIn(forbidden, low)
        self.assertIn("Officials met on Monday.", cleaned)

    def test_build_model_text_matches_prepare_dataset(self) -> None:
        df = _make_synthetic_df()
        prepared, _steps, removed = data_utils.prepare_dataset_with_audit(df)

        # Short bodies (2), exact duplicate (1), body duplicate (1), conflicting label (2) => 6 removed
        self.assertEqual(len(removed), 6)
        reasons = removed["removed_by"].value_counts().to_dict()
        self.assertEqual(reasons.get("short body"), 2)
        self.assertEqual(reasons.get("exact duplicate"), 1)
        self.assertEqual(reasons.get("body duplicate"), 1)
        self.assertEqual(reasons.get("both labels (exact)"), 2)

        # Every prepared row's clean_text equals build_model_text(title, text)
        for _, row in prepared.iterrows():
            self.assertEqual(
                row["clean_text"],
                data_utils.build_model_text(row["title"], row["text"]),
            )

    def test_group_split_never_separates_near_duplicates(self) -> None:
        df = _make_synthetic_df()
        prepared, _ = data_utils.prepare_dataset(df)
        train_df, test_df = data_utils.split_train_test(prepared)
        shared = set(train_df["dup_group"]) & set(test_df["dup_group"])
        self.assertEqual(len(shared), 0)
        # Verify the synthetic near-duplicate pair was actually grouped together
        nd = prepared[prepared["title"].isin(["Near duplicate A", "Near duplicate B"])]
        self.assertEqual(nd["dup_group"].nunique(), 1)

    def test_all_four_models_fit_evaluate_and_select_on_synthetic(self) -> None:
        df = _make_synthetic_df()
        prepared, _ = data_utils.prepare_dataset(df)
        train_df, test_df = data_utils.split_train_test(prepared)
        specs = model_defs.get_specs(smoke=True)
        # Use min_df=1 in synthetic tiny-corpus test by temporarily patching TFIDF_PARAMS
        orig_min_df = model_defs.TFIDF_PARAMS["min_df"]
        model_defs.TFIDF_PARAMS["min_df"] = 1
        try:
            cv_rec = train_models.run_cross_validation(train_df, specs, n_folds=3)
            cv_summary = train_models.summarise_cv(specs, cv_rec, n_folds=3)
            samples = train_df["clean_text"].head(5).tolist()
            fitted, deploy = {}, {}
            for spec in specs:
                pipe = model_defs.build_pipeline(spec.name, cv_summary[spec.name]["best_params"], smoke=True)
                pipe.fit(train_df["clean_text"].to_numpy(), train_df["label"].to_numpy())
                deploy[spec.name] = train_models.measure_deployment(pipe, samples)
                fitted[spec.name] = pipe
            sel = train_models.select_model(cv_summary, deploy, n_folds=3)
            self.assertIn(sel["chosen"], {s.name for s in specs})
            classes = sorted(prepared["label"].unique())
            with tempfile.TemporaryDirectory() as tmp:
                for spec in specs:
                    res, cm = train_models.evaluate(
                        fitted[spec.name], test_df["clean_text"].to_numpy(), test_df["label"].to_numpy(), classes
                    )
                    self.assertEqual(cm.shape, (2, 2))
                    self.assertIn("accuracy", res)
                    self.assertIn("macro_f1", res)
                    self.assertIn("classification_report_text", res)
                    train_models.save_confusion_png(cm, classes, spec.name, Path(tmp) / f"{spec.slug}.png")
                    self.assertTrue((Path(tmp) / f"{spec.slug}.png").exists())
        finally:
            model_defs.TFIDF_PARAMS["min_df"] = orig_min_df


if __name__ == "__main__":
    unittest.main(verbosity=2)
