"""
backend/ml_service.py
---------------------
Loads the Phase 3 trained classifier and TF-IDF vectorizer once at startup
and produces ISOT writing-pattern predictions using the exact training-time
preprocessing from training/data_utils.py.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import joblib

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TRAINING_DIR = PROJECT_ROOT / "training"
if str(TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(TRAINING_DIR))

from data_utils import MIN_BODY_CHARS, build_model_text, clean_text  # noqa: E402


class MLService:
    """Wrapper around the saved Phase 3 TF-IDF + classifier pipeline."""

    def __init__(self, models_dir: Path | str | None = None) -> None:
        self.models_dir = Path(models_dir) if models_dir else PROJECT_ROOT / "models"
        self.model: Any = None
        self.clf: Any = None
        self.vectorizer: Any = None
        self.model_loaded = False
        self.vectorizer_loaded = False
        self.supports_probabilities = False
        self.classes: list[str] = []
        self.model_name = "Unknown"
        self.best_params: dict[str, Any] = {}
        self.load_error: str | None = None
        self._load_artefacts()

    def _load_artefacts(self) -> None:
        model_path = self.models_dir / "best_model.pkl"
        vec_path = self.models_dir / "tfidf_vectorizer.pkl"
        sel_path = self.models_dir / "model_selection.json"

        try:
            if not model_path.exists():
                raise FileNotFoundError("Saved model file is missing.")
            self.model = joblib.load(model_path)
            self.model_loaded = True
        except Exception:
            self.model_loaded = False
            self.load_error = "Failed to load saved ML model."
            return

        try:
            if not vec_path.exists():
                raise FileNotFoundError("Saved TF-IDF vectorizer file is missing.")
            self.vectorizer = joblib.load(vec_path)
            self.vectorizer_loaded = True
        except Exception:
            self.vectorizer_loaded = False
            self.load_error = "Failed to load saved TF-IDF vectorizer."
            return

        # Extract classifier step if best_model.pkl is an sklearn Pipeline
        if hasattr(self.model, "named_steps") and "clf" in self.model.named_steps:
            self.clf = self.model.named_steps["clf"]
            pipe_vec = self.model.named_steps.get("tfidf")
            if pipe_vec is not None and getattr(pipe_vec, "vocabulary_", None) != getattr(
                self.vectorizer, "vocabulary_", None
            ):
                self.load_error = "Vectorizer vocabulary does not match the saved model pipeline."
                self.model_loaded = False
                self.vectorizer_loaded = False
                return
        else:
            self.clf = self.model

        raw_classes = getattr(self.clf, "classes_", getattr(self.model, "classes_", None))
        if raw_classes is None or len(raw_classes) < 2:
            self.load_error = "Loaded model is missing valid class labels."
            self.model_loaded = False
            return

        self.classes = [str(c) for c in raw_classes]
        self.supports_probabilities = callable(getattr(self.clf, "predict_proba", None))
        self.model_name = self.clf.__class__.__name__

        if sel_path.exists():
            try:
                sel = json.loads(sel_path.read_text(encoding="utf-8"))
                self.model_name = str(sel.get("selected_model") or self.model_name)
                if isinstance(sel.get("best_params"), dict):
                    self.best_params = sel["best_params"]
            except Exception:
                pass

    @property
    def is_ready(self) -> bool:
        return self.model_loaded and self.vectorizer_loaded and self.load_error is None

    def health_summary(self) -> dict[str, Any]:
        """Return safe startup status without exposing filesystem paths or secrets."""
        return {
            "loaded": self.model_loaded,
            "vectorizer_loaded": self.vectorizer_loaded,
            "ready": self.is_ready,
            "model_name": self.model_name if self.model_loaded else None,
            "classes": self.classes if self.model_loaded else [],
            "supports_probabilities": self.supports_probabilities if self.model_loaded else False,
            "error": self.load_error,
        }

    @staticmethod
    def preprocess(title: str, body: str) -> dict[str, Any]:
        """Run the exact Phase 3 cleaning and text construction logic."""
        cleaned_title = clean_text(title)
        cleaned_body = clean_text(body)
        model_text = build_model_text(title, body)
        return {
            "clean_title": cleaned_title,
            "clean_body": cleaned_body,
            "clean_body_chars": len(cleaned_body),
            "min_body_chars": MIN_BODY_CHARS,
            "model_text": model_text,
        }

    def predict(self, title: str, body: str) -> dict[str, Any]:
        """Run ISOT writing-pattern classification on (title, body)."""
        if not self.is_ready:
            raise RuntimeError(self.load_error or "ML service is not ready.")

        prep = self.preprocess(title, body)
        X = self.vectorizer.transform([prep["model_text"]])
        pred_raw = self.clf.predict(X)[0]
        predicted_label = str(pred_raw)

        class_probabilities: dict[str, float] | None = None
        predicted_class_probability: float | None = None
        if self.supports_probabilities:
            probs = self.clf.predict_proba(X)[0]
            class_probabilities = {
                cls_name: round(float(prob), 6)
                for cls_name, prob in zip(self.classes, probs)
            }
            predicted_class_probability = class_probabilities.get(predicted_label)

        params_str = ", ".join(f"{k}={v}" for k, v in self.best_params.items())
        model_descriptor = (
            f"{self.model_name} (TF-IDF, {params_str})"
            if params_str
            else f"{self.model_name} (TF-IDF)"
        )

        return {
            "status": "completed",
            "classification_scope": "isot_writing_pattern",
            "model_type": model_descriptor,
            "classes": list(self.classes),
            "supports_probabilities": self.supports_probabilities,
            "predicted_label": predicted_label,
            "class_probabilities": class_probabilities,
            "predicted_class_probability": predicted_class_probability,
            "interpretation": (
                "ISOT writing-pattern classification only (linguistic resemblance to the "
                "Reuters vs. unreliable-site articles in the ISOT dataset). This score "
                "does not verify whether factual claims in the article are true."
            ),
            "disclaimer": (
                "Held-out ISOT test accuracy reflects performance on the ISOT corpus and "
                "must not be interpreted as per-article factual certainty on unseen publishers."
            ),
        }
