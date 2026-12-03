"""
training/check_setup.py
-----------------------
Phase 3 pre-flight check. Takes a few seconds. Run it FIRST:

    python training/check_setup.py

It verifies, without training anything:
  * Python and package versions
  * that data_utils.py is the Phase 3 version (not the old Phase 2 file)
  * that data/True.csv and data/Fake.csv exist, have the ISOT columns, and are readable
  * where the project root is, and that models/ can be written to
  * that the cleaning function works on a sample string
"""
from __future__ import annotations

import platform
import sys
from importlib import metadata
from pathlib import Path

REQUIRED = [("pandas", None), ("numpy", None), ("scipy", None),
            ("scikit-learn", (1, 3)), ("joblib", None), ("matplotlib", (3, 5))]
failures = []


def ok(msg):
    print(f"  [OK]   {msg}")


def bad(msg):
    print(f"  [FAIL] {msg}")
    failures.append(msg)


def version_tuple(v: str):
    parts = []
    for piece in v.split(".")[:2]:
        digits = "".join(ch for ch in piece if ch.isdigit())
        parts.append(int(digits) if digits else 0)
    return tuple(parts)


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    print("1. Python and packages")
    print(f"     Python {platform.python_version()} on {platform.platform()}")
    for pkg, minimum in REQUIRED:
        try:
            v = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            bad(f"{pkg} is not installed  ->  pip install -r requirements-train.txt")
            continue
        if minimum and version_tuple(v) < minimum:
            bad(f"{pkg} {v} is too old (need >= {'.'.join(map(str, minimum))})  ->  "
                "pip install --upgrade -r requirements-train.txt")
        else:
            ok(f"{pkg} {v}")

    print("\n2. Project files")
    try:
        import data_utils
    except Exception as exc:  # noqa: BLE001
        bad(f"cannot import data_utils.py ({exc})")
        return finish()
    needed = ["build_model_text", "dataset_file_info", "configure_console", "fuzzy_clusters",
              "CLEANING_LEVEL", "CLEANING_PATTERNS", "canonicalise_characters",
              "clean_text_with_trace", "prepare_dataset_with_audit", "group_split",
              "drop_group_overlap", "save_exclusion_audit"]
    missing = [n for n in needed if not hasattr(data_utils, n)]
    if missing:
        bad(f"data_utils.py is still the OLD Phase 2 file (missing {missing}) -> replace it "
            "with the new one")
        return finish()
    ok(f"data_utils.py is the Phase 3 version ({Path(data_utils.__file__).resolve()})")
    here = Path(data_utils.__file__).resolve().parent
    for name in ("model_defs.py", "style_features.py", "diagnose_leakage.py",
                 "investigate_shortcuts.py", "audit_data_quality.py", "train_models.py",
                 "evaluate_generalization.py"):
        (ok if (here / name).exists() else bad)(
            f"training/{name}" + ("" if (here / name).exists() else " is missing"))
    root = data_utils.PROJECT_ROOT
    print(f"     Project root detected as: {root}")
    if here.name != "training":
        bad(f"scripts are in a folder called '{here.name}', expected 'training' "
            "(the project root is taken as that folder's parent)")

    print("\n3. Dataset files")
    try:
        df = data_utils.load_isot(fill=False)
    except Exception as exc:  # noqa: BLE001
        bad(str(exc))
        return finish()
    counts = df["label"].value_counts().to_dict()
    ok(f"loaded {len(df):,} rows; {counts}")
    info = data_utils.dataset_file_info()
    for fname, d in info.items():
        print(f"     {fname}: {d['size_mb']} MB, {d['rows']:,} rows, sha256 {d['sha256'][:16]}...")

    print("\n4. Output folder is writable")
    out = root / "models"
    try:
        out.mkdir(exist_ok=True)
        probe = out / ".write_test"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
        ok(f"{out}")
    except OSError as exc:
        bad(f"cannot write to {out}: {exc}")

    print("\n5. Cleaning function sample")
    sample = "WASHINGTON (Reuters) - The Senate voted on Tuesday. Reporting by A B; Editing by C D."
    cleaned = data_utils.clean_text(sample)
    print(f"     in : {sample}\n     out: {cleaned}")
    (ok if "reuters" not in cleaned.lower() else bad)("Reuters markers removed")
    return finish()


def finish() -> int:
    print()
    if failures:
        print(f"{len(failures)} problem(s) found. Fix them, then run this check again.")
        return 1
    print("All checks passed. Next: audit_data_quality.py, then train_models.py.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
