"""
training/data_utils.py   (Phase 3 version - REPLACES the Phase 2 file)
----------------------------------------------------------------------
Shared helpers for TruthLens AI: loading ISOT, cleaning text, de-duplicating,
and creating the single, fixed train/test split.

Every Phase 3 script (diagnose / train / generalization) imports from this
file, so the data is prepared identically everywhere. The Flask app will use
`build_model_text()` so inference text is built EXACTLY like training text.

What changed compared with the Phase 2 version
  1. clean_text(): every "(Reuters)" dateline is removed, not only the first
     one (a second one used to leave a "( )" fragment that is itself a signature).
  2. build_model_text(): one function that turns (title, body) into the model
     input. Training and the future app both call it.
  3. Duplicates: exact title+body copies and identical bodies are removed. Near-duplicates
     (re-worded copies, TF-IDF cosine >= 0.90) are KEPT but grouped (column dup_group); the
     train/test split and cross-validation never separate a group. Same-opening matching is
     no longer used, because a shared opening is not evidence of the same story.
  4. Articles with a body shorter than MIN_BODY_CHARS are excluded from modelling but written
     to an audit csv (save_exclusion_audit), never silently discarded.
  5. Shared helpers: parse_dates(), load_prepared_data(), group_split(), similarity helpers.
"""
from __future__ import annotations

import hashlib
import re
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedGroupKFold

# --------------------------------------------------------------------------
# Constants (documented so you can explain them in your viva)
# --------------------------------------------------------------------------
RANDOM_SEED = 42          # fixed seed -> reproducible results
TEST_SIZE = 0.20          # 80% train / 20% locked-away test set
MIN_BODY_CHARS = 50       # bodies shorter than this carry no usable content
DATELINE_WINDOW = 120     # only cut a leading "CITY (Reuters) -" in the first 120 chars
FUZZY_THRESHOLD = 0.90    # cosine similarity at/above which two articles are "the same"
FUZZY_MIN_DF = 2          # similarity vocabulary: words in >= 2 articles ...
FUZZY_MAX_DF = 0.02       # ... but in <= 2% of articles (rare words identify an article)
SIM_CHUNK = 500           # rows processed per block (keeps memory low)
CLEANING_LEVEL = 1       # 1 = remove source names / web scaffolding only (DEFAULT). 2 = + character
                         # canonicalisation: kept for ablation only; it showed no measured effect on ISOT

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"

TEXT_COLUMNS = ("title", "text", "subject", "date")
REQUIRED_COLUMNS = TEXT_COLUMNS
# Row counts of the published ISOT files (approximate sanity check only; we warn, never stop).
PUBLISHED_ROWS = {"True.csv": 21417, "Fake.csv": 23481}


def configure_console() -> None:
    """Make printing safe on Windows: headlines may contain characters (curly quotes,
    emoji) that the default console/file encoding cannot show. Call once in main()."""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------
def load_isot(data_dir: Path = DATA_DIR, fill: bool = True) -> pd.DataFrame:
    """Load True.csv (Real) and Fake.csv (Fake) into one DataFrame.

    Label mapping is explicit and comes from the FILE NAME:
        True.csv -> "Real"      Fake.csv -> "Fake"
    String labels are used on purpose so class order is never guessed.
    The absolute paths are printed so you can see exactly which files were read.
    """
    frames = {}
    for fname, label in (("True.csv", "Real"), ("Fake.csv", "Fake")):
        path = Path(data_dir) / fname
        if not path.exists():
            raise FileNotFoundError(
                f"Missing {path}. Put True.csv and Fake.csv inside the 'data' folder."
            )
        part = pd.read_csv(path)
        missing = [c for c in REQUIRED_COLUMNS if c not in part.columns]
        if missing:
            raise ValueError(f"{path} is missing column(s) {missing}; "
                             f"found {list(part.columns)}. Is this the ISOT file?")
        expected = PUBLISHED_ROWS[fname]
        note = ""
        if abs(len(part) - expected) > 0.05 * expected:
            note = f"  [WARNING: published ISOT has about {expected:,} rows]"
        print(f"  Read {path.resolve()}  ->  {len(part):,} rows  => label '{label}'{note}")
        part["label"] = label
        frames[fname] = part
    df = pd.concat(frames.values(), ignore_index=True)
    return fill_text_columns(df) if fill else df


def dataset_file_info(data_dir: Path = DATA_DIR) -> dict:
    """Name, absolute path, size, row count and SHA-256 of the two source files.
    Stored in the JSON reports as proof of exactly which data was used."""
    info = {}
    for fname in ("True.csv", "Fake.csv"):
        path = Path(data_dir) / fname
        if not path.exists():
            info[fname] = {"path": str(path), "exists": False}
            continue
        rows = len(pd.read_csv(path, usecols=["title"]))
        info[fname] = {"path": str(path.resolve()), "exists": True,
                       "size_mb": round(path.stat().st_size / 1e6, 2), "rows": int(rows),
                       "published_rows_approx": PUBLISHED_ROWS[fname],
                       "sha256": file_sha256(path)}
    return info


def fill_text_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Turn missing values into empty strings and make every text column a str."""
    df = df.copy()
    for col in TEXT_COLUMNS:
        df[col] = df[col].fillna("").astype(str)
    return df


def parse_dates(series: pd.Series) -> pd.Series:
    """Parse the messy ISOT date strings; unparsable values become NaT."""
    cleaned = series.astype(str).str.strip()
    try:
        return pd.to_datetime(cleaned, errors="coerce", format="mixed")
    except (TypeError, ValueError):  # older pandas without format="mixed"
        return pd.to_datetime(cleaned, errors="coerce")


def file_sha256(path: Path) -> str:
    """Fingerprint of a file (stored with the model so we can prove which
    preprocessing code produced it)."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# --------------------------------------------------------------------------
# Cleaning
# --------------------------------------------------------------------------
# Why each pattern exists (all are PUBLISHER / FORMATTING artefacts, not news content):
#  * "(Reuters)" dateline, "Reporting by ..." credits, Reuters trust boilerplate
#       -> appear almost only in the Real class (it was scraped from Reuters).
#  * "21st Century Wire", "Featured image via ...", "Getty Images", pic.twitter.com
#       -> appear almost only in the Fake class (source-site habits).
#  * URLs -> link formatting differs between the two source groups.
# A classifier could learn these shortcuts instead of learning how misleading
# writing looks, so we remove them and then MEASURE what is left (diagnostics).
_DATELINE = re.compile(r"\(\s*Reuters\s*\)\s*[-–—]*\s*", re.I)
_TRUST_BOILERPLATE = re.compile(
    r"our standards:\s*the thomson reuters trust principles\.?", re.I
)
_CREDIT_LINE = re.compile(
    r"\b(?:Additional reporting|Reporting|Writing|Editing) by\b[^\n]{0,200}"
)  # case-sensitive: skips normal sentences like "according to reporting by ..."
_REUTERS_WORD = re.compile(r"reuters", re.I)
_WIRE_NAME = re.compile(r"21st\s*century\s*wire|21wire", re.I)
_FEATURED_IMAGE = re.compile(r"\bfeatured image\b[^\n]{0,200}", re.I)
_IMAGE_CREDIT = re.compile(
    r"\b(?:image|photo)\s+(?:via|by|from|credit|courtesy)\b[^\n]{0,200}", re.I
)
_GETTY = re.compile(r"getty images?", re.I)
_PIC_TWITTER = re.compile(r"pic\.twitter\.com/\S+", re.I)
_URL = re.compile(r"https?://\S+|www\.\S+", re.I)
_WHITESPACE = re.compile(r"\s+")

# Ordered removal patterns, applied after the leading-dateline cut. Public so the
# audit in investigate_shortcuts.py shows EXACTLY what clean_text removes (no drift).
CLEANING_PATTERNS = (
    ("dateline (any position)", _DATELINE),
    ("trust-principles boilerplate", _TRUST_BOILERPLATE),
    ("credit line (Reporting/Editing by ...)", _CREDIT_LINE),
    ("'featured image ...'", _FEATURED_IMAGE),
    ("image credit (image/photo via|by|from ...)", _IMAGE_CREDIT),
    ("pic.twitter.com link", _PIC_TWITTER),
    ("URL", _URL),
    ("'21st Century Wire'", _WIRE_NAME),
    ("'Getty Images'", _GETTY),
    ("bare word 'Reuters'", _REUTERS_WORD),
)

# --- Level 2: character canonicalisation -----------------------------------
# Different websites / scrapers encode the SAME visible character with different
# code points (curly vs straight quotes, non-breaking spaces, invisible characters).
# That is a property of the publishing/scraping software, not of the writing, so we map
# visually-equivalent variants to one canonical form. We do NOT touch dashes, digits,
# capitals or punctuation marks themselves: those are writing choices.
_CHAR_TABLE = {}
_CHAR_TABLE.update({ord(c): "'" for c in "‘’‚‛′´ʼ"})
_CHAR_TABLE.update({ord(c): '"' for c in "“”„‟″«»"})
_CHAR_TABLE.update({ord(c): None for c in "​‌‍⁠﻿­‎‏"})
_CHAR_TABLE.update({ord(c): " " for c in
                    "            "
                    "   　"})
# An apostrophe BETWEEN letters (don't, Trump's) becomes a space. The word-level TF-IDF
# tokenizer already splits there ('don't' -> 'don'), so no word-level information is lost;
# it only stops the presence/absence of the apostrophe CHARACTER from being a signal.
_INTRAWORD_APOS = re.compile(r"(?<=[A-Za-z])'(?=[A-Za-z])")


def canonicalise_characters(text: str) -> str:
    """Level-2 step: visually-equivalent characters -> one form (see notes above)."""
    text = text.translate(_CHAR_TABLE)
    text = unicodedata.normalize("NFKC", text)   # e.g. the single character '...' -> '...'
    return _INTRAWORD_APOS.sub(" ", text)


def clean_text(text: str, level: int = CLEANING_LEVEL) -> str:
    """Remove source-specific artefacts while keeping the article's own content.

    level 1 = pattern removal only (the Phase 3 behaviour).
    level 2 = level 1 + canonicalise_characters() first (ablation only).
    """
    if not text:
        return ""
    if level >= 2:
        text = canonicalise_characters(text)
    # 1) Leading dateline: cut everything up to and including "(Reuters) -", but only
    #    if it appears in the first 120 chars (that region is just "CITY (Reuters) -").
    m = _DATELINE.search(text[:DATELINE_WINDOW])
    if m:
        text = text[m.end():]
    # 2) Everything else: further datelines, boilerplate, credits, image credits, links,
    #    wire names, and the bare word "Reuters".
    for _name, pattern in CLEANING_PATTERNS:
        text = pattern.sub(" ", text)
    # 3) Tidy whitespace (also removes paragraph/newline layout differences)
    return _WHITESPACE.sub(" ", text).strip()


def clean_text_with_trace(text: str, level: int = CLEANING_LEVEL, context: int = 50):
    """Same result as clean_text(), plus a record of what each step removed:
    returns (cleaned, [(step_name, n_matches, chars_removed, [context snippets]), ...]).
    Used only by the audit; training uses clean_text()."""
    trace = []
    if not text:
        return "", trace
    if level >= 2:
        text = canonicalise_characters(text)
    m = _DATELINE.search(text[:DATELINE_WINDOW])
    if m:
        trace.append(("leading dateline", 1, m.end(), [text[:m.end()]]))
        text = text[m.end():]
    for name, pattern in CLEANING_PATTERNS:
        found = list(pattern.finditer(text))
        if found:
            removed = sum(x.end() - x.start() for x in found)
            snippets = [text[max(0, x.start() - context):x.end() + context] for x in found[:2]]
            trace.append((name, len(found), removed, snippets))
            text = pattern.sub(" ", text)
    return _WHITESPACE.sub(" ", text).strip(), trace


def combine_title_body(clean_title: str, clean_body: str) -> str:
    """Join an already-cleaned title and body into the model input string."""
    title, body = clean_title.strip(), clean_body.strip()
    if title and body:
        sep = " " if title[-1] in ".!?:" else ". "
        return f"{title}{sep}{body}"
    return title or body


def build_model_text(title: str, body: str) -> str:
    """THE function that turns a raw (title, body) into model input.
    Training uses it (via prepare_dataset) and the Flask app must call it too."""
    return combine_title_body(clean_text(title), clean_text(body))


def normalise(text: str) -> str:
    """Lower-case and keep only letters/digits - used to build duplicate keys."""
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


# --------------------------------------------------------------------------
# Content-based similarity (used for fuzzy de-duplication and the audits)
# --------------------------------------------------------------------------
def rare_term_fit(fit_texts):
    """Fit a TF-IDF space made only of RARE words (in 2+ articles but <= 2% of them).
    Common words say nothing about whether two articles are the same article;
    shared rare words do. Returns (vectorizer, matrix) or (None, None) if the
    corpus is too small. Rows are L2-normalised, so a dot product = cosine."""
    vec = TfidfVectorizer(min_df=FUZZY_MIN_DF, max_df=FUZZY_MAX_DF, sublinear_tf=True,
                          stop_words="english", dtype=np.float32)
    try:
        X = vec.fit_transform(fit_texts)
    except ValueError:
        return None, None
    return vec, X


def similar_pairs(X, threshold: float, chunk: int = SIM_CHUNK):
    """All (i, j), i < j, whose cosine similarity is >= threshold."""
    XT = X.T.tocsr()
    n = X.shape[0]
    rows, cols = [], []
    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        block = (X[start:end] @ XT).toarray()
        r, c = np.nonzero(block >= threshold)
        keep = c > (r + start)          # upper triangle only: each pair once
        rows.append(r[keep] + start)
        cols.append(c[keep])
    if not rows:
        return np.array([], dtype=np.int64), np.array([], dtype=np.int64)
    return np.concatenate(rows), np.concatenate(cols)


def nearest_neighbour(Xq, Xref, chunk: int = SIM_CHUNK):
    """For each row of Xq: (highest cosine similarity to any row of Xref, its index)."""
    XT = Xref.T.tocsr()
    n = Xq.shape[0]
    best = np.zeros(n, dtype=np.float32)
    idx = np.zeros(n, dtype=np.int64)
    for start in range(0, n, chunk):
        end = min(start + chunk, n)
        block = (Xq[start:end] @ XT).toarray()
        j = block.argmax(axis=1)
        idx[start:end] = j
        best[start:end] = block[np.arange(end - start), j]
    return best, idx


def fuzzy_clusters(texts, threshold: float = FUZZY_THRESHOLD):
    """Group articles whose content similarity is >= threshold (transitively).
    Returns (cluster_id per article, size of the largest cluster)."""
    n = len(texts)
    vec, X = rare_term_fit(texts)
    if X is None:
        print("  [warning] corpus too small for the fuzzy duplicate scan - skipped")
        return np.arange(n), 1
    rows, cols = similar_pairs(X, threshold)
    graph = coo_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(n, n))
    _, comp = connected_components(graph, directed=False)
    return comp, int(np.bincount(comp).max())


# --------------------------------------------------------------------------
# Preparation: clean + remove unusable rows + remove duplicates
# --------------------------------------------------------------------------
def _log(steps: list, name: str, before: pd.DataFrame, after: pd.DataFrame) -> None:
    steps.append({
        "step": name,
        "removed_total": int(len(before) - len(after)),
        "removed_real": int((before["label"] == "Real").sum() - (after["label"] == "Real").sum()),
        "removed_fake": int((before["label"] == "Fake").sum() - (after["label"] == "Fake").sum()),
        "remaining": int(len(after)),
    })


def _drop_conflicting(df: pd.DataFrame, key: str) -> pd.DataFrame:
    """Drop every row whose key appears under BOTH labels (label is ambiguous)."""
    n_labels = df.groupby(key)["label"].transform("nunique")
    return df[n_labels == 1]


_AUDIT_COLUMNS = ["title", "text", "subject", "label", "clean_title", "clean_body"]


def _record_removed(removed: list, tag: str, before: pd.DataFrame, after: pd.DataFrame,
                    key: str | None = None) -> None:
    """Remember which rows a step removed (audit only). For duplicate steps also note
    the kept 'representative' row and whether the two cleaned bodies are IDENTICAL."""
    gone = before.index.difference(after.index)
    if len(gone) == 0:
        return
    part = before.loc[gone, _AUDIT_COLUMNS].copy()
    part["removed_by"] = tag
    if key is None:
        part["rep_index"], part["rep_title"], part["rep_label"] = np.nan, "", ""
        part["identical_body"] = False
    else:
        first = dict(zip(after[key], after.index))
        rep_idx = before.loc[gone, key].map(first)
        rep = before.loc[rep_idx.to_numpy()]
        part["rep_index"] = rep_idx.to_numpy()
        part["rep_title"] = rep["title"].to_numpy()
        part["rep_label"] = rep["label"].to_numpy()
        part["identical_body"] = [normalise(a) == normalise(b)
                                  for a, b in zip(part["clean_body"], rep["clean_body"])]
    removed.append(part)


def _prepare(df: pd.DataFrame, fuzzy_threshold, audit: bool):
    steps: list = []
    removed: list = []
    df = fill_text_columns(df)
    df["raw_text"] = (df["title"] + " " + df["text"]).str.strip()
    df["clean_title"] = df["title"].map(clean_text)
    df["clean_body"] = df["text"].map(clean_text)
    df["clean_text"] = [combine_title_body(t, b)
                        for t, b in zip(df["clean_title"], df["clean_body"])]
    steps.append({
        "step": "loaded", "removed_total": 0, "removed_real": 0,
        "removed_fake": 0, "remaining": int(len(df)),
    })

    def note(tag, before, after, key=None):
        if audit:
            _record_removed(removed, tag, before, after, key)

    # 1) bodies too short to be an article (kept in the audit file, never silently lost)
    before = df
    df = df[df["clean_body"].str.len() >= MIN_BODY_CHARS]
    _log(steps, f"body shorter than {MIN_BODY_CHARS} chars after cleaning", before, df)
    note("short body", before, df)

    # 2) exact duplicates of title+body (and the contradictory case: same text, both labels)
    df = df.assign(exact_key=df["raw_text"].map(normalise))
    before = df
    df = _drop_conflicting(df, "exact_key")
    _log(steps, "same article under both labels (exact title+body)", before, df)
    note("both labels (exact)", before, df)
    before = df
    df = df.drop_duplicates(subset="exact_key", keep="first")
    _log(steps, "exact duplicates of title+body (kept first copy)", before, df)
    note("exact duplicate", before, df, "exact_key")
    df = df.drop(columns="exact_key")

    # 3) identical BODY text (any title). Bodies are long enough here (>= MIN_BODY_CHARS), so
    #    an identical body is the same article, not a coincidence.
    df = df.assign(body_key=df["clean_body"].map(normalise))
    before = df
    df = _drop_conflicting(df, "body_key")
    _log(steps, "identical body under both labels", before, df)
    note("both labels (body)", before, df)
    before = df
    df = df.drop_duplicates(subset="body_key", keep="first")
    _log(steps, "identical body text, different title (kept first copy)", before, df)
    note("body duplicate", before, df, "body_key")
    df = df.drop(columns="body_key")

    # 4) NEAR-duplicates are NOT deleted. They are grouped, so that a group can never be split
    #    between train and test (see group_split). Same-opening matching is not used at all.
    df = df.reset_index(drop=True)
    if fuzzy_threshold is not None:
        print(f"  Near-duplicate grouping on {len(df):,} articles (cosine >= {fuzzy_threshold}) ...")
        comp, largest = fuzzy_clusters(df["clean_body"].tolist(), fuzzy_threshold)
    else:
        comp, largest = np.arange(len(df)), 1
    df["dup_group"] = comp
    sizes = df.groupby("dup_group")["label"].transform("size")
    multi = df[sizes > 1]
    both = int((multi.groupby("dup_group")["label"].nunique() > 1).sum()) if len(multi) else 0
    steps.append({
        "step": f"near-duplicate groups (cosine>={fuzzy_threshold}): KEPT, grouped for splitting",
        "removed_total": 0, "removed_real": 0, "removed_fake": 0, "remaining": int(len(df)),
        "groups_total": int(df["dup_group"].nunique()),
        "groups_with_2plus_articles": int(multi["dup_group"].nunique()),
        "articles_in_such_groups": int(len(multi)),
        "groups_spanning_both_labels": both,
        "largest_group": int(largest),
    })

    removed_df = (pd.concat(removed) if removed
                  else pd.DataFrame(columns=_AUDIT_COLUMNS + ["removed_by", "rep_index",
                                                               "rep_title", "rep_label",
                                                               "identical_body"]))
    return df, steps, removed_df


def prepare_dataset(df: pd.DataFrame, fuzzy_threshold=FUZZY_THRESHOLD):
    """Return (prepared_df, steps).

    Every step is logged so you can show it in your report:
      1. build raw_text and cleaned text
      2. exclude rows whose cleaned body is shorter than MIN_BODY_CHARS (listed in the audit)
      3. drop articles whose title+body appear under BOTH labels (contradictory labels)
      4. drop exact duplicates of title+body
      5. drop identical-body duplicates and identical bodies under both labels
      6. group near-duplicates (cosine >= 0.90) in the column `dup_group`. They are KEPT.
    Duplicates are handled BEFORE the train/test split, and near-duplicate groups are never
    split across train and test, so a re-worded copy cannot leak the answer.
    Pass fuzzy_threshold=None to give every article its own group.
    """
    prepared, steps, _ = _prepare(df, fuzzy_threshold, audit=False)
    return prepared, steps


def prepare_dataset_with_audit(df: pd.DataFrame, fuzzy_threshold=FUZZY_THRESHOLD):
    """Same rows as prepare_dataset(), plus a DataFrame of every removed row with the
    step that removed it and (for duplicates) whether it was IDENTICAL to the kept row.
    Returns (prepared_df, steps, removed_df)."""
    return _prepare(df, fuzzy_threshold, audit=True)


def load_prepared_data(smoke: bool = False, audit: bool = False):
    """Load ISOT and run prepare_dataset(). smoke=True uses a small stratified
    sample so scripts can be smoke-tested in about a minute.
    audit=True returns (prepared, steps, removed) instead of (prepared, steps)."""
    df = load_isot()
    if smoke:
        n = min(2000, int(df["label"].value_counts().min()))
        df = (df.groupby("label", group_keys=False)
                .sample(n=n, random_state=RANDOM_SEED)
                .reset_index(drop=True))
        print(f"  [SMOKE MODE] using only {len(df):,} articles - results are NOT final")
    if audit:
        return prepare_dataset_with_audit(df)
    return prepare_dataset(df)


def save_exclusion_audit(removed: pd.DataFrame, path: Path) -> Path:
    """Write every removed article (reason, label, title, kept twin, short preview) to a NEW csv
    so nothing is discarded silently. The original ISOT files are never modified."""
    cols = pd.DataFrame({
        "removed_by": removed["removed_by"].to_numpy(),
        "label": removed["label"].to_numpy(),
        "subject": removed["subject"].to_numpy(),
        "title": removed["title"].to_numpy(),
        "raw_body_chars": removed["text"].str.len().to_numpy(),
        "clean_body_chars": removed["clean_body"].str.len().to_numpy(),
        "kept_twin_title": removed["rep_title"].to_numpy(),
        "kept_twin_label": removed["rep_label"].to_numpy(),
        "identical_body_to_kept": removed["identical_body"].to_numpy(),
        "body_preview": removed["text"].str.replace(r"\s+", " ", regex=True).str[:200].to_numpy(),
    })
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cols.to_csv(path, index=False, encoding="utf-8")
    return path


# --------------------------------------------------------------------------
# The ONE train/test split used by the whole project
# --------------------------------------------------------------------------
def group_split(df: pd.DataFrame, n_splits: int = 5, seed: int = RANDOM_SEED):
    """Stratified, GROUP-aware split: roughly 1/n_splits of the articles become the second part.
    Articles in the same near-duplicate group (column `dup_group`) always stay together."""
    if "dup_group" not in df.columns:
        raise KeyError("dup_group column missing - build the data with load_prepared_data()")
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    first, second = next(sgkf.split(df, df["label"], df["dup_group"]))
    return df.iloc[first].reset_index(drop=True), df.iloc[second].reset_index(drop=True)


def split_train_test(df: pd.DataFrame):
    """Stratified, group-aware 80/20 split with a fixed seed (TEST_SIZE = 1/5).
    Same call = same split, always."""
    return group_split(df, n_splits=int(round(1 / TEST_SIZE)), seed=RANDOM_SEED)


def drop_group_overlap(train: pd.DataFrame, test: pd.DataFrame):
    """Remove from `test` every article whose near-duplicate group also appears in `train`.
    Used by the generalization experiments, whose splits are not group-aware by construction.
    Returns (filtered_test, number_removed)."""
    keep = ~test["dup_group"].isin(set(train["dup_group"]))
    return test[keep].reset_index(drop=True), int((~keep).sum())
