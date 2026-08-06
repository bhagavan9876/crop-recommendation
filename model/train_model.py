"""
Batch 28: Crop Recommendation System
-------------------------------------
Step 1: Load the real Crop Recommendation dataset (N, P, K, temperature,
        humidity, ph, rainfall -> crop label), 2200 rows, 22 crops.
Step 2: Train a RandomForestClassifier on it (replaces the previous
        DecisionTreeClassifier trained on synthetic per-crop ranges).

BUGFIX NOTES (see project README / chat write-up for full details):
  - The old version generated a *synthetic* dataset by sampling each
    feature from a hard-coded (N, P, K, ...) range per crop. Those ranges
    barely overlapped, so a shallow DecisionTreeClassifier could carve
    the feature space into a handful of near-pure regions. That produced
    predict_proba() outputs that were almost always exactly 1.0 for one
    class and 0.0 for every other class -- hence "confidence is wrong"
    and "alternative crops always show 0%". It also meant large chunks
    of the input space mapped to the *same* leaf/prediction, which is
    why moving a slider sometimes didn't change the result.
  - Fix: use the real, published Crop Recommendation dataset (2200 real
    samples, realistic overlapping feature distributions) and a
    RandomForestClassifier (an ensemble of many trees, each seeing a
    bootstrap sample + random feature subset). Averaging across many
    trees produces smooth, graded probabilities instead of 0/100 spikes,
    and the ensemble is far more sensitive to small input changes.
  - The model is now trained ONCE and cached to disk with joblib
    (model.pkl + model_meta.pkl). On every subsequent app startup the
    trained model is simply loaded from disk instead of being retrained,
    which is faster and 100% deterministic across worker processes.

Run directly to (re)build model.pkl / model_meta.pkl from crop_data.csv:
    python model/train_model.py
"""

import os

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score

RANDOM_SEED = 42

# Order matters: this is the exact column order the model is trained on,
# and app.py MUST build its prediction input using this same order.
FEATURE_KEYS = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]

HERE = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(HERE, "crop_data.csv")
MODEL_PATH = os.path.join(HERE, "model.pkl")
META_PATH = os.path.join(HERE, "model_meta.pkl")

# Small human-readable info card used by the frontend "crop info" feature.
# Keys match the 22 crop labels found in crop_data.csv exactly.
CROP_INFO = {
    "rice":        {"season": "Kharif (Monsoon)",  "water": "High",   "tip": "Needs standing water; grows well in clayey loam."},
    "maize":       {"season": "Kharif / Rabi",     "water": "Medium", "tip": "Prefers well-drained, fertile loamy soil."},
    "chickpea":    {"season": "Rabi (Winter)",     "water": "Low",    "tip": "Drought tolerant; avoid waterlogging."},
    "kidneybeans": {"season": "Kharif",             "water": "Medium", "tip": "Needs cool climate during flowering."},
    "pigeonpeas":  {"season": "Kharif",             "water": "Low",    "tip": "Deep-rooted, tolerates dry spells well."},
    "mothbeans":   {"season": "Kharif",             "water": "Very Low","tip": "Ideal for arid and semi-arid regions."},
    "mungbean":    {"season": "Kharif / Summer",    "water": "Low",    "tip": "Short duration crop, fixes soil nitrogen."},
    "blackgram":   {"season": "Kharif / Rabi",      "water": "Medium", "tip": "Sensitive to waterlogging."},
    "lentil":      {"season": "Rabi (Winter)",      "water": "Low",    "tip": "Grows best in cool, dry weather."},
    "pomegranate": {"season": "Year-round",         "water": "Low",    "tip": "Thrives in semi-arid climates."},
    "banana":      {"season": "Year-round",         "water": "High",   "tip": "Needs rich soil and frequent irrigation."},
    "mango":       {"season": "Perennial",          "water": "Medium", "tip": "Deep, well-drained soil preferred."},
    "grapes":      {"season": "Perennial",          "water": "Medium", "tip": "High potassium demand for fruit quality."},
    "watermelon":  {"season": "Summer",             "water": "High",   "tip": "Sandy loam soil with good drainage."},
    "muskmelon":   {"season": "Summer",             "water": "High",   "tip": "Warm climate, needs consistent moisture."},
    "apple":       {"season": "Perennial (Temperate)","water": "Medium","tip": "Requires cold winters for flowering."},
    "orange":      {"season": "Perennial",          "water": "Medium", "tip": "Sensitive to frost; well-drained soil."},
    "papaya":      {"season": "Year-round",         "water": "Medium", "tip": "Fast growing; avoid waterlogged soil."},
    "coconut":     {"season": "Perennial (Coastal)","water": "Medium", "tip": "Prefers sandy coastal soils."},
    "cotton":      {"season": "Kharif",             "water": "Medium", "tip": "Needs high nitrogen, long frost-free period."},
    "jute":        {"season": "Kharif",             "water": "High",   "tip": "Warm humid climate, alluvial soil."},
    "coffee":      {"season": "Perennial (Shade)",  "water": "Medium", "tip": "Grows best under partial shade, cool hills."},
}


def load_dataset() -> pd.DataFrame:
    """Load the real Crop Recommendation dataset and sanity-check its columns."""
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(
            f"Dataset not found at {DATA_PATH}. Expected crop_data.csv with "
            f"columns: {FEATURE_KEYS + ['label']}"
        )
    df = pd.read_csv(DATA_PATH)
    required_cols = FEATURE_KEYS + ["label"]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"crop_data.csv is missing required column(s): {missing}")
    if df[required_cols].isnull().any().any():
        raise ValueError("crop_data.csv contains missing values in required columns.")
    return df


def train_and_save(verbose: bool = True):
    """Step 2: Train RandomForestClassifier on the real dataset, evaluate it,
    and persist the trained model + metadata to disk with joblib."""
    df = load_dataset()

    # Explicit column order -> guarantees the model always sees features in
    # exactly FEATURE_KEYS order, both here and in app.py at prediction time.
    X = df[FEATURE_KEYS]
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=RANDOM_SEED, stratify=y
    )

    clf = RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_leaf=1,
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    clf.fit(X_train, y_train)

    test_predictions = clf.predict(X_test)
    test_accuracy = accuracy_score(y_test, test_predictions)

    # 5-fold cross validation across the whole dataset for a more robust
    # accuracy estimate than a single train/test split.
    cv_scores = cross_val_score(clf, X, y, cv=5, n_jobs=-1)
    cv_accuracy = float(cv_scores.mean())

    crop_list = sorted(y.unique().tolist())

    if verbose:
        print(f"[train_model] Trained RandomForestClassifier on {len(df)} real samples, "
              f"{len(crop_list)} crops, {len(FEATURE_KEYS)} features.")
        print(f"[train_model] Hold-out test accuracy: {test_accuracy * 100:.2f}%")
        print(f"[train_model] 5-fold CV accuracy: {cv_accuracy * 100:.2f}% "
              f"(+/- {cv_scores.std() * 100:.2f}%)")

    joblib.dump(clf, MODEL_PATH)
    joblib.dump(
        {"accuracy": test_accuracy, "cv_accuracy": cv_accuracy, "crop_list": crop_list},
        META_PATH,
    )
    if verbose:
        print(f"[train_model] Saved {MODEL_PATH} and {META_PATH}")

    return clf, test_accuracy, crop_list


def get_model():
    """Used by the Flask app at startup.

    Loads a previously-trained model from disk (model.pkl / model_meta.pkl)
    if present -- this is the normal path on every restart after the first
    run, and avoids retraining the model every time the server starts.
    If the cached files are missing or fail to load (e.g. very first run
    on a fresh clone), trains once and caches the result for next time.
    """
    if os.path.exists(MODEL_PATH) and os.path.exists(META_PATH):
        try:
            clf = joblib.load(MODEL_PATH)
            meta = joblib.load(META_PATH)
            print("[train_model] Loaded cached model from disk (skipped retraining).")
            return clf, meta["accuracy"], meta["crop_list"]
        except Exception as exc:  # noqa: BLE001 - corrupt cache should never crash the app
            print(f"[train_model] Could not load cached model ({exc!r}); retraining.")

    print("[train_model] No cached model found -- training now (one-time cost)...")
    return train_and_save()


if __name__ == "__main__":
    train_and_save()
