"""
Batch 28: Crop Recommendation System
-------------------------------------
Step 3: Receive soil test parameters via sliders (web UI).
Step 4: Output recommended crop name.

Flask web app wrapping a scikit-learn RandomForestClassifier trained on
the real Crop Recommendation dataset: soil (N, P, K) and climate
(temperature, humidity, pH, rainfall) data for 22 crops.
Deployable on Windows / GitHub / Railway (or any WSGI host) without changes.
"""

import logging
import os
import traceback

import pandas as pd
from flask import Flask, jsonify, render_template, request

from model.train_model import CROP_INFO, FEATURE_KEYS, get_model

# ---------------------------------------------------------------------------
# Logging - prints useful debug info for every request instead of failing
# silently. Visible in the terminal / Railway logs.
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s] %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("crop-recommendation")

app = Flask(__name__)

# Load (or, on first run only, train + cache) the model once at startup and
# keep it + its metadata in memory for the lifetime of the process.
MODEL, ACCURACY, CROP_LIST = get_model()
FEATURE_ORDER = FEATURE_KEYS  # ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]

FEATURE_LIMITS = {
    "N": (0, 140),
    "P": (5, 145),
    "K": (5, 205),
    "temperature": (8, 44),
    "humidity": (10, 100),
    "ph": (3.5, 9.5),
    "rainfall": (20, 300),
}

# Presentation metadata for each slider: label, short symbol, unit, step size,
# a sensible starting value, and which visual group / color it belongs to.
FEATURE_META = {
    "N":           {"label": "Nitrogen",   "chem": "N",  "unit": "kg/ha", "group": "nutrient", "color": "n-color", "step": 1,   "default": 50},
    "P":           {"label": "Phosphorus", "chem": "P",  "unit": "kg/ha", "group": "nutrient", "color": "p-color", "step": 1,   "default": 50},
    "K":           {"label": "Potassium",  "chem": "K",  "unit": "kg/ha", "group": "nutrient", "color": "k-color", "step": 1,   "default": 50},
    "temperature": {"label": "Temperature","chem": "T",  "unit": "\u00b0C", "group": "climate",  "color": "c-color", "step": 0.5, "default": 25},
    "humidity":    {"label": "Humidity",   "chem": "H",  "unit": "%",     "group": "climate",  "color": "c-color", "step": 1,   "default": 70},
    "ph":          {"label": "Soil pH",    "chem": "pH", "unit": "",      "group": "climate",  "color": "c-color", "step": 0.1, "default": 6.5},
    "rainfall":    {"label": "Rainfall",   "chem": "R",  "unit": "mm",    "group": "climate",  "color": "c-color", "step": 1,   "default": 100},
}


def _build_slider_list():
    sliders = []
    for key in FEATURE_ORDER:
        meta = dict(FEATURE_META[key])
        lo, hi = FEATURE_LIMITS[key]
        meta["key"] = key
        meta["min"] = lo
        meta["max"] = hi
        sliders.append(meta)
    return sliders


SLIDERS = _build_slider_list()


@app.route("/")
def index():
    return render_template(
        "index.html",
        sliders=SLIDERS,
        feature_count=len(FEATURE_ORDER),
        accuracy=round(ACCURACY * 100, 1),
        crop_count=len(CROP_LIST),
    )


def _validate_payload(data):
    """Validate the incoming JSON body.

    Returns (values, error_message). `values` is an ordered dict of
    field -> float when valid; `error_message` is a human-readable string
    when invalid (values is None in that case).
    """
    if data is None:
        return None, "Request body must be valid JSON with a 'Content-Type: application/json' header."

    if not isinstance(data, dict):
        return None, "Request body must be a JSON object of feature readings."

    missing = [f for f in FEATURE_ORDER if f not in data]
    if missing:
        return None, f"Missing required field(s): {', '.join(missing)}."

    values = {}
    for f in FEATURE_ORDER:
        raw = data.get(f)
        try:
            # Reject booleans (True/False are technically floatable in Python
            # but are never a meaningful soil/climate reading).
            if isinstance(raw, bool):
                raise ValueError
            val = float(raw)
        except (TypeError, ValueError):
            return None, f"'{f}' must be a number (received: {raw!r})."

        if val != val:  # NaN check (NaN != NaN is True)
            return None, f"'{f}' must be a valid number, not NaN."
        if val in (float("inf"), float("-inf")):
            return None, f"'{f}' must be a finite number."

        lo, hi = FEATURE_LIMITS[f]
        if not (lo - 1e-6 <= val <= hi + 1e-6):
            return None, f"'{f}' must be between {lo} and {hi} (received: {val})."

        values[f] = val

    return values, None


@app.route("/api/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True)
    logger.info("POST /api/predict payload=%s", data)

    values, error = _validate_payload(data)
    if error:
        logger.warning("Rejected /api/predict request: %s", error)
        return jsonify({"error": error}), 400

    try:
        # Build the model input as a DataFrame with the exact same column
        # order/names used during training (FEATURE_KEYS) -- this guarantees
        # feature order can never silently drift between training and
        # inference, and avoids scikit-learn's "missing feature names"
        # warnings that would otherwise spam the server console.
        input_df = pd.DataFrame([values], columns=FEATURE_ORDER)

        probs = MODEL.predict_proba(input_df)[0]
        classes = MODEL.classes_
        ranked = sorted(zip(classes, probs), key=lambda t: t[1], reverse=True)

        top = []
        for crop, prob in ranked[:3]:
            info = CROP_INFO.get(crop, {})
            top.append(
                {
                    "crop": crop,
                    "confidence": round(float(prob) * 100, 1),
                    "season": info.get("season", "\u2014"),
                    "water": info.get("water", "\u2014"),
                    "tip": info.get("tip", ""),
                }
            )

        logger.info(
            "Prediction OK: top=%s (%.1f%%)", top[0]["crop"], top[0]["confidence"]
        )
        return jsonify({"input": values, "predictions": top})

    except Exception:
        # Never let an unexpected error crash the request or return an HTML
        # error page -- always respond with valid JSON so the frontend can
        # show a clean error message instead of failing silently.
        logger.error("Unhandled error during prediction:\n%s", traceback.format_exc())
        return jsonify({"error": "Something went wrong while analyzing the soil data. Please try again."}), 500


@app.route("/api/health")
def health():
    return jsonify({"status": "ok", "model_accuracy": round(ACCURACY * 100, 1), "crops": len(CROP_LIST)})


# ---------------------------------------------------------------------------
# Global error handlers - guarantee that *every* response (including ones
# Flask itself generates for unmatched routes, bad methods, or unexpected
# server errors) is valid JSON, never Flask's default HTML error page.
# ---------------------------------------------------------------------------
@app.errorhandler(404)
def not_found(e):
    return jsonify({"error": "Not found."}), 404


@app.errorhandler(405)
def method_not_allowed(e):
    return jsonify({"error": "Method not allowed."}), 405


@app.errorhandler(500)
def server_error(e):
    logger.error("Unhandled 500 error:\n%s", traceback.format_exc())
    return jsonify({"error": "Internal server error."}), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    debug_mode = os.environ.get("FLASK_DEBUG", "0") == "1"
    logger.info("Starting Crop Recommendation server on port %s (debug=%s)", port, debug_mode)
    app.run(host="0.0.0.0", port=port, debug=debug_mode)
