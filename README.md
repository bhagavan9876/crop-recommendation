# 🌾 Crop Recommendation System — Batch 28

A web app that recommends the ideal crop for a field based on its **soil nutrients (Nitrogen, Phosphorus, Potassium)** and **climate conditions (temperature, humidity, pH, rainfall)**, using a **scikit-learn Decision Tree Classifier**.

Live demo: _add your Railway URL here after deploying_

## How it works

| Step | What happens |
|------|---------------|
| 1 | A dataset `[N, P, K, temperature, humidity, ph, rainfall] → crop` is generated from realistic agronomic requirement ranges for 22 crops (`model/train_model.py`). |
| 2 | A `DecisionTreeClassifier` is trained on the dataset at app startup (~91% hold-out accuracy). |
| 3 | The web UI exposes all 7 readings as interactive sliders, grouped into **Soil nutrients** and **Climate & pH**. |
| 4 | The app outputs the recommended crop name, a confidence score, two runner-up crops, and quick agronomic info (season, water need, growing tip). |

## Features

- 🎚️ Live sliders for all 7 inputs (N, P, K, temperature, humidity, pH, rainfall) with instant (debounced) prediction
- ⌨️ Each slider has an editable number box next to it — type an exact value instead of dragging
- 🧪 Signature **soil core sample** visual — animated N/P/K bands
- 🌤️ Live **climate readout strip** (temperature, humidity, pH, rainfall) next to the core
- 🥇 Top recommendation with a confidence bar
- 🥈 Two runner-up crop suggestions
- ℹ️ Crop info card: growing season, water requirement, agronomy tip
- 📊 Model accuracy + crop/feature counts shown on the homepage
- 🔌 `/api/predict` JSON API and `/api/health` health-check endpoint
- 📱 Responsive, dark "soil lab" themed UI, no external JS framework needed

## Project structure

```
crop-recommendation-system/
├── app.py                 # Flask app + API routes
├── model/
│   └── train_model.py     # Dataset generation + Decision Tree training
├── templates/
│   └── index.html
├── static/
│   ├── style.css
│   └── script.js
├── requirements.txt
├── Procfile                # for Railway/Heroku-style process launch
├── railway.json             # explicit Railway build/start config
└── .gitignore
```

## Run locally

```bash
git clone https://github.com/<your-username>/crop-recommendation-system.git
cd crop-recommendation-system
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Visit `http://localhost:5000`.

Optional — regenerate the standalone dataset/model files for inspection:

```bash
python model/train_model.py     # writes model/crop_data.csv and model/model.pkl
```

## Deploy to GitHub + Railway (permanent link)

1. **Push to GitHub**
   ```bash
   git init
   git add .
   git commit -m "Crop Recommendation System"
   git branch -M main
   git remote add origin https://github.com/<your-username>/crop-recommendation-system.git
   git push -u origin main
   ```

2. **Deploy on Railway**
   - Go to [railway.app](https://railway.app) → **New Project** → **Deploy from GitHub repo**
   - Select your `crop-recommendation-system` repo
   - Railway auto-detects Python via Nixpacks and reads `railway.json` / `Procfile` to run:
     `gunicorn app:app --bind 0.0.0.0:$PORT`
   - No environment variables are required — Railway injects `$PORT` automatically
   - Once deployed, open **Settings → Networking → Generate Domain** to get your permanent public URL

3. **Update this README** with your live Railway URL once you have it, for your project submission.

## API reference

**POST** `/api/predict`
```json
{ "N": 90, "P": 42, "K": 43, "temperature": 23, "humidity": 82, "ph": 6.5, "rainfall": 220 }
```
Response:
```json
{
  "input": { "N": 90, "P": 42, "K": 43, "temperature": 23, "humidity": 82, "ph": 6.5, "rainfall": 220 },
  "predictions": [
    { "crop": "rice", "confidence": 91.7, "season": "Kharif (Monsoon)", "water": "High", "tip": "..." },
    { "crop": "jute", "confidence": 5.2, "season": "Kharif", "water": "High", "tip": "..." },
    { "crop": "maize", "confidence": 3.1, "season": "Kharif / Rabi", "water": "Medium", "tip": "..." }
  ]
}
```

**GET** `/api/health` → `{ "status": "ok", "model_accuracy": 96.4 }`

## Tech stack

Flask · scikit-learn · pandas · numpy · gunicorn · vanilla HTML/CSS/JS

---
Built for **Batch 28: Crop Recommendation System** college project.
