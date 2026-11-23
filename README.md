# Disaster Lens AI – Disaster Resource Planning Simulator

Flask website: weather, disaster areas, road network, route planning (Normal / BFS / A*) and rule-based ambulance allocation.

## Run
```
pip install -r requirements.txt
copy .env.example .env        (Windows)   |   cp .env.example .env   (Mac/Linux)
# edit .env and paste your OpenWeatherMap key
python app.py
```
Open http://localhost:5000. The site works without a key; only the Weather page shows a friendly error.

Self-check: `python tests.py`

## Files
| File | Purpose |
|---|---|
| `data.py` | ALL sample data (areas, roads, coordinates, normal routes, weights) |
| `algorithms.py` | graph, BFS, A*, route cost, ambulance allocation |
| `weather.py` | OpenWeatherMap call + error handling |
| `app.py` | Flask routes |
| `templates/`, `static/` | pages, one shared `style.css`, tiny `main.js` |



## ML module (Logistic Regression)
- `generate_dataset.py` -> `disaster_data.csv` (800 SYNTHETIC records, fixed seed 42)
- `ml_model.py` -> trains once, saves `saved_model.pkl`, `scaler.pkl`, `metrics.json`; the website only loads them
- Retrain manually: `python ml_model.py` (results are identical every time)
- Page: **AI Prediction / ML Model** (metrics, confusion matrix, live predictor). The Ambulance page uses the model's predicted priority.
- Predictions come from synthetic data: academic demo only.
