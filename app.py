"""
app.py - Flask application for Disaster Lens AI.
Run with:  python app.py   then open http://localhost:5000
"""
import os
from datetime import date

from dotenv import load_dotenv
from flask import Flask, render_template, request

load_dotenv()  # reads OPENWEATHER_API_KEY from the .env file

from algorithms import (GRAPH, NAMES, allocate_ambulances, compare_routes,
                        road_cost, validate_data)
from data import (AREAS, COORDS, DEFAULT_AMBULANCES, HOSPITAL_ID, HOSPITAL_NAME,
                  MAX_AMBULANCES, ROADS)
from weather import get_weather
import ml_model

app = Flask(__name__)
validate_data()  # stop immediately if the sample data is inconsistent

# Train the ML model only if the saved files are missing (normally they already exist).
try:
    ml_model.ensure_model()
except Exception as error:  # the rest of the site must still work
    print("ML model could not be prepared:", error)

AREA_BY_ID = {a["id"]: a for a in AREAS}
SEVERITY_NUMBER = {"Low": 1, "Medium": 2, "High": 3}

NAV = [
    ("home", "Home", "home"),
    ("weather", "Weather", "cloud"),
    ("locations", "Disaster Locations", "pin"),
    ("roads", "Road Network", "road"),
    ("routes", "Route Planning", "route"),
    ("ml", "AI Prediction / ML Model", "cpu"),
    ("ambulances", "Ambulance Allocation", "pulse"),
]


@app.context_processor
def inject_globals():
    return {"nav": NAV, "year": date.today().year}


# ---------------------------------------------------------------------------
# Map drawing helper: converts km coordinates into SVG pixel positions
# ---------------------------------------------------------------------------
def map_data(routes=None):
    width, height, pad = 640, 520, 50
    xs = [c[0] for c in COORDS.values()]
    ys = [c[1] for c in COORDS.values()]
    scale = min((width - 2 * pad) / (max(xs) - min(xs)),
                (height - 2 * pad) / (max(ys) - min(ys)))

    def pos(node):
        x, y = COORDS[node]
        return (round(pad + (x - min(xs)) * scale, 1),
                round(height - pad - (y - min(ys)) * scale, 1))   # flip y axis

    edges = [{"p1": pos(a), "p2": pos(b), "distance": d, "traffic": t}
             for a, b, d, t in ROADS]
    nodes = []
    for node in COORDS:
        severity = AREA_BY_ID[node]["severity"] if node in AREA_BY_ID else "Hospital"
        nodes.append({"id": node, "label": "+" if node == HOSPITAL_ID else node,
                      "name": NAMES[node], "pos": pos(node), "severity": severity})
    route_lines = []
    for r in routes or []:
        points = " ".join(f"{x},{y}" for x, y in (pos(n) for n in r["path"]))
        route_lines.append({"key": r["key"], "label": r["label"], "points": points})
    return {"w": width, "h": height, "edges": edges, "nodes": nodes, "routes": route_lines}


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------
@app.route("/")
def home():
    stats = {
        "areas": len(AREAS),
        "population": sum(a["population"] for a in AREAS),
        "high": sum(1 for a in AREAS if a["severity"] == "High"),
        "roads": len(ROADS),
    }
    return render_template("home.html", stats=stats, default_ambulances=DEFAULT_AMBULANCES)


@app.route("/weather")
def weather():
    city = request.args.get("city", "").strip() or os.getenv("DEFAULT_CITY", "Delhi")
    return render_template("weather.html", city=city, result=get_weather(city))


@app.route("/locations")
def locations():
    return render_template("locations.html", areas=AREAS, hospital=HOSPITAL_NAME)


@app.route("/roads")
def roads():
    rows = [{"a": NAMES[a], "b": NAMES[b], "distance": d, "traffic": t,
             "cost": road_cost(d, t)} for a, b, d, t in ROADS]
    return render_template("roads.html", rows=rows, graph_map=map_data(),
                           total_km=sum(r["distance"] for r in rows))


@app.route("/routes")
def routes():
    start = request.args.get("area", "C")
    if start not in AREA_BY_ID:
        start = "C"
    results = compare_routes(start)
    return render_template("routes.html", areas=AREAS, area=AREA_BY_ID[start],
                           results=results, graph_map=map_data(results),
                           hospital=HOSPITAL_NAME)


@app.route("/ambulances")
def ambulances():
    error = None
    raw = request.args.get("total", str(DEFAULT_AMBULANCES)).strip()
    try:
        total = int(raw)
        if not 1 <= total <= MAX_AMBULANCES:
            raise ValueError
    except ValueError:
        error = f"Please enter a whole number between 1 and {MAX_AMBULANCES}."
        total = DEFAULT_AMBULANCES
    # ML step: predict a priority for each area (falls back to severity if the model fails)
    predictions, ml_ok = {}, True
    try:
        for area in AREAS:
            predictions[area["id"]] = ml_model.predict_priority({
                "Population": area["population"], "Severity": SEVERITY_NUMBER[area["severity"]],
                "Rainfall": area["rainfall"], "Temperature": area["temperature"],
                "Humidity": area["humidity"]})
    except Exception:
        predictions, ml_ok = {}, False
    # Allocation step: uses the predicted priorities
    rows = allocate_ambulances(total, predictions)
    return render_template("ambulances.html", rows=rows, total=total, error=error, ml_ok=ml_ok,
                           allocated=sum(r["ambulances"] for r in rows),
                           max_amb=MAX_AMBULANCES)


@app.route("/ml", methods=["GET", "POST"])
def ml():
    form = request.form if request.method == "POST" else {
        "population": 15000, "severity": 2, "rainfall": 60, "temperature": 30, "humidity": 70}
    prediction, errors, warnings = None, [], []
    try:
        metrics = ml_model.get_metrics()
    except Exception as error:
        return render_template("ml.html", metrics=None, load_error=str(error), form=form,
                               prediction=None, errors=[], warnings=[])
    if request.method == "POST":
        values, errors, warnings = ml_model.validate_inputs(request.form)
        if not errors:
            prediction = ml_model.predict_priority(values)
    return render_template("ml.html", metrics=metrics, load_error=None, form=form,
                           prediction=prediction, errors=errors, warnings=warnings)


if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=5000)
