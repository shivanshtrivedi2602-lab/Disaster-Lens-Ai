"""
tests.py - quick self-checks. Run with:  python tests.py
Checks the algorithms against brute force, ambulance totals, weather handling
and that every page loads.
"""
from unittest.mock import MagicMock, patch

import requests

from algorithms import (GRAPH, allocate_ambulances, astar, bfs, compare_routes,
                        road_cost, route_details, validate_data)
from app import app
from data import AREAS, HOSPITAL_ID, TRAFFIC_MULTIPLIER
from weather import get_weather
import ml_model


def all_simple_paths(start, goal, path=None):
    """Brute force: every loop-free path (the graph is tiny, so this is fast)."""
    path = path or [start]
    if start == goal:
        yield path
        return
    for nxt in GRAPH[start]:
        if nxt not in path:
            yield from all_simple_paths(nxt, goal, path + [nxt])


def test_algorithms():
    validate_data()
    for area in AREAS:
        s = area["id"]
        every = [route_details(p) for p in all_simple_paths(s, HOSPITAL_ID)]
        min_hops = min(r["hops"] for r in every)
        min_cost = min(r["cost"] for r in every)

        b_path, _ = bfs(s)
        a_path, _ = astar(s)
        b, a = route_details(b_path), route_details(a_path)
        assert b["hops"] == min_hops, f"BFS not fewest roads for {s}"
        assert a["cost"] == min_cost, f"A* not minimum cost for {s}"

        # hand-recompute cost/distance of A* result from the raw graph
        dist = sum(GRAPH[u][v]["distance"] for u, v in zip(a_path, a_path[1:]))
        cost = sum(GRAPH[u][v]["distance"] * TRAFFIC_MULTIPLIER[GRAPH[u][v]["traffic"]]
                   for u, v in zip(a_path, a_path[1:]))
        assert (dist, cost) == (a["distance"], a["cost"])
        for r in compare_routes(s):
            assert r["path"][0] == s and r["path"][-1] == HOSPITAL_ID
        print(f"  {s}: paths={len(every):2d}  BFS hops={b['hops']} cost={b['cost']:<5} | "
              f"A* hops={a['hops']} cost={a['cost']:<5} (min {min_cost})")
    print("algorithms OK (BFS = fewest roads, A* = brute-force minimum cost)")


def test_ambulances():
    for total in list(range(1, 60)) + [100, 250, 500]:
        rows = allocate_ambulances(total)
        got = sum(r["ambulances"] for r in rows)
        assert got == total, (total, got)
        assert all(r["ambulances"] >= 0 for r in rows)
        if total >= len(AREAS):
            assert all(r["ambulances"] >= 1 for r in rows)
    rows = allocate_ambulances(30)
    print("  30 ambulances ->", {r["area"]["id"]: r["ambulances"] for r in rows})
    print("ambulances OK (total never exceeded, always exact)")


def test_ml():
    import joblib, numpy as np, pandas as pd
    from sklearn.metrics import accuracy_score
    from sklearn.model_selection import train_test_split
    first = ml_model.train_and_save()
    second = ml_model.train_and_save()                      # retrain -> identical (fixed seeds)
    assert first["accuracy"] == second["accuracy"], "not reproducible"
    m = ml_model.get_metrics()
    assert m["total"] == m["train"] + m["test"] and 500 <= m["total"] <= 1000
    assert m["train"] == 640 and m["test"] == 160
    assert all(m["class_counts_train"][c] > 0 and m["class_counts_test"][c] > 0 for c in m["labels"])

    # independent recomputation of the metrics from the saved model + scaler
    df = pd.read_csv(ml_model.DATA_CSV, comment="#")
    Xtr, Xte, ytr, yte = train_test_split(df[ml_model.FEATURES], df["Priority"], test_size=0.2,
                                          random_state=42, stratify=df["Priority"])
    model, scaler = joblib.load(ml_model.MODEL_PATH), joblib.load(ml_model.SCALER_PATH)
    assert np.allclose(scaler.mean_, Xtr.mean().values), "scaler was not fitted on train only"
    assert not np.allclose(scaler.mean_, df[ml_model.FEATURES].mean().values), "scaler saw all data"
    acc = accuracy_score(yte, model.predict(scaler.transform(Xte)))
    assert abs(acc - m["accuracy"]) < 1e-12
    assert sum(map(sum, m["confusion_matrix"])) == m["test"]

    # predictions react to the inputs and the probabilities add up to 1
    low = ml_model.predict_priority({"Population": 800, "Severity": 1, "Rainfall": 5, "Temperature": 25, "Humidity": 45})
    high = ml_model.predict_priority({"Population": 28000, "Severity": 3, "Rainfall": 150, "Temperature": 40, "Humidity": 85})
    assert low["label"] == "Low" and high["label"] == "High", (low, high)
    for p in (low, high):
        assert abs(sum(p["probabilities"].values()) - 1) < 1e-9
    # validation
    _, errs, _ = ml_model.validate_inputs({"population": "abc", "severity": "5", "rainfall": "", "temperature": "99", "humidity": "-3"})
    assert len(errs) == 5, errs
    vals, errs, warns = ml_model.validate_inputs({"population": "50000", "severity": "2", "rainfall": "60", "temperature": "30", "humidity": "70"})
    assert not errs and warns
    print(f"  accuracy {m['accuracy']:.3f}, low-> {low['label']} {low['confidence']:.2f}, high-> {high['label']} {high['confidence']:.2f}")
    print("ml OK (reproducible, stratified, no leakage, metrics recomputed independently, validation)")


def test_ml_allocation():
    from app import SEVERITY_NUMBER
    preds = {a["id"]: ml_model.predict_priority({"Population": a["population"], "Severity": SEVERITY_NUMBER[a["severity"]],
             "Rainfall": a["rainfall"], "Temperature": a["temperature"], "Humidity": a["humidity"]}) for a in AREAS}
    for total in list(range(1, 80)) + [500]:
        rows = allocate_ambulances(total, preds)
        assert sum(r["ambulances"] for r in rows) == total
    rows = allocate_ambulances(30, preds)
    print("  area: ML priority -> ambulances:", {r["area"]["id"]: (r["priority"], r["ambulances"]) for r in rows})
    print("ml allocation OK")


def fake(status, body=None):
    m = MagicMock()
    m.status_code = status
    m.json.return_value = body
    return m


def test_weather():
    with patch.dict("os.environ", {"OPENWEATHER_API_KEY": ""}):
        assert not get_weather("Delhi")["ok"]
    env = {"OPENWEATHER_API_KEY": "abc"}
    ok_body = {"name": "Delhi", "sys": {"country": "IN"}, "main": {"temp": 31.2, "humidity": 40, "feels_like": 33},
               "weather": [{"main": "Haze", "description": "haze"}]}
    with patch.dict("os.environ", env):
        with patch("weather.requests.get", return_value=fake(200, ok_body)):
            r = get_weather("Delhi")
            assert r["ok"] and r["rainfall"] is None and r["humidity"] == 40
        with patch("weather.requests.get", return_value=fake(200, {**ok_body, "rain": {"1h": 2.5}})):
            assert get_weather("Delhi")["rainfall"] == 2.5
        for status in (401, 404, 500):
            with patch("weather.requests.get", return_value=fake(status)):
                assert not get_weather("x")["ok"]
        with patch("weather.requests.get", side_effect=requests.exceptions.Timeout):
            assert not get_weather("x")["ok"]
        with patch("weather.requests.get", side_effect=requests.exceptions.ConnectionError):
            assert not get_weather("x")["ok"]
        with patch("weather.requests.get", return_value=fake(200, {"junk": 1})):
            assert not get_weather("x")["ok"]
    print("weather OK (success, no rain, no key, 401, 404, 500, timeout, offline, bad JSON)")


def test_pages():
    client = app.test_client()
    urls = ["/", "/weather", "/locations", "/roads", "/routes", "/ambulances",
            "/routes?area=A", "/routes?area=zzz", "/ambulances?total=abc", "/ambulances?total=0",
            "/ambulances?total=9", "/ml", "/static/css/style.css", "/static/js/main.js"]
    urls += [f"/routes?area={a['id']}" for a in AREAS]
    for u in urls:
        res = client.get(u)
        assert res.status_code == 200, (u, res.status_code)
        if not u.startswith("/static"):
            assert b"/static/css/style.css" in res.data, u
    good = {"population": "15000", "severity": "3", "rainfall": "80", "temperature": "30", "humidity": "70"}
    res = client.post("/ml", data=good)
    assert res.status_code == 200 and b"MODEL PREDICTION" in res.data
    res = client.post("/ml", data={**good, "population": "x"})
    assert res.status_code == 200 and b"must be a number" in res.data
    print(f"pages OK ({len(urls)} URLs return 200, CSS linked on every page)")


if __name__ == "__main__":
    test_algorithms()
    test_ambulances()
    test_weather()
    test_ml()
    test_ml_allocation()
    test_pages()
    print("ALL TESTS PASSED")
