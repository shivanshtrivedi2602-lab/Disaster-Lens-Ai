"""
data.py - ALL sample data for Disaster Lens AI lives in this one file.

Everything here is fixed (hand-written, not random), so the results are the
same every time the project is demonstrated.
"""

# ---------------------------------------------------------------------------
# Central hospital (the destination of every route)
# ---------------------------------------------------------------------------
HOSPITAL_ID = "HOSP"
HOSPITAL_NAME = "Central Hospital"

# ---------------------------------------------------------------------------
# 9 disaster areas (Area A ... Area I)
# rainfall (mm), temperature (C) and humidity (%) are fixed SAMPLE conditions for each
# area. They are the extra inputs the ML model needs to predict a priority level.
# ---------------------------------------------------------------------------
AREAS = [
    {"id": "A", "name": "Area A", "disaster": "Flood",      "population": 12000, "severity": "Medium", "rainfall": 85, "temperature": 27, "humidity": 82},
    {"id": "B", "name": "Area B", "disaster": "Fire",       "population": 4500,  "severity": "High", "rainfall": 0, "temperature": 41, "humidity": 25},
    {"id": "C", "name": "Area C", "disaster": "Earthquake", "population": 18000, "severity": "High", "rainfall": 12, "temperature": 29, "humidity": 60},
    {"id": "D", "name": "Area D", "disaster": "Flood",      "population": 8000,  "severity": "Low", "rainfall": 60, "temperature": 26, "humidity": 78},
    {"id": "E", "name": "Area E", "disaster": "Fire",       "population": 6500,  "severity": "Medium", "rainfall": 2, "temperature": 38, "humidity": 30},
    {"id": "F", "name": "Area F", "disaster": "Earthquake", "population": 22000, "severity": "High", "rainfall": 8, "temperature": 31, "humidity": 55},
    {"id": "G", "name": "Area G", "disaster": "Flood",      "population": 3000,  "severity": "Low", "rainfall": 45, "temperature": 25, "humidity": 75},
    {"id": "H", "name": "Area H", "disaster": "Fire",       "population": 7500,  "severity": "Medium", "rainfall": 1, "temperature": 39, "humidity": 28},
    {"id": "I", "name": "Area I", "disaster": "Earthquake", "population": 9500,  "severity": "High", "rainfall": 15, "temperature": 30, "humidity": 58},
]

# ---------------------------------------------------------------------------
# Road network: (from, to, distance in km, traffic condition)
# Roads are two-way. 16 roads, many alternative routes to the hospital.
# ---------------------------------------------------------------------------
ROADS = [
    ("A", "B", 4, "Low"),
    ("A", "D", 6, "Medium"),
    ("B", "C", 5, "High"),
    ("B", "E", 3, "Low"),
    ("C", "F", 5, "Medium"),
    ("D", "E", 5, "Medium"),
    ("D", "G", 7, "Low"),
    ("E", "F", 5, "Low"),
    ("E", "G", 8, "Medium"),
    ("E", "HOSP", 6, "High"),
    ("F", "HOSP", 6, "Low"),
    ("F", "I", 6, "Medium"),
    ("G", "HOSP", 5, "Low"),
    ("G", "H", 6, "Medium"),
    ("H", "HOSP", 7, "Medium"),
    ("I", "HOSP", 4, "Medium"),
]

# Traffic multiplier:  road cost = distance x multiplier
TRAFFIC_MULTIPLIER = {"Low": 1, "Medium": 1.5, "High": 2}

# ---------------------------------------------------------------------------
# Map coordinates in km (x, y). Used for two things only:
#   1. drawing the network map
#   2. the A* heuristic (straight-line distance to the hospital)
# Every road length above is >= the straight-line distance between its two
# ends (checked in validate_data), which is what makes the heuristic safe.
# ---------------------------------------------------------------------------
COORDS = {
    "A": (1, 9),
    "B": (4, 6.5),
    "C": (8, 4),
    "D": (0, 7),
    "E": (3, 4),
    "F": (6, 0),
    "G": (-4, 3),
    "H": (-5, -2),
    "I": (2, -3),
    "HOSP": (0, 0),
}

# ---------------------------------------------------------------------------
# "Normal Route": the ordinary route people usually take (the main roads).
# Written by hand, and validated to make sure every road really exists.
# ---------------------------------------------------------------------------
NORMAL_ROUTES = {
    "A": ["A", "D", "G", "HOSP"],
    "B": ["B", "E", "HOSP"],
    "C": ["C", "B", "E", "HOSP"],
    "D": ["D", "G", "HOSP"],
    "E": ["E", "HOSP"],
    "F": ["F", "HOSP"],
    "G": ["G", "HOSP"],
    "H": ["H", "HOSP"],
    "I": ["I", "HOSP"],
}

# ---------------------------------------------------------------------------
# Ambulance allocation settings
# ---------------------------------------------------------------------------
SEVERITY_WEIGHT = {"Low": 1, "Medium": 2, "High": 3}
DEFAULT_AMBULANCES = 30
MAX_AMBULANCES = 500
