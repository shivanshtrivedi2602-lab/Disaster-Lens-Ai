
"""
Weather module for Disaster Lens AI.
Fetches current weather from OpenWeatherMap.
"""

import os
from pathlib import Path

import requests
from dotenv import load_dotenv

# Load environment variables from project folder
BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env.example", override=True)

API_URL = "https://api.openweathermap.org/data/2.5/weather"


def get_weather(city):

    api_key = os.getenv("OPENWEATHER_API_KEY", "").strip()

    if not api_key:
        return {
            "ok": False,
            "error": "No API key found. Check .env.example."
        }

    try:
        response = requests.get(
            API_URL,
            params={
                "q": city,
                "appid": api_key,
                "units": "metric"
            },
            timeout=8
        )

        if response.status_code == 401:
            return {
                "ok": False,
                "error": "API key rejected. Check your OpenWeatherMap key."
            }

        if response.status_code == 404:
            return {
                "ok": False,
                "error": f"City '{city}' not found."
            }

        response.raise_for_status()
        data = response.json()

        rain = data.get("rain", {})
        rainfall = rain.get("1h", rain.get("3h"))

        return {
            "ok": True,
            "city": data["name"],
            "country": data.get("sys", {}).get("country", ""),
            "temperature": data["main"]["temp"],
            "feels_like": data["main"].get("feels_like"),
            "humidity": data["main"]["humidity"],
            "condition": data["weather"][0]["main"],
            "description": data["weather"][0]["description"].title(),
            "rainfall": rainfall
        }

    except requests.exceptions.Timeout:
        return {
            "ok": False,
            "error": "Weather service timed out."
        }

    except requests.exceptions.RequestException as e:
        return {
            "ok": False,
            "error": f"Weather API error: {e}"
        }

    except (ValueError, KeyError, IndexError):
        return {
            "ok": False,
            "error": "Unexpected weather response."
        }
