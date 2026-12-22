"""The agent's two tools (video 05), with shorter timeouts: a visitor is waiting."""
import requests
from tavily import TavilyClient

from agent_app import config

GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
web = requests.Session()                    # keeps the connection open: a new one for every request is slow


def get_json(url, params):
    reply = web.get(url, params=params, timeout=config.TOOL_TIMEOUT)
    reply.raise_for_status()                # an error page is not a forecast
    return reply.json()


def get_weather(city, date=None, hour=9):
    # 1. city name -> coordinates
    found = get_json(GEOCODING_URL, {"name": city, "count": 1})
    if not found.get("results"):
        return {"error": f"no city called {city!r}"}
    place = found["results"][0]

    # 2. coordinates -> weather
    weather = get_json(FORECAST_URL, {
        "latitude": place["latitude"],
        "longitude": place["longitude"],
        "timezone": "auto",
        "forecast_days": 16,
        "current": "temperature_2m,precipitation,cloud_cover_low,visibility",
        "hourly": "temperature_2m,precipitation_probability,cloud_cover_low,visibility",
    })

    # 3a. no date: the reading right now
    if not date:
        now = weather["current"]
        return {
            "city": place["name"],
            "when": now["time"],
            "temperature_c": now["temperature_2m"],
            "precipitation_mm": now["precipitation"],
            "low_cloud_pct": now["cloud_cover_low"],
            "visibility_km": round(now["visibility"] / 1000, 1),
        }

    # 3b. a date: that hour of the forecast
    when = f"{date}T{int(hour):02d}:00"
    hourly = weather["hourly"]
    if when not in hourly["time"]:
        return {"error": f"no forecast for {when}: only today and the next 15 days"}
    i = hourly["time"].index(when)
    return {
        "city": place["name"],
        "when": when,
        "temperature_c": hourly["temperature_2m"][i],
        "rain_chance_pct": hourly["precipitation_probability"][i],
        "low_cloud_pct": hourly["cloud_cover_low"][i],
        "visibility_km": round(hourly["visibility"][i] / 1000, 1),
    }


def web_search(query):
    pages = TavilyClient(api_key=config.TAVILY_KEY).search(query, max_results=3)["results"]
    return [{"title": page["title"], "url": page["url"], "text": page["content"][:500]} for page in pages]


RUN_TOOL = {"get_weather": get_weather}
TOOLS = [{
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Weather in a city: right now if no date is given, or the forecast for a date and hour.",
        "parameters": {
            "type": "object",
            "properties": {
                "city": {"type": "string", "description": "city name in English"},
                "date": {"type": "string", "description": "YYYY-MM-DD, only for a forecast"},
                "hour": {"type": "integer", "description": "0-23, local time, only with a date"},
            },
            "required": ["city"],
        },
    },
}]

if config.TAVILY_KEY:                       # no key, no tool: the model is never offered what cannot work
    RUN_TOOL["web_search"] = web_search
    TOOLS.append({
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search the web for current facts, news or schedules. Returns the top 3 pages.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        },
    })
