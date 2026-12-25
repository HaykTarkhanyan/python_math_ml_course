"""Video 14: today's public list prices of the same models on Azure, Bedrock, Google and OpenRouter.

No login and no key: every source is a public page or a public price API. Reads:
  - Azure:      https://prices.azure.com/api/retail/prices (region swedencentral)
  - Bedrock:    AWS's public price list for eu-north-1 (Stockholm), about 0.9 MB
  - Google:     the partner-model price page (HTML table)
  - OpenRouter: /api/v1/models/<model>/endpoints, one price per provider
Writes results/v14_prices.json (dollars per 1M tokens, with source and date).
A price that cannot be found stops the script: no old or guessed number is ever written.

Run (~20 s):
    ./ma/.venv/Scripts/python.exe llms/07_cloud_platforms/py_src/v14_prices.py
"""
import json
import logging
import sys
import time
from datetime import datetime
from pathlib import Path

import requests
from bs4 import BeautifulSoup

CH = Path(__file__).resolve().parents[1]
OUT = CH / "results" / "v14_prices.json"
(CH / "logs").mkdir(exist_ok=True)
log = logging.getLogger("v14_prices")

AZURE_URL = "https://prices.azure.com/api/retail/prices"
AZURE_REGION = "swedencentral"
AWS_URL = "https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonBedrock/current/eu-north-1/index.json"
GOOGLE_URL = "https://cloud.google.com/model-garden/partner-models/pricing"
OPENROUTER_URL = "https://openrouter.ai/api/v1/models/{model}/endpoints"
BROWSER = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}

# model -> (Azure meter for input, Azure meter for output), pay-per-token, "Global" deployment
AZURE_METERS = {
    "gpt-oss-120b": ("gpt-oss-120B Inp glbl Tokens", "gpt-oss-120B Outp glbl Tokens"),
    "gpt-oss-120b, EU data zone": ("gpt-oss-120B Inp DZone Tokens", "gpt-oss-120B Outp DZone Tokens"),
    "gpt-4.1-mini": ("gpt 4.1 mini Inp glbl Tokens", "gpt 4.1 mini Outp glbl Tokens"),
    "gpt-6-luna": ("6-luna ShortCo Inp Std Gl 1M Tokens", "6-luna ShortCo Opt Std Gl 1M Tokens"),
}
OPENROUTER_MODELS = {
    "gpt-oss-120b": "openai/gpt-oss-120b",
    "gpt-4.1-mini": "openai/gpt-4.1-mini",
    "gpt-6-luna": "openai/gpt-6-luna",
}


def get(url, **kw):
    reply = requests.get(url, headers=BROWSER, timeout=60, **kw)
    reply.raise_for_status()
    return reply


def azure_meter(name):
    found = get(AZURE_URL, params={"$filter": f"armRegionName eq '{AZURE_REGION}' and meterName eq '{name}'"}).json()["Items"]
    prices = {(i["retailPrice"], i["unitOfMeasure"]) for i in found if i["type"] == "Consumption"}
    if len(prices) != 1:
        raise RuntimeError(f"Azure meter {name!r}: expected one price, found {sorted(prices)}")
    price, unit = prices.pop()
    per_million = {"1K": 1000, "1M": 1}[unit]
    return round(price * per_million, 6)


def bedrock_price(price_list, usagetype):
    for sku, product in price_list["products"].items():
        if product["attributes"].get("usagetype") == usagetype:
            terms = price_list["terms"]["OnDemand"][sku].values()
            dimension = next(iter(next(iter(terms))["priceDimensions"].values()))
            if dimension["unit"] != "1K tokens":
                raise RuntimeError(f"{usagetype}: unexpected unit {dimension['unit']}")
            return round(float(dimension["pricePerUnit"]["USD"]) * 1000, 6)
    raise RuntimeError(f"Bedrock usage type {usagetype!r} not in the price list")


def google_price(html, model):
    # the row "gpt-oss-120b | Input | $0.09" is followed by "| | Output | $0.36"
    rows = [[c.get_text(" ", strip=True) for c in tr.find_all(["td", "th"])]
            for tr in BeautifulSoup(html, "html.parser").find_all("tr")]
    for i, row in enumerate(rows):
        if row[:2] == [model, "Input"]:
            nxt = rows[i + 1]
            j = nxt.index("Output")
            return float(row[2].strip("$")), float(nxt[j + 1].strip("$"))
    raise RuntimeError(f"no row for {model!r} on Google's price page")


def openrouter_prices(slug):
    endpoints = get(OPENROUTER_URL.format(model=slug)).json()["data"]["endpoints"]
    return [{"provider": e["provider_name"], "tag": e["tag"],
             "input": round(float(e["pricing"]["prompt"]) * 1e6, 6),
             "output": round(float(e["pricing"]["completion"]) * 1e6, 6),
             "tools": "tools" in (e.get("supported_parameters") or [])}
            for e in endpoints]


def main():
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    for h in (logging.StreamHandler(sys.stdout), logging.FileHandler(CH / "logs" / "v14_prices.log", encoding="utf-8")):
        h.setFormatter(fmt)
        log.addHandler(h)
    log.setLevel(logging.INFO)
    t0 = time.perf_counter()

    azure = {m: {"input": azure_meter(i), "output": azure_meter(o)} for m, (i, o) in AZURE_METERS.items()}
    log.info(f"Azure: {azure}")

    aws = get(AWS_URL).json()
    bedrock = {"gpt-oss-120b": {"input": bedrock_price(aws, "EUN1-gpt-oss-120b-input-tokens"),
                                "output": bedrock_price(aws, "EUN1-gpt-oss-120b-output-tokens")}}
    log.info(f"Bedrock, Stockholm: {bedrock} (list published {aws['publicationDate']})")

    g_in, g_out = google_price(get(GOOGLE_URL).text, "gpt-oss-120b")
    google = {"gpt-oss-120b": {"input": g_in, "output": g_out}}
    log.info(f"Google, global: {google}")

    openrouter = {m: openrouter_prices(slug) for m, slug in OPENROUTER_MODELS.items()}
    for m, rows in openrouter.items():
        cheap = min(rows, key=lambda r: r["input"] + r["output"])
        log.info(f"OpenRouter, {m}: {len(rows)} offers, cheapest {cheap['provider']} {cheap['input']} / {cheap['output']}")

    OUT.write_text(json.dumps({
        "date": f"{datetime.now():%Y-%m-%d %H:%M}",
        "unit": "US dollars per 1M tokens, list price, pay per token",
        "sources": {"azure": f"{AZURE_URL} ({AZURE_REGION})", "bedrock": AWS_URL, "google": GOOGLE_URL,
                    "openrouter": OPENROUTER_URL},
        "bedrock_list_published": aws["publicationDate"],
        "azure": azure, "bedrock": bedrock, "google": google, "openrouter": openrouter,
    }, indent=1), encoding="utf-8")
    log.info(f"wrote {OUT} in {time.perf_counter() - t0:.0f} s")


if __name__ == "__main__":
    main()
