"""Synthetic sales database for a fictional car brand ("Velora").

Everything in here is invented: brand, models, dealers, prices and volumes.
The generator is seeded, so every build produces the same database.
"""

from __future__ import annotations

import random
import sqlite3
from pathlib import Path

DEFAULT_DB_PATH = Path("data") / "velora.db"
FIRST_MONTH = (2024, 1)
LAST_MONTH = (2026, 11)  # data freshness: the latest complete month
SEED = 42

MARKETS = [
    # market_id, market_name, region, currency, relative size, price factor
    (1, "Mexico", "Latin America", "MXN", 1.0, 1.04),
    (2, "Brazil", "Latin America", "BRL", 0.9, 1.10),
    (3, "India", "Asia Pacific", "INR", 0.8, 1.15),
    (4, "Japan", "Asia Pacific", "JPY", 1.3, 1.02),
    (5, "Australia", "Asia Pacific", "AUD", 1.1, 1.06),
    (6, "South Africa", "Middle East & Africa", "ZAR", 0.6, 1.08),
    (7, "United Arab Emirates", "Middle East & Africa", "AED", 0.7, 1.00),
    (8, "Canada", "North America", "CAD", 1.2, 1.03),
]

MODELS = [
    # model_id, model_name, segment, body_type, powertrain, base_price_eur, popularity
    (1, "Velora C3", "Compact", "Hatchback", "ICE", 38000, 1.6),
    (2, "Velora C3 e", "Compact", "Hatchback", "BEV", 44000, 0.9),
    (3, "Velora S5", "Sedan", "Sedan", "ICE", 56000, 1.3),
    (4, "Velora S5 Hybrid", "Sedan", "Sedan", "PHEV", 61000, 0.8),
    (5, "Velora X5", "SUV", "SUV", "ICE", 68000, 1.5),
    (6, "Velora X5 e", "SUV", "SUV", "BEV", 79000, 0.9),
    (7, "Velora X7", "SUV", "SUV", "PHEV", 95000, 0.7),
    (8, "Velora GT", "Sports", "Coupe", "ICE", 128000, 0.35),
    (9, "Velora GT e", "Sports", "Coupe", "BEV", 139000, 0.2),
    (10, "Velora Grand", "Luxury", "Sedan", "PHEV", 165000, 0.25),
]

DEALER_CITIES = {
    1: ["Mexico City", "Guadalajara", "Monterrey"],
    2: ["Sao Paulo", "Rio de Janeiro"],
    3: ["Mumbai", "Delhi", "Bengaluru"],
    4: ["Tokyo", "Osaka"],
    5: ["Sydney", "Melbourne"],
    6: ["Johannesburg", "Cape Town"],
    7: ["Dubai", "Abu Dhabi"],
    8: ["Toronto", "Vancouver", "Montreal"],
}

# Monthly seasonality (index 1..12): quarter-end pushes, quiet January and August.
SEASONALITY = {1: 0.75, 2: 0.9, 3: 1.2, 4: 0.95, 5: 1.0, 6: 1.15,
               7: 0.95, 8: 0.8, 9: 1.15, 10: 1.0, 11: 1.05, 12: 1.3}

# Powertrain trend per year: BEV grows, ICE slowly declines.
TREND = {
    "BEV": {2024: 0.6, 2025: 1.0, 2026: 1.5},
    "PHEV": {2024: 0.9, 2025: 1.0, 2026: 1.1},
    "ICE": {2024: 1.1, 2025: 1.0, 2026: 0.9},
}

SCHEMA_SQL = """
CREATE TABLE markets (
    market_id   INTEGER PRIMARY KEY,
    market_name TEXT NOT NULL,
    region      TEXT NOT NULL,
    currency    TEXT NOT NULL
);
CREATE TABLE models (
    model_id       INTEGER PRIMARY KEY,
    model_name     TEXT NOT NULL,
    segment        TEXT NOT NULL,
    body_type      TEXT NOT NULL,
    powertrain     TEXT NOT NULL,
    base_price_eur REAL NOT NULL
);
CREATE TABLE dealers (
    dealer_id   INTEGER PRIMARY KEY,
    dealer_name TEXT NOT NULL,
    market_id   INTEGER NOT NULL REFERENCES markets(market_id),
    city        TEXT NOT NULL
);
CREATE TABLE sales (
    sale_month  TEXT NOT NULL,      -- first day of the month, 'YYYY-MM-01'
    dealer_id   INTEGER NOT NULL REFERENCES dealers(dealer_id),
    model_id    INTEGER NOT NULL REFERENCES models(model_id),
    units       INTEGER NOT NULL,
    revenue_eur REAL NOT NULL,
    PRIMARY KEY (sale_month, dealer_id, model_id)
);
CREATE TABLE targets (
    year         INTEGER NOT NULL,
    market_id    INTEGER NOT NULL REFERENCES markets(market_id),
    model_id     INTEGER NOT NULL REFERENCES models(model_id),
    target_units INTEGER NOT NULL,
    PRIMARY KEY (year, market_id, model_id)
);
"""


def iter_months():
    year, month = FIRST_MONTH
    while (year, month) <= LAST_MONTH:
        yield year, month
        month += 1
        if month == 13:
            year, month = year + 1, 1


def _poisson(rng: random.Random, lam: float) -> int:
    """Small-lambda Poisson sampler (Knuth); good enough for dealer-level volumes."""
    if lam <= 0:
        return 0
    if lam > 60:  # normal approximation for larger volumes
        return max(0, round(rng.gauss(lam, lam ** 0.5)))
    limit, k, p = pow(2.718281828459045, -lam), 0, 1.0
    while True:
        p *= rng.random()
        if p <= limit:
            return k
        k += 1


def build_database(path: str | Path = DEFAULT_DB_PATH, overwrite: bool = False) -> Path:
    """Create the synthetic SQLite database and return its path."""
    path = Path(path)
    if path.exists():
        if not overwrite:
            return path
        path.unlink()
    path.parent.mkdir(parents=True, exist_ok=True)

    rng = random.Random(SEED)
    conn = sqlite3.connect(path)
    try:
        conn.executescript(SCHEMA_SQL)
        conn.executemany("INSERT INTO markets VALUES (?, ?, ?, ?)",
                         [m[:4] for m in MARKETS])
        conn.executemany("INSERT INTO models VALUES (?, ?, ?, ?, ?, ?)",
                         [m[:6] for m in MODELS])

        dealers = []
        dealer_id = 1
        for market_id, cities in DEALER_CITIES.items():
            for city in cities:
                weight = rng.uniform(0.7, 1.3)
                dealers.append((dealer_id, f"Velora {city}", market_id, city, weight))
                dealer_id += 1
        conn.executemany("INSERT INTO dealers VALUES (?, ?, ?, ?)",
                         [d[:4] for d in dealers])

        market_by_id = {m[0]: m for m in MARKETS}
        sales_rows = []
        expected_units: dict[tuple[int, int, int], float] = {}
        for year, month in iter_months():
            month_str = f"{year:04d}-{month:02d}-01"
            for d_id, _, market_id, _, weight in dealers:
                _, _, _, _, size, price_factor = market_by_id[market_id]
                for model_id, _, _, _, powertrain, price, popularity in MODELS:
                    lam = 6.0 * size * weight * popularity * SEASONALITY[month] * TREND[powertrain][year]
                    key = (year, market_id, model_id)
                    expected_units[key] = expected_units.get(key, 0.0) + lam
                    units = _poisson(rng, lam)
                    if units == 0:
                        continue
                    discount = rng.uniform(0.0, 0.08)
                    revenue = round(units * price * price_factor * (1 - discount), 2)
                    sales_rows.append((month_str, d_id, model_id, units, revenue))
        conn.executemany("INSERT INTO sales VALUES (?, ?, ?, ?, ?)", sales_rows)

        target_rows = []
        for (year, market_id, model_id), exp_units in sorted(expected_units.items()):
            if year == LAST_MONTH[0]:
                exp_units *= 12 / LAST_MONTH[1]  # targets are full-year figures
            target_rows.append((year, market_id, model_id, round(exp_units * rng.uniform(0.9, 1.12))))
        conn.executemany("INSERT INTO targets VALUES (?, ?, ?, ?)", target_rows)
        conn.commit()
    finally:
        conn.close()
    return path


def ensure_database(path: str | Path = DEFAULT_DB_PATH) -> Path:
    return build_database(path, overwrite=False)
