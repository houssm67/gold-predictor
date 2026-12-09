"""Central configuration: paths, symbols, series and split dates."""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
DATA_SAMPLE = ROOT / "data" / "sample"
REPORTS = ROOT / "reports"

SYMBOL = "PAXGUSDT"
BINANCE_KLINES_URL = "https://api.binance.com/api/v3/klines"
# Binance listed PAXG/USDT in 2020; we request from well before that and let the API trim.
PRICE_START = "2020-01-01"

# FRED daily series. Values for calendar day t are lagged by one day before use
# (see features.py), so publication timing cannot leak.
FRED_SERIES: dict[str, str] = {
    "DTWEXBGS": "usd_broad",      # Nominal broad U.S. dollar index
    "DFII10": "real_yield_10y",   # 10-year TIPS real yield
    "DGS10": "yield_10y",         # 10-year nominal Treasury yield
    "T10YIE": "breakeven_10y",    # 10-year breakeven inflation
    "DCOILWTICO": "wti_oil",      # WTI crude oil spot
    "VIXCLS": "vix",              # CBOE VIX
}

# GDELT news query (English-language gold market coverage).
GDELT_URL = "https://api.gdeltproject.org/api/v2/doc/doc"
GDELT_QUERY = '("gold price" OR "gold prices" OR "price of gold" OR "gold futures") sourcelang:english'
GDELT_TIMELINE_QUERY = '"gold price" sourcelang:english'
FINBERT_MODEL = "ProsusAI/finbert"

# Chronological split boundaries (inclusive start dates). Never shuffled.
VAL_START = "2024-07-01"
TEST_START = "2025-07-01"

FEE = 0.001  # 0.1% per trade (each entry or exit)
RANDOM_STATE = 42
