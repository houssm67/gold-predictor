"""Start the live 15-minute signal dashboard at http://127.0.0.1:8050.

Usage:
    python dashboard.py            # serve on 127.0.0.1:8050
    python dashboard.py --retrain  # refresh 15m history and retrain the model first
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
import webbrowser
from pathlib import Path

import uvicorn

HERE = Path(__file__).resolve().parent
os.chdir(HERE)  # so it works when started from any folder
sys.path.insert(0, str(HERE))

from src import intraday as I  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--retrain", action="store_true", help="update 15m data and retrain before serving")
    ap.add_argument("--port", type=int, default=8050)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if args.retrain:
        I.train_and_evaluate(I.collect_15m())
    if not args.no_browser:
        webbrowser.open(f"http://127.0.0.1:{args.port}")
    uvicorn.run("src.live_app:app", host="127.0.0.1", port=args.port, log_level="warning")
