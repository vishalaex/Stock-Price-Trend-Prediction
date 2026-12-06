"""Flask dashboard and educational signal report."""
from datetime import timedelta
from functools import lru_cache
import csv
import io
import json
import logging
import re
from threading import Lock

import joblib
import numpy as np
import pandas as pd
import pandas_market_calendars as mcal
from flask import Flask, Response, render_template, request

from pipeline import OHLCV, RISK, ROOT, WINDOW, download, features

app = Flask(__name__)
PREDICT_LOCK = Lock()
TICKER_PATTERN = re.compile(r"[A-Z0-9^][A-Z0-9.^=\-]{0,14}")


@lru_cache(maxsize=8)
def bundle(ticker):
    from tensorflow import keras

    path = ROOT / "artifacts" / ticker
    meta = json.loads((path / "metadata.json").read_text())
    selected = json.loads((path / "metrics.json").read_text())["selected"]
    scaler = joblib.load(path / "scaler.joblib")
    models = {task: keras.models.load_model(path / f"{model.lower()}_{task}.keras", compile=False)
              for task, model in selected.items()}
    return meta, selected, scaler, models


def get_bars(ticker, path, source_mode, calendar, price_basis):
    snapshot = path / "ohlcv.csv"
    now = pd.Timestamp.now(tz="UTC")
    today = now.date()
    if source_mode == "live":
        try:
            if price_basis and price_basis != "Yahoo OHLC; auto_adjust=False":
                raise ValueError("Model uses archive prices.")
            # Use the original start when available, preserving cumulative indicators.
            start = today - timedelta(days=550)
            if snapshot.is_file():
                first_day = pd.read_csv(snapshot, usecols=["Date"], nrows=1).Date.iloc[0]
                start = min(start, pd.Timestamp(first_day).date())
            bars = download(ticker, start.isoformat(), (today + timedelta(days=1)).isoformat())
            if calendar:
                schedule = mcal.get_calendar(calendar).schedule(bars.index[-5], today)
                complete = schedule.market_close[schedule.market_close <= now].index
                bars = bars.loc[(bars.index < bars.index[-5]) | bars.index.isin(complete)]
            else:
                # Without exchange metadata, leave a full UTC-day buffer.
                bars = bars.loc[bars.index < pd.Timestamp(today) - pd.Timedelta(days=1)]
            if len(bars) < 110:
                raise ValueError("Too few completed sessions.")
            return bars, "Yahoo Finance download"
        except Exception as error:
            logging.getLogger(__name__).info("Live data unavailable for %s: %s", ticker, error)
            if not snapshot.is_file():
                raise ValueError("Yahoo Finance is unavailable for this ticker.") from error
    if not snapshot.is_file():
        raise ValueError("No bundled snapshot for this ticker. Try live lookup.")
    label = "Bundled historical snapshot" if source_mode == "snapshot" else "Historical fallback · live fetch unavailable"
    return pd.read_csv(snapshot, index_col="Date", parse_dates=True), label


def forecast(raw, meta, scaler, models, days):
    future = mcal.get_calendar(meta["calendar"]).valid_days(
        raw.index[-1] + pd.Timedelta(days=1), raw.index[-1] + pd.Timedelta(days=35)
    ).tz_localize(None)[:days]
    scenario = raw.copy()
    rows = []
    for step, date in enumerate(future, 1):
        window = features(scenario).loc[:, meta["features"]].tail(WINDOW)
        if len(window) != WINDOW or not np.isfinite(window.to_numpy()).all():
            raise ValueError("Forecast needs 60 consecutive valid feature rows.")
        values = scaler.transform(window)
        outside = int(np.count_nonzero((values[-1] < 0) | (values[-1] > 1)))
        x = values.astype("float32")[None, :, :]
        with PREDICT_LOCK:
            probability = float(models["classification"](x, training=False).numpy().item())
            expected = float(models["regression"](x, training=False).numpy().item()) / 100
        last = float(scenario.Close.iloc[-1])
        close = last * (1 + expected)
        if not np.isfinite([probability, close]).all() or close <= 0:
            raise ValueError("Forecast generated an invalid scenario.")
        rows.append(dict(date=date.date().isoformat(), step=step, p=probability,
                         trend="Up" if probability >= .5 else "Down / flat",
                         move=expected, close=close, outside=outside,
                         signal="Long" if probability >= .5 and expected > 0 else "Cash"))
        # Placeholder future OHLC and volume for recursive scenario exploration.
        scenario.loc[date, OHLCV] = [last, max(last, close), min(last, close), close,
                                     float(scenario.Volume.tail(20).median())]
    return rows


def chart(df, names):
    recent = df.tail(80)
    data = recent[names].to_numpy(float)
    finite = data[np.isfinite(data)]
    if not len(finite):
        return []
    low, high = finite.min(), finite.max()
    spread = high - low or 1
    return [" ".join(f"{12 + idx * 576 / max(len(data)-1, 1):.1f},"
                     f"{100 - 80 * (value-low)/spread:.1f}"
                     for idx, value in enumerate(line) if np.isfinite(value))
            for line in data.T]


def lookup(ticker, days, mode):
    path = ROOT / "artifacts" / ticker
    meta = json.loads((path / "metadata.json").read_text()) if (path / "metadata.json").is_file() else None
    calendar = meta["calendar"] if meta else ("NASDAQ" if ticker in {"AAPL", "MSFT", "TSLA"} else None)
    raw, source = get_bars(ticker, path, mode, calendar, meta["price_basis"] if meta else None)
    frame = features(raw)
    latest = frame.iloc[-1]
    cards = []
    for label, column in (("Close", "Close"), ("RSI 14", "RSI_14"), ("MACD", "MACD"),
                          ("BB width", "BB_width"), ("Volume ratio", "volume_ratio")):
        value = latest[column]
        cards.append((label, format(value, ".2f") if np.isfinite(value) else "N/A"))
    rows, selected = [], {}
    if meta:
        meta, selected, scaler, models = bundle(ticker)
        rows = forecast(raw, meta, scaler, models, days)
    return dict(ticker=ticker, as_of=str(raw.index[-1].date()), source=source, cards=cards,
                charts=[(name, chart(frame, cols), cols) for name, cols in [
                    ("Close and Bollinger Bands", ["Close", "BB_upper", "BB_lower"]),
                    ("Relative Strength Index", ["RSI_14"]),
                    ("MACD and signal", ["MACD", "MACD_signal"])]],
                rows=rows, selected=selected)


def params():
    raw = request.args.get("tickers", "AAPL")
    symbols = list(dict.fromkeys(x.strip().upper() for x in raw.split(",") if x.strip()))
    if not 1 <= len(symbols) <= 4 or not all(TICKER_PATTERN.fullmatch(x) for x in symbols):
        raise ValueError("Enter one to four valid comma-separated ticker symbols.")
    try:
        days = int(request.args.get("days", "3"))
    except ValueError as error:
        raise ValueError("Horizon must be an integer from 1 to 5.") from error
    mode = request.args.get("mode", "snapshot")
    if days not in range(1, 6) or mode not in {"snapshot", "live"}:
        raise ValueError("Choose a horizon from 1 to 5 and a valid data mode.")
    return symbols, days, mode


@app.get("/")
def dashboard():
    results, errors = [], []
    try:
        symbols, days, mode = params()
        for symbol in symbols:
            try:
                results.append(lookup(symbol, days, mode))
            except (ValueError, OSError) as error:
                errors.append(f"{symbol} · {error}")
    except ValueError as error:
        errors.append(str(error))
    return render_template("dashboard.html", results=results, errors=errors, risk=RISK,
                           tickers=request.args.get("tickers", "AAPL"),
                           days=request.args.get("days", "3"), mode=request.args.get("mode", "snapshot"))


@app.get("/report.csv")
def signal_report():
    try:
        symbols, days, mode = params()
    except ValueError as error:
        return Response(str(error), status=400, mimetype="text/plain")
    buffer = io.StringIO()
    fields = ["ticker", "as_of", "source", "date", "step", "p", "trend", "move",
              "close", "outside", "signal", "status", "disclaimer"]
    writer = csv.DictWriter(buffer, fieldnames=fields)
    writer.writeheader()
    for symbol in symbols:
        safe_symbol = "'" + symbol if symbol.startswith(("=", "+", "-", "@")) else symbol
        try:
            item = lookup(symbol, days, mode)
            common = dict(ticker=safe_symbol, as_of=item["as_of"], source=item["source"], disclaimer=RISK)
            for row in item["rows"]:
                writer.writerow(dict(common, **row, status="Forecast" if row["step"] == 1 else "Recursive scenario"))
            if not item["rows"]:
                writer.writerow(dict(common, status="No trained model for this ticker"))
        except (ValueError, OSError):
            writer.writerow(dict(ticker=safe_symbol, status="Data or forecast unavailable", disclaimer=RISK))
    return Response(buffer.getvalue(), mimetype="text/csv",
                    headers={"Content-Disposition": "attachment; filename=stock-signals.csv"})
