"""Daily end-of-session OHLCV processing and forecasting models."""
from pathlib import Path
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "2")

import numpy as np
import pandas as pd
import talib
import yfinance as yf

ROOT = Path(__file__).resolve().parent
OHLCV = ["Open", "High", "Low", "Close", "Volume"]
WINDOW = 60
ARCHITECTURES = ("LSTM", "GRU", "Hybrid")
RISK = "Educational research only. This is not investment advice. Forecasts may be wrong and trading can result in losses."


def clean(raw):
    df = raw.loc[:, OHLCV].apply(pd.to_numeric, errors="coerce")
    df.index = pd.to_datetime(df.index).tz_localize(None).normalize()
    df = df.sort_index()
    df = df.loc[~df.index.duplicated(keep="last")]
    df = df.replace([np.inf, -np.inf], np.nan).dropna()
    return df.loc[(df[OHLCV[:4]] > 0).all(axis=1) & (df.Volume >= 0)]


def download(ticker, start, end):
    raw = yf.download(ticker, start=start, end=end, interval="1d",
                      auto_adjust=False, threads=False, timeout=8,
                      multi_level_index=False, progress=False)
    if raw is None or raw.empty:
        raise ValueError(f"Yahoo Finance returned no daily bars for {ticker}.")
    return clean(raw)


def features(raw):
    df = raw.copy().astype(float)
    o, h, l, c, v = (df[k] for k in OHLCV)
    df["return"] = c.pct_change()
    for period in (5, 10, 20, 50):
        df[f"SMA_{period}"] = talib.SMA(c, period)
    for period in (12, 26, 50):
        df[f"EMA_{period}"] = talib.EMA(c, period)
    df["RSI_14"] = talib.RSI(c, 14)
    df["MACD"], df["MACD_signal"], df["MACD_hist"] = talib.MACD(c)
    df["BB_upper"], df["BB_middle"], df["BB_lower"] = talib.BBANDS(c, 20, 2, 2)
    spread = df.BB_upper - df.BB_lower
    df["BB_width"] = spread / df.BB_middle
    df["BB_pct"] = (c - df.BB_lower) / spread.replace(0, np.nan)
    df["ATR_14"] = talib.ATR(h, l, c, 14)
    df["ATR_pct"] = df.ATR_14 / c
    df["volatility_20d"] = df["return"].rolling(20).std()
    df["volatility_10d"] = df["return"].rolling(10).std()
    df["volume_SMA_20"] = talib.SMA(v, 20)
    df["volume_ratio"] = v / v.shift().replace(0, np.nan)
    df["volume_relative_20"] = v / df.volume_SMA_20.replace(0, np.nan)
    df["OBV"] = talib.OBV(c, v)
    df["ADX_14"] = talib.ADX(h, l, c, 14)
    df["CCI_20"] = talib.CCI(h, l, c, 20)
    df["MFI_14"] = talib.MFI(h, l, c, v, 14)
    df["williams_R_14"] = talib.WILLR(h, l, c, 14)
    df["stoch_K"], df["stoch_D"] = talib.STOCH(h, l, c)
    df["momentum_10"] = talib.MOM(c, 10)
    df["ROC_10"] = talib.ROC(c, 10)
    df["range_pct"] = (h - l) / c
    df["gap_pct"] = o / c.shift() - 1
    df["body_pct"] = (c - o) / o
    for lag in (1, 2, 3, 5, 10):
        df[f"return_lag_{lag}"] = df["return"].shift(lag)
    return df.replace([np.inf, -np.inf], np.nan)


def model_for(architecture, task, n_features):
    from tensorflow import keras

    first = keras.layers.GRU if architecture == "GRU" else keras.layers.LSTM
    second = keras.layers.LSTM if architecture == "LSTM" else keras.layers.GRU
    classification = task == "classification"
    model = keras.Sequential([
        keras.Input(shape=(WINDOW, n_features)),
        first(64, return_sequences=True),
        keras.layers.Dropout(0.3),
        second(32),
        keras.layers.Dropout(0.3),
        keras.layers.Dense(1, activation="sigmoid" if classification else "linear"),
    ])
    model.compile(optimizer=keras.optimizers.Adam(0.001),
                  loss="binary_crossentropy" if classification else keras.losses.Huber(delta=1.0))
    return model
