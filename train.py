"""Train all six models and evaluate a locked chronological holdout."""
import argparse
import hashlib
import json

import joblib
import numpy as np
import pandas as pd
import pandas_market_calendars as mcal
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             mean_absolute_error, mean_absolute_percentage_error,
                             precision_score, r2_score, recall_score,
                             roc_auc_score, root_mean_squared_error)
from sklearn.preprocessing import MinMaxScaler

from pipeline import ARCHITECTURES, ROOT, WINDOW, clean, download, features, model_for

ARCHIVE = ("https://raw.githubusercontent.com/FarhanAli97/"
           "Apple-AAPL-Stock-Data-1980-to-December-2024/main/"
           "Apple%20%28AAPL%29%20From%201980%20To%20Dec-2024.csv")


def classification(actual, probability):
    guess = probability >= 0.5
    return dict(accuracy=accuracy_score(actual, guess),
                precision=precision_score(actual, guess, zero_division=0),
                recall=recall_score(actual, guess, zero_division=0),
                f1=f1_score(actual, guess, zero_division=0),
                auc=roc_auc_score(actual, probability) if len(set(actual)) > 1 else None,
                confusion=confusion_matrix(actual, guess, labels=[0, 1]).tolist())


def regression(actual, prediction):
    return dict(mae=mean_absolute_error(actual, prediction),
                rmse=root_mean_squared_error(actual, prediction),
                mape=100 * mean_absolute_percentage_error(actual, prediction),
                r2=r2_score(actual, prediction))


def trade(position, asset_return, cost=0.001):
    turnover = np.abs(np.diff(np.r_[0, position])).astype(float)
    gross = position * asset_return
    factor = (1 - turnover * cost) * (1 + gross)
    factor[-1] *= 1 - position[-1] * cost
    equity = np.cumprod(factor)
    net = factor - 1
    daily_std = net.std(ddof=1)
    peaks = np.maximum.accumulate(np.r_[1, equity])[1:]
    return equity, dict(total_return=float(equity[-1] - 1),
                        sharpe=float(np.sqrt(252) * net.mean() / daily_std) if daily_std else None,
                        max_drawdown=float(np.min(equity / peaks - 1)),
                        exposure=float(position.mean()),
                        fills=int(turnover.sum() + position[-1]))


def main():
    import tensorflow as tf

    parser = argparse.ArgumentParser()
    parser.add_argument("--ticker", default="AAPL")
    parser.add_argument("--start", default="2018-01-01")
    parser.add_argument("--end", default="2024-12-01")
    parser.add_argument("--csv")
    parser.add_argument("--source-url")
    parser.add_argument("--calendar", default="NASDAQ")
    parser.add_argument("--epochs", type=int, default=32)
    args = parser.parse_args()
    ticker = args.ticker.upper()
    out = ROOT / "artifacts" / ticker
    out.mkdir(parents=True, exist_ok=True)
    if args.csv:
        original = pd.read_csv(args.csv)
        original["Date"] = pd.to_datetime(original.Date.astype(str).str[:10], format="%Y-%m-%d")
        original = original.set_index("Date")
    else:
        original = download(ticker, args.start, args.end)
    original = original.loc[(original.index >= args.start) & (original.index < args.end)]
    raw = clean(original)
    if raw.index.empty or raw.index[-1] < raw.index[0] + pd.DateOffset(years=5):
        raise ValueError("Training requires at least five years of OHLCV history.")
    raw.index.name = "Date"
    raw.to_csv(out / "ohlcv.csv")
    calendar = mcal.get_calendar(args.calendar)
    sessions = calendar.valid_days(raw.index[0], raw.index[-1]).tz_localize(None)
    f = features(raw)
    columns = list(f.columns)
    # Each label is paired by position on the original trading-session index.
    next_date = pd.Series(raw.index, index=raw.index).shift(-1)
    next_price = raw.Close.shift(-1)
    valid = f.notna().all(axis=1).to_numpy()
    anchors = np.array([i for i in range(WINDOW - 1, len(raw) - 1)
                        if valid[i-WINDOW+1:i+1].all()])
    train_end, val_end = int(len(anchors) * .70), int(len(anchors) * .85)
    if train_end < 200 or val_end == train_end or val_end == len(anchors):
        raise ValueError("Insufficient complete input windows.")
    train_rows = np.unique((anchors[:train_end, None] + np.arange(1-WINDOW, 1)).ravel())
    scaler = MinMaxScaler().fit(f.iloc[train_rows])
    z = scaler.transform(f)
    x = np.stack([z[i-WINDOW+1:i+1] for i in anchors]).astype("float32")
    current = raw.Close.iloc[anchors].to_numpy()
    actual = next_price.iloc[anchors].to_numpy()
    y_return = actual / current - 1
    y_up = (actual > current).astype("float32")
    index = pd.DatetimeIndex(next_date.iloc[anchors], name="Target_date")
    test = slice(val_end, None)
    result = pd.DataFrame(dict(Actual=actual[test], Persistence=current[test], Up=y_up[test],
                               Origin=raw.index[anchors[test]]), index=index[test])
    test_bars = raw.loc[result.index]
    # Mark at the following open, with final liquidation at the final close.
    opens = test_bars.Open.to_numpy()
    asset = np.r_[opens[1:], test_bars.Close.iloc[-1]] / opens - 1
    metrics = dict(models={}, baseline={}, trading={}, thresholds=dict(accuracy=0.55, r2=0.85))
    metrics["baseline"]["always_up"] = classification(y_up[test], np.ones(len(result)))
    metrics["baseline"]["persistence"] = regression(actual[test], current[test])
    histories = {}
    scores = {}
    options = tf.data.Options()
    options.threading.private_threadpool_size = 1

    def dataset(xx, yy):
        return tf.data.Dataset.from_tensor_slices((xx, yy.astype("float32"))).batch(96).with_options(options)

    for a_idx, architecture in enumerate(ARCHITECTURES):
        metrics["models"][architecture] = {}
        scores[architecture] = {}
        for t_idx, task in enumerate(("classification", "regression")):
            tf.keras.backend.clear_session()
            tf.keras.utils.set_random_seed(31 + a_idx * 2 + t_idx)
            model = model_for(architecture, task, len(columns))
            name = f"{architecture.lower()}_{task}"
            target = y_up if t_idx == 0 else y_return * 100
            callbacks = [
                tf.keras.callbacks.EarlyStopping(patience=15, restore_best_weights=True),
                tf.keras.callbacks.ReduceLROnPlateau(factor=.5, patience=5),
                tf.keras.callbacks.TerminateOnNaN(),
            ]
            history = model.fit(dataset(x[:train_end], target[:train_end]),
                                validation_data=dataset(x[train_end:val_end], target[train_end:val_end]),
                                epochs=args.epochs, shuffle=False, callbacks=callbacks, verbose=0).history
            if not np.isfinite(history["val_loss"]).all():
                raise ValueError(f"Non-finite validation loss for {name}")
            model.save(out / f"{name}.keras")
            histories[name] = history
            scores[architecture][task] = min(history["val_loss"])
            prediction = model(x[test], training=False).numpy().ravel()
            if t_idx == 0:
                result[f"{architecture}_prob"] = prediction
                values = classification(y_up[test], prediction)
            else:
                result[f"{architecture}_return"] = prediction / 100
                predicted_close = current[test] * (1 + prediction / 100)
                result[f"{architecture}_price"] = predicted_close
                values = regression(actual[test], predicted_close)
                values["return_sign_accuracy"] = accuracy_score(y_up[test], prediction > 0)
            values.update(params=model.count_params(), epochs=len(history["loss"]),
                          best_epoch=int(np.argmin(history["val_loss"])) + 1,
                          validation_loss=min(history["val_loss"]))
            metrics["models"][architecture][task] = values
            print(name, values, flush=True)
        position = ((result[f"{architecture}_prob"] >= .5) & (result[f"{architecture}_return"] > 0)).to_numpy()
        result[f"{architecture}_equity"], metrics["trading"][architecture] = trade(position.astype(int), asset)
        metrics["trading"][architecture]["cost_sensitivity"] = {
            str(bps): trade(position.astype(int), asset, bps / 10000)[1]["total_return"]
            for bps in (0, 5, 10, 25)
        }
    result["BuyHold_equity"], metrics["trading"]["Buy and hold"] = trade(np.ones(len(result)), asset)
    result["Asset_return"] = asset
    result.to_csv(out / "predictions.csv")
    joblib.dump(scaler, out / "scaler.joblib")
    metrics["selected"] = {task: min(scores, key=lambda a: scores[a][task])
                           for task in ("classification", "regression")}
    metadata = dict(ticker=ticker, source_url=args.source_url or f"https://finance.yahoo.com/quote/{ticker}/history/",
                    source="Archived Yahoo Finance CSV" if args.csv else "Yahoo Finance via yfinance",
                    calendar=args.calendar, first=str(raw.index[0].date()), last=str(raw.index[-1].date()),
                    rows=len(raw), missing_rows=len(sessions.difference(raw.index)),
                    off_calendar_rows=len(raw.index.difference(sessions)),
                    original_rows=len(original), null_counts=original.isna().sum().astype(int).to_dict(),
                    dtypes=original.dtypes.astype(str).to_dict(), features=columns,
                    csv_sha256=hashlib.sha256((out/"ohlcv.csv").read_bytes()).hexdigest(),
                    splits=[dict(name=name, count=len(part), start=str(part[0].date()), end=str(part[-1].date()))
                            for name, part in zip(("Train", "Validation", "Test"),
                                                  (index[:train_end], index[train_end:val_end], index[val_end:]))],
                    price_basis="Archive OHLC as supplied" if args.csv else "Yahoo OHLC; auto_adjust=False",
                    epochs=args.epochs)
    for name, obj in (("metadata", metadata), ("metrics", metrics), ("histories", histories)):
        (out / f"{name}.json").write_text(json.dumps(obj, indent=2, allow_nan=False))
    print(json.dumps(metrics["selected"]), flush=True)


if __name__ == "__main__":
    main()
