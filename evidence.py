"""Generate report plots and verify source, saved models and the Flask routes."""
import hashlib
import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler

from pipeline import ARCHITECTURES, ROOT, WINDOW, features
from train import trade

OUT = ROOT / "artifacts" / "AAPL"
FIG = ROOT / "evidence"


def main():
    from tensorflow import keras
    from app import app

    FIG.mkdir(exist_ok=True)
    raw = pd.read_csv(OUT / "ohlcv.csv", index_col="Date", parse_dates=True)
    pred = pd.read_csv(OUT / "predictions.csv", index_col="Target_date", parse_dates=True)
    metrics = json.loads((OUT / "metrics.json").read_text())
    meta = json.loads((OUT / "metadata.json").read_text())
    history = json.loads((OUT / "histories.json").read_text())
    f = features(raw)
    recent = f.tail(180)
    sns.set_theme(style="whitegrid", palette=["#106960", "#a15024", "#5a58a0", "#4f6980"])
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})

    def canvas():
        return plt.subplots(figsize=(9.6, 4.4), layout="constrained")

    def save(fig, name):
        fig.savefig(FIG / (name + ".png"), dpi=150, facecolor="white")
        plt.close(fig)

    def line(frame, names, name, title, units):
        fig, ax = canvas()
        for key in names:
            ax.plot(frame.index, frame[key], label=key.replace("_", " "), lw=1.4)
        ax.set(title=title, ylabel=units, xlabel="Trading-session date")
        ax.legend(loc="best")
        save(fig, name)

    line(f, ["Close"], "close", "AAPL daily close", "USD per share")
    line(f, ["Close", "SMA_10", "SMA_50"], "sma", "AAPL trend overlays", "USD per share")
    fig, ax = canvas()
    ax.plot(recent.index, recent.RSI_14, lw=1.5, color="#106960")
    for threshold in (30, 70):
        ax.axhline(threshold, ls="--", lw=1, color="#a15024")
    ax.set(title="RSI, last 180 observations", ylabel="RSI (0–100)", xlabel="Trading-session date", ylim=(0,100))
    save(fig, "rsi")
    fig, ax = canvas()
    ax.bar(recent.index, recent.MACD_hist, color="#9ab9c5", label="Histogram")
    ax.plot(recent.index, recent.MACD, label="MACD")
    ax.plot(recent.index, recent.MACD_signal, label="Signal")
    ax.set(title="MACD, last 180 observations", ylabel="USD", xlabel="Trading-session date")
    ax.legend()
    save(fig, "macd")
    fig, ax = canvas()
    ax.fill_between(recent.index, recent.BB_lower, recent.BB_upper, color="#d8e8e9", label="±2 rolling std")
    ax.plot(recent.index, recent.Close, color="#106960", label="Close")
    ax.plot(recent.index, recent.BB_middle, color="#a15024", label="20-session SMA")
    ax.set(title="Bollinger Bands, last 180 observations", ylabel="USD per share", xlabel="Trading-session date")
    ax.legend()
    save(fig, "bollinger")
    fig, ax = canvas()
    ax.bar(recent.index, recent.Volume / 1e6, color="#9ab9c5", label="Daily volume")
    ax.plot(recent.index, recent.volume_SMA_20 / 1e6, color="#106960", label="20-session average")
    ax.set(title="AAPL volume, last 180 observations", ylabel="Million shares", xlabel="Trading-session date")
    ax.legend()
    save(fig, "volume")
    fig, ax = canvas()
    ax.hist(f["return"].dropna() * 100, bins=65, color="#106960")
    ax.set(title="Daily close-to-close return distribution", ylabel="Sessions", xlabel="Return (%)")
    save(fig, "returns")

    for task, name in (("classification", "class"), ("regression", "reg")):
        fig, axes = plt.subplots(1, 3, figsize=(10.7, 3.8), layout="constrained", sharey=True)
        for ax, arch in zip(axes, ARCHITECTURES):
            values = history[f"{arch.lower()}_{task}"]
            epochs = np.arange(1, len(values["loss"]) + 1)
            ax.plot(epochs, values["loss"], label="Train")
            ax.plot(epochs, values["val_loss"], label="Validation")
            ax.axvline(metrics["models"][arch][task]["best_epoch"], ls=":", lw=1, color="#697582")
            ax.set(title=arch, xlabel="Epoch")
        axes[0].set_ylabel("Binary cross-entropy" if name == "class" else "Huber loss")
        axes[0].legend()
        save(fig, f"learning_{name}")
    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.8), layout="constrained")
    for ax, arch in zip(axes, ARCHITECTURES):
        sns.heatmap(metrics["models"][arch]["classification"]["confusion"], fmt="d", annot=True,
                    cbar=False, cmap="GnBu", vmin=0, vmax=len(pred),
                    xticklabels=["Down/flat", "Up"], yticklabels=["Down/flat", "Up"], ax=ax)
        ax.set(title=arch, xlabel="Predicted", ylabel="Actual")
    save(fig, "confusion")
    line(pred, ["Actual"] + [f"{a}_price" for a in ARCHITECTURES], "predicted",
         "Actual and predicted next-session close", "USD per share")
    trend = pd.DataFrame({arch: ((pred[f"{arch}_prob"] >= .5) == pred.Up).rolling(30).mean() * 100
                          for arch in ARCHITECTURES}, index=pred.index)
    trend["Always up"] = pred.Up.rolling(30).mean() * 100
    line(trend, list(trend), "accuracy", "Trailing 30-session directional accuracy", "Accuracy (%)")
    equity = pred.rename(columns={f"{a}_equity": a for a in ARCHITECTURES} | {"BuyHold_equity": "Buy and hold"})
    line(equity, [*ARCHITECTURES, "Buy and hold"], "equity", "Long/cash strategies and buy-and-hold", "Growth of $1")
    fig, ax = canvas()
    for arch in ARCHITECTURES:
        ax.hist(pred[f"{arch}_price"] - pred.Actual, bins=35, histtype="step", linewidth=1.5, label=arch)
    ax.axvline(0, color="#66788a", lw=1)
    ax.set(title="Holdout price residuals", xlabel="Predicted minus actual (USD)", ylabel="Sessions")
    ax.legend()
    save(fig, "residuals")

    for idx in (180, 650, 1200, len(raw)-5):
        pd.testing.assert_series_equal(features(raw.iloc[:idx+1]).iloc[-1], f.iloc[idx], check_exact=False,
                                       rtol=1e-10, atol=1e-10)
    assert hashlib.sha256((OUT / "ohlcv.csv").read_bytes()).hexdigest() == meta["csv_sha256"]
    scaler = joblib.load(OUT / "scaler.joblib")
    last_train_target = raw.index.get_loc(pd.Timestamp(meta["splits"][0]["end"]))
    first = int(np.flatnonzero(f.notna().all(axis=1).to_numpy())[0])
    recomputed = MinMaxScaler().fit(f.iloc[first:last_train_target])
    np.testing.assert_allclose(scaler.data_min_, recomputed.data_min_)
    np.testing.assert_allclose(scaler.data_max_, recomputed.data_max_)
    np.testing.assert_allclose(raw.loc[pred.index, "Close"], pred.Actual)
    origins = raw.index.get_indexer(pd.DatetimeIndex(pred.Origin))
    assert (raw.index[origins+1] == pred.index).all()
    xx = np.stack([scaler.transform(f.iloc[i-WINDOW+1:i+1]) for i in origins[:4]]).astype("float32")
    for architecture in ARCHITECTURES:
        for task in ("classification", "regression"):
            model = keras.models.load_model(OUT / f"{architecture.lower()}_{task}.keras", compile=False)
            output = model(xx, training=False).numpy().ravel()
            column = f"{architecture}_prob" if task == "classification" else f"{architecture}_return"
            np.testing.assert_allclose(output if task == "classification" else output / 100,
                                       pred[column].iloc[:4], rtol=1e-4, atol=1e-6)
    with app.test_client() as client:
        response = client.get("/?tickers=AAPL&days=5&mode=snapshot")
        assert response.status_code == 200 and b"Projected close" in response.data
        response = client.get("/report.csv?tickers=AAPL&days=5&mode=snapshot")
        assert response.status_code == 200 and len(response.get_data(as_text=True).splitlines()) == 6
        assert client.get("/report.csv?tickers=../../invalid").status_code == 400
        (FIG / "signal_sample.csv").write_bytes(response.data)
    c, r = metrics["selected"]["classification"], metrics["selected"]["regression"]
    mixed = ((pred[f"{c}_prob"] >= .5) & (pred[f"{r}_return"] > 0)).astype(int)
    _, mixed_stats = trade(mixed.to_numpy(), pred.Asset_return.to_numpy())
    (FIG / "audit.json").write_text(json.dumps({"prefix_checks": 4, "restored_models": 6,
                                               "verified_feature_count": len(meta["features"]),
                                               "dashboard_pair": mixed_stats,
                                               "route_checks": 3}, indent=2))
    print("All data, checkpoint and route checks passed.")


if __name__ == "__main__":
    main()
