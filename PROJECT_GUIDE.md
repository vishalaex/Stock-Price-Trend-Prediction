# Market Signals Lab

Deep learning internship submission by Vishal Pawar. Python 3.12 was used for training and verification.

## Run the bundled Flask app

```bash
python -m venv .venv
# Activate: source .venv/bin/activate (Linux/macOS)
# Activate: .venv\Scripts\activate (Windows cmd)
python -m pip install -r requirements.txt
python -m waitress --listen=127.0.0.1:8000 app:app
```

Open http://127.0.0.1:8000 in your browser. AAPL historical snapshot mode works offline. Choose Yahoo Finance to request completed sessions, or enter up to four comma-separated tickers for batch lookup. A forecast requires a separately trained bundle for the chosen ticker. Live requests depend on Yahoo Finance availability. Historical fallback is dated and labeled. The CSV includes the data source, forecast date, scenario status and risk disclaimer.

## Retrain and regenerate charts

From the project directory:

```bash
python train.py --ticker AAPL --start 2018-01-01 --end 2024-12-01
python train.py --ticker AAPL --csv artifacts/AAPL/ohlcv.csv --source-url https://finance.yahoo.com/quote/AAPL/history/
python train.py --ticker MSFT --calendar NASDAQ --start 2018-01-01 --end 2024-12-01
python evidence.py
```

Choose either the live download or local CSV for AAPL. Train while the Flask service is stopped, then restart it to reload cached models. The Yahoo end date is exclusive. The quote-history page is the data source. The bundled CSV preserves this run's dates and values. Specify the correct exchange calendar if training a different ticker. The app downloads raw Yahoo OHLC with dividend adjustment disabled and follows the source price basis.

Each ticker folder contains six native Keras saves, a Joblib MinMaxScaler, data and split metadata, losses, test predictions and metrics. Load model and scaler files only from a trusted source. The AAPL metrics refer to a fixed historical holdout. Model forecasts are educational. The second and later sessions are recursive scenarios using assumed OHLCV, with no measured multi-session skill.

## Backtest conventions

Signals are formed after the close, a long/cash order executes at the following open, and the position is held until the following open or final sample close. The signal uses probability at least 0.5 and positive predicted return. Transaction cost is 10 bps for each buy or sell. Buy-and-hold uses the same opening fill, final liquidation, and costs. Dividends, cash yield, spreads beyond the cost allowance, taxes, and market impact are omitted. See the report for fixed-test results and caveats.
