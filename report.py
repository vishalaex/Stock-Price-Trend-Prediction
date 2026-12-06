"""Render the evidence-backed internship report as a self-contained PDF."""
import json
import sys
from pathlib import Path
from xml.sax.saxutils import escape

from PIL import Image as Raster
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "artifacts" / "AAPL"
EVIDENCE = ROOT / "evidence"
meta = json.loads((DATA / "metadata.json").read_text())
metrics = json.loads((DATA / "metrics.json").read_text())
audit = json.loads((EVIDENCE / "audit.json").read_text())

INK = colors.HexColor("#142d43")
TEAL = colors.HexColor("#07675f")
MUTE = colors.HexColor("#4b6378")
LIGHT = colors.HexColor("#e8eff3")
WHITE = colors.white
style = {
    "chapter": ParagraphStyle("chapter", fontName="Helvetica-Bold", fontSize=9, leading=13, textColor=TEAL, spaceAfter=11),
    "title": ParagraphStyle("title", fontName="Helvetica-Bold", fontSize=31, leading=35, textColor=INK, spaceAfter=17),
    "hero": ParagraphStyle("hero", fontName="Helvetica-Bold", fontSize=48, leading=51, textColor=INK, spaceAfter=18),
    "body": ParagraphStyle("body", fontName="Helvetica", fontSize=11.2, leading=17.5, textColor=INK, spaceAfter=11),
    "note": ParagraphStyle("note", fontName="Helvetica", fontSize=9.4, leading=14, textColor=MUTE, spaceAfter=9),
    "cell": ParagraphStyle("cell", fontName="Helvetica", fontSize=9, leading=12, textColor=INK),
    "head": ParagraphStyle("head", fontName="Helvetica-Bold", fontSize=9, leading=12, textColor=WHITE),
    "code": ParagraphStyle("code", fontName="Courier", fontSize=8.2, leading=13, textColor=INK),
}
pages = []


def para(value, kind="body"):
    return Paragraph(value, style[kind])


def text(value, kind="body"):
    return para(escape(value), kind)


def tbl(headers, rows, widths=None):
    items = [[text(str(x), "head") for x in headers]] + [[text(str(x), "cell") for x in row] for row in rows]
    table = Table(items, colWidths=widths or [487/len(headers)]*len(headers), hAlign="LEFT")
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), INK), ("ROWBACKGROUNDS", (0, 1), (-1, -1), [LIGHT, WHITE]),
        ("VALIGN", (0, 0), (-1, -1), "TOP"), ("TOPPADDING", (0, 0), (-1, -1), 8),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
    ]))
    return table


def spread(chapter, title, *items, figure=None, caption=None):
    contents = [text(chapter, "chapter"), text(title, "title")]
    contents.extend(text(i) if isinstance(i, str) else i for i in items)
    if figure:
        path = EVIDENCE / f"{figure}.png"
        with Raster.open(path) as image:
            width, height = image.size
        scale = min(487 / width, 415 / height)
        contents += [Spacer(1, 8), Image(str(path), width * scale, height * scale), Spacer(1, 7), text(caption, "note")]
    pages.append((chapter, title, contents, caption))


def header(title):
    return text(title, "chapter")


def pct(value):
    return f"{100*value:.2f}%"


models = metrics["models"]
base = metrics["baseline"]
strategies = metrics["trading"]
names = list(models)


def c_row(name, m):
    return [name, pct(m["accuracy"]), f"{m['precision']:.3f}", f"{m['recall']:.3f}",
            f"{m['f1']:.3f}", f"{m['auc']:.3f}"]


def r_row(name, m):
    return [name, f"{m['mae']:.3f}", f"{m['rmse']:.3f}", f"{m['mape']:.3f}%", f"{m['r2']:.6f}"]


def t_row(name, m):
    return [name, pct(m["total_return"]), f"{m['sharpe']:.3f}" if m["sharpe"] is not None else "N/A",
            pct(m["max_drawdown"]), pct(m["exposure"]), m["fills"]]


pages.append(("FRONT MATTER", "Cover", [
    Spacer(1, 82), header("AI & DEEP LEARNING INTERNSHIP"),
    text("Stock Price Trend Prediction", "hero"),
    text("LSTM, GRU and hybrid recurrent networks for next-session direction and close price"),
    Spacer(1, 24), tbl(["Submitted by", "Programme", "Provider"],
                      [["Vishal Pawar", "B.Tech Mechanical Engineering", "DATA ALCOTT SYSTEMS"],
                       ["Bajaj Institute of Technology, Wardha", "Deep Learning Project", "FreeInternships.in"]],
                      [180, 160, 147]),
    Spacer(1, 24), text("December 2026", "note"),
    text("Educational research only. This report is not investment advice. Forecasts may be wrong and trading can result in losses.", "note")
], None))
spread("FRONT MATTER", "Abstract",
       "This project asks whether daily AAPL open, high, low, close and volume data support useful out-of-sample forecasts. Historical market data were downloaded with yfinance. The study builds 46 input features, including 35 derived features before five lag columns and a daily return. Each model sees 60 successive observed sessions.",
       "The experiment compares three network families, each trained separately for direction and next-session return. Return forecasts are converted into close-price forecasts. The data comprise 1,740 observed sessions from January 2018 through November 2024. The 245-session final holdout remained chronological and was separate from early stopping and scaling.",
       tbl(["Criterion", "Measured outcome"], [
           ["Directional accuracy target 55%", "54.29% maximum. The always-up baseline also reached 54.29%."],
           ["Price R² target 0.85", "All three models exceeded 0.9835. Last-close persistence attained 0.983517."],
           ["Transaction-cost simulation", "A long/cash rule was compared with buy-and-hold using next-open fills."],
           ["Deployment", "A Flask dashboard supports AAPL forecasting, ticker lookup, and CSV export."]], [170,317]),
       Spacer(1, 14),
       "The results provide little evidence of useful directional discrimination. A high level-based R² largely reflects the prior close available at forecast time. The application labels multi-session outputs as recursive scenarios and displays the data date and forecast limitations.")
for title in ("Table of Contents", "List of Figures", "List of Tables", "List of Abbreviations"):
    spread("FRONT MATTER", title)
spread("1  INTRODUCTION", "Background and problem statement",
       "Trading-session OHLCV provides a compact description of the daily range, settlement and activity. Momentum, dispersion and volume features can summarize parts of recent market behavior that a learner might otherwise need to extract from long input sequences. The study tests whether those inputs contain signal that generalizes beyond the training years.",
       "The forecasting origin is the end of a completed session t. Classification predicts whether the next observed session closes above C(t). Regression estimates the next-session close-to-close percentage return. Its output becomes a price estimate using the known C(t). The app exposes both results, since a model can predict an upward move while another estimates a negative return.",
       header("RESEARCH QUESTIONS"),
       tbl(["Question", "Evidence"], [
           ["How well does direction generalize?", "Holdout confusion matrices, directional accuracy, F1 and ROC-AUC."],
           ["Does regression improve on yesterday's close?", "Dollar errors and price R² compared with persistence."],
           ["Can a joint signal support a trading rule?", "Next-open, cost-adjusted long/cash simulation against buy-and-hold."],
           ["Can the workflow be demonstrated?", "Saved models and scaler reloaded through a working Flask dashboard."]], [225,262]))
spread("2  EXISTING SYSTEM", "Baselines and existing approaches",
       "A persistence forecast sets tomorrow's estimated close equal to today's close. This zero-return rule requires no training and is a strong benchmark when successive price levels are close. Always-up predicts class 1 every day and measures the advantage available from the test sample's class distribution alone.",
       "Moving-average and oscillator rules are common technical-analysis approaches. They expose understandable price and volume transforms and can be used in small models. A recurrent network can combine multiple time scales and nonlinear interactions. With many parameters relative to the number of observations, it can also learn correlations specific to the training interval.",
       "Weak-form market efficiency concerns whether price history can systematically produce excess performance. It motivates a skeptical interpretation of OHLCV-only forecasts and a comparison after costs. The experimental design offers one empirical test on one ticker and one final interval.",
       tbl(["Baseline", "Purpose"], [["Always up", "Directional class-balance benchmark."],
                                   ["Last close", "Price persistence benchmark."],
                                   ["Buy and hold", "Passive price-return benchmark with the same fill convention."]], [160,327]))
spread("3  PROPOSED SYSTEM", "Architecture and data flow",
       "The offline stage owns data acquisition, feature fitting, model training and evaluation. The online stage loads compatible ticker-specific artifacts and runs inference with the same feature definitions. Keeping these stages separate lets the lookup respond without training a network in a web request.",
       tbl(["Stage", "Consumes", "Produces"], [
           ["Acquire", "Ticker, daily interval, dates", "Sorted OHLCV snapshot"],
           ["Transform", "Bars through the forecast origin", "46 features per session"],
           ["Window and split", "Valid feature rows and next-day targets", "Train, validation, test tensors"],
           ["Train", "Train inputs, validation losses", "Six Keras checkpoints and one scaler"],
           ["Evaluate", "Held-out prediction dates", "Metric tables, trade traces and charts"],
           ["Serve", "Ticker, data mode, horizon", "Dashboard, forecast, downloadable CSV"]], [126,179,182]),
       Spacer(1, 12),
       "A ticker can be looked up for analytics using Yahoo Finance. Only ticker-specific model bundles produce forecasts. This guards against accidentally using AAPL-trained price and volume ranges on unrelated securities.")
spread("4  METHODOLOGY", "Dataset acquisition",
       f"The yfinance daily download returned {meta['rows']:,} rows for AAPL, covering {meta['first']} through {meta['last']}. The request used an inclusive start of 2018-01-01 and an exclusive end of 2024-12-01, with auto_adjust=False. The observed span exceeds five years.",
       tbl(["Field", "Source dtype", "Meaning"], [[field, dtype, meaning] for (field,dtype),meaning in
           zip(meta["dtypes"].items(), ["Opening price", "Session high", "Session low", "Closing price", "Shares traded"])], [125,125,237]),
       "Yahoo's OHLC series is used as served at download time. Vendor adjustments and historical corrections can change subsequent reproductions. This project uses price returns and omits reinvested dividends.",
       figure="close", caption="Figure 1. AAPL closing price over the downloaded study interval.")
spread("4  METHODOLOGY", "Cleaning and session continuity",
       "The date index is normalized and sorted. Duplicate dates keep the last observed row. Non-finite fields, non-positive prices and negative volume are rejected. Non-trading weekends and holidays remain absent, with no synthetic business-day bars. A rejected bar creates a data gap; the archived run had no such gaps.",
       tbl(["Audit item", "Observed result"], [
           ["Downloaded and retained rows", f"{meta['original_rows']:,} / {meta['rows']:,}"],
           ["Nulls (Open, High, Low, Close, Volume)", "0 / 0 / 0 / 0 / 0"],
           ["Missing expected NASDAQ sessions", meta["missing_rows"]],
           ["Unexpected off-calendar sessions", meta["off_calendar_rows"]]], [270,217]),
       Spacer(1, 10),
       "The first daily return is undefined, and longer indicators have additional warm-up periods. A sample is accepted only when all values in its 60-row feature window are finite and a subsequent observed close is available. Missing values never receive future values through backfilling.",
       "The one-day target is the next available observed session. A feed with missing exchange sessions can therefore silently extend the economic interval between kept bars. A production deployment should reject such discontinuities explicitly and record corrections.")
spread("4  METHODOLOGY", "Trend and momentum features",
       "The five raw OHLCV columns accompany 41 engineered inputs. TA-Lib supplies standard moving averages and oscillators. Feature values are computed only from observations available by the end of the indexed session.",
       tbl(["Group", "Feature columns", "Interpretation"], [
           ["Simple averages", "SMA_5, SMA_10, SMA_20, SMA_50", "Mean closing price over each trailing window."],
           ["Exponential averages", "EMA_12, EMA_26, EMA_50", "Weighted averages emphasizing recent closes."],
           ["Relative strength", "RSI_14", "Wilder gain/loss oscillator from 0 to 100."],
           ["MACD", "MACD, MACD_signal, MACD_hist", "12/26 EMA difference, 9-period signal and residual."],
           ["Directional trend", "ADX_14, CCI_20", "Trend strength and deviation from typical price."],
           ["Bounded oscillators", "williams_R_14, stoch_K, stoch_D", "Relative location of close within recent range."],
           ["Momentum", "momentum_10, ROC_10", "Absolute and percentage changes across 10 sessions."]], [105,187,195]),
       Spacer(1, 9),
       "Correlated transforms add redundancy. The experiment measures the combined feature set and does not attribute improvement or deterioration to any individual indicator.")
spread("4  METHODOLOGY", "Risk, range and volume features",
       tbl(["Group", "Feature columns", "Interpretation"], [
           ["Bollinger", "BB_upper, BB_middle, BB_lower, BB_width, BB_pct", "20-session mean +/- 2 population standard deviations, relative width and position."],
           ["Range and volatility", "ATR_14, ATR_pct, volatility_10d, volatility_20d", "True-range average and rolling standard deviations of daily returns."],
           ["Volume", "volume_SMA_20, volume_ratio, volume_relative_20, OBV, MFI_14", "Activity versus yesterday and trailing mean, signed volume and money flow."],
           ["Candle shape", "range_pct, gap_pct, body_pct", "High-low over close, open over previous close minus one, and body over open."],
           ["Returns", "return, return_lag_1, return_lag_2, return_lag_3, return_lag_5, return_lag_10", "Current close-to-close return and prior values of that daily return."]],
           [111,197,179]),
       Spacer(1, 11),
       "Bollinger width divides the band spread by its midpoint. OBV is cumulative and depends on the first supplied bar. Thus the live AAPL lookup requests history back to the model's initial date to align the calculation. A zero denominator creates a missing feature and prevents that window from being used.")
spread("4  METHODOLOGY", "Exploratory analysis: price and SMA",
       "Overlaying the short and longer averages contextualizes trend without requiring categorical judgments about each market phase. The separation between the two averages is a lagged description of recent prices. It is not direct evidence of a profitable trend-following rule.",
       figure="sma", caption="Figure 2. AAPL close with 10-session and 50-session simple moving averages.")
spread("4  METHODOLOGY", "Exploratory analysis: RSI",
       "RSI summarizes the relative magnitude of recent gains and losses. The conventional 70 and 30 reference levels are included to make sustained strong or weak readings visible. A threshold breach alone is not the entry condition in this study.",
       figure="rsi", caption="Figure 3. RSI(14) with the 30 and 70 reference levels.")
spread("4  METHODOLOGY", "Exploratory analysis: MACD",
       "The MACD line describes a separation between short and long exponential averages. The histogram shows the difference from the signal line. The model receives all three fields, so the analysis does not require a hand-coded crossover label.",
       figure="macd", caption="Figure 4. MACD(12,26,9), its signal line and histogram.")
spread("4  METHODOLOGY", "Exploratory analysis: Bollinger Bands",
       "A wider band indicates greater dispersion over the trailing window. The normalized width lets the learner observe dispersion on a comparable scale across different price levels. No future volatility label or centered moving average enters the inputs.",
       figure="bollinger", caption="Figure 5. AAPL close, trailing SMA(20), and two-standard-deviation bands.")
spread("4  METHODOLOGY", "Exploratory analysis: volume and returns",
       "Daily liquidity varies considerably. The volume average smooths short-lived bursts, while the two relative volume measures distinguish one-session spikes from activity unusual for the preceding month. Large negative and positive return observations motivate the use of Huber loss.",
       figure="volume", caption="Figure 6. Session volume and 20-session average, with volume measured in millions of shares.")
spread("4  METHODOLOGY", "Targets and return distribution",
       "At the end of session t, the classifier target is 1 if C(t+1) exceeds C(t), and 0 otherwise. The regressor learns 100 times [C(t+1) / C(t) - 1]. Multiplying by 100 gives practical optimization units. The predicted close is C(t) times [1 + predicted percentage return / 100].",
       "The terminal row can serve inference but cannot serve training because its next close is unknown. The target date and origin date are both recorded in the test artifact for verification.",
       figure="returns", caption="Figure 7. Histogram of AAPL daily close-to-close returns across the observed data.")
spread("4  METHODOLOGY", "Chronological split and scaling",
       "Samples are assigned by target date in order. The first 70% are used for fitting, the following 15% for validation and the final 15% for evaluation, with differences due to integer counts. The TensorFlow input pipeline batches sequential data with shuffle disabled.",
       tbl(["Partition", "Samples", "First target", "Last target"],
           [[r["name"], r["count"], r["start"], r["end"]] for r in meta["splits"]], [112,80,147,148]),
       Spacer(1, 9),
       "The MinMaxScaler is fitted using the unique feature rows that occur in the training windows. Its learned minima and maxima are reused for validation, test and Flask inference. Training values lie within [0,1] subject to numerical precision. Later extremes are allowed outside that interval and are flagged in the app.",
       "Windows can cross an observation boundary between splits. A validation or test origin may use previously observed bars from an earlier partition. Its target remains outside the training partition. This models information available at each forecast date.")
spread("4  METHODOLOGY", "Temporal leakage checks",
       tbl(["Control", "Implementation and verification"], [
           ["Causal features", "Four prefix-invariance checks recomputed the full feature vector from historical prefixes and matched the original row."],
           ["No target columns in X", "Feature names are captured before computing the future close and future date."],
           ["Input/label time order", "Every test target date was verified as the next date in the observed dataset."],
           ["Training-only normalization", "Recomputed training feature minima and maxima match the saved scaler."],
           ["Validation selection", "Model configuration selected on validation loss by task. Fixed 0.5 classification threshold."],
           ["Checkpoint parity", "Each of six reloads reproduced four archived holdout outputs within floating-point tolerance."]], [153,334]),
       Spacer(1, 12),
       "This verifies the intended program timing on the bundled data. The exercise uses a historical vendor snapshot downloaded after the observation dates. A point-in-time data service would be needed to test for external revisions or vendor adjustments unavailable at the original forecast date.")
spread("4  METHODOLOGY", "Network architecture and training",
       "Each model sees a 60 by 46 array. The first recurrent layer returns the full sequence, dropout discards 30% of activations during training, and the second recurrent layer emits 32 units. A second 30% dropout precedes the output. Sigmoid and binary cross-entropy serve classification. A linear scalar output and Huber loss serve regression.",
       tbl(["Family", "First recurrent layer", "Second recurrent layer", "Parameters"],
           [[a, "GRU(64)" if a == "GRU" else "LSTM(64)", "LSTM(32)" if a == "LSTM" else "GRU(32)",
             f"{models[a]['classification']['params']:,}"] for a in names], [92,141,141,113]),
       Spacer(1, 10),
       "The six training runs used Adam at 0.001, batches of 96 and up to 32 epochs. Early stopping monitors validation loss with patience 15 and restores the best weights. The learning rate falls by half after five stagnant validation epochs. Fixed seeds support reproduction, with small hardware-related numerical differences still possible.",
       "LSTM uses separate input, output and forget behavior around a cell state. GRU combines state handling through reset and update gates. The hybrid uses LSTM in the first layer and GRU in the second.")
spread("4  METHODOLOGY", "Evaluation and trade execution",
       "Directional accuracy counts correct classes. Precision measures the share of up calls that were true up moves, recall measures the coverage of actual up moves, and F1 balances precision and recall. ROC-AUC evaluates ordering across decision thresholds and is reported using predicted probabilities.",
       "Price MAE averages absolute dollar errors. RMSE emphasizes larger errors. MAPE expresses average absolute error relative to observed prices. Price R² compares squared errors with the deviation around the test mean. Return sign accuracy is an additional comparison for each regressor.",
       "A long position requires both P(up) >= 0.5 and predicted return above zero. Otherwise the rule holds cash. Signals formed after a close are applied at the following open and marked at the following open or final test close. This avoids assuming a trade at the same close used to form a signal.",
       "Each buy or sell costs 0.10% of equity. Buy-and-hold starts and ends at the same fills and is charged the same entry and exit costs. Sharpe uses the sample standard deviation of daily net returns, a zero cash rate and square-root-of-252 annualization. Drawdown is the worst percentage decline from a running peak.")
spread("5  RESULTS AND DISCUSSION", "Classification learning curves",
       tbl(["Architecture", "Trained epochs", "Best epoch", "Validation loss"],
           [[a, models[a]["classification"]["epochs"], models[a]["classification"]["best_epoch"],
             f"{models[a]['classification']['validation_loss']:.5f}"] for a in names]),
       "Validation loss selected the LSTM classifier for the dashboard. Early minima and later degradation suggest limited generalization from fitting deeper into the training interval.",
       figure="learning_class", caption="Figure 8. Train and validation cross-entropy. Dotted lines mark the best validation epochs.")
spread("5  RESULTS AND DISCUSSION", "Regression learning curves",
       tbl(["Architecture", "Trained epochs", "Best epoch", "Validation loss"],
           [[a, models[a]["regression"]["epochs"], models[a]["regression"]["best_epoch"],
             f"{models[a]['regression']['validation_loss']:.5f}"] for a in names]),
       "GRU had the lowest validation return loss and supplies the dashboard's price forecast. Its validation-loss advantage is small. The ranking based on validation losses need not match a ranking by test price errors.",
       figure="learning_reg", caption="Figure 9. Train and validation Huber loss in return percentage-point units.")
spread("5  RESULTS AND DISCUSSION", "Directional results",
       tbl(["Model", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC"],
           [c_row(a, models[a]["classification"]) for a in names] + [c_row("Always up", base["always_up"])]),
       "AAPL rose on 133 of 245 holdout sessions. LSTM made an up call on every session, so it tied the majority-class baseline at 54.29%. GRU and Hybrid were below it. Neither the fixed 55% requirement nor superiority to the simple baseline was demonstrated.",
       "The confusion matrices show that high up recall is compatible with very low discrimination. LSTM and Hybrid rank near chance by AUC. GRU's AUC is below 0.5 on this particular sample.",
       figure="confusion", caption="Figure 10. Test confusion matrices, with actual classes in rows and predicted classes in columns.")
spread("5  RESULTS AND DISCUSSION", "Direction over time",
       "Trailing 30-session accuracy highlights changes in the fraction of up days. When every LSTM call is up, the LSTM and always-up lines overlap exactly. The chart reports a trailing descriptive metric by target date. It was not used to change the trade threshold.",
       figure="accuracy", caption="Figure 11. Rolling 30-session holdout accuracy for all architectures and the always-up benchmark.")
spread("5  RESULTS AND DISCUSSION", "Next-close regression results",
       tbl(["Model", "MAE (USD)", "RMSE (USD)", "MAPE", "Price R²"],
           [r_row(a, models[a]["regression"]) for a in names] + [r_row("Last close", base["persistence"])]),
       "All regressors exceeded 0.85 price R². Hybrid had the best price RMSE by less than half a cent compared with last-close persistence. LSTM produced the lowest MAE, with an advantage over persistence of less than one cent. These differences do not establish a durable forecast edge.",
       figure="predicted", caption="Figure 12. Actual next-session close and all three predicted close paths for the locked test dates.")
spread("5  RESULTS AND DISCUSSION", "Residuals and practical significance",
       "The close forecast uses today's price as an anchor. Slow movements in the price level can make actual and predicted series visually close even when the return estimate carries very little incremental information. The three residual distributions are accordingly similar.",
       "Return sign accuracy was 54.29% for LSTM, 54.69% for GRU and 54.29% for Hybrid. A robust study would estimate uncertainty using time-series resampling and repeat the comparison across multiple assets and regimes.",
       figure="residuals", caption="Figure 13. Holdout prediction errors as predicted close minus actual close.")
spread("5  RESULTS AND DISCUSSION", "Trading simulation",
       tbl(["Rule", "Net return", "Sharpe", "Max drawdown", "Exposure", "Fills"],
           [t_row(a, m) for a,m in strategies.items()], [113,83,60,88,80,63]),
       "LSTM remained fully invested and exactly replicated buy-and-hold. GRU spent more time in cash and earned less in this sample. Hybrid marginally exceeded the passive return while remaining invested for over 99% of the observations. Every rule experienced about 16.50% drawdown.",
       figure="equity", caption="Figure 14. Equity after 10-basis-point transaction costs per side, with final liquidation included.")
spread("5  RESULTS AND DISCUSSION", "Trading robustness and app model pair",
       tbl(["Rule", "0 bps", "5 bps", "10 bps", "25 bps"],
           [[a]+[pct(strategies[a]["cost_sensitivity"][str(bps)]) for bps in (0,5,10,25)] for a in names]),
       "Higher turnover reduces the strategy's observed return more when per-side costs rise. At 25 bps, Hybrid's slight edge over buy-and-hold at matched costs disappeared. The annualized Sharpe estimates summarize this path and are sensitive to serial dependence, sample length and cost assumptions.",
       tbl(["Rule", "Net return", "Sharpe", "Max drawdown", "Exposure", "Fills"],
           [t_row("Dashboard pair", audit["dashboard_pair"]), t_row("Buy and hold", strategies["Buy and hold"])],
           [113,83,60,88,80,63]),
       Spacer(1, 10),
       "The dashboard combines the validation-selected LSTM classifier and GRU regressor. It outperformed passive exposure over the test path by about 1.88 percentage points after modeled costs, with four fills and near-continuous exposure. The gap is driven by a single session out of the market, which provides weak evidence for a repeatable edge.",
       "The simulation omits dividends, taxes, cash interest, fills away from the quoted open and market impact. It expresses a historical price-only comparison under the listed assumptions.")
spread("6  CONCLUSION", "Findings, limitations and future work",
       "The system met the data volume, feature count, architecture comparison, regression R² and interface requirements. It missed the 55% classification target. The always-up baseline and negligible close-price improvements are central to the interpretation. The test set is kept fixed and results are reported as measured.",
       "The evaluation covers one ticker and one holdout period. AAPL concentration, overlapping windows, feature collinearity, short-run class imbalance, open-price execution assumptions and market regime changes all limit inference. Macroeconomic surprises, earnings and news are absent from this OHLCV-only design.",
       "The later dashboard sessions use synthetic candles and median volume as model inputs. Those values are assumptions, and their forecast uncertainty compounds. Model probabilities are not calibrated and should not be treated as confidence levels.",
       "Further work could use walk-forward evaluation, compare ARIMA or linear return models and evaluate an ARIMA-plus-deep-learning ensemble on separate data. A prospective test could track drift and fill prices, quantify performance uncertainty and assess direct multi-horizon targets.",
       header("RISK DISCLAIMER"),
       "Educational research only. This is not investment advice. Forecasts may be wrong and trading can result in losses.")
spread("7  REFERENCES", "References and software",
       "Fama, E. F. (1970). Efficient Capital Markets: A Review of Theory and Empirical Work. Journal of Finance, 25(2), 383-417. https://doi.org/10.2307/2325486",
       "Sharpe, W. F. (1994). The Sharpe Ratio. Journal of Portfolio Management, 21(1), 49-58. https://web.stanford.edu/~wfsharpe/art/sr/sr.htm",
       "Hochreiter, S., and Schmidhuber, J. (1997). Long Short-Term Memory. Neural Computation, 9(8), 1735-1780. https://doi.org/10.1162/neco.1997.9.8.1735",
       "Cho, K., et al. (2014). Learning Phrase Representations using RNN Encoder-Decoder for Statistical Machine Translation. https://aclanthology.org/D14-1179/",
       "yfinance API reference. https://ranaroussi.github.io/yfinance/reference/api/yfinance.download.html",
       "FreeInternships.in project report format. https://www.freeinternships.in/project.php",
       "Free Internships Online. Phishing Website Detection Using Machine Learning. Project-demo reference supplied for the submission. https://youtu.be/0sczcQqX6OU",
       "Implementation tools include Python 3.12, TensorFlow/Keras, pandas, NumPy, scikit-learn, TA-Lib, Joblib, Flask, Waitress, Matplotlib, Seaborn and ReportLab.")
spread("APPENDIX A", "Implementation and reproduction",
       tbl(["File", "Role"], [
           ["pipeline.py", "Daily OHLCV loading, features and model definitions."],
           ["train.py", "Chronological experiment, checkpoints, metrics and backtest."],
           ["app.py, templates, static", "Dashboard, ticker input, forecast and CSV download."],
           ["evidence.py", "Charts, leakage tests, route tests and model-reload checks."],
           ["report.py", "Builds this PDF from the stored measurements and images."],
           ["artifacts/AAPL/", "Snapshot, six .keras files, scaler, histories and predictions."]], [165,322]),
       Spacer(1, 12),
       para("python -m pip install -r requirements.txt<br/>python -m waitress --listen=127.0.0.1:8000 app:app<br/>python train.py --ticker AAPL<br/>python evidence.py<br/>python report.py Stock_Price_Trend_Prediction.pdf", "code"),
       Spacer(1, 12),
       "Start the server from the project directory and open http://127.0.0.1:8000. Snapshot mode supports an offline demonstration. Waitress was used for local deployment. A public endpoint was outside this demonstration.")
spread("APPENDIX B", "Dashboard and signal report",
       "The Flask dashboard provides a dated AAPL forecast, technical indicators and CSV export. Live batch lookup accepts up to four tickers. Untrained tickers can show technicals when Yahoo Finance returns data. Checkpoints are ticker-specific.",
       "The verification covered five-session forecast rendering, downloadable CSV content and an invalid ticker rejection. The screenshot shows the same application served locally with the numbered horizon and historical snapshot controls.",
       figure="flask", caption="Figure 15. Live capture of the locally served Flask dashboard in AAPL snapshot mode.")
spread("APPENDIX C", "Dataset details and link",
       f"The reproducible snapshot contains {meta['rows']:,} daily OHLCV rows from {meta['first']} to {meta['last']}. The source is Yahoo Finance and the retrieval client is yfinance. Download parameters were AAPL, interval=1d, start=2018-01-01, end=2024-12-01 and auto_adjust=False.",
       "The exact CSV used for training and evaluation is included at artifacts/AAPL/ohlcv.csv in the source ZIP.",
       text("Snapshot SHA-256", "chapter"), text(meta["csv_sha256"], "code"),
       Spacer(1, 22), text("Dataset link", "chapter"),
       para(f'<link href="{escape(meta["source_url"])}" color="#07675f"><u>{escape(meta["source_url"])}</u></link>'))

toc = [("Abstract", 2), ("List of Figures", 4), ("List of Tables", 5), ("List of Abbreviations", 6)]
for n, (chapter,title,_,_) in enumerate(pages, 1):
    if n >= 7:
        if not toc or toc[-1][0].split(" / ")[0] != chapter:
            toc.append((f"{chapter} / {title}", n))
for index, items in [
    (2, [tbl(["Section", "PDF page"], toc, [419,68])]),
    (3, [tbl(["Embedded figure", "PDF page"],
             [[caption, n] for n, (_,_,_,caption) in enumerate(pages, 1) if caption], [419,68])]),
    (4, [tbl(["Table", "PDF page"], [[label, n] for label,n in [
        ("Executive outcome summary", 2), ("Research questions and evidence", 7), ("Baselines", 8),
        ("System data flow", 9), ("OHLCV schema", 10), ("Continuity audit", 11),
        ("Trend and momentum features", 12), ("Risk and volume features", 13), ("Split bounds", 20),
        ("Leakage controls", 21), ("Recurrent layers and parameter counts", 22), ("Classification training", 24),
        ("Regression training", 25), ("Classification results", 26), ("Regression results", 28),
        ("Trading metrics", 30), ("Transaction-cost sensitivity and dashboard pair", 31),
        ("Code inventory", 34)]], [419,68])]),
    (5, [tbl(["Term", "Meaning"], [["AAPL", "Apple Inc. ticker"], ["OHLCV", "Open, high, low, close and volume"],
        ["SMA / EMA", "Simple / exponential moving average"], ["RSI", "Relative Strength Index"],
        ["MACD", "Moving Average Convergence Divergence"], ["ATR / OBV", "Average True Range / On-Balance Volume"],
        ["LSTM / GRU", "Long Short-Term Memory / Gated Recurrent Unit"], ["MAE / RMSE", "Mean Absolute Error / Root Mean Squared Error"],
        ["MAPE", "Mean Absolute Percentage Error"], ["ROC-AUC", "Area under the receiver operating characteristic curve"],
        ["R²", "Coefficient of determination"], ["bps", "Basis points. One basis point equals 0.01 percentage point."],
        ["CSV", "Comma-separated values"]], [120,367])])
]:
    pages[index][2].extend(items)


def page_design(canvas, document):
    width, height = A4
    canvas.setFillColor(TEAL)
    canvas.rect(54, height-42, 44, 4, fill=1, stroke=0)
    canvas.setFillColor(MUTE)
    canvas.setFont("Helvetica", 8.5)
    canvas.drawString(107, height-42, "MARKET SIGNALS LAB")
    canvas.setStrokeColor(LIGHT)
    canvas.line(54, 43, width-54, 43)
    canvas.drawString(54, 27, "Vishal Pawar  /  AI & Deep Learning Internship")
    canvas.drawRightString(width-54, 27, f"{document.page:02d}")


def main(target):
    doc = SimpleDocTemplate(str(target), pagesize=A4, rightMargin=48, leftMargin=48,
                            topMargin=66, bottomMargin=55,
                            title="Stock Price Trend Prediction", author="Vishal Pawar")
    story = []
    for i, (_,_,content,_) in enumerate(pages):
        if i:
            story.append(PageBreak())
        story.extend(content)
    doc.build(story, onFirstPage=page_design, onLaterPages=page_design)
    print(f"Designed {len(pages)} report pages.")


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "Stock_Price_Trend_Prediction.pdf")
