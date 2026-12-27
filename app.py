import streamlit as st
import pandas as pd
import numpy as np
import yfinance as yf
import plotly.graph_objects as go
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, precision_score
from datetime import date

st.set_page_config(page_title="BHARAT AI TRADE", page_icon="📈", layout="wide")

NIFTY50 = [
    "RELIANCE.NS","HDFCBANK.NS","ICICIBANK.NS","INFY.NS","TCS.NS",
    "ITC.NS","SBIN.NS","BHARTIARTL.NS","LICI.NS","HINDUNILVR.NS",
    "LT.NS","BAJFINANCE.NS","HCLTECH.NS","MARUTI.NS","SUNPHARMA.NS",
    "KOTAKBANK.NS","AXISBANK.NS","TITAN.NS","ULTRACEMCO.NS","NTPC.NS",
    "TATAMOTORS.NS","ONGC.NS","POWERGRID.NS","M&M.NS","TATASTEEL.NS",
    "ADANIENT.NS","ADANIPORTS.NS","COALINDIA.NS","ASIANPAINT.NS","WIPRO.NS",
    "NESTLEIND.NS","JSWSTEEL.NS","GRASIM.NS","TECHM.NS","INDUSINDBK.NS",
    "HINDALCO.NS","DRREDDY.NS","CIPLA.NS","EICHERMOT.NS","APOLLOHOSP.NS",
    "DIVISLAB.NS","BAJAJFINSV.NS","BRITANNIA.NS","TATACONSUM.NS",
    "HEROMOTOCO.NS","SBILIFE.NS","HDFCLIFE.NS","BEL.NS","TRENT.NS","SHRIRAMFIN.NS"
]

FEATURES = ["ret1","ret5","ret10","sma_gap","ema_gap","rsi","macd_gap","volatility","volume_ratio","atr_pct"]

@st.cache_data(ttl=900, show_spinner=False)
def load_history(symbol, period="3y"):
    df = yf.download(symbol, period=period, interval="1d", auto_adjust=True, progress=False, threads=False)
    if df is None or df.empty:
        return pd.DataFrame()
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.rename(columns=str.title)
    needed = ["Open","High","Low","Close","Volume"]
    if not all(c in df.columns for c in needed):
        return pd.DataFrame()
    return df[needed].dropna()

def make_features(df):
    x = df.copy()
    close = x["Close"]
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    x["rsi"] = 100 - (100 / (1 + rs))
    ema12 = close.ewm(span=12, adjust=False).mean()
    ema26 = close.ewm(span=26, adjust=False).mean()
    macd = ema12 - ema26
    x["macd_gap"] = (macd - macd.ewm(span=9, adjust=False).mean()) / close
    x["ret1"] = close.pct_change(1)
    x["ret5"] = close.pct_change(5)
    x["ret10"] = close.pct_change(10)
    x["sma_gap"] = close / close.rolling(20).mean() - 1
    x["ema_gap"] = close / close.ewm(span=20, adjust=False).mean() - 1
    x["volatility"] = x["ret1"].rolling(20).std()
    x["volume_ratio"] = x["Volume"] / x["Volume"].rolling(20).mean()
    prev_close = close.shift(1)
    tr = pd.concat([(x["High"]-x["Low"]), (x["High"]-prev_close).abs(),
                    (x["Low"]-prev_close).abs()], axis=1).max(axis=1)
    x["atr"] = tr.rolling(14).mean()
    x["atr_pct"] = x["atr"] / close
    x["future_return"] = close.shift(-5) / close - 1
    x["target"] = (x["future_return"] > 0).astype(int)
    return x.replace([np.inf, -np.inf], np.nan)

def train_and_predict(df):
    feat = make_features(df)
    train = feat.dropna(subset=FEATURES + ["future_return"]).copy()
    if len(train) < 180:
        return None
    # Keep the final 20% as a chronological out-of-sample check.
    split = int(len(train) * 0.8)
    tr, te = train.iloc[:split], train.iloc[split:]
    model = HistGradientBoostingClassifier(max_iter=100, learning_rate=0.06,
                                           max_leaf_nodes=7, l2_regularization=2,
                                           random_state=42)
    model.fit(tr[FEATURES], tr["target"])
    test_pred = model.predict(te[FEATURES])
    test_acc = accuracy_score(te["target"], test_pred)
    test_precision = precision_score(te["target"], test_pred, zero_division=0)
    # Refit on all available labelled history before producing the next-session estimate.
    model.fit(train[FEATURES], train["target"])
    latest = feat.dropna(subset=FEATURES).iloc[[-1]]
    prob_up = float(model.predict_proba(latest[FEATURES])[0][1])
    return {
        "prob_up": prob_up, "accuracy": float(test_acc),
        "precision": float(test_precision), "samples": int(len(te)),
        "latest": latest.iloc[0], "model": model
    }

def money(v):
    return f"₹{v:,.2f}"

st.title("📈 BHARAT AI TRADE")
st.caption("Indian equity research dashboard · Daily data · Experimental signals, not guaranteed predictions")

with st.sidebar:
    st.header("Scanner settings")
    universe = st.radio("Stock universe", ["NIFTY 50", "Custom symbols"])
    if universe == "NIFTY 50":
        symbols = NIFTY50
    else:
        raw = st.text_area("Yahoo Finance symbols (comma-separated)", "RELIANCE.NS, TCS.NS, INFY.NS")
        symbols = [s.strip().upper() for s in raw.split(",") if s.strip()]
    period = st.selectbox("Historical data", ["2y", "3y", "5y"], index=1)
    threshold = st.slider("Minimum model probability for a directional signal", 0.50, 0.80, 0.58, 0.01)
    capital = st.number_input("Trading capital (₹)", min_value=1000, value=100000, step=5000)
    risk_pct = st.slider("Capital risk per trade (%)", 0.25, 10.0, 1.0, 0.25)
    st.caption("10% is available as requested, but it is highly aggressive. Default is 1%.")
    run = st.button("🔎 Scan stocks", type="primary", use_container_width=True)

st.warning("Data note: Yahoo Finance data can be delayed, incomplete, or unavailable. This dashboard is for research and paper trading. It does not place orders.")
st.info("Default forecast horizon: approximately 5 trading sessions (swing-style). The probability is a model estimate, not a certainty.")

if "results" not in st.session_state:
    st.session_state.results = []

if run:
    rows = []
    progress = st.progress(0)
    status = st.empty()
    symbols = list(dict.fromkeys(symbols))[:100]
    for i, symbol in enumerate(symbols):
        status.write(f"Analysing {symbol} ({i+1}/{len(symbols)})…")
        try:
            hist = load_history(symbol, period)
            if hist.empty:
                continue
            out = train_and_predict(hist)
            if out is None:
                continue
            last = out["latest"]
            p = out["prob_up"]
            if p >= threshold:
                signal = "BUY WATCH"
            elif p <= (1-threshold):
                signal = "SELL WATCH"
            else:
                signal = "WAIT"
            entry = float(last["Close"])
            atr = float(last["atr"]) if pd.notna(last["atr"]) else entry*0.02
            # A volatility-aware illustrative stop; target is 2x the entry-to-stop distance.
            stop_distance = max(atr * 1.5, entry * 0.005)
            if signal == "SELL WATCH":
                stop = entry + stop_distance
                target = entry - 2*stop_distance
            else:
                stop = entry - stop_distance
                target = entry + 2*stop_distance
            risk_amount = capital * risk_pct / 100
            qty = max(0, int(risk_amount / stop_distance))
            rows.append({
                "Symbol": symbol, "Signal": signal, "Model probability up": p,
                "Entry reference": entry, "Stop reference": stop,
                "2R target reference": target, "Qty by risk": qty,
                "Risk budget": risk_amount, "OOS accuracy": out["accuracy"],
                "OOS precision": out["precision"], "Test samples": out["samples"],
                "Date": hist.index[-1].date().isoformat()
            })
        except Exception:
            continue
        progress.progress((i+1)/len(symbols))
    st.session_state.results = rows
    status.write(f"Scan complete. Analysed {len(rows)} symbols with usable data.")
    progress.empty()

rows = st.session_state.results
if rows:
    result_df = pd.DataFrame(rows).sort_values("Model probability up", ascending=False)
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Stocks analysed", len(result_df))
    c2.metric("BUY WATCH", int((result_df["Signal"]=="BUY WATCH").sum()))
    c3.metric("SELL WATCH", int((result_df["Signal"]=="SELL WATCH").sum()))
    c4.metric("WAIT", int((result_df["Signal"]=="WAIT").sum()))
    st.subheader("Today's model watchlist")
    display = result_df.copy()
    display["Model probability up"] = (display["Model probability up"]*100).round(1).astype(str)+"%"
    display["OOS accuracy"] = (display["OOS accuracy"]*100).round(1).astype(str)+"%"
    display["OOS precision"] = (display["OOS precision"]*100).round(1).astype(str)+"%"
    for col in ["Entry reference","Stop reference","2R target reference","Risk budget"]:
        display[col] = display[col].map(money)
    st.dataframe(display, use_container_width=True, hide_index=True)
    st.download_button("Download scan as CSV", result_df.to_csv(index=False).encode("utf-8"),
                       file_name=f"bharat_ai_trade_scan_{date.today().isoformat()}.csv",
                       mime="text/csv")
    chosen = st.selectbox("View chart and model details", result_df["Symbol"].tolist())
    hist = load_history(chosen, period)
    if not hist.empty:
        fig = go.Figure()
        fig.add_trace(go.Candlestick(x=hist.index, open=hist["Open"], high=hist["High"],
                                     low=hist["Low"], close=hist["Close"], name=chosen))
        fig.update_layout(height=480, xaxis_rangeslider_visible=False, title=f"{chosen} · Daily candles")
        st.plotly_chart(fig, use_container_width=True)
    st.caption("The out-of-sample accuracy is a chronological holdout score for each stock's historical five-session direction classification. It is not a live win rate or proof of profitability.")
else:
    st.subheader("How to use")
    st.markdown("""
    1. Choose NIFTY 50 or enter Yahoo Finance symbols such as `RELIANCE.NS`.
    2. Set capital and risk percentage. Position quantity is estimated from the stop distance and risk budget.
    3. Press **Scan stocks**. Symbols without enough clean historical data are skipped.
    4. Review the probability, stop and two-times-risk target; verify charts and news independently.
    """)
    st.write("No scan has been run in this session yet.")

with st.expander("Risk, limitations and interpretation"):
    st.markdown("""
    - **No guaranteed accuracy:** markets change; a historical test can fail in live conditions.
    - **Not a broker terminal:** no order placement, account connection, or automatic trading.
    - **Position sizing:** quantity = (capital × risk %) ÷ (entry-to-stop distance). This estimates planned price risk before brokerage, taxes, gaps and slippage.
    - **10% risk warning:** risking 10% of total capital on one trade can cause severe drawdowns. Consider paper trading and much smaller risk first.
    - **Short signals:** SELL WATCH is an analytical bearish signal; short-selling availability and rules depend on product and broker.
    - **Data quality:** Yahoo Finance is an unofficial source and may have delays, missing candles, symbol changes, or rate limits.
    - **Model:** lightweight HistGradientBoosting classifier using price, momentum, volatility, volume and ATR features. No news, fundamentals, options flow or intraday tick data.
    - **Backtest limitation:** the displayed score is a simple holdout classification metric, not a full transaction-cost-aware strategy backtest.
    """)

st.divider()
st.caption("BHARAT AI TRADE · Educational research tool · Verify every trade independently.")
