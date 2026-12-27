# BHARAT AI TRADE

Lightweight Streamlit dashboard for researching Indian equities using daily Yahoo Finance candles and a small machine-learning classifier.

## Files
- `app.py` — dashboard and prediction scanner
- `requirements.txt` — Python dependencies

## Run locally (Windows)
1. Install Python 3.10 or 3.11 from https://www.python.org/downloads/
2. Extract this ZIP.
3. Open Command Prompt in the extracted folder.
4. Run:

```bat
py -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

The browser should open the dashboard at the local address printed in the terminal.

## Deploy on GitHub + Streamlit Community Cloud
1. Sign in to GitHub and create a new public repository named `bharat-ai-trade`.
2. Upload `app.py`, `requirements.txt`, and `README.md` to the repository root.
3. Open https://share.streamlit.io/ and sign in with GitHub.
4. Choose **Create app**, select your repository and branch, and set the main file path to `app.py`.
5. Deploy. The first build may take several minutes.

## Important
- The app uses Yahoo Finance through `yfinance`; it is unofficial and not guaranteed real-time.
- It does not place trades or connect to a broker.
- Default horizon is approximately five trading sessions, not intraday.
- The displayed probability and historical holdout accuracy are estimates, not guaranteed win rates.
- Paper trade and independently validate data, signals, costs, liquidity and risk before using real money.
- Position sizing is based on planned entry-to-stop price distance. Gaps, slippage, brokerage and taxes can increase actual losses.
- Ten percent capital risk per trade is highly aggressive; the default is one percent.
