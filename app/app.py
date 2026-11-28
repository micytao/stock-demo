"""Stock Next-Day Predictor — Streamlit UI.

Data:   daily OHLCV pulled live from Yahoo Finance, cached in memory for 1h.
Charts: candlestick + volume per ticker (tabs), with the predicted next-day
        close overlaid as a dashed marker.
Model:  when MODEL_URL/MODEL_NAME point at the InferenceService deployed on
        Red Hat OpenShift AI, predictions run on the fly — nothing stored.
        Without a model the app still works as a pure visualizer.
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))          # predictor (same directory)
sys.path.insert(0, str(HERE.parent))   # common package (repo root)

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf
from plotly.subplots import make_subplots

from common.features import latest_feature_vector
from common.tickers import DEFAULT_TICKERS, TICKER_OPTIONS
from predictor import (
    model_available,
    model_endpoint,
    model_name,
    model_url,
    predict_next_return,
)

st.set_page_config(page_title="Stock Next-Day Predictor", page_icon="📈", layout="wide")

HISTORY_PERIOD = "10y"  # fetched once per ticker, then cached in memory
RANGES = {"6M": 126, "1Y": 252, "2Y": 504, "5Y": None}  # trading days, None = all

UP, DOWN, PRED = "#26a641", "#f6465d", "#f0b90b"  # standard stock colors: green=up, red=down


@st.cache_data(ttl=3600, show_spinner="Fetching price history from Yahoo Finance…")
def load_history(ticker: str) -> pd.DataFrame:
    df = yf.download(ticker, period=HISTORY_PERIOD, interval="1d", auto_adjust=True, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
    return df.sort_index()


def next_business_day(last_date: pd.Timestamp) -> pd.Timestamp:
    return pd.bdate_range(start=last_date + pd.Timedelta(days=1), periods=1)[0]


def price_chart(df: pd.DataFrame, pred: dict | None) -> go.Figure:
    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True, row_heights=[0.75, 0.25], vertical_spacing=0.02
    )
    fig.add_trace(
        go.Candlestick(
            x=df.index, open=df["Open"], high=df["High"], low=df["Low"], close=df["Close"],
            name="Daily OHLC", increasing_line_color=UP, decreasing_line_color=DOWN,
        ),
        row=1, col=1,
    )
    vol_colors = np.where(df["Close"] >= df["Open"], UP, DOWN)
    fig.add_trace(
        go.Bar(x=df.index, y=df["Volume"], marker_color=vol_colors, name="Volume", showlegend=False),
        row=2, col=1,
    )
    if pred:
        fig.add_trace(
            go.Scatter(
                x=[pred["last_date"], pred["date"]],
                y=[pred["last_close"], pred["price"]],
                mode="lines+markers",
                line=dict(dash="dot", width=2, color=PRED),
                marker=dict(color=PRED, size=[8, 14], symbol=["circle", "star-diamond"]),
                name="Predicted next close",
            ),
            row=1, col=1,
        )
    fig.update_layout(
        height=520,
        template="plotly_white",
        margin=dict(l=10, r=10, t=30, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.01),
        xaxis_rangeslider_visible=False,
    )
    fig.update_yaxes(title_text="Price (USD)", row=1, col=1)
    fig.update_yaxes(title_text="Volume", row=2, col=1)
    return fig


# ---------------------------------------------------------------- sidebar --

with st.sidebar:
    st.title("📈 Stock Next-Day Predictor")
    st.caption("Live data from Yahoo Finance · model served on Red Hat OpenShift AI")

    selected = st.multiselect(
        "Tickers",
        options=list(TICKER_OPTIONS),
        default=DEFAULT_TICKERS,
        format_func=lambda t: f"{t} · {TICKER_OPTIONS[t]}",
    )
    range_key = st.radio("History range", list(RANGES), horizontal=True)

    if st.button(
        "🔄 Refresh data",
        help="Clear the in-memory cache and pull the latest daily bars from Yahoo Finance",
    ):
        st.cache_data.clear()
        st.toast("Cache cleared - fetching fresh data", icon="🔄")

    st.divider()
    st.subheader("Model serving")
    st.caption("Config via environment variables")
    m_url, m_name = model_url(), model_name()
    st.caption("`MODEL_URL`")
    st.code(m_url if m_url else "(not set)", language=None)
    st.caption("`MODEL_NAME`")
    st.code(m_name, language=None)
    if model_available():
        st.success("🟢 Model connected")
        st.caption(f"Inference endpoint: `{model_endpoint()}/infer`")
    else:
        st.warning(
            "🟡 Model not reachable — charts work, predictions are disabled.\n\n"
            "Deploy the model on OpenShift AI, then set `MODEL_URL` / `MODEL_NAME` "
            "(see README, Parts 2–3)."
        )

    st.divider()
    with st.expander("How it works"):
        st.markdown(
            "1. **Features** — returns over 1–10 days, gaps to 5/10/20-day moving "
            "averages, volatility, RSI and volume ratio are computed from daily "
            "closes. All *relative*, so one model serves every ticker.\n"
            "2. **Inference** — the latest feature vector is sent to an XGBoost "
            "model on OpenShift AI (KServe v2 REST API).\n"
            "3. **Prediction** — the predicted next-day return is converted to a "
            "price and drawn on the chart.\n\n"
            "Everything is computed on the fly — nothing is stored."
        )

# ------------------------------------------------------------------- main --

if not selected:
    st.info("👈 Pick at least one ticker to get started.")
    st.stop()

n_days = RANGES[range_key]
predictions = st.session_state.setdefault("predictions", {})

for ticker in selected:
    df_full = load_history(ticker)
    if df_full.empty:
        st.error(
            f"No data returned for **{ticker}** — it may be delisted, or Yahoo "
            "Finance is rate-limiting. Try again in a minute."
        )
        continue
    df = df_full if n_days is None else df_full.tail(n_days)

    with st.container(border=True):
        head = st.columns([3, 2])
        head[0].subheader(f"{ticker} · {TICKER_OPTIONS.get(ticker, ticker)}")
        clicked = head[1].button(
            "🔮 Predict next close",
            key=f"predict-{ticker}",
            type="primary",
            disabled=not model_available(),
            help=(
                "Sends the latest feature vector to the model on OpenShift AI"
                if model_available()
                else "Connect the model first (MODEL_URL / MODEL_NAME)"
            ),
        )

        if clicked:
            vec, _ = latest_feature_vector(df_full)
            try:
                predicted_return = predict_next_return(vec)
            except Exception as exc:
                st.error(f"Prediction request failed: {exc}")
            else:
                last_close = float(df_full["Close"].iloc[-1])
                predictions[ticker] = {
                    "return": predicted_return,
                    "price": last_close * (1.0 + predicted_return),
                    "last_close": last_close,
                    "last_date": df_full.index[-1],
                    "date": next_business_day(df_full.index[-1]),
                }
            st.rerun()

        pred = predictions.get(ticker)

        last_close = float(df["Close"].iloc[-1])
        prev_close = float(df["Close"].iloc[-2])
        change = last_close - prev_close

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Last close", f"${last_close:,.2f}", f"{change:+,.2f} ({change / prev_close:+.2%})")
        m2.metric("Period high", f"${float(df['High'].max()):,.2f}")
        m3.metric("Period low", f"${float(df['Low'].min()):,.2f}")
        m4.metric(
            "Next-day prediction",
            f"${pred['price']:,.2f}" if pred else "—",
            f"{pred['return']:+.2%} vs last close" if pred else "run the prediction",
        )

        st.plotly_chart(price_chart(df, pred), width="stretch")

        if st.toggle("📄 Show raw data", key=f"raw-{ticker}"):
            st.caption(
                f"{len(df):,} daily rows · OHLCV as fetched from Yahoo Finance "
                "(split-adjusted) - sortable and searchable"
            )
            st.dataframe(
                df,
                width="stretch",
                height=420,
                column_config={
                    "Open": st.column_config.NumberColumn("Open", format="$ %.2f"),
                    "High": st.column_config.NumberColumn("High", format="$ %.2f"),
                    "Low": st.column_config.NumberColumn("Low", format="$ %.2f"),
                    "Close": st.column_config.NumberColumn("Close", format="$ %.2f"),
                    "Volume": st.column_config.NumberColumn("Volume", format="%.0f"),
                },
            )

        if pred:
            st.caption(
                f"Prediction based on market data through **{pred['last_date']:%Y-%m-%d}** "
                "— computed on the fly, nothing stored."
            )

st.divider()
st.caption(
    "⚠️ **Educational demo only — not financial advice.** Yahoo Finance data may be "
    "delayed and a statistical model cannot reliably predict markets. "
    "UI: Streamlit · Data: yfinance · Model: XGBoost served on Red Hat OpenShift AI."
)
