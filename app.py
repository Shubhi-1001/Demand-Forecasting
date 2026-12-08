"""Afficionado Coffee Roasters: demand forecasting dashboard.

Reads the CSV files in ./data (exported from the Colab notebook) and shows
store-wise forecasts, calibrated intervals, hourly demand heatmaps and a
model comparison built from the backtest KPIs.
"""
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="Afficionado Coffee Roasters: demand forecasts", layout="wide")

DATA = Path(__file__).parent / "data"
FILES = ["history_daily", "future_daily", "future_hourly", "kpi1_accuracy",
         "kpi2_peak_capture", "kpi3_revenue_error", "kpi4_lead_time", "kpi5_stability"]
STORES = {3: "Astoria", 5: "Lower Manhattan", 8: "Hell's Kitchen"}
MODELS = {"naive": "Naive", "moving_avg": "7-day moving average", "exp_smoothing": "Exponential smoothing",
          "arima": "ARIMA", "sarima": "SARIMA", "prophet": "Prophet", "gb": "Gradient boosting"}
GREY, BLUE, ORANGE = "#7f7f7f", "#1f77b4", "#d95f02"
DAY_NOTE = "Day numbers are a reconstructed index (the source file has no dates), not calendar dates."


@st.cache_data
def load_data():
    return {name: pd.read_csv(DATA / f"{name}.csv") for name in FILES}


missing = [f"{n}.csv" for n in FILES if not (DATA / f"{n}.csv").exists()]
if missing:
    st.error(f"Missing data files in the data folder: {', '.join(missing)}")
    st.stop()
D = load_data()

st.title("Afficionado Coffee Roasters: demand forecasts")
st.caption("Store-wise revenue and demand forecasts for the next 30 days, with hourly peaks and a model comparison.")

# ---------------------------------------------------------------- sidebar
st.sidebar.header("Controls")
store_name = st.sidebar.selectbox("Store", list(STORES.values()))
store = {v: k for k, v in STORES.items()}[store_name]
horizon = st.sidebar.slider("Forecast horizon (days ahead)", 1, 30, 7)
measure = st.sidebar.radio("Measure", ["Revenue", "Quantity (transactions)"])
hourly_model = st.sidebar.radio("Hourly forecast model", ["Prophet", "7-day moving average"])
st.sidebar.caption(DAY_NOTE)

band = "short" if horizon <= 7 else "medium"
band_label = "1-7 days" if band == "short" else "14-30 days"


def kpi_value(table, column, **filters):
    df = D[table]
    mask = df["store"] == store
    for col, val in filters.items():
        mask &= df[col] == val
    vals = df.loc[mask, column]
    return float(vals.iloc[0]) if len(vals) else float("nan")


tab_fc, tab_heat, tab_models, tab_about = st.tabs(
    ["Forecast", "Hourly demand heatmap", "Model comparison", "About and limitations"])

# ---------------------------------------------------------------- forecast tab
with tab_fc:
    hist = D["history_daily"].query("store_id == @store").sort_values("day").tail(60)
    fig = go.Figure()
    if measure == "Revenue":
        fut = D["future_daily"].query("store_id == @store and h <= @horizon").sort_values("h")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric(f"Base forecast, next {horizon} d", f"{fut['base'].sum():,.0f}")
        c2.metric("Low (calibrated)", f"{fut['low_cal'].sum():,.0f}")
        c3.metric("High (calibrated)", f"{fut['high_cal'].sum():,.0f}")
        c4.metric(f"Backtest accuracy, Prophet ({band_label})",
                  f"{kpi_value('kpi1_accuracy', band, model='prophet'):.1f}%")
        fig.add_trace(go.Scatter(x=hist["day"], y=hist["revenue"], mode="lines", name="Actual",
                                 line=dict(color=GREY)))
        fig.add_trace(go.Scatter(x=fut["day"], y=fut["high_cal"], mode="lines", line=dict(width=0),
                                 showlegend=False, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=fut["day"], y=fut["low_cal"], mode="lines", line=dict(width=0),
                                 fill="tonexty", fillcolor="rgba(31,119,180,0.2)",
                                 name="Calibrated 80% range"))
        fig.add_trace(go.Scatter(x=fut["day"], y=fut["base"], mode="lines", name="Prophet forecast",
                                 line=dict(color=BLUE)))
        fig.update_yaxes(title="Daily revenue")
        st.caption("The shaded range is built from the backtest (10th to 90th percentile of actual / forecast, "
                   "per store and horizon band), not from Prophet's own interval, which was too narrow. "
                   "The totals above sum the daily bounds, a conservative envelope. The base forecast "
                   "itself tends to run low (about 5 to 9% in the backtest).")
    else:
        fh = D["future_hourly"].query("store_id == @store and h <= @horizon")
        daily_q = fh.groupby("day")[["prophet", "moving_avg"]].sum().reset_index()
        p_tot, m_tot = daily_q["prophet"].sum(), daily_q["moving_avg"].sum()
        c1, c2, c3 = st.columns(3)
        c1.metric(f"Prophet, next {horizon} d", f"{p_tot:,.0f}")
        c2.metric(f"7-day moving average, next {horizon} d", f"{m_tot:,.0f}")
        c3.metric("Prophet vs moving average", f"{100 * (p_tot / m_tot - 1):+.1f}%")
        fig.add_trace(go.Scatter(x=hist["day"], y=hist["transactions"], mode="lines", name="Actual",
                                 line=dict(color=GREY)))
        fig.add_trace(go.Scatter(x=daily_q["day"], y=daily_q["prophet"], mode="lines", name="Prophet",
                                 line=dict(color=BLUE)))
        fig.add_trace(go.Scatter(x=daily_q["day"], y=daily_q["moving_avg"], mode="lines",
                                 name="7-day moving average", line=dict(color=ORANGE, dash="dash")))
        fig.update_yaxes(title="Transactions per day")
        st.caption("Quantity here is transaction volume summed over the store's typical open hours. "
                   "Hourly forecasts are point forecasts only: Prophet's hourly intervals covered just "
                   "54 to 71% in the backtest, so no band is shown.")
    fig.update_xaxes(title="Day index (placeholder, not calendar dates)")
    fig.update_layout(height=430, margin=dict(l=10, r=10, t=10, b=10), hovermode="x unified",
                      legend=dict(orientation="h", y=1.08))
    st.plotly_chart(fig, width="stretch")

# ---------------------------------------------------------------- heatmap tab
with tab_heat:
    col = "prophet" if hourly_model == "Prophet" else "moving_avg"
    model_key = col
    fh = D["future_hourly"].query("store_id == @store and h <= @horizon")
    pv = fh.pivot(index="hour", columns="h", values=col).sort_index()
    heat = go.Figure(go.Heatmap(z=pv.values, x=pv.columns.tolist(), y=pv.index.tolist(),
                                colorscale="YlOrRd", colorbar=dict(title="Transactions")))
    heat.update_yaxes(title="Hour of day", dtick=1, autorange="reversed")
    heat.update_xaxes(title="Days ahead")
    heat.update_layout(height=460, margin=dict(l=10, r=10, t=10, b=10))
    st.subheader(f"{store_name}: forecast transactions per hour ({hourly_model})")
    st.plotly_chart(heat, width="stretch")

    prof = fh.groupby("hour")[col].mean()
    top3 = sorted(prof.nlargest(3).index.tolist())
    st.markdown("**Predicted peak hours (top 3 by average forecast):** "
                + ", ".join(f"{h:02d}:00" for h in top3))
    bars = go.Figure(go.Bar(x=[f"{h:02d}:00" for h in prof.index], y=prof.values,
                            marker_color=[ORANGE if h in top3 else BLUE for h in prof.index]))
    bars.update_layout(height=300, margin=dict(l=10, r=10, t=10, b=10),
                       yaxis_title="Avg transactions per hour")
    st.plotly_chart(bars, width="stretch")

    p1, p2 = st.columns(2)
    p1.metric("Backtest peak capture, 1-7 days", f"{kpi_value('kpi2_peak_capture', 'short', model=model_key):.1f}%")
    p2.metric("Backtest peak capture, 14-30 days", f"{kpi_value('kpi2_peak_capture', 'medium', model=model_key):.1f}%")
    st.caption("Peak capture = share of a day's top 3 hours that the model's own top 3 hours caught "
               "(random guessing would capture about 24%). Forecasts cover each store's typical open hours "
               "and assume the hour is open; future opening hours are not modelled. Day-to-day variation in "
               "the heatmap is weak, so read it mainly as the hour-of-day pattern.")

# ---------------------------------------------------------------- model comparison tab
METRICS = {
    "Forecast accuracy, 1-7 days (%)": ("kpi1_accuracy", "short", None, True),
    "Forecast accuracy, 14-30 days (%)": ("kpi1_accuracy", "medium", None, True),
    "Stability: SD of fold accuracy (pp, lower is better)": ("kpi5_stability", "std_pp", None, False),
    "7-day revenue error: mean absolute % (lower is better)": ("kpi3_revenue_error", "abs_err_pct", "7-day", False),
    "30-day revenue error: mean absolute % (lower is better)": ("kpi3_revenue_error", "abs_err_pct", "30-day", False),
    "30-day revenue bias % (negative = forecast too low)": ("kpi3_revenue_error", "bias_pct", "30-day", None),
    "Peak demand capture, 1-7 days (%, hourly models)": ("kpi2_peak_capture", "short", None, True),
    "Peak demand capture, 14-30 days (%, hourly models)": ("kpi2_peak_capture", "medium", None, True),
}


def metric_table(label):
    table, column, window, _ = METRICS[label]
    df = D[table]
    if window:
        df = df[df["window"] == window]
    out = df[["store", "model", column]].rename(columns={column: "value"}).copy()
    out["Store"] = out["store"].map(STORES)
    out["Model"] = out["model"].map(MODELS).fillna(out["model"])
    return out


with tab_models:
    label = st.selectbox("Metric", list(METRICS))
    higher = METRICS[label][3]
    mt = metric_table(label)
    one = mt[mt["store"] == store].sort_values("value", ascending=(higher is False))
    best = one["value"].iloc[0] if higher is not None else None
    colors = [ORANGE if (best is not None and v == best) else BLUE for v in one["value"]]
    bar = go.Figure(go.Bar(x=one["Model"], y=one["value"], marker_color=colors,
                           text=[f"{v:.1f}" for v in one["value"]], textposition="outside"))
    bar.update_layout(height=380, margin=dict(l=10, r=10, t=10, b=10), yaxis_title=label)
    st.subheader(f"{store_name}: {label}")
    st.plotly_chart(bar, width="stretch")
    if higher is not None:
        st.caption("The best model on this metric is highlighted. ")
    st.caption("Seven overlapping backtest folds: differences between models under about 10% are not reliable.")

    st.markdown("**All stores**")
    wide = mt.pivot(index="Model", columns="Store", values="value").round(1)
    st.dataframe(wide, width="stretch")

    st.markdown("**Lead time accuracy: accuracy by days ahead (daily revenue)**")
    chosen = st.multiselect("Models", list(MODELS.values()), default=["Prophet", "Naive", "7-day moving average"])
    k4 = D["kpi4_lead_time"].query("store == @store")
    buckets = ["1-3", "4-7", "8-14", "15-21", "22-30"]
    lead = go.Figure()
    for key, nice in MODELS.items():
        if nice in chosen and key in set(k4["model"]):
            row = k4[k4["model"] == key].iloc[0]
            lead.add_trace(go.Scatter(x=buckets, y=[row[b] for b in buckets], mode="lines+markers", name=nice))
    lead.update_layout(height=340, margin=dict(l=10, r=10, t=10, b=10),
                       xaxis_title="Days ahead", yaxis_title="Forecast accuracy %")
    st.plotly_chart(lead, width="stretch")

# ---------------------------------------------------------------- about tab
with tab_about:
    st.markdown("""
**KPI definitions**
- **Forecast Accuracy %** = 100 x (1 - WAPE), where WAPE is total absolute error divided by total actual revenue.
- **Peak Demand Capture Rate** = 100% minus the peak error rate: the share of a store-day's top 3 hours that the model's top 3 hours caught (hourly forecasts only).
- **Revenue Forecast Error** = (forecast total - actual total) / actual total over a 7-day or 30-day window, as signed bias and mean absolute error.
- **Lead Time Accuracy** = forecast accuracy by days ahead.
- **Store Forecast Stability** = standard deviation of fold-level accuracy across the 7 backtest folds (lower is more stable).

**Method.** Time-based backtest, expanding window, 7 forecast origins, 30-day test windows, evaluated separately per store.
Forecasts shown are from Prophet (weekly seasonality on, yearly off), refit on all 181 days of history.

**Limitations**
- The data has no dates: days are a reconstructed index (181 days), so horizons are "days ahead" and no weekday or month patterns are claimed.
- 181 days is short. There is a strong upward trend, and the base forecast tends to run low.
- Prophet's own intervals were too narrow; the shaded range is calibrated on the same backtest rows it is judged on, so it covers about 80% by construction.
- Opening hours vary by store and day and are not modelled; hourly forecasts cover typical open hours and assume the hour is open.
- Seven overlapping folds: model differences under about 10% are not reliable.
- Revenue KPIs are for daily revenue only; peak capture is for hourly forecasts only.
""")
