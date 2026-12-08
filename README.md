# Afficionado Coffee Roasters: demand forecasting dashboard

A Streamlit app for store-wise demand forecasts, built from a 181-day backtest and forecasting notebook (Python, Prophet).

**What it shows**
- **Forecast:** history plus the next 1 to 30 days, by store, as revenue or transactions. Revenue forecasts have a calibrated 80% range.
- **Hourly demand heatmap:** hour of day by days ahead, with predicted peak hours.
- **Model comparison:** backtest KPIs for 7 models, plus accuracy by lead time.
- **About and limitations:** KPI definitions and caveats.

Controls: store selector, horizon slider, Revenue / Quantity toggle, hourly model choice (Prophet or 7-day moving average).

## Files

```
app.py
requirements.txt
data/                      (the 8 CSV files below)
```

| File | Columns |
|---|---|
| `history_daily.csv` | store_id, day, revenue, transactions |
| `future_daily.csv` | store_id, day, h, base, low_cal, high_cal |
| `future_hourly.csv` | store_id, store_name, day, h, hour, ds, prophet, moving_avg |
| `kpi1_accuracy.csv` | store, model, medium, short |
| `kpi2_peak_capture.csv` | store, model, medium, short |
| `kpi3_revenue_error.csv` | window, store, model, bias_pct, abs_err_pct, folds |
| `kpi4_lead_time.csv` | store, model, 1-3, 4-7, 8-14, 15-21, 22-30 |
| `kpi5_stability.csv` | store, model, mean_acc, std_pp, worst_fold, best_fold |

Store ids: 3 = Astoria, 5 = Lower Manhattan, 8 = Hell's Kitchen. `h` is days ahead (1 to 30). `day` is a reconstructed day index (history 1 to 181, forecast 182 to 211).

## Run locally

1. Install a recent Python 3 and open a terminal in this folder.
2. Install the packages: `pip install -r requirements.txt`
3. Make sure the 8 CSV files are in `data/` 
4. Start the app: `streamlit run app.py`

