# Time-Series Forecasting (SARIMAX)

A forecasting project aligned to your resume: *SARIMAX / Prophet used for demand forecasting*.

## What this project demonstrates
- Synthetic daily demand series with trend + weekly + yearly effects and promo spikes.
- Train SARIMAX with weekly seasonality.
- Backtest and export forecasts.

## Quickstart
```bash
python -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
```
```bash
python scripts/make_data.py
```
```bash
python scripts/train.py
```
```bash
python scripts/evaluate.py
```

## Repo structure
- `data/raw/daily_demand.csv (included)`
- `scripts/train.py (SARIMAX)`
- `outputs/forecast_last_60_days.csv`

## Outputs you should expect
- **Primary metric:** MAE on backtest window
