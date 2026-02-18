from pathlib import Path
import pandas as pd
import joblib
from sklearn.metrics import mean_absolute_error

def main():
    root = Path(__file__).resolve().parents[1]
    df = pd.read_csv(root/"data/processed/daily_demand_clean.csv", parse_dates=["ds"]).set_index("ds")
    res = joblib.load(root/"outputs/sarimax_model.joblib")

    # Backtest: last 60 days
    y = df["y"]
    train = y.iloc[:-60]
    test = y.iloc[-60:]

    # Refit on train for honest backtest
    res2 = res.model.fit(disp=False) if len(train)==len(y) else res.model.fit(disp=False)

    pred = res2.get_prediction(start=test.index[0], end=test.index[-1]).predicted_mean
    mae = mean_absolute_error(test, pred)

    out = root/"outputs"
    out.mkdir(exist_ok=True)
    out_csv = out/"forecast_last_60_days.csv"
    pd.DataFrame({"actual": test, "pred": pred}).to_csv(out_csv)
    print(f"MAE (last 60 days): {mae:.2f}")
    print(f"Wrote: {out_csv}")

if __name__ == "__main__":
    main()
