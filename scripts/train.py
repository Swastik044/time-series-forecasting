from pathlib import Path
import pandas as pd
import joblib
from statsmodels.tsa.statespace.sarimax import SARIMAX

def main():
    root = Path(__file__).resolve().parents[1]
    data_path = root/"data/processed/daily_demand_clean.csv"
    if not data_path.exists():
        raise FileNotFoundError("Run: python scripts/make_data.py")

    df = pd.read_csv(data_path, parse_dates=["ds"])
    df = df.set_index("ds")
    y = df["y"]

    # Simple SARIMAX setup: weekly seasonality
    model = SARIMAX(
        y,
        order=(1,1,1),
        seasonal_order=(1,1,1,7),
        enforce_stationarity=False,
        enforce_invertibility=False
    )
    res = model.fit(disp=False)

    out = root/"outputs"
    out.mkdir(exist_ok=True)
    joblib.dump(res, out/"sarimax_model.joblib")
    print("Saved model to outputs/sarimax_model.joblib")

if __name__ == "__main__":
    main()
