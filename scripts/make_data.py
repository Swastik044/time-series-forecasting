import pandas as pd
from pathlib import Path

def main():
    root = Path(__file__).resolve().parents[1]
    raw = root/"data/raw/daily_demand.csv"
    out = root/"data/processed/daily_demand_clean.csv"
    out.parent.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(raw)
    df["ds"] = pd.to_datetime(df["ds"])
    df = df.sort_values("ds")
    df.to_csv(out, index=False)
    print(f"Wrote: {out} ({len(df)} rows)")

if __name__ == "__main__":
    main()
