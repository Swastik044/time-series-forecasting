from pathlib import Path
import pandas as pd

def test_ts_data_length():
    root = Path(__file__).resolve().parents[1]
    df = pd.read_csv(root/"data/raw/daily_demand.csv")
    assert len(df) >= 500
    assert {"ds","y","promo_flag"} <= set(df.columns)
