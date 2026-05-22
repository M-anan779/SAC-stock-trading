import pandas as pd

df = pd.read_csv("data/raw_csv_1-minute/SPY.csv", index_col=0).reset_index(drop=True)
df = df[["timestamp","open","high","low","close","volume","market_price"]]
df.to_csv("data/raw_csv_1-minute/SPY.csv", index=False)
