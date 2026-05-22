import os
import requests
import pandas as pd
import time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from dotenv import load_dotenv

# load POLYGON_API_KEY (and anything else) from .env at the repo root
load_dotenv()

def fetch_ticker_data(ticker_name, dir_path, multiplier, timespan, start_date, end_date):
    try:
        api_key = os.environ["POLYGON_API_KEY"]
    except KeyError:
        raise RuntimeError(
            "POLYGON_API_KEY environment variable not set. "
            "In PowerShell: $env:POLYGON_API_KEY = 'your-key-here'"
        )
    rows = []

    # 2-month windows. pd.date_range with freq="2MS" only emits the
    # first-of-month timestamps strictly inside [start, end], silently dropping
    # any partial window at the start (if start_date is not a 2-month-start) and
    # at the end (if end_date is past the last 2MS boundary). Pin the actual
    # start_date and end_date onto the boundary list so neither edge is lost.
    start_ts = pd.Timestamp(start_date)
    end_ts = pd.Timestamp(end_date)
    dates = pd.date_range(start=start_ts, end=end_ts, freq="2MS").tolist()
    if not dates or dates[0] > start_ts:
        dates.insert(0, start_ts)
    if dates[-1] < end_ts:
        dates.append(end_ts)

    print(f"Requesting data from polygon: {ticker_name}, {multiplier}-{timespan}")

    for i in range(len(dates) - 1):
        current_date = dates[i].date()
        next_date = dates[i + 1].date()

        # Retry logic - retry on any non-200 response (Polygon returns 401 instead of 429
        # for rate-limit on some plans, so 429-only catch was leaving silent gaps).
        for attempt in range(5):
            try:
                url = f"https://api.polygon.io/v2/aggs/ticker/{ticker_name}/range/{multiplier}/{timespan}/{current_date}/{next_date}?adjusted=true&sort=asc&limit=50000&apiKey={api_key}"
                response = requests.get(url)
                if response.status_code != 200:
                    print(f"[{ticker_name}] HTTP {response.status_code} on {current_date} → retrying (attempt {attempt+1}/5)...")
                    time.sleep(2 * (attempt + 1))
                    continue

                data = response.json()
                if "error" in data or data.get("status") == "ERROR":
                    print(f"[{ticker_name}] Polygon error on {current_date}: {data.get('error', 'Unknown')} → retrying...")
                    time.sleep(2 * (attempt + 1))
                    continue

                # Success
                break

            except requests.exceptions.RequestException as e:
                print(f"[{ticker_name}] Exception on {current_date}: {e} → retrying...")
                time.sleep(2 * (attempt + 1))
        else:
            print(f"[{ticker_name}] FAILED after 5 retries: {current_date} → {next_date} (data WILL have a gap here)")
            continue

        if not data.get("results"):
            continue

        for candle in data["results"]:
            rows.append({
                "t": candle["t"],
                "o": candle["o"],
                "h": candle["h"],
                "l": candle["l"],
                "c": candle["c"],
                "v": candle["v"]
            })

    print(f"Finished processing: {ticker_name}, Total: {len(rows)} candles")

    df = pd.DataFrame(rows)
    df["t"] = pd.to_datetime(df["t"], unit="ms")
    df.rename(columns={"t": "timestamp", "o": "open", "h": "high", "l": "low", "c": "close", "v": "volume"}, inplace=True)
    df = df.set_index("timestamp").between_time("09:30", "15:55").reset_index()
    file_path = dir_path / Path(f"{ticker_name}.csv")
    df.to_csv(file_path, index=False)

def run(config):
    tickers = config["tickers"]
    multiplier = config["multiplier"]
    timespan = config["timespan"]
    start_date = config["start_date"]
    end_date = config["end_date"]
    # write to the same directory enrichment reads from, so a fresh ingest
    # feeds the next pipeline stage without any manual path juggling.
    output_dir = Path(config["input_dir"])

    output_dir.mkdir(parents=True, exist_ok=True)

    partial_function = partial(fetch_ticker_data, dir_path=output_dir, multiplier=multiplier, timespan=timespan, start_date=start_date, end_date=end_date)
    with ProcessPoolExecutor(max_workers=8) as executor:
        list(executor.map(partial_function, tickers))
    
if __name__ == "__main__":
    run()


