"""
Download daily closes and volumes from Yahoo Finance.

Constituents come from Wikipedia's S&P 500 list; they are ranked by current
Yahoo market cap and the top --n_stocks are kept. Writes, into --out_dir:
  - constituents_marketcap.csv : every constituent with its market cap
  - closes.csv                 : date x ticker adjusted daily closes (same
                                 wide layout as DowJones.csv prices)
  - volumes.csv                : date x ticker daily trading volumes

    python src/Chiarella/sp500/download_yahoo.py --start 2026-01-01 --n_stocks 20
"""
import argparse
import io
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile

import pandas as pd

WIKI_URL = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
# Second share class of a company already in the index (same price path)
DUPLICATE_SHARE_CLASSES = {"GOOG", "FOX", "NWS"}


def sp500_tickers() -> list[str]:
    import requests

    html = requests.get(WIKI_URL, headers={"User-Agent": "Mozilla/5.0"}, timeout=30).text
    table = pd.read_html(io.StringIO(html))[0]
    # Yahoo uses '-' where the S&P list uses '.' (BRK.B -> BRK-B)
    tickers = [t.replace(".", "-") for t in table["Symbol"]]
    return [t for t in tickers if t not in DUPLICATE_SHARE_CLASSES]


def market_cap(ticker: str) -> float:
    import yfinance as yf

    try:
        return float(yf.Ticker(ticker).fast_info["marketCap"])
    except Exception:
        return float("nan")


def download_prices_and_volumes(tickers, start, end):
    import yfinance as yf

    data = yf.download(
        tickers, start=start, end=end, interval="1d", auto_adjust=True,
        progress=False, group_by="column", multi_level_index=True, timeout=30,
    )
    if data is None or data.empty:
        raise RuntimeError("Yahoo Finance returned no daily prices or volumes")
    closes = data["Close"].reindex(columns=tickers)
    volumes = data["Volume"].reindex(index=closes.index, columns=tickers)
    missing = [ticker for ticker in tickers if not closes[ticker].notna().any()]
    if missing:
        raise RuntimeError(f"Yahoo Finance returned no closing prices for {', '.join(missing)}")
    return closes, volumes


def write_csv(frame, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False, mode="w") as handle:
        temp_path = Path(handle.name)
        try:
            frame.to_csv(handle, index_label="date")
            handle.close()
            temp_path.replace(path)
        finally:
            temp_path.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default="2026-01-01")
    parser.add_argument("--end", default=None, help="Exclusive end date (default: today)")
    parser.add_argument("--n_stocks", type=int, default=20)
    parser.add_argument("--out_dir", default="data/yahoo_sp500_2026")
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    tickers = sp500_tickers()
    print(f"{len(tickers)} S&P 500 constituents; fetching market caps …")
    with ThreadPoolExecutor(16) as pool:
        caps = list(pool.map(market_cap, tickers))
    ranking = (
        pd.DataFrame({"ticker": tickers, "market_cap": caps})
        .sort_values("market_cap", ascending=False, na_position="last")
        .reset_index(drop=True)
    )
    ranking.to_csv(os.path.join(args.out_dir, "constituents_marketcap.csv"), index=False)
    top = ranking["ticker"].head(args.n_stocks).tolist()
    print("Top by market cap:", top)

    closes, volumes = download_prices_and_volumes(top, args.start, args.end)
    write_csv(closes, os.path.join(args.out_dir, "closes.csv"))
    write_csv(volumes, os.path.join(args.out_dir, "volumes.csv"))
    print(f"{len(closes)} days {closes.index.min().date()} → {closes.index.max().date()}; "
          f"missing per ticker: {closes.isna().sum().to_dict()}")


if __name__ == "__main__":
    main()
