"""
Earnings-based (relative P/E) value signal for the real-stock study, from SEC EDGAR.

For every ticker in <data_dir>/closes.csv:
  1. download the diluted EPS reported in 10-Q / 10-K filings (XBRL company-concept API,
     us-gaap EarningsPerShareDiluted, falling back to Basic), cached in <out_dir>/raw/,
  2. rebuild quarterly EPS: 3-month values as reported; Q4 = annual - 9-month YTD
     (or annual - Q1 - Q2 - Q3),
  2b. stock splits are detected from restatements (same period, integer ratio between filings)
     and every EPS is converted to current share units, like the split-adjusted closes;
     BRK-B EPS (per class A share) is divided by 1500,
  3. TTM EPS = sum of the last 4 consecutive quarters, AVAILABLE from the filing date of the
     report that completes it (no look-ahead on information). Amounts are taken from the most
     recent filing of each period, so they are restated for stock splits like the adjusted closes,
  4. earnings yield EY_i,t = TTM EPS / close (defined also for negative earnings),
     market EY_t = cross-sectional median of EY over the tickers,
     relative value x_i,t = EY_i,t - EY_mkt,t  (> 0: cheaper than the market).

Writes <out_dir>/relative_ey.csv (date x ticker, x), ey.csv, ttm_eps.csv and quarters.csv.
real_stock_episodes.py --fundamental pe standardizes x per stock on the train days only and
uses it as the log mispricing (scaled to the ABM std).

    python src/Chiarella/sp500/pe_fundamental.py --out_dir data/pe_fundamental
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import pandas as pd
import requests

_SRC_DIR = str(Path(__file__).resolve().parents[2])
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

from Chiarella.sp500.data_paths import DATA_DIR

TAGS = ["EarningsPerShareDiluted", "EarningsPerShareBasic", "EarningsPerShareBasicAndDiluted"]


def sec_headers():
    user_agent = os.environ.get("SEC_USER_AGENT", "").strip()
    if not user_agent:
        raise ValueError("Set SEC_USER_AGENT to your name or institution and a contact email to download SEC filings")
    return {"User-Agent": user_agent}


def cik_map():
    r = requests.get("https://www.sec.gov/files/company_tickers.json", headers=sec_headers(), timeout=30)
    r.raise_for_status()
    return {v["ticker"].upper(): int(v["cik_str"]) for v in r.json().values()}


def fetch_concept(cik, tag, raw_dir):
    path = os.path.join(raw_dir, f"{cik}_{tag}.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    url = f"https://data.sec.gov/api/xbrl/companyconcept/CIK{cik:010d}/us-gaap/{tag}.json"
    r = requests.get(url, headers=sec_headers(), timeout=30)
    time.sleep(0.2)                       # SEC fair-access limit is 10 requests / s
    if r.status_code == 404:
        return None
    r.raise_for_status()
    data = r.json()
    with NamedTemporaryFile(dir=raw_dir, delete=False, mode="w") as f:
        temp_path = Path(f.name)
        try:
            json.dump(data, f)
            f.close()
            temp_path.replace(path)
        finally:
            temp_path.unlink(missing_ok=True)
    return data


SPLIT_FACTORS = [2, 3, 4, 5, 6, 8, 10, 15, 20, 25, 30, 40, 50]
# EPS reported per share of another class than the traded one (BRK-B = 1/1500 of a class A share)
SHARE_CLASS_FACTOR = {"BRK-B": 1500.0}


def detect_splits(df):
    """Stock splits from restatements: the same period reported in two filings with an integer
    ratio k (old / new). Returns [(k, first post-split filing date)]."""
    events = []
    for _, g in df.sort_values("filed").groupby(["start", "end"]):
        v, d = g["val"].to_numpy(), g["filed"].to_numpy()
        for i in range(1, len(v)):
            if v[i] == 0 or v[i - 1] == 0 or np.sign(v[i]) != np.sign(v[i - 1]):
                continue
            r = v[i - 1] / v[i]
            for k in SPLIT_FACTORS:
                if abs(r / k - 1) < 0.03:
                    events.append((k, pd.Timestamp(d[i])))
    merged = []
    for k, d in sorted(events, key=lambda e: e[1]):
        if merged and merged[-1][0] == k and (d - merged[-1][1]).days < 400:
            continue                                   # same split seen in another period
        merged.append((k, d))
    return merged


def facts_frame(data, ticker=None):
    rows = []
    for unit, items in data["units"].items():
        if "/shares" not in unit:
            continue
        for it in items:
            if it.get("form") not in ("10-Q", "10-K", "10-Q/A", "10-K/A") or "start" not in it:
                continue
            rows.append({"start": it["start"], "end": it["end"], "val": float(it["val"]),
                         "filed": it["filed"], "form": it["form"]})
    df = pd.DataFrame(rows)
    if df.empty:
        return df, []
    for c in ("start", "end", "filed"):
        df[c] = pd.to_datetime(df[c])
    df["days"] = (df["end"] - df["start"]).dt.days
    splits = detect_splits(df)
    # every value in current share units: divide by the splits that happened after its filing
    factor = np.ones(len(df))
    for k, d in splits:
        factor[(df["filed"] < d).to_numpy()] *= k
    df["val"] = df["val"] / factor / SHARE_CLASS_FACTOR.get(ticker, 1.0)
    # availability = first filing reporting the period; amount = latest filing
    g = df.sort_values("filed").groupby(["start", "end"])
    out = g.agg(val=("val", "last"), first_filed=("filed", "first"), days=("days", "first")).reset_index()
    return out, splits


def quarterly_eps(f):
    """3-month EPS per fiscal quarter end, with the date it became public."""
    q = f[(f.days >= 80) & (f.days <= 100)][["start", "end", "val", "first_filed"]].copy()
    annual = f[(f.days >= 350) & (f.days <= 380)]
    ytd9 = f[(f.days >= 260) & (f.days <= 285)]
    extra = []
    for _, a in annual.iterrows():
        same = q[(q.end - a.end).abs().dt.days <= 5]
        if len(same) and (same.first_filed <= a.first_filed).any():
            continue                                   # Q4 already public as a quarter
        nine = ytd9[(ytd9.start - a.start).abs().dt.days <= 5]
        nine = nine[(nine.end < a.end) & (nine.end > a.end - pd.Timedelta(days=110))]
        if len(nine):
            v = a.val - nine.iloc[-1].val
        else:
            inside = q[(q.start >= a.start - pd.Timedelta(days=5)) & (q.end < a.end - pd.Timedelta(days=30))]
            if len(inside) != 3:
                continue
            v = a.val - inside.val.sum()
        extra.append({"start": a.end - pd.Timedelta(days=91), "end": a.end, "val": v, "first_filed": a.first_filed})
    # restated periods (e.g. after a spin-off) appear twice: keep the first published version
    q = pd.concat([q, pd.DataFrame(extra)], ignore_index=True)
    q["end_key"] = q["end"].dt.to_period("W")
    q = q.sort_values(["end_key", "first_filed"]).drop_duplicates("end_key", keep="first")
    q = q.drop(columns="end_key").sort_values("end").reset_index(drop=True)
    return q


def ttm_series(q):
    """TTM EPS at each quarter end with 4 consecutive quarters; available at max filing date."""
    rows = []
    for k in range(3, len(q)):
        w = q.iloc[k - 3: k + 1]
        gaps = w.end.diff().dt.days.iloc[1:]
        if (gaps < 70).any() or (gaps > 125).any():
            continue
        rows.append({"end": w.end.iloc[-1], "available": w.first_filed.max(), "ttm_eps": w.val.sum()})
    return pd.DataFrame(rows)


def build_earnings_tables(closes, raw_dir, max_age=200):
    os.makedirs(raw_dir, exist_ok=True)
    ciks = cik_map()
    ttm_daily, quarters = {}, []
    for t in closes.columns:
        cik = ciks.get(t.upper()) or ciks.get(t.upper().replace("-", "."))
        if cik is None:
            print(f"{t}: no CIK, skipped")
            continue
        q = None
        for tag in TAGS:
            data = fetch_concept(cik, tag, raw_dir)
            if data is None:
                continue
            f, splits = facts_frame(data, t)
            if f.empty:
                continue
            q = quarterly_eps(f)
            if len(q) >= 8:
                break
        if q is None or len(q) < 8:
            print(f"{t}: not enough EPS data, skipped")
            continue
        tt = ttm_series(q)
        if tt.empty:
            print(f"{t}: no consecutive quarters for TTM EPS, skipped")
            continue
        q["ticker"], q["tag"] = t, tag
        quarters.append(q)
        s = tt.sort_values("available").drop_duplicates("available", keep="last").set_index("available")["ttm_eps"]
        daily = s.reindex(closes.index.union(s.index)).ffill().reindex(closes.index)
        # a TTM older than --max_age days (company stopped reporting the tag) is not used
        avail = pd.Series(s.index, index=s.index).reindex(closes.index.union(s.index)).ffill().reindex(closes.index)
        daily[(closes.index - avail).dt.days > max_age] = np.nan
        ttm_daily[t] = daily
        first = closes.index[ttm_daily[t].notna()][0].date() if ttm_daily[t].notna().any() else None
        print(f"{t}: tag {tag}, splits {[(k, str(d.date())) for k, d in splits]}, {len(q)} quarters, TTM from {first}, last TTM {s.iloc[-1]:.2f}")
    if not quarters:
        raise ValueError("No usable quarterly earnings from SEC EDGAR")
    ttm = pd.DataFrame(ttm_daily, index=closes.index)
    ttm = ttm.loc[:, ttm.notna().mean() > 0.95]          # drop tickers without usable recent EPS
    ey = ttm / closes[ttm.columns]
    rel = ey.sub(ey.median(axis=1), axis=0)
    return rel, ey, ttm, pd.concat(quarters, ignore_index=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default=str(DATA_DIR / "yahoo_sp500_2021"))
    ap.add_argument("--out_dir", default=str(DATA_DIR / "pe_fundamental"))
    ap.add_argument("--max_age", type=int, default=200, help="Max age (days) of the latest TTM EPS")
    a = ap.parse_args()
    closes = pd.read_csv(os.path.join(a.data_dir, "closes.csv"), index_col=0, parse_dates=True)
    rel, ey, ttm, quarters = build_earnings_tables(closes, os.path.join(a.out_dir, "raw"), a.max_age)
    ttm.to_csv(os.path.join(a.out_dir, "ttm_eps.csv"))
    ey.to_csv(os.path.join(a.out_dir, "ey.csv"))
    rel.to_csv(os.path.join(a.out_dir, "relative_ey.csv"))
    quarters.to_csv(os.path.join(a.out_dir, "quarters.csv"), index=False)
    print("missing fraction per ticker:\n", rel.isna().mean().round(3).to_string())


if __name__ == "__main__":
    main()
