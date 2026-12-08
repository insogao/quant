"""Resumable, throttled downloader for the China ETF dataset (public sources only).

Raw responses are cached under the HOLDOUT tree (they contain sealed dates):
    D:\\quant\\research_reframe\\holdout\\data\\etf\\_raw\\<stream>\\<key>.parquet
`build.py` then splits everything into research / test / sealed partitions.

Streams (one thread per host so each host is throttled independently):
    lists     : current SSE / SZSE / Sina / Eastmoney code lists (1 request each)
    sse_share : SSE daily ETF shares, one request per trading day (query.sse.com.cn)
    szse_share: SZSE daily ETF shares, 6-month windows (www.szse.cn)
    sina      : Sina unadjusted daily OHLCV + dividend/split factor file, per code
    overview  : Eastmoney F10 overview (inception, tracking index, fees), per code
    tx        : Tencent qfq/hfq/raw daily for 5 cross-check ETFs

No proxy: these are domestic hosts and the local proxy breaks some of them.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import random
import sys
import threading
import time
import traceback
from pathlib import Path

for _k in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy", "ALL_PROXY", "all_proxy"):
    os.environ.pop(_k, None)
os.environ["NO_PROXY"] = "*"

import pandas as pd  # noqa: E402
import requests  # noqa: E402
import akshare as ak  # noqa: E402

RAW = Path(r"D:\quant\research_reframe\holdout\data\etf\_raw")
LOG = RAW / "download.log"
CROSS_CHECK = ["510300", "510500", "159915", "518880", "511010"]
_log_lock = threading.Lock()


def log(msg: str) -> None:
    line = f"{dt.datetime.now():%Y-%m-%d %H:%M:%S} {msg}"
    with _log_lock:
        RAW.mkdir(parents=True, exist_ok=True)
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(line + "\n")
        print(line, flush=True)


class Throttle:
    def __init__(self, min_interval: float):
        self.min_interval = min_interval
        self.last = 0.0

    def wait(self) -> None:
        dt_ = time.monotonic() - self.last
        need = self.min_interval * random.uniform(1.0, 1.5)
        if dt_ < need:
            time.sleep(need - dt_)
        self.last = time.monotonic()


def fetch(fn, throttle: Throttle, what: str, tries: int = 4):
    """Call fn() with throttling + exponential backoff. Returns None after final failure."""
    for i in range(tries):
        throttle.wait()
        try:
            return fn()
        except Exception as e:  # noqa: BLE001
            back = [3, 10, 30, 90][i]
            log(f"WARN {what} attempt {i + 1}/{tries}: {type(e).__name__}: {str(e)[:200]} -> sleep {back}s")
            time.sleep(back)
    log(f"FAIL {what}")
    return None


def save(df: pd.DataFrame | None, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if df is None:
        df = pd.DataFrame()
    df = df.copy()
    for c in df.columns:
        if df[c].dtype == object:
            df[c] = df[c].astype("string")
    tmp = path.with_suffix(".tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(path)


# ---------------------------------------------------------------- lists
def run_lists() -> None:
    th = Throttle(1.0)
    d = RAW / "lists"
    jobs = {
        "szse_etf_list": lambda: ak.fund_etf_scale_szse(),
        "sina_etf_list": lambda: ak.fund_etf_category_sina(symbol="ETF基金"),
        "em_fund_names": lambda: ak.fund_name_em(),
    }
    for k, fn in jobs.items():
        p = d / f"{k}.parquet"
        if p.exists():
            continue
        df = fetch(fn, th, k)
        if df is not None:
            save(df, p)
            log(f"lists {k}: {df.shape}")


# ---------------------------------------------------------------- calendar
def trading_calendar() -> list[dt.date]:
    p = RAW / "lists" / "calendar_sina_sh510050.parquet"
    if not p.exists():
        df = fetch(lambda: ak.fund_etf_hist_sina(symbol="sh510050"), Throttle(1.0), "calendar")
        save(df[["date"]], p)
    cal = pd.to_datetime(pd.read_parquet(p)["date"]).dt.date.tolist()
    return sorted(cal)


# ---------------------------------------------------------------- SSE shares
def run_sse_share(start: dt.date = dt.date(2011, 1, 1)) -> None:
    th = Throttle(0.6)
    d = RAW / "sse_share"
    cal = [x for x in trading_calendar() if x >= start]
    todo = [x for x in cal if not (d / f"{x:%Y%m%d}.parquet").exists()]
    log(f"sse_share: {len(todo)} dates to fetch")
    for i, day in enumerate(todo):
        key = f"{day:%Y%m%d}"

        def fn(key=key):
            try:
                return ak.fund_etf_scale_sse(date=key)
            except KeyError:  # akshare raises KeyError when the result list is empty
                return pd.DataFrame()

        df = fetch(fn, th, f"sse_share {key}")
        if df is not None:
            save(df, d / f"{key}.parquet")
        if i % 200 == 0:
            log(f"sse_share progress {i}/{len(todo)} ({key}: {0 if df is None else len(df)} rows)")


# ---------------------------------------------------------------- SZSE shares
def run_szse_share(start: dt.date = dt.date(2016, 1, 1)) -> None:
    th = Throttle(1.5)
    d = RAW / "szse_share"
    today = dt.date.today()
    cur = start
    while cur <= today:
        end = min((pd.Timestamp(cur) + pd.DateOffset(months=3) - pd.Timedelta(days=1)).date(), today)
        key = f"{cur:%Y%m%d}_{end:%Y%m%d}"
        p = d / f"{key}.parquet"
        # always refetch the window containing today (it is incomplete)
        if not p.exists() or end >= today - dt.timedelta(days=3):
            df = fetch(lambda: ak.fund_scale_daily_szse(start_date=f"{cur:%Y%m%d}", end_date=f"{end:%Y%m%d}", symbol="ETF"),
                       th, f"szse_share {key}")
            if df is not None:
                save(df, p)
                log(f"szse_share {key}: {len(df)} rows, {df['日期'].nunique() if len(df) else 0} dates")
        cur = end + dt.timedelta(days=1)


# ---------------------------------------------------------------- universe of codes to fetch
def candidate_codes() -> list[str]:
    codes: set[str] = set()
    lists = RAW / "lists"
    s = pd.read_parquet(lists / "sina_etf_list.parquet")
    codes |= set(s["代码"].str[-6:])
    z = pd.read_parquet(lists / "szse_etf_list.parquet")
    codes |= set(z["基金代码"].astype(str).str.zfill(6))
    for sub, col in (("sse_share", "基金代码"), ("szse_share", "基金代码")):
        for f in (RAW / sub).glob("*.parquet"):
            df = pd.read_parquet(f)
            if col in df.columns:
                codes |= set(df[col].astype(str).str.zfill(6))
    # Eastmoney full fund-name list: exchange ETF code ranges whose name says ETF
    em = pd.read_parquet(lists / "em_fund_names.parquet")
    em = em[em["基金代码"].str.match(r"^(51|52|53|55|56|58|159)") & em["基金简称"].str.contains("ETF", case=False, na=False)]
    em = em[~em["基金简称"].str.contains("联接", na=False)]
    codes |= set(em["基金代码"])
    codes = {c for c in codes if c[:2] in ("51", "52", "53", "55", "56", "58") or c.startswith("159")}
    return sorted(codes)


def sina_symbol(code: str) -> str:
    return ("sz" if code.startswith("1") else "sh") + code


def run_sina(codes: list[str]) -> None:
    th = Throttle(0.8)
    d = RAW / "sina_hist"
    f = RAW / "sina_factor"
    for i, code in enumerate(codes):
        sym = sina_symbol(code)
        p = d / f"{code}.parquet"
        if not p.exists():
            df = fetch(lambda: ak.fund_etf_hist_sina(symbol=sym), th, f"sina_hist {code}")
            if df is not None:
                save(df, p)
        q = f / f"{code}.parquet"
        if not q.exists():
            def get_factor():
                r = requests.get(f"https://finance.sina.com.cn/realstock/company/{sym}/hfq.js", timeout=30,
                                 headers={"User-Agent": "Mozilla/5.0", "Referer": "https://finance.sina.com.cn/"})
                if r.status_code == 404:  # Sina serves no factor file for funds without events
                    return pd.DataFrame(columns=["d", "f", "s", "u", "http404"])
                r.raise_for_status()
                t = r.text
                if not t.startswith("var"):
                    return pd.DataFrame(columns=["d", "f", "s", "u"])
                j = json.loads(t[t.index("{"): t.rindex("}") + 1])
                return pd.DataFrame(j.get("data", []))
            df = fetch(get_factor, th, f"sina_factor {code}")
            if df is not None:
                save(df, q)
        if i % 100 == 0:
            log(f"sina progress {i}/{len(codes)}")


def run_overview(codes: list[str]) -> None:
    th = Throttle(0.8)
    d = RAW / "em_overview"
    for i, code in enumerate(codes):
        p = d / f"{code}.parquet"
        if p.exists():
            continue
        df = fetch(lambda: ak.fund_overview_em(symbol=code), th, f"overview {code}", tries=2)
        if df is not None:
            save(df, p)
        if i % 100 == 0:
            log(f"overview progress {i}/{len(codes)}")


def run_tx() -> None:
    th = Throttle(1.0)
    d = RAW / "tx_hist"
    for code in CROSS_CHECK:
        sym = sina_symbol(code)
        for adj in ("", "qfq", "hfq"):
            p = d / f"{code}_{adj or 'raw'}.parquet"
            if p.exists():
                continue
            df = fetch(lambda: ak.stock_zh_a_hist_tx(symbol=sym, adjust=adj), th, f"tx {code} {adj}")
            if df is not None:
                save(df, p)
    log("tx done")


NAV_FORCED = ["518880", "511010", "510300", "510500", "159915", "513100"]


def select_nav_codes(n_top: int = 49, n_cross: int = 6) -> pd.DataFrame:
    """~50 liquid ETFs by mean amount over the last 20 trading days up to 2024-12-31 (research data
    only). Money-market ETFs are excluded (NAV ~ constant, premium uninformative). Adds the forced
    cross-check names and the top cross-border names, if they traded in Dec 2024."""
    d = pd.read_parquet(r"D:\quant\research_reframe\data\etf\research\daily.parquet", columns=["date", "code", "amount"])
    inst = pd.read_parquet(r"D:\quant\research_reframe\data\etf\instruments.parquet", columns=["code", "name", "category"])
    last20 = sorted(d["date"].unique())[-20:]
    a = d[d["date"].isin(last20)].groupby("code")["amount"].mean().rename("amt20").reset_index().merge(inst, on="code")
    a = a[a["category"] != "money_market"].sort_values("amt20", ascending=False)
    top = a.head(n_top)
    cross = a[a["category"] == "cross_border_qdii"].head(n_cross)
    forced = a[a["code"].isin(NAV_FORCED)]
    sel = pd.concat([top.assign(reason="top_amt20"), cross.assign(reason="top_cross_border"),
                     forced.assign(reason="forced")]).drop_duplicates("code")
    sel["asof"] = pd.Timestamp(last20[-1])
    return sel.reset_index(drop=True)


def run_nav() -> None:
    th = Throttle(0.6)
    d = RAW / "em_nav"
    sel = select_nav_codes()
    save(sel, RAW / "lists" / "nav_codes.parquet")
    log(f"nav: {len(sel)} codes")
    url = "https://api.fund.eastmoney.com/f10/lsjz"
    for i, code in enumerate(sel["code"]):
        p = d / f"{code}.parquet"
        if p.exists():
            continue
        hdr = {"User-Agent": "Mozilla/5.0", "Referer": f"https://fundf10.eastmoney.com/jjjz_{code}.html"}

        def page(n, code=code, hdr=hdr):
            r = requests.get(url, params={"fundCode": code, "pageIndex": n, "pageSize": 20, "startDate": "", "endDate": ""},
                             headers=hdr, timeout=30)
            r.raise_for_status()
            j = r.json()
            if j.get("Data") is None:
                raise ValueError(f"no Data: {str(j)[:150]}")
            return j

        first = fetch(lambda: page(1), th, f"nav {code} p1")
        if first is None:
            continue
        total = int(first["TotalCount"])
        rows = list(first["Data"]["LSJZList"])
        ok = True
        for n in range(2, (total + 19) // 20 + 1):
            j = fetch(lambda n=n: page(n), th, f"nav {code} p{n}")
            if j is None:
                ok = False
                break
            rows += j["Data"]["LSJZList"]
        if ok:
            save(pd.DataFrame(rows), p)
            log(f"nav {code}: {len(rows)}/{total} rows ({i + 1}/{len(sel)})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["lists", "shares", "perfund", "nav", "all"])
    a = ap.parse_args()
    try:
        if a.phase in ("lists", "all"):
            run_lists()
            trading_calendar()
        if a.phase in ("shares", "all"):
            ts = [threading.Thread(target=run_sse_share), threading.Thread(target=run_szse_share), threading.Thread(target=run_tx)]
            [t.start() for t in ts]
            [t.join() for t in ts]
        if a.phase in ("perfund", "all"):
            codes = candidate_codes()
            log(f"perfund: {len(codes)} candidate codes")
            pd.Series(codes, name="code").to_frame().to_parquet(RAW / "lists" / "candidate_codes.parquet", index=False)
            ts = [threading.Thread(target=run_sina, args=(codes,)), threading.Thread(target=run_overview, args=(codes,))]
            [t.start() for t in ts]
            [t.join() for t in ts]
        if a.phase == "nav":
            run_nav()
        log(f"phase {a.phase} finished")
    except Exception:
        log("FATAL " + traceback.format_exc())
        sys.exit(1)


if __name__ == "__main__":
    main()
