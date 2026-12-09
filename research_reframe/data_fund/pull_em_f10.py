"""Eastmoney F10 statements (latest/restated values) per symbol: income, balance, cash flow.

Variants: G (general), B (bank), I (insurance), S (securities). Detection: G balance first; if it is
empty while the stock has data, try B, I, S. Query-time filter: REPORT_DATE >= 2009-12-31 and
NOTICE_DATE <= 2026-09-30 (sealed never requested); asserted again before write.
Universe: BaoStock SH/SZ universe (incl. delisted) + BSE from cninfo bj_stock.json (920xxx.BJ).
Checkpoint: _raw/em/done/<secu>.json. Single process, ~1 req/s.
"""
from __future__ import annotations

import datetime as dt
import json
import sys
import time
import traceback

import pandas as pd
import requests

from fund_common import ANN_END, PERIOD_START, RAW, Throttle, log, save_parquet, write_progress

EM = RAW / "em"
DONE = EM / "done"
URL = "https://datacenter.eastmoney.com/securities/api/data/get"
S = requests.Session()
S.trust_env = False
S.headers["User-Agent"] = "Mozilla/5.0"
TH = Throttle(0.9)
NAME = "em_f10"


def sty(prefix, kind):
    return f"F10_FINANCE_{prefix}BALANCE" if kind == "BALANCE" else f"APP_F10_{prefix}{kind}"


def get(params, tries=5):
    for i in range(tries):
        TH.wait()
        try:
            r = S.get(URL, params=params, timeout=40)
            r.raise_for_status()
            return r.json()
        except Exception as e:  # noqa: BLE001
            back = [5, 20, 60, 180, 600][i]
            log(NAME, f"WARN {params.get('type')} {params.get('filter')[:40]}: {type(e).__name__} {str(e)[:100]} -> {back}s")
            time.sleep(back)
    raise RuntimeError("eastmoney request failed repeatedly")


def fetch(prefix, kind, secu):
    rows, page = [], 1
    while True:
        j = get({"type": f"RPT_F10_FINANCE_{prefix}{kind}", "sty": sty(prefix, kind),
                 "filter": f'(SECUCODE="{secu}")(REPORT_DATE>=\'{PERIOD_START}\')(NOTICE_DATE<=\'{ANN_END}\')',
                 "p": page, "ps": 200, "sr": -1, "st": "REPORT_DATE", "source": "HSF10", "client": "PC"})
        res = j.get("result") or {}
        rows += res.get("data") or []
        if page >= int(res.get("pages") or 1):
            break
        page += 1
    return pd.DataFrame(rows)


def build_universe():
    u = pd.read_parquet(RAW / "bs" / "universe.parquet")
    secu = [f"{c[3:]}.{c[:2].upper()}" for c in u["code"]]
    r = S.get("http://www.cninfo.com.cn/new/data/bj_stock.json", timeout=30)
    bj = r.json()["stockList"]
    rows = [{"secucode": s, "board_src": "bs"} for s in secu]
    for x in bj:
        old = x["orgId"][5:] if str(x.get("orgId", "")).startswith("gfbj0") else None
        rows.append({"secucode": f"{x['code']}.BJ", "board_src": "cninfo_bj", "bse_old_code": old, "name": x.get("zwjc")})
    df = pd.DataFrame(rows).drop_duplicates("secucode")
    save_parquet(df, EM / "universe.parquet")
    log(NAME, f"universe {len(df)} ({len(bj)} BSE)")


def main():
    DONE.mkdir(parents=True, exist_ok=True)
    uni = pd.read_parquet(EM / "universe.parquet")
    t0, n = time.time(), 0
    for secu in uni["secucode"]:
        if (DONE / f"{secu}.json").exists():
            continue
        try:
            variant = "G"
            bal = fetch("G", "BALANCE", secu)
            inc = fetch("G", "INCOME", secu)
            if bal.empty and not inc.empty:
                for p in ("B", "I", "S"):
                    b2 = fetch(p, "BALANCE", secu)
                    if not b2.empty:
                        variant, bal = p, b2
                        break
            if variant != "G":
                inc = fetch(variant, "INCOME", secu)
            cf = fetch(variant, "CASHFLOW", secu)
            for kind, df in (("income", inc), ("balance", bal), ("cashflow", cf)):
                save_parquet(df, EM / kind / f"{secu}.parquet", date_cols=["NOTICE_DATE"], what=f"em {kind} {secu}")
            (DONE / f"{secu}.json").write_text(json.dumps({"variant": variant, "income": len(inc), "balance": len(bal),
                                                           "cashflow": len(cf), "at": dt.datetime.now().isoformat()}), encoding="utf-8")
        except Exception as e:  # noqa: BLE001
            log(NAME, f"ERROR {secu}: {e}")
            continue
        n += 1
        if n % 50 == 0:
            done = len(list(DONE.glob("*.json")))
            rate = n / (time.time() - t0) * 3600
            log(NAME, f"progress {done}/{len(uni)} ({rate:.0f}/h)")
            write_progress(NAME, done=done, universe=len(uni), per_hour=round(rate))
    log(NAME, f"ALL DONE ({len(list(DONE.glob('*.json')))}/{len(uni)})")


if __name__ == "__main__":
    try:
        build_universe() if sys.argv[1:] == ["universe"] else main()
    except Exception:
        log(NAME, "FATAL " + traceback.format_exc())
        raise
