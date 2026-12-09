"""I075 phase-1 sample: 20 A-shares x report periods 2019Q1..2021Q4 from BaoStock, Eastmoney
datacenter (the endpoints AkShare wraps) and cninfo (official announcement list, date ground truth).

Single process, sequential, throttled. Output -> research_reframe/data/fund_sample/ (git-ignored).
No credentials (BaoStock anonymous login). Nothing dated >= 2026-10-01 is requested; rows whose
vendor UPDATE_DATE is in the sealed range are kept only as metadata flags (see survey).
"""
from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path

for _k in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"):
    os.environ.pop(_k, None)

import baostock as bs
import pandas as pd
import requests

OUT = Path(r"D:\quant\research_reframe\data\fund_sample")
OUT.mkdir(parents=True, exist_ok=True)

SAMPLE = {
    # large/mid caps across boards
    "600519": "SH", "000001": "SZ", "600036": "SH", "000858": "SZ", "601318": "SH", "300750": "SZ",
    "002594": "SZ", "600276": "SH", "688981": "SH", "688111": "SH", "601857": "SH", "000725": "SZ",
    "603259": "SH", "002415": "SZ",
    # known restatement case
    "600518": "SH",
    # delisted (BaoStock outDate 2023-05 / 2024-06 / 2024-07)
    "300330": "SZ", "600823": "SH", "000961": "SZ",
    # BSE
    "430047": "BJ", "833819": "BJ",
}
PERIODS = [(y, q) for y in (2019, 2020, 2021) for q in (1, 2, 3, 4)]
QEND = {1: "03-31", 2: "06-30", 3: "09-30", 4: "12-31"}

S = requests.Session()
S.trust_env = False
S.headers["User-Agent"] = "Mozilla/5.0"
_last = {"t": 0.0}


def polite(min_gap=0.8):
    dt = time.monotonic() - _last["t"]
    need = min_gap * random.uniform(1.0, 1.4)
    if dt < need:
        time.sleep(need - dt)
    _last["t"] = time.monotonic()


def get_json(url, params, tries=3):
    for i in range(tries):
        polite()
        try:
            r = S.get(url, params=params, timeout=30)
            r.raise_for_status()
            return r.json()
        except Exception as e:  # noqa: BLE001
            print("WARN", url, e)
            time.sleep(5 * (i + 1))
    return None


# ------------------------------------------------------------- BaoStock
def bs_q(f, *a, **k):
    rs = f(*a, **k)
    rows = []
    while rs.error_code == "0" and rs.next():
        rows.append(rs.get_row_data())
    return pd.DataFrame(rows, columns=rs.fields), rs.error_code, rs.error_msg


def pull_baostock():
    bs.login()
    out = {k: [] for k in ("profit", "growth", "cash", "balance", "operation", "express", "forecast")}
    errs = []
    fn = {"profit": bs.query_profit_data, "growth": bs.query_growth_data, "cash": bs.query_cash_flow_data,
          "balance": bs.query_balance_data, "operation": bs.query_operation_data}
    for code, ex in SAMPLE.items():
        if ex == "BJ":
            errs.append({"code": code, "table": "all", "err": "BaoStock has no BSE (bj.) support"})
            continue
        sym = f"{ex.lower()}.{code}"
        for t, f in fn.items():
            for y, q in PERIODS:
                d, e, m = bs_q(f, code=sym, year=y, quarter=q)
                if e != "0":
                    errs.append({"code": code, "table": t, "y": y, "q": q, "err": m})
                out[t].append(d)
        for t, f in (("express", bs.query_performance_express_report), ("forecast", bs.query_forecast_report)):
            d, e, m = bs_q(f, sym, start_date="2019-01-01", end_date="2022-12-31")
            out[t].append(d)
    bs.logout()
    for t, frames in out.items():
        df = pd.concat([x for x in frames if len(x)], ignore_index=True) if any(len(x) for x in frames) else pd.DataFrame()
        df.to_parquet(OUT / f"bs_{t}.parquet", index=False)
        print("baostock", t, df.shape)
    pd.DataFrame(errs).to_csv(OUT / "bs_errors.csv", index=False, encoding="utf-8-sig")


# ------------------------------------------------------------- Eastmoney
def em_dc(report, flt, sort, host="https://datacenter-web.eastmoney.com/api/data/v1/get"):
    rows, pn = [], 1
    while True:
        j = get_json(host, {"reportName": report, "columns": "ALL", "filter": flt, "pageNumber": pn,
                            "pageSize": 500, "sortColumns": sort, "sortTypes": "-1,-1", "source": "WEB", "client": "WEB"})
        res = (j or {}).get("result") or {}
        rows += res.get("data") or []
        if pn >= (res.get("pages") or 1):
            break
        pn += 1
    return rows


def em_f10(kind, secu):
    rdates = ",".join(f"'{y}-{QEND[q]}'" for y, q in PERIODS)
    j = get_json("https://datacenter.eastmoney.com/securities/api/data/get",
                 {"type": f"RPT_F10_FINANCE_G{kind}", "sty": ("F10_FINANCE_GBALANCE" if kind == "BALANCE" else f"APP_F10_G{kind}"),
                  "filter": f'(SECUCODE="{secu}")(REPORT_DATE in ({rdates}))',
                  "p": 1, "ps": 200, "sr": -1, "st": "REPORT_DATE", "source": "HSF10", "client": "PC"})
    return ((j or {}).get("result") or {}).get("data") or []


KINDS = ("INCOME", "BALANCE", "CASHFLOW")


def pull_eastmoney():
    codes = ",".join(f'"{c}"' for c in SAMPLE)
    rd = ",".join(f"'{y}-{QEND[q]}'" for y, q in PERIODS)
    cpd = em_dc("RPT_LICO_FN_CPD", f"(SECURITY_CODE in ({codes}))(REPORTDATE in ({rd}))", "SECURITY_CODE,REPORTDATE")
    pd.DataFrame(cpd).to_parquet(OUT / "em_cpd.parquet", index=False)
    print("em cpd", len(cpd))
    yjyg = em_dc("RPT_PUBLIC_OP_NEWPREDICT", f"(SECURITY_CODE in ({codes}))(REPORT_DATE in ({rd}))",
                 "SECURITY_CODE,NOTICE_DATE", host="https://datacenter.eastmoney.com/securities/api/data/v1/get")
    pd.DataFrame(yjyg).to_parquet(OUT / "em_yjyg.parquet", index=False)
    print("em yjyg", len(yjyg))
    yjkb = em_dc("RPT_FCI_PERFORMANCEE", f"(SECURITY_CODE in ({codes}))(REPORT_DATE in ({rd}))",
                 "SECURITY_CODE,NOTICE_DATE", host="https://datacenter.eastmoney.com/securities/api/data/v1/get")
    pd.DataFrame(yjkb).to_parquet(OUT / "em_yjkb.parquet", index=False)
    print("em yjkb", len(yjkb))
    for kind in KINDS:
        rows = []
        for c, ex in SAMPLE.items():
            rows += em_f10(kind, f"{c}.{ex}")
        pd.DataFrame(rows).to_parquet(OUT / f"em_f10_{kind.lower()}.parquet", index=False)
        print("em f10", kind, len(rows))


# ------------------------------------------------------------- cninfo (official announcement list)
CNINFO_CAT = {"年报": "category_ndbg_szsh", "半年报": "category_bndbg_szsh", "一季报": "category_yjdbg_szsh",
              "三季报": "category_sjdbg_szsh", "业绩预告": "category_yjygjxz_szsh", "补充更正": "category_bcgz_szsh"}


CN_HDR = {"Referer": "http://www.cninfo.com.cn/new/commonUrl/pageOfSearch?url=disclosure/list/search",
          "X-Requested-With": "XMLHttpRequest", "Accept": "application/json"}


def cninfo_orgids():
    polite()
    r = S.get("http://www.cninfo.com.cn/new/data/szse_stock.json", timeout=30)
    m = {x["code"]: x["orgId"] for x in r.json()["stockList"]}
    polite()
    r = S.get("http://www.cninfo.com.cn/new/data/bj_stock.json", timeout=30)
    if r.ok:
        m.update({x["code"]: x["orgId"] for x in r.json().get("stockList", [])})
    return m


def pull_cninfo():
    orgs = cninfo_orgids()
    rows, missing = [], []
    for code in SAMPLE:
        org = orgs.get(code)
        if not org:
            missing.append(code)
            continue
        for cname, cat in CNINFO_CAT.items():
            pn = 1
            while True:
                polite(1.2)
                r = S.post("http://www.cninfo.com.cn/new/hisAnnouncement/query", timeout=30, headers=CN_HDR, data={
                    "pageNum": pn, "pageSize": 30, "column": "szse", "tabName": "fulltext", "plate": "",
                    "stock": f"{code},{org}", "searchkey": "", "secid": "", "category": cat, "trade": "",
                    "seDate": "2019-01-01~2022-12-31", "sortName": "", "sortType": "", "isHLtitle": "true"})
                j = r.json()
                for a in j.get("announcements") or []:
                    rows.append({"code": code, "category": cname, "title": a.get("announcementTitle"),
                                 "ann_time_ms": a.get("announcementTime"), "ann_id": a.get("announcementId")})
                if not j.get("hasMore"):
                    break
                pn += 1
    df = pd.DataFrame(rows)
    df["ann_date"] = pd.to_datetime(df["ann_time_ms"], unit="ms", utc=True).dt.tz_convert("Asia/Shanghai").dt.date
    df.to_parquet(OUT / "cninfo_ann.parquet", index=False)
    print("cninfo", df.shape, "missing orgId:", missing)


if __name__ == "__main__":
    import sys
    which = sys.argv[1:] or ["bs", "em", "cninfo"]
    if "bs" in which:
        pull_baostock()
    if "em" in which:
        pull_eastmoney()
    if "em_bal" in which:
        KINDS = ("BALANCE",)
        rows = []
        for c, ex in SAMPLE.items():
            rows += em_f10("BALANCE", f"{c}.{ex}")
        pd.DataFrame(rows).to_parquet(OUT / "em_f10_balance.parquet", index=False)
        print("em f10 BALANCE", len(rows))
    if "cninfo" in which:
        pull_cninfo()
