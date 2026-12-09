"""cninfo announcement-date backbone (bulk by category and date window, no per-stock loop).

Categories: periodic reports (年报/半年报/一季报/三季报), 业绩预告(及修正), 补充更正, plus keyword search
'快报' (express reports have no own category). Windows are split adaptively so each holds < 2,900
results (cninfo caps paging at ~100 pages x 30). Date range 2010-01-01..2026-09-30 only.
Raw: _raw/cninfo/<tag>/<start>_<end>.parquet  (one file per completed window = checkpoint).
"""
from __future__ import annotations

import datetime as dt
import sys
import time

import pandas as pd
import requests

from fund_common import ANN_END, ANN_START, RAW, Throttle, log, save_parquet, write_progress

URL = "http://www.cninfo.com.cn/new/hisAnnouncement/query"
HDR = {"User-Agent": "Mozilla/5.0", "Accept": "application/json", "X-Requested-With": "XMLHttpRequest",
       "Referer": "http://www.cninfo.com.cn/new/commonUrl/pageOfSearch?url=disclosure/list/search"}
JOBS = {  # tag: (category, searchkey)
    "ndbg": ("category_ndbg_szsh", ""), "bndbg": ("category_bndbg_szsh", ""),
    "yjdbg": ("category_yjdbg_szsh", ""), "sjdbg": ("category_sjdbg_szsh", ""),
    "yjyg": ("category_yjygjxz_szsh", ""), "bcgz": ("category_bcgz_szsh", ""),
    "kb": ("", "快报"),
    # restatement evidence outside the 补充更正 category (keyword search, all categories)
    "kjcc": ("", "会计差错"), "zstz": ("", "追溯调整"), "gz": ("", "更正"),
    # major restructurings / backdoor listings (completion notices give the contamination boundary)
    "zdcz": ("", "重大资产重组"), "jk": ("", "借壳"), "fxgm": ("", "发行股份购买资产"),
}
DEFAULT_TAGS = ["ndbg", "bndbg", "yjdbg", "sjdbg", "yjyg", "bcgz", "kb"]
CAP = 2900
S = requests.Session()
S.trust_env = False
TH = Throttle(1.1)
NAME = "cninfo"


def post(page, start, end, cat, key, tries=5):
    for i in range(tries):
        TH.wait()
        try:
            r = S.post(URL, headers=HDR, timeout=40, data={
                "pageNum": page, "pageSize": 30, "column": "szse", "tabName": "fulltext", "plate": "", "stock": "",
                "searchkey": key, "secid": "", "category": cat, "trade": "", "seDate": f"{start}~{end}",
                "sortName": "", "sortType": "", "isHLtitle": "true"})
            r.raise_for_status()
            return r.json()
        except Exception as e:  # noqa: BLE001
            back = [5, 20, 60, 180, 600][i]
            log(NAME, f"WARN {cat or key} {start}~{end} p{page}: {type(e).__name__} {str(e)[:120]} -> sleep {back}s")
            time.sleep(back)
    raise RuntimeError(f"cninfo failed {cat} {start}~{end} p{page}")


def windows(start: dt.date, end: dt.date):
    d = start
    while d <= end:
        nxt = (pd.Timestamp(d) + pd.offsets.MonthEnd(0)).date()
        yield d, min(nxt, end)
        d = nxt + dt.timedelta(days=1)


def pull_window(tag, cat, key, start, end, stats):
    path = RAW / "cninfo" / tag / f"{start:%Y%m%d}_{end:%Y%m%d}.parquet"
    if path.exists():
        return
    j = post(1, start, end, cat, key)
    total = int(j.get("totalAnnouncement") or 0)
    if total > CAP and start < end:
        mid = start + (end - start) // 2
        pull_window(tag, cat, key, start, mid, stats)
        pull_window(tag, cat, key, mid + dt.timedelta(days=1), end, stats)
        return
    if total > CAP:
        log(NAME, f"WARN {tag} single day {start} has {total} > cap; keeping first {CAP}")
    rows = list(j.get("announcements") or [])
    page = 1
    while j.get("hasMore") and page * 30 < min(total, 3000):
        page += 1
        j = post(page, start, end, cat, key)
        rows += j.get("announcements") or []
    df = pd.DataFrame([{
        "secCode": a.get("secCode"), "secName": a.get("secName"), "orgId": a.get("orgId"),
        "announcementId": a.get("announcementId"), "title": a.get("announcementTitle"),
        "announcementTime": a.get("announcementTime"), "adjunctUrl": a.get("adjunctUrl"),
        "columnId": a.get("columnId"), "pageColumn": a.get("pageColumn"),
    } for a in rows])
    if len(df):
        df["ann_ts"] = pd.to_datetime(df["announcementTime"], unit="ms", utc=True).dt.tz_convert("Asia/Shanghai").dt.tz_localize(None)
        df = df[df["ann_ts"].dt.date <= ANN_END]  # belt and braces
    df["n_total_reported"] = total
    save_parquet(df, path, date_cols=["ann_ts"], what=f"cninfo {tag}")
    stats["windows"] += 1
    stats["rows"] += len(df)


def main():
    tags = sys.argv[1:] or DEFAULT_TAGS
    stats = {"windows": 0, "rows": 0}
    for tag in tags:
        cat, key = JOBS[tag]
        log(NAME, f"start {tag}")
        for ws, we in windows(ANN_START, ANN_END):
            pull_window(tag, cat, key, ws, we, stats)
            write_progress(NAME, tag=tag, window=f"{ws}~{we}", **stats)
        log(NAME, f"done {tag}: {stats}")
    log(NAME, "ALL DONE")


if __name__ == "__main__":
    main()
