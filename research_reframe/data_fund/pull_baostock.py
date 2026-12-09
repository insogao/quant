"""BaoStock first-published fundamentals + every forecast / express revision, per symbol.

Usage:  python pull_baostock.py universe            # build symbol list (SH/SZ incl. delisted)
        python pull_baostock.py worker <k>          # run a worker (launch up to 3 for 3 sessions)

Work distribution: dynamic claims (_raw/bs/claims/<sym>.claim created atomically), so any number of
workers share the queue; a symbol is done when _raw/bs/done/<sym>.json exists (idempotent re-runs).
Throttling: per-call backoff; if a worker sees >= 5 consecutive errors it writes THROTTLED and all
workers except worker 0 exit (drop to 1 session). Periods: max(2009Q4, IPO quarter) .. min(delist, 2026Q2).
Rows with pubDate >= 2026-10-01 are dropped (and counted) before the asserted write.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import sys
import time
import traceback

import socket

import baostock as bs
import pandas as pd

socket.setdefaulttimeout(60)  # BaoStock sockets otherwise block forever when the server stops answering

import zlib  # noqa: E402

import baostock.common.contants as _cons  # noqa: E402
import baostock.common.context as _ctx  # noqa: E402
import baostock.util.socketutil as _su  # noqa: E402


def _safe_send_msg(msg):
    """Replacement for baostock's send_msg: its recv loop spins forever on a closed socket (recv -> b'').
    Here: empty read or timeout -> return None (caller sees an error code and we back off / re-login)."""
    sock = getattr(_ctx, "default_socket", None)
    if sock is None:
        return None
    try:
        sock.send(bytes(msg + "\n", encoding="utf-8"))
        receive = b""
        deadline = time.monotonic() + 120
        while True:
            chunk = sock.recv(8192)
            if not chunk:
                raise ConnectionError("server closed connection")
            receive += chunk
            if receive[-13:] == b"<![CDATA[]]>\n":
                break
            if time.monotonic() > deadline:
                raise TimeoutError("baostock response > 120s")
        head_str = bytes.decode(receive[0:_cons.MESSAGE_HEADER_LENGTH])
        head_arr = head_str.split(_cons.MESSAGE_SPLIT)
        if head_arr[1] in _cons.COMPRESSED_MESSAGE_TYPE_TUPLE:
            n = int(head_arr[2])
            return head_str + bytes.decode(zlib.decompress(receive[_cons.MESSAGE_HEADER_LENGTH:_cons.MESSAGE_HEADER_LENGTH + n]))
        return bytes.decode(receive)
    except Exception as ex:  # noqa: BLE001
        print(f"baostock socket error: {type(ex).__name__} {ex}", flush=True)
        try:
            sock.close()
        except Exception:  # noqa: BLE001
            pass
        _ctx.default_socket = None
        return None


_su.send_msg = _safe_send_msg
for _modname in list(sys.modules):  # modules that did `from ...socketutil import send_msg`
    _m = sys.modules[_modname]
    if _modname.startswith("baostock") and getattr(_m, "send_msg", None) is not None and _m is not _su:
        try:
            _m.send_msg = _safe_send_msg
        except Exception:  # noqa: BLE001
            pass

import numpy as np  # noqa: E402

from fund_common import ANN_END, LAST_PERIOD, PERIOD_START, RAW, ROOT, Throttle, assert_not_sealed, log, quarter_ends, save_parquet, write_progress

BS = RAW / "bs"
CLAIMS = BS / "claims"
DONE = BS / "done"
DATA = BS / "data"
THROTTLED = BS / "THROTTLED"
BLACKLISTED = BS / "BLACKLISTED"  # set when the server answers 10001011 (blacklisted); never auto-cleared
TABLES = {"profit": "query_profit_data", "growth": "query_growth_data",
          "cash": "query_cash_flow_data", "balance": "query_balance_data"}


def build_universe():
    bs.login()
    rs = bs.query_stock_basic()
    rows = []
    while rs.error_code == "0" and rs.next():
        rows.append(rs.get_row_data())
    bs.logout()
    b = pd.DataFrame(rows, columns=rs.fields)
    s = b[b["type"] == "1"].copy()
    s["ipo"] = pd.to_datetime(s["ipoDate"], errors="coerce")
    s["out"] = pd.to_datetime(s["outDate"].replace("", None), errors="coerce")
    s = s[(s["ipo"] <= pd.Timestamp(ANN_END)) & (s["out"].isna() | (s["out"] >= pd.Timestamp(PERIOD_START)))]
    save_parquet(s.drop(columns=["ipo", "out"]), BS / "universe.parquet")
    log("bs", f"universe: {len(s)} SH/SZ stocks ({(s['status'] == '0').sum()} delisted)")


class Session:
    def __init__(self, k):
        self.k = k
        self.consec = 0
        self.login()

    def login(self):
        for i in range(10):
            lg = bs.login()
            if lg.error_code == "0":
                return
            if lg.error_code == "10001011":  # blacklisted: stop hard, do not keep knocking
                BLACKLISTED.write_text(f"{dt.datetime.now()} worker {self.k}: {lg.error_code} {lg.error_msg}", encoding="utf-8")
                log("bs", f"BLACKLISTED by server (worker {self.k}); exiting without retry")
                raise SystemExit(3)
            log(f"bs_w{self.k}", f"login failed {lg.error_code} {lg.error_msg}; retry")
            time.sleep(30 * (i + 1))
        raise RuntimeError("baostock login failed repeatedly")

    def query(self, fn, *a, **kw):
        for i in range(6):
            try:
                rs = getattr(bs, fn)(*a, **kw)
                if rs.error_code == "0":
                    rows = []
                    while rs.next():
                        rows.append(rs.get_row_data())
                    if rs.error_code not in ("0",):
                        raise RuntimeError(f"iter error {rs.error_code} {rs.error_msg}")
                    self.consec = 0
                    return pd.DataFrame(rows, columns=rs.fields)
                msg = f"{rs.error_code} {rs.error_msg}"
            except Exception as e:  # noqa: BLE001
                msg = f"{type(e).__name__} {str(e)[:150]}"
            self.consec += 1
            log(f"bs_w{self.k}", f"WARN {fn} {a} {kw}: {msg} (consec {self.consec})")
            if self.consec >= 5 and not THROTTLED.exists():
                THROTTLED.write_text(f"{dt.datetime.now()} worker {self.k}: {msg}", encoding="utf-8")
                log("bs", f"THROTTLED flag set by worker {self.k}")
            time.sleep([5, 15, 45, 120, 300, 600][i])
            try:  # any failure may leave the shared socket broken: always re-login before retrying
                bs.logout()
            except Exception:  # noqa: BLE001
                pass
            self.login()
        raise RuntimeError(f"{fn} failed: {msg}")


COOL_OFF_UNTIL = dt.datetime(2026, 12, 10, 0, 40)
# value-first ordering under the 1 call / 3 s cap: first-published profit + all forecast/express revisions
# for every symbol, then the ratio tables
GENTLE_PASSES = [("p1_profit_events", ("profit",), True), ("p2_growth", ("growth",), False),
                 ("p3_cash", ("cash",), False), ("p4_balance", ("balance",), False)]
STOPPED = BS / "STOPPED_3ERRORS"
PRIORITY = BS / "priority.parquet"


class GentleSession(Session):
    """Architect rule (2026-12-09): one session, <= 1 call / 3 s with jitter, 1 h pause on any socket or
    login error, stop for good after 3 errors in a day, stop immediately on 10001011 (blacklist)."""

    def __init__(self):
        self.k = 0
        self.th = Throttle(3.0)  # Throttle adds x1.0..1.4 jitter -> 3.0..4.2 s between calls
        self.errors: dict[str, int] = {}
        self.login()

    def _error(self, msg: str):
        day = dt.date.today().isoformat()
        self.errors[day] = self.errors.get(day, 0) + 1
        log("bs_gentle", f"ERROR #{self.errors[day]} today: {msg}")
        if self.errors[day] >= 3:
            STOPPED.write_text(f"{dt.datetime.now()} 3 errors on {day}; last: {msg}", encoding="utf-8")
            log("bs_gentle", "3 errors today -> stopping for good (STOPPED_3ERRORS marker)")
            raise SystemExit(4)
        log("bs_gentle", "pausing 1 hour")
        time.sleep(3600)

    def login(self):
        while True:
            self.th.wait()
            lg = bs.login()
            if lg.error_code == "0":
                return
            if lg.error_code == "10001011":
                BLACKLISTED.write_text(f"{dt.datetime.now()} gentle: {lg.error_code} {lg.error_msg}", encoding="utf-8")
                log("bs_gentle", f"BLACKLISTED ({lg.error_code}); stopping without retry")
                raise SystemExit(3)
            self._error(f"login {lg.error_code} {lg.error_msg}")

    def query(self, fn, *a, **kw):
        while True:
            self.th.wait()
            try:
                rs = getattr(bs, fn)(*a, **kw)
                if rs.error_code == "0":
                    rows = []
                    while rs.next():
                        rows.append(rs.get_row_data())
                    if rs.error_code == "0":
                        return pd.DataFrame(rows, columns=rs.fields)
                msg = f"{fn} {a} {kw}: {rs.error_code} {rs.error_msg}"
            except Exception as e:  # noqa: BLE001
                msg = f"{fn} {a} {kw}: {type(e).__name__} {str(e)[:150]}"
            self._error(msg)
            try:
                bs.logout()
            except Exception:  # noqa: BLE001
                pass
            self.login()


def build_priority():
    """Order: SH/SZ symbols ever in the bottom 2 size terciles (year-end mcap, 2011..2024 only) first,
    most recent such year first; then everything else. mcap = raw year-end close x EM SHARE_CAPITAL."""
    uni = pd.read_parquet(BS / "universe.parquet")
    uni["sym6"] = uni["code"].str[3:]
    px = []
    a = pd.read_parquet(ROOT / "data" / "daily_ext_2011_2019.parquet", columns=["symbol", "date", "close"])
    b = pd.read_parquet(ROOT / "data" / "panel.parquet", columns=["symbol", "date", "close"],
                        filters=[("date", "<=", pd.Timestamp("2024-12-31"))])
    for d in (a, b):
        d = d[pd.to_datetime(d["date"]) <= pd.Timestamp("2024-12-31")].copy()
        d["year"] = pd.to_datetime(d["date"]).dt.year
        d["sym6"] = d["symbol"].str[:6]
        px.append(d.sort_values("date").groupby(["sym6", "year"])["close"].last().reset_index())
    px = pd.concat(px).drop_duplicates(["sym6", "year"], keep="last")
    sh = []
    for f in (RAW / "em" / "balance").glob("*.parquet"):
        x = pd.read_parquet(f, columns=None)
        if len(x) and "SHARE_CAPITAL" in x.columns:
            x = x[["REPORT_DATE", "SHARE_CAPITAL"]].dropna()
            x["year"] = pd.to_datetime(x["REPORT_DATE"]).dt.year
            x = x[x["year"] <= 2024].sort_values("REPORT_DATE").groupby("year").last().reset_index()
            x["sym6"] = f.stem[:6]
            sh.append(x[["sym6", "year", "SHARE_CAPITAL"]])
    sh = pd.concat(sh)
    m = px.merge(sh, on=["sym6", "year"], how="inner")
    m["mcap"] = m["close"] * m["SHARE_CAPITAL"]
    m["tercile"] = m.groupby("year")["mcap"].transform(lambda s: pd.qcut(s.rank(method="first"), 3, labels=False))
    low = m[m["tercile"] <= 1].groupby("sym6")["year"].agg(["max", "count"]).rename(columns={"max": "last_low_year", "count": "n_low_years"})
    uni = uni.merge(low, left_on="sym6", right_index=True, how="left")
    uni["priority_group"] = np.where(uni["last_low_year"].notna(), 1, 2)
    uni = uni.sort_values(["priority_group", "last_low_year", "n_low_years"], ascending=[True, False, False])
    save_parquet(uni.drop(columns=["sym6"]), PRIORITY)
    log("bs", f"priority: group1 {int((uni['priority_group'] == 1).sum())}, group2 {int((uni['priority_group'] == 2).sum())}")


def gentle_worker(override_cooloff: bool = False):
    now = dt.datetime.now()
    if override_cooloff:
        log("bs_gentle", "cool-off gate overridden once (user-approved start 2026-12-09)")
    elif now < COOL_OFF_UNTIL:
        log("bs_gentle", f"refusing: cool-off until {COOL_OFF_UNTIL}")
        return
    if STOPPED.exists():
        log("bs_gentle", "refusing: STOPPED_3ERRORS marker present")
        return
    # single instance: refuse if another gentle worker holds the lock (stale lock = PID no longer alive)
    lock = BS / "gentle.lock"
    if lock.exists():
        try:
            old_pid = int(lock.read_text().strip())
            import ctypes
            h = ctypes.windll.kernel32.OpenProcess(0x1000, False, old_pid)  # PROCESS_QUERY_LIMITED_INFORMATION
            alive = bool(h)
            if h:
                code = ctypes.c_ulong()
                ctypes.windll.kernel32.GetExitCodeProcess(h, ctypes.byref(code))
                alive = code.value == 259  # STILL_ACTIVE
                ctypes.windll.kernel32.CloseHandle(h)
        except Exception:  # noqa: BLE001
            alive = False
        if alive:
            log("bs_gentle", f"refusing: another gentle worker (pid {old_pid}) is running")
            return
    lock.write_text(str(os.getpid()))
    for p in (DONE, DATA):
        p.mkdir(parents=True, exist_ok=True)
    old = BLACKLISTED.read_text(encoding="utf-8") if BLACKLISTED.exists() else None
    log("bs_gentle", f"probe login (one attempt); previous blacklist marker: {old!r}")
    lg = bs.login()
    if lg.error_code != "0":
        if lg.error_code == "10001011":
            BLACKLISTED.write_text(f"{dt.datetime.now()} probe: {lg.error_code} {lg.error_msg}", encoding="utf-8")
        log("bs_gentle", f"PROBE FAILED {lg.error_code} {lg.error_msg}; stopping, no retry")
        return
    log("bs_gentle", "probe login OK")
    if BLACKLISTED.exists():
        BLACKLISTED.rename(BS / f"BLACKLISTED.cleared_{dt.datetime.now():%Y%m%d_%H%M}")
    bs.logout()
    sess = GentleSession()
    order = pd.read_parquet(PRIORITY)
    t0, n = time.time(), 0
    for pname, tables, events in GENTLE_PASSES:
        pdone = BS / "done_gentle" / pname
        pdone.mkdir(parents=True, exist_ok=True)
        todo = [r for _, r in order.iterrows()
                if not (DONE / f"{r['code']}.json").exists() and not (pdone / f"{r['code']}.json").exists()]
        log("bs_gentle", f"pass {pname} {tables}+events={events}: {len(todo)} symbols to do (priority order)")
        for row in todo:
            if BLACKLISTED.exists() or STOPPED.exists():
                return
            res = do_symbol(sess, row, tables=tables, with_events=events)
            (pdone / f"{row['code']}.json").write_text(json.dumps({"at": dt.datetime.now().isoformat(),
                                                                   "priority_group": int(row["priority_group"]), **res}), encoding="utf-8")
            n += 1
            if n % 10 == 0:
                pd_n = len(list(pdone.glob("*.json")))
                log("bs_gentle", f"pass {pname}: {pd_n} done (+{len(list(DONE.glob('*.json')))} fully done earlier) / {len(order)}; "
                                 f"{n / (time.time() - t0) * 3600:.1f} symbols/h this run")
                write_progress("bs_gentle", pass_name=pname, pass_done=pd_n, full_done_earlier=len(list(DONE.glob("*.json"))), universe=len(order))
    log("bs_gentle", f"exit; did {n}")


def periods_for(row) -> list[dt.date]:
    ipo = pd.Timestamp(row["ipoDate"]).date()
    out = pd.Timestamp(row["outDate"]).date() if row["outDate"] else None
    start = max(PERIOD_START, (pd.Timestamp(ipo) - pd.offsets.QuarterEnd(1)).date())  # include last pre-IPO quarter
    end = LAST_PERIOD if out is None else min(LAST_PERIOD, (pd.Timestamp(out) + pd.offsets.QuarterEnd(0)).date())
    return quarter_ends(start, end)


def claim(sym, k) -> bool:
    if (DONE / f"{sym}.json").exists():
        return False
    try:
        fd = os.open(CLAIMS / f"{sym}.claim", os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, f"w{k} {dt.datetime.now().isoformat()}".encode())
        os.close(fd)
        return True
    except FileExistsError:
        return False


def do_symbol(sess: Session, row, tables=None, with_events=True) -> dict:
    sym = row["code"]
    out = {}
    dropped = 0
    for t, fn in TABLES.items():
        if tables is not None and t not in tables:
            continue
        frames = []
        for q in periods_for(row):
            d = sess.query(fn, code=sym, year=q.year, quarter=(q.month - 1) // 3 + 1)
            if len(d):
                frames.append(d)
        df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
        if len(df):
            pdt = pd.to_datetime(df["pubDate"], errors="coerce")
            dropped += int((pdt.dt.date > ANN_END).sum())
            df = df[~(pdt.dt.date > ANN_END)]
        save_parquet(df, DATA / t / f"{sym}.parquet", date_cols=["pubDate"], what=f"bs {t} {sym}")
        out[t] = len(df)
    for t, fn, dcol in ((("forecast", "query_forecast_report", "profitForcastExpPubDate"),
                         ("express", "query_performance_express_report", "performanceExpPubDate")) if with_events else ()):
        df = sess.query(fn, sym, start_date="2009-10-01", end_date=ANN_END.isoformat())
        if len(df):
            pdt = pd.to_datetime(df[dcol], errors="coerce")
            dropped += int((pdt.dt.date > ANN_END).sum())
            df = df[~(pdt.dt.date > ANN_END)]
        cols = [dcol] + (["performanceExpUpdateDate"] if t == "express" else [])
        save_parquet(df, DATA / t / f"{sym}.parquet", date_cols=cols, what=f"bs {t} {sym}")
        out[t] = len(df)
    out["dropped_sealed_rows"] = dropped
    return out


def worker(k: int):
    if BLACKLISTED.exists():
        log(f"bs_w{k}", f"BLACKLISTED marker present ({BLACKLISTED}); refusing to start")
        return
    for p in (CLAIMS, DONE, DATA):
        p.mkdir(parents=True, exist_ok=True)
    uni = pd.read_parquet(BS / "universe.parquet")
    order = uni.sample(frac=1.0, random_state=k).reset_index(drop=True)  # spread workers across the queue
    sess = Session(k)
    n_done = 0
    t0 = time.time()
    try:
        for _, row in order.iterrows():
            if THROTTLED.exists() and k != 0:
                log(f"bs_w{k}", "THROTTLED flag present -> worker exits (dropping to 1 session)")
                break
            sym = row["code"]
            if not claim(sym, k):
                continue
            try:
                res = do_symbol(sess, row)
            except Exception as e:  # noqa: BLE001
                log(f"bs_w{k}", f"ERROR {sym}: {e}; releasing claim")
                (CLAIMS / f"{sym}.claim").unlink(missing_ok=True)
                continue
            (DONE / f"{sym}.json").write_text(json.dumps({"worker": k, "at": dt.datetime.now().isoformat(), **res}), encoding="utf-8")
            n_done += 1
            if n_done % 20 == 0:
                total_done = len(list(DONE.glob("*.json")))
                rate = n_done / (time.time() - t0) * 3600
                log(f"bs_w{k}", f"progress: worker {n_done} symbols ({rate:.1f}/h); all workers {total_done}/{len(uni)}")
                write_progress(f"bs_w{k}", worker_done=n_done, all_done=total_done, universe=len(uni), per_hour=round(rate, 1))
    finally:
        try:
            bs.logout()
        except Exception:  # noqa: BLE001
            pass
    log(f"bs_w{k}", f"worker exit; did {n_done}")


if __name__ == "__main__":
    if sys.argv[1] == "universe":
        build_universe()
    elif sys.argv[1] == "clearclaims":  # run only when no worker is alive: frees claims of unfinished symbols
        n = 0
        for c in CLAIMS.glob("*.claim"):
            if not (DONE / f"{c.stem}.json").exists():
                c.unlink()
                n += 1
        THROTTLED.unlink(missing_ok=True)
        log("bs", f"cleared {n} stale claims")
    elif sys.argv[1] == "priority":
        build_priority()
    elif sys.argv[1] == "reprioritize":  # Kangmei, then restructured/backdoor symbols (latest completion first), then the rest
        pr = pd.read_parquet(PRIORITY)
        evs = [pd.read_parquet(p) for p in (ROOT / "data" / "fund" / "research" / "restructure_events.parquet",
                                            ROOT / "data" / "fund" / "local_only_year=2025-2026" / "restructure_events.parquet") if p.exists()]
        ev = pd.concat(evs) if evs else pd.DataFrame(columns=["symbol", "completion_date", "is_backdoor"])
        rs = ev.groupby("symbol").agg(last=("completion_date", "max"), backdoor=("is_backdoor", "max")).reset_index()
        rs["code"] = np.where(rs["symbol"].str.startswith("6"), "sh.", "sz.") + rs["symbol"]
        rs = rs.sort_values(["backdoor", "last"], ascending=[False, False])
        first = pr[pr["code"] == "sh.600518"]
        mid = pr.set_index("code").loc[[c for c in rs["code"] if c in set(pr["code"]) and c != "sh.600518"]].reset_index()
        mid["priority_group"] = 0.5
        rest = pr[~pr["code"].isin(set(first["code"]) | set(mid["code"]))]
        new = pd.concat([first, mid, rest], ignore_index=True)
        assert len(new) == len(pr)
        save_parquet(new, PRIORITY)
        log("bs", f"reprioritized: Kangmei + {len(mid)} restructured symbols first ({int(rs['backdoor'].sum())} backdoor), then {len(rest)}")
    elif sys.argv[1] == "gentle":
        try:
            gentle_worker(override_cooloff="--override-cooloff" in sys.argv[2:])
        except SystemExit:
            raise
        except Exception:
            log("bs_gentle", "FATAL " + traceback.format_exc())
            raise
    elif sys.argv[1] == "worker":
        try:
            worker(int(sys.argv[2]))
        except Exception:
            log("bs", "FATAL " + traceback.format_exc())
            raise
