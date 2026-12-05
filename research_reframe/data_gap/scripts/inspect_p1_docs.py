import urllib.request
import re

def fetch(url):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=20) as r:
        return r.read().decode("utf-8", errors="ignore")

def strip_html(h):
    t = re.sub(r"<script[^>]*>.*?</script>", " ", h, flags=re.S | re.I)
    t = re.sub(r"<style[^>]*>.*?</style>", " ", t, flags=re.S | re.I)
    t = re.sub(r"<[^>]+>", " ", t)
    return re.sub(r"\s+", " ", t).strip()

# 1. Zhundata
h = fetch("https://docs.zhundata.cn/hist-data-cloud.html")
links = sorted(set(re.findall(r'href="([^"]+)"', h)))
print("=== ZHUNDATA LINKS ===")
for l in links:
    if l.endswith(".html") or "pan.baidu" in l or "zhundata" in l:
        print(" ", l)

t = strip_html(h)
print("\n=== ZHUNDATA BOND SECTIONS ===")
for kw in ["可转债日线行情", "可转债分钟行情", "可转债 Tick", "可转债Tick", "bond_minute", "bond_tick", "bond_date"]:
    idx = t.find(kw)
    if idx != -1:
        print(f"--- [{kw}] ---")
        print(t[max(0, idx - 40):idx + 1400])

# Also fetch Zhundata overview / pricing pages
for path in [l for l in links if l.startswith("/") and l.endswith(".html")]:
    if any(k in path for k in ["overview", "service", "price", "hist", "bond", "sample", "tick"]):
        try:
            t2 = strip_html(fetch("https://docs.zhundata.cn" + path))
            print(f"\n=== ZHUNDATA {path} (len={len(t2)}) ===")
            print(t2[:1500])
        except Exception as e:
            print(f"ERR {path}:", e)

# 2. Ricequant convertible-mod & get_price / tick docs
rq_h = fetch("https://rqopen.ricequant.com/doc/rqdata/python/convertible-mod")
rq_t = strip_html(rq_h)
print("\n=== RICEQUANT CONVERTIBLE-MOD (TAIL / TICK / HISTORY) ===")
for kw in ["tick", "1m", "分钟", "历史", "退市", "get_price", "盘口", "a1", "b1"]:
    idx = rq_t.lower().find(kw.lower())
    if idx != -1:
        print(f"  [{kw}]:", rq_t[max(0, idx - 60):idx + 260])

# Check Ricequant get_price doc for CB tick/minute start dates & bid/ask fields
try:
    gp_t = strip_html(fetch("https://rqopen.ricequant.com/doc/rqdata/python/generic-api"))
    print("\n=== RICEQUANT GENERIC-API (CB / TICK) ===")
    for kw in ["可转债", "a1", "b1", "五档", "tick"]:
        pos = [m.start() for m in re.finditer(kw, gp_t, re.I)]
        if pos:
            print(f"  [{kw}] count={len(pos)}:", gp_t[max(0, pos[0] - 80):pos[0] + 350])
except Exception as e:
    print("RQ generic-api ERR:", e)

# 3. BigQuant: check CB tick & stock 1m & pricing links
bq_h = fetch("https://bigquant.com/data/datasources/cn_cbond_bar1m")
bq_t = strip_html(bq_h)
print("\n=== BIGQUANT cn_cbond_bar1m FULL ===")
idx = bq_t.find("数据简介")
print(bq_t[max(0, idx):idx + 2000])
for sub in ["cn_cbond_basic_info", "cn_cbond_bar1d", "cn_stock_bar1m", "cn_cbond_tick"]:
    try:
        u = f"https://bigquant.com/data/datasources/{sub}"
        st = strip_html(fetch(u))
        i2 = st.find("数据简介")
        print(f"\n=== BIGQUANT {sub} ===")
        print(st[max(0, i2):i2 + 600] if i2 != -1 else st[:400])
    except Exception as e:
        print(f"BIGQUANT {sub} ERR:", e)
