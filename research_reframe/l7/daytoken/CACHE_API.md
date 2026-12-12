# DAYTOKEN 张量缓存读取接口（E072 阶段 1 第 5 步，草案 v0.2，待架构师审）

**作者：** L8，2026-12-11。
**依据：** `L7_DAYTOKEN_SYNTHESIS_v0.2.md` §2 第 5 步；数据语义以 `DATA_NOTES_DAYTOKEN.md` 为准。
**用途：** 修订 A1 之后有三个并行分支，**三者都只依赖本页**：
- 0 级全量日内块（v0.1 约 25 列 + 18 列 A 股特有特征，即 Block G；Opus 与 DeepSeek 的对比任务）；
- 1 级形态词表（16 点价格和量能形状向量）；
- Block H 周、月聚合。

实现方不直接读 1m 原始数据，只通过本接口取数。需要分钟分辨率时用 `load_minute_dense`，它在内部调用 `common.load_1m`。

## 1. 文件布局

```
research_reframe/l7/daytoken/cache/blocks_v1/
  manifest.json                   # 全局 manifest（见 §5）
  {YYYY}-{MM}.blocks.npy          # float16, shape (G, 48, 5), C-order
  {YYYY}-{MM}.index.parquet       # G 行，第 g 行描述 blocks[g]
```

- 一个月一对文件，覆盖 2011-01..2024-12，共 168 个月。超过 2024-12 的月份不存在，接口也会拒绝读取。
- `G` 是当月的股票-日数。行按 `(date, symbol)` 升序排列，所以同一天的股票连续存放，便于做截面运算。
- 大小估算：约 1,200 万行 × 48 × 5 × 2 B ≈ 5.8 GB。按月 mmap 读取，单月约 35 MB。

## 2. 接口（`research_reframe/l7/daytoken/cache_api.py`）

```python
CHANNELS: tuple[str, ...] = ("r_open", "rv", "vol_share", "amt_share", "resid")   # 第 3 维顺序
N_BLOCKS = 48
BLOCK_BARS: np.ndarray        # (48, 5) int16，每块 5 根 bar 的 hhmm（930 已丢弃）
BLOCK_START_HHMM: np.ndarray  # (48,) 每块第一根 bar，如 931, 936, …, 1126, 1301, …, 1456
LAST_BLOCK = 47               # 14:56–15:00，含 1500 收盘竞价 bar

@dataclass(frozen=True)
class MonthSlice:
    year: int
    month: int
    index: pl.DataFrame       # §4 的列；"row" 列 = 0..G-1
    blocks: np.ndarray        # (G, 48, 5) float16；mmap 只读

def iter_months(start: dt.date | str, end: dt.date | str, *, cache_dir: Path | None = None,
                mmap: bool = True, verify: bool = False) -> Iterator[MonthSlice]: ...
def load_month(year: int, month: int, *, cache_dir: Path | None = None,
               mmap: bool = True, verify: bool = False) -> MonthSlice: ...
def load_index(start, end, *, columns: Sequence[str] | None = None,
               cache_dir: Path | None = None) -> pl.DataFrame: ...
    # 多月 index 拼接，另加 "month_key" 列（"YYYY-MM"），供只需日度标量的特征使用
def shape16(blocks: np.ndarray) -> tuple[np.ndarray, np.ndarray]: ...
    # 1 级形状向量（v0.1 §2 1 级；评审 S6：按交易分钟重采样，不按墙钟，午休不占点）：
    #   price16[k] = r_open[3k+2]，即每 15 个交易分钟取一点，k=0..15，第 15 点 = 收盘；
    #   vol16[k]   = Σ_{b=3k..3k+2} vol_share[b]
    # 返回两个 (G, 16) float32 数组。区间归一化、sqrt 量能等标准化由 1 级实现方按规格自行完成。

def load_daily(start, end, *, columns: Sequence[str] | None = None, cache_dir: Path | None = None) -> pl.DataFrame: ...
    # 等价于 load_index，但只返回日度标量（不含 row、month_key），按 (symbol, date) 排序。
    # Block H 的周、月聚合直接用它：区间收益、区间位置、区间波动用 official_* × hfq_factor；
    # 量能 z 值用 amount；行业超额用 sw_l1。

def verify_manifest(*, cache_dir: Path | None = None, months: Sequence[str] | None = None) -> dict: ...
    # 重算 sha256，与 manifest 对比；不一致时 raise

MINUTE_HHMM: np.ndarray       # (241,) 930, 931..1130, 1301..1500
def load_minute_dense(ms: MonthSlice, fields: Sequence[str] = ("open", "high", "low", "close", "volume", "amount"),
                      ) -> dict[str, np.ndarray]: ...
    # 每个字段返回 (G, 241) float32，行与 ms.index["row"] 对齐，列对应 MINUTE_HHMM。
    # 缺失 bar 填 NaN（价格）或 0（量、额），不做向前填充，由调用方决定。
    # 现场读 1m（common.load_1m，RESEARCH_POLICY），单月约 2–3 s，峰值 RSS 约 5 GiB。
```

**为什么另有分钟级接口：** Block G 中的开板次数、首次触板时刻、封板时长、聪明钱因子、5 分钟对 1 分钟方差比，都需要 1 分钟分辨率，48 块张量做不到。全量 1m 张量约 46 GB，不值得缓存。因此由 `load_minute_dense` 现场散列：只读当月，与 index 行顺序一致，两边实现用的是同一份数据。

- `end > 2024-12-31` 一律 `raise`（`RESEARCH_POLICY`），与 `load_1m` 的守卫一致。
- `verify=True` 时，读取前先校验该月两个文件的 sha256。
- 默认 `float16` mmap 只读。计算前请先 `.astype(np.float32)`，不要在 float16 上直接累加。

## 3. 通道定义（每块 b = 0..47，块内 5 根 bar）

记 `P0` = 当日**官方开盘价**（日线 `open`，不用 930 bar）。`c_i` 是第 i 根 bar 的收盘价；零成交 bar 的价格向前填充，第一根成交前用 `P0`。

| # | 名称 | 定义 | 备注 |
|---|---|---|---|
| 0 | `r_open` | `log(C_b / P0)`，`C_b` = 块内最后一根 bar 的收盘价 | 第 47 块 = `log(收盘价 / 官方开盘价)` |
| 1 | `rv` | `sqrt(Σ_{i∈b} log(c_i / c_{i-1})²)`，其中 `c_{-1} = P0` | 块内已实现波动，未年化 |
| 2 | `vol_share` | 块内成交量 ÷ 全日成交量（1m 241 根之和，含 930 和 1500 bar；DATA_NOTES §2） | 48 块之和 = 1 − `v930_share` |
| 3 | `amt_share` | 块内成交额 ÷ 全日成交额 | 同上 |
| 4 | `resid` | `rb − med_ind(rb)`，其中 `rb = r_open[b] − r_open[b−1]`（`r_open[−1] = 0`） | 见下 |

**`resid` 的定义（请架构师确认）：**
- `med_ind` 取同日同块、同申万一级行业的块收益中位数。
- 行业成员 < 5 只时，退回全市场中位数 `med_mkt`。行业未知时同样退回 `med_mkt`。
- 中位数样本 = 当日 `in_meta & meta_eligible & ~anomaly_any` 的行。
- 行业码取自 V1 meta 的 `sw_l1`，与基线 Block D 一致。
- 这里理解"减市场和行业"为减行业中位数，行业中位数已经包含了市场成分，以免重复扣除。另一种理解是 `rb − med_mkt − (med_ind − med_mkt)·β`，等价于本定义在 β=1 时的情形。

**第 47 块：** 断点之后，1457–1459 零成交，1500 是收盘竞价的单笔成交。
- 本块照常计算，所以 `r_open[47]` 恒等于全日日内收益。
- 收盘竞价另存为 index 中的标量（§4）。
- 是否处于断点之后由 `post_close_auction` 标记。消费者要分段处理时用这个标记。

**异常日不置 NaN：** 一字板、熔断截断、停牌半日等照样存储张量，由 index 中的标记决定怎么用（按 Opus 评审 S2，一字板本身就是信息）。张量里只在 `P0` 缺失或无效时整行为 NaN，并且 `valid_tensor = False`。

## 4. index 列（每行一个股票-日）

| 列 | 类型 | 含义 |
|---|---|---|
| `row` | u32 | 对应 `blocks[row]` |
| `symbol`, `date` | str, date | |
| `exch` | cat | `SH` / `SZ` / `BJ` |
| `board` | cat | `main` / `chinext` / `star` / `bse` |
| `official_open`, `official_close`, `official_high`, `official_low` | f32 | 日线原始价（未复权） |
| `ref_prev_close` | f32 | 当日涨跌停参考价 = 昨收 × hfq(t−1) / hfq(t)（除权日已调整） |
| `limit_up_px`, `limit_down_px` | f32 | `exec_v2.statutory_limit_price(symbol, date, ref_prev_close, up, is_st=…, ipo_age_days=…, ipo_pre_2020=…)`，构建时预先算好 |
| `hfq_factor` | f64 | 当日后复权因子；跨日价格 = 原始价 × `hfq_factor` |
| `volume`, `amount` | f64 | 日线全日量、额 |
| `v930_share`, `a930_share` | f32 | 开盘竞价 bar 的量、额占比 |
| `r_930_vs_open` | f32 | `log(o930 / P0)`；2019 年以前不恒为 0（见 DATA_NOTES） |
| `v1500_share`, `a1500_share` | f32 | 15:00 bar 的量、额占比 |
| `r_close_auction` | f32 | `log(c1500 / c1456)`。断点之前它不是竞价，看 `post_close_auction` |
| `post_close_auction` | bool | `SZ | BJ | star | (SH & date ≥ 2018-08-20)`（DATA_NOTES §3.2，数据已核实） |
| `n_vpos`, `n_vpos_cont` | i16 | 有成交的 bar 数（全部 / 仅连续竞价 931..1456）。只作流动性描述，**不作异常判定**（DATA_NOTES §4） |
| `bar930_single_print` | bool | 930 bar 的 O=H=L=C。为 False 时，数据源把开盘头几秒的连续竞价成交并进了 930 bar（深市 2021 年后常见） |
| `truncated_session` | bool | 最后一笔连续竞价成交早于 14:30，或第一笔成交晚于 10:00，或全日无连续竞价成交 |
| `first_trade_hhmm`, `last_cont_trade_hhmm` | i16 | |
| `one_price` | bool | 日线 high == low；方向看 `official_close` 与 `ref_prev_close` 的比较 |
| `range_atr` | f32 | 当日复权振幅 ÷ ATR20（只用 t−1 及以前的数据） |
| `lowrange` | bool | `range_atr < 0.15` |
| `cb_day` | bool | 2016-01-04 / 2016-01-07 熔断日 |
| `anomaly_any` | bool | `one_price | lowrange | truncated_session | cb_day`（待架构师确认 DATA_NOTES ⚑1） |
| `is_st` | bool | PIT ST（`reference.load_st_history`） |
| `pre_bse` | bool | 北交所股在 `pre_bse_cutoff_date` 之前 |
| `in_meta`, `meta_eligible` | bool | 是否在 V1 meta 中、是否 eligible（与基线行对齐用） |
| `sw_l1` | str | 来自 V1 meta；不在 meta 中的行为 null |
| `valid_tensor` | bool | 张量有效（`P0 > 0` 且全日成交量 > 0） |

- 缓存行 = 日线与 1m 同时存在的股票-日（B 股除外）。它是 V1 meta 的超集。
- 与基线对齐时请用 `in_meta`，或按 `(symbol, date)` join。

## 5. Manifest 与幂等

```json
{"version": "blocks_v1", "builder_sha256": "...", "channels": [...], "dtype": "float16",
 "months": {"2018-08": {"inputs_fingerprint": "...", "n_rows": 81234,
            "blocks_sha256": "...", "index_sha256": "...", "built_at": "...",
            "elapsed_s": 3.1, "peak_rss_gib": 4.4, "n_nan_rows": 0}}}
```

- `inputs_fingerprint` = sha256（builder 代码的 sha256 + 当月 1m 分片的 name/size/mtime + 日线、复权、reference、meta 文件的 name/size/mtime）。
- 重跑时，fingerprint 与输出 sha 都一致的月份直接跳过；不一致就重建该月。写入先写临时文件，再原子替换。
- 输出的 sha256 用于下游复现，例如"哪一版缓存产生了哪个 IC"。

## 6. 给 Block G 实现方的约定

- 只用 `iter_months` / `load_month` / `load_index` / `load_minute_dense`。需要跨日的特征（20 日统计、隔夜项等）时，自己按 `symbol` 拼接日度标量；跨日价格一律用 `原始价 × hfq_factor`。
- 涨停价直接用 index 的 `limit_up_px` / `limit_down_px`，它们已经由 `exec_v2.statutory_limit_price` 算好，不要自己重算。判断是否触板用 `|price − limit| < 0.005`。
- 不读取 2025 年及以后的数据；单进程，≤12 线程，≤12 GB 内存。按月流式处理时，常驻内存应 < 2 GB（不含当月张量）。
