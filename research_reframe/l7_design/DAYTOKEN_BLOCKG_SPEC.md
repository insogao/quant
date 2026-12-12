# DAYTOKEN Block G 特征模块规格（E072 0 级；Opus 与 DeepSeek 同需求对比任务）

**作者：** 架构师，2026-12-11。
**依据：** `L7_DAYTOKEN_SYNTHESIS_v0.2.md`（含 §5 修订 A1：全量放入）、`l7/daytoken/CACHE_API.md`、`l7/daytoken/DATA_NOTES_DAYTOKEN.md`。

**这是一次对比评估：** 两位实现方各自独立完成，**不得阅读对方目录下的代码**。

| 实现方 | 代码与产出目录 |
|---|---|
| L8（Opus） | `research_reframe/l7/daytoken/blockg_opus/` |
| DeepSeek | `research_reframe/l7/daytoken/blockg_ds/` |

两边共用同一份缓存 `research_reframe/l7/daytoken/cache/blocks_v1/`，只读，不重建。

## 0. 通用约定

- **取数：** 只通过 `research_reframe.l7.daytoken.cache_api`，即 `iter_months`、`load_month`、`load_index`、`load_daily`、`load_minute_dense`。不直接读 1m 原始文件。
- **数值：** float16 张量先 `.astype(np.float32)` 再计算。
- **记号：**
  - `R[b] = r_open[b]`，为第 b 块收盘相对官方开盘价 P0 的对数收益，b = 0..47；
  - 块收益 `rb[b] = R[b] − R[b−1]`，其中 `R[−1] = 0`；
  - 分钟数据 `M = load_minute_dense(ms)`，每个字段形状为 (G, 241)，列 0 是 930 bar，**计算分钟类特征时丢弃第 0 列**，只用 931..1500 共 240 根；
  - 分钟收益 `rm[i] = log(c[i]/c[i−1])`，`c[−1] = P0`。零成交 bar 的价格向前填充，第一笔成交之前取 P0。
- **因果：** t 日的特征只能用 t 日及以前的数据。滚动统计用截至 t 的窗口，包含 t 当日。
- **异常行：** `anomaly_any` 为真的行，除 G25、G29、G43、G44 外，所有日值特征置 NaN。
- **线程与内存：** 单进程，≤12 线程，≤12 GB 内存。不读取 2025 年及以后的数据。交易日 15:00–16:30 不运行。

## 1. 日值特征（共 44 个）

### 节奏与路径

| id | 名称 | 定义 |
|---|---|---|
| G01 | r_open30 | `R[5]`（9:31–10:00 收盘相对开盘） |
| G02 | r_am | `R[23]`（上午收盘） |
| G03 | r_pm | `R[47] − R[23]` |
| G04 | r_close30 | `R[47] − R[41]` |
| G05 | gap | `log(official_open / ref_prev_close)` |
| G06 | close_pos | `(official_close − official_low) / (official_high − official_low)`；高等于低时为 NaN |
| G07 | t_high | 240 根分钟中，最高价首次出现的位置 ÷ 239 |
| G08 | t_low | 最低价首次出现的位置 ÷ 239 |
| G09 | t_hl_diff | G07 − G08 |
| G10 | path_eff | `\|R[47]\| / Σ_b \|rb[b]\|`；分母为 0 时为 NaN |
| G11 | max_dd | 路径 `[0, R[0..47]]` 的最大回撤（≤ 0，取对数差） |
| G12 | max_runup | 同一路径的最大反弹（≥ 0） |

### 波动

| id | 名称 | 定义 |
|---|---|---|
| G13 | rv_day | `sqrt(Σ_b rv[b]²)` |
| G14 | semivar_ratio | `log((Σ rm²·[rm>0] + 1e-12) / (Σ rm²·[rm<0] + 1e-12))`（分钟） |
| G15 | skew_1m | 240 根 rm 的样本偏度 |
| G16 | kurt_1m | 240 根 rm 的超额峰度 |
| G17 | jump_share | `Σ rm²·[\|rm\| > 4σ̂] / Σ rm²`，其中 `σ̂ = 1.4826 × median(\|rm\|)`；σ̂ = 0 时为 NaN |

### 量价

| id | 名称 | 定义 |
|---|---|---|
| G18 | ushape | `Σ vol_share[0:6] + Σ vol_share[42:48]` |
| G19 | updown_vol | `log((Σ vol·[rm>0] + 1) / (Σ vol·[rm<0] + 1))`（分钟） |
| G20 | signed_vol | `Σ sign(rm)·vol / Σ vol`（分钟） |
| G21 | vwap_dev | `log((amount/volume) / official_close)`（日值） |
| G22 | pv_corr | 分钟 rm 与分钟成交量的 Pearson 相关；任一方方差为 0 时为 NaN |
| G23 | bigflow | 取成交额排名前 10% 的分钟（按分钟数计，取 24 根），`Σ sign(rm)·amt / Σ amt` |
| G24 | tail15_share | `Σ vol_share[45:48]` |

### A 股特有（涨停价、跌停价一律用 index 中的 `limit_up_px` / `limit_down_px`，容差 0.005 元）

| id | 名称 | 定义 |
|---|---|---|
| G25 | touch_up | 任一分钟最高价 ≥ limit_up − 0.005，记为 0/1 |
| G26 | first_touch_t | 首次触板的分钟位置 ÷ 239；未触板时为 NaN |
| G27 | n_open_board | 首次触板之后，分钟收盘从"≥ 涨停价 − 0.005"变为"< 涨停价 − 0.005"的次数 |
| G28 | sealed_frac | 首次触板（含）之后的分钟中，收盘 ≥ 涨停价 − 0.005 的比例；未触板时为 NaN |
| G29 | close_sealed | official_close ≥ limit_up − 0.005，记为 0/1 |
| G30 | auction_vol_ratio | `log(v930 / median(过去 5 个交易日的 v930))`，其中 `v930 = v930_share × volume`，"过去 5 日"不含 t；样本不足 3 日时为 NaN |
| G31 | r_tail3 | `log(c[1500] / c[1457])`（分钟，1457 为第 1457 根 bar 的收盘价） |
| G32 | close_auction_jump | `post_close_auction` 为真时取 `r_close_auction`，否则为 NaN |
| G33 | midday_gap | `log(1301 bar 的开盘价 / 1130 bar 的收盘价)`；1301 未成交时为 NaN |
| G34 | dump_depth | `min(0, min_b R[b])` |
| G35 | recover_ratio | `(R[47] − G34) / (−G34)`，仅当 G34 < −0.005 时计算，否则为 NaN；截断到 [−1, 3] |
| G36 | path_eff_resid | 用 resid 通道替代 rb，按 G10 的公式计算：`\|Σ resid\| / Σ \|resid\|` |
| G37 | smart_money | 每根分钟计算 `S = \|rm\| / sqrt(vol)`（vol = 0 时跳过）；按 S 降序累加成交量，直到累计量达到全日量的 20%；`log(VWAP_smart / VWAP_all)` |
| G43 | touch_down | 任一分钟最低价 ≤ limit_down + 0.005，记为 0/1 |
| G44 | one_price | index 的 `one_price`，并带方向：一字涨为 +1，一字跌为 −1，否则为 0 |

### 20 日统计（窗口为截至 t 的最近 20 个有效交易日，至少 10 个）

| id | 名称 | 定义 |
|---|---|---|
| G38 | on_id_tug | G05（隔夜）与 R[47]（日内）的 20 日 Pearson 相关 |
| G39 | intraday_beta | 用 20 日 × 48 块的数据，把个股块收益 rb 回归到市场块收益上，取斜率。市场块收益 = 当日当块在 `meta_eligible & ~anomaly_any` 行上的 rb 中位数 |
| G40 | var_ratio | 日值：`var(5 分钟收益) / (5 × var(1 分钟收益))`，其中 5 分钟收益 = rb；然后取 20 日均值 |
| G41 | style_stab_eff | G10 的 20 日标准差 |
| G42 | style_stab_tail | G04 的 20 日标准差 |

## 2. 输出

1. **派生的 20 日均值：** 对 G01–G37、G43 各计算一个 20 日均值（至少 10 个有效值），列名加后缀 `_m20`。
2. **截面 rank：** 每个交易日，在 `meta_eligible` 行内把所有列（日值和 `_m20`）转成 rank，映射到 [−0.5, 0.5]，NaN 保持 NaN。G31 和 G32 要在 `post_close_auction` 的两组内分别 rank。
3. **文件：**
   - `{你的目录}/out/blockg_{YYYY}.parquet`，列为 `symbol, date`，加上全部 rank 后的列；
   - 另存未 rank 的原始值 `blockg_raw_{YYYY}.parquet`。
   - 行集合 = 缓存中 `in_meta` 为真的行。
4. **单测**（放在你的目录下的 `test_blockg.py`）：
   - 因果性：在未来行注入异常值，过去行的特征不变；
   - 追加不变性；
   - 至少 5 个特征用手算的小例子核对；
   - 拒读 2025 年；
   - 涨停类特征用 2–3 个真实的已知涨停样本核对。
5. **报告**（`{你的目录}/REPORT_BLOCKG.md`）：
   - 总耗时和峰值内存；
   - 每列的 NaN 率和均值、标准差（原始值，按年给出）；
   - 你对规格中任何歧义所做的解释；
   - 已知限制。

**不要计算任何收益或 IC 指标。** 那是下一步统一做的事情，两份实现会用同一个评估脚本来比较。

## 3. 对比方式（架构师执行）

1. 测试是否全部通过；
2. 两份实现逐列的相关系数和不一致率（原始值，以 |差| > 1e-4 记为不一致），不一致的地方由架构师找出谁对；
3. 一位独立评审查出的问题数；
4. 耗时和资源；
5. 对规格歧义的处理质量。
