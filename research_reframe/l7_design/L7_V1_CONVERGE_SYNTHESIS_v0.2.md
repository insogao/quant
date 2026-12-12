# L7 V1-CONVERGE v0.2: synthesis after the dual review (frozen spec for implementation)

**Supersedes** `L7_V1_CONVERGE_DESIGN_v0.1.md`.

**Reviews:** `reviews/L7_V1_CONVERGE_REVIEW_opus.md` and `reviews/L7_V1_CONVERGE_REVIEW_gemini.md`, both "Approve with changes". Every required change from both reviews is resolved below, as adopted (A), changed (C) or rejected (R).

Data rules are unchanged from v0.1. The only exception is §6, which needs the user's sign-off.

## 0. Corrections to v0.1 (misquotes)

| v0.1 claim | Correct |
|---|---|
| Tree+NN blend +0.0058 IC | That figure is N4 + L3_warm_W versus L3_warm_W. **The V1 pair (L1 + N) has never been measured**; against L1 the gain is about +0.002 |
| −2.45%/yr versus micro-cap | That is the **DR11-LiqBal** book, not the standard book |
| M=30 is the best risk-adjusted book in E061 | False: M10 and M20 have a higher Calmar at q=30%, and M30 q=50% is best overall. **M=30, q=30% is an a-priori choice** (300k lot feasibility, tail risk). M20 and q=50% are reported sensitivities |
| Target-vol was tested | **Untested.** E033/E034/E060 Leg B tested other dynamic rules |
| "No new training code" | False: the NN leg (§3) and the exam runner (§5) are new code |
| The discovery look is inference | Block D, M/q/H and `<2 RMB` were all chosen on 2013–21, so the discovery run is an **optimistic consistency check, not inference**. The prereg says so |

## 1. Step 0 (2011–2024 only; blocks the prereg)

### S0a. Survivorship (Opus 10, Gemini 7)

**Roster:** R002 from the data side, due 2026-12-15, built from local sources.

**Tests:**
1. Compare the panel's last bar with the **official last trading day, including the 退市整理期**, not the delist date.
2. Check that the 退市整理期 bars survive into the **feature panel**: eligibility and min-history filters can drop them.
3. Classify mergers and code changes (e.g. 000024→001979), backdoor listings and relistings separately. These are conversions, not losses.
4. Counts by year × reason (face value, financial, violation), plus how many fell in the bottom PIT-mcap quintile in their last 250 days.
5. **Impact bound:** rerun the M=30 baseline book with a stale haircut of {0.5, 0.9, 1.0}, reusing the IND1 A1.2 machinery.
6. IPO and list-date completeness, including the first days on BSE and STAR.

**Universe hygiene (data notice N001):** exclude pre-BSE-listing NEEQ bars via `is_pre_bse_listing`. Report how many rows the current research panel contains.

**Pass:** ≥ 95% of roster delistings present up to the official last trading day, and the impact bound moves baseline LogG by < 1 pp/yr. Otherwise every discovery result carries a survivorship caveat.

### S0b. Beta versus selection (Opus 6, Gemini 4)

**Size measure:** PIT float mcap = `fund_data.shares_asof` × close. `log(amt20)` is a sensitivity only.

**Report, for 2013–21 and 2022–24:**
- L1 trained on the size-residualised label;
- within-size-quintile IC;
- a **size-matched random-30 null** (B=500);
- the **EW_SizeMatched_Net** benchmark (contemporaneous PIT-mcap decile weights matched to the held book).

The size-matched benchmark becomes a pre-declared co-metric in discovery and in the exam.

### S0c. Engine fixes

**Metrics:** add `top_decile_ic`, `topM_book_excess`, Ulcer and CDaR95 to `common/stats.py`, with tests.

**`exec_v2`:**
- **Date-dependent ST limit:** main-board ST ±5% until 2026-07-05 and ±10% from 2026-07-06 (exchange rules of 2026-04-24, data notice N002). Add a unit test.
- All lenses use `fee_mode="user"`, `star_one_share_increment=True` and `max_one_lot_target_mult=1.5`.

**Poisoned-future unit tests** for both the tree path and the NN path.

## 2. Feature-entry rule (Opus 9)

A block enters V1 only if it covers the **full universe** and **passed its own prereg**.
- Block D (E059, all five sub-blocks) is in.
- `cb_resid_lead` (partial universe) goes to V1.1.
- Block F and F-lite go to V1.1 (§4).

## 3. V1 stack

| Leg | Spec |
|---|---|
| L_V1 | L1_expanding_M, monthly refit, 5-seed bag, `label_end < t_k − purge` |
| N_V1 | **N2_expanding_M, causal** (C: Gemini 1 over Opus 3). Train pool 2011..t_k − purge. 107 stock features (89 + Block D), **no** MKT_STATE scalars. Pearson-IC loss, frozen bf16, 3 seeds averaged by daily rank. Generalise `tabular_nn` beyond the hard-coded 95/89 features. **The VRAM/GPU profile gate must pass at late 2024 (~11M rows, ≤ 5 GB) before any run**: use streaming or a fixed pre-declared row subsample if needed |
| B_V1 | Fixed 50/50 daily rank blend |
| Descriptive arm | N_V1 with z-MSE |

**Why N2 and not N4:** the validated N4 pretrains on a fixed 2012–2019 pool, which is in-sample for discovery. A per-fold rebuild of N4 is close to an expanding N2 with an extra stage. The simpler causal spec is preferred. N2_expanding_M measured 0.1137 IC in E045. Discovery is also reported ex-2021-H2, the NN selection span.

**Book:** M=30, q=30%, H=5, t+1 open, LOT, 300k CNY, `EXEC_V2_USER_FEE`. Lenses: canonical, VWAP5, NearLimit50.

**Segments:** S1 = 2013-04..2015, S2 = 2016–2018, S3 = 2019–2021.

**Protocols**
- **P_A** = B_V1 + the book.
- **P_B** = P_A + DR11 LiqBal only. The `<2 RMB` filter is dropped: it failed its primary in E056.

**Discovery go rule (2013-04..2021-12), checked on P_A versus the baseline book (L1_expanding_M, single model, monthly, same harness and seeds policy)**
- **Sanity:** ΔRankIC > 0, fold-block bootstrap.
- **Substantive (non-inferiority of the book):**
  - ΔCalmar ≥ −0.05;
  - Ulcer and CDaR95 no worse than +10% relative;
  - the same checks ex-2015.
- **2022–24 gate:** ΔRankIC ≥ 0 **and** ΔLogG ≥ −1 pp/yr on each of Full, ex-BSE and ex-2024-09..11.
- P_B is reported descriptively.

**If P_A fails: hard pause** for architect review. There is no automatic fallback.

## 4. Fundamentals: decoupled to V1.1 (Opus 4, Gemini 6)

- V1 freezes **without** Block F. Coverage makes the full F improbable before any deadline: BaoStock is blacklisted and covers about 5.5% of symbols.
- **V1.1 batch:**
  - F-lite (cninfo announcement timing and titles plus `capital` PIT shares, true mcap and turnover);
  - full F when available;
  - `cb_resid_lead`.
- V1.1 has its own prereg. Its **tail metric** (M=30 book MDD and Ulcer in the 2018 and 2024-01/02 crashes) is a **Holm co-primary**.
- V1.1 is judged on 2013–21 plus the forward shadow only, because the exam will be spent. This is accepted.

## 5. Exam (2025-01-01..2026-09-30): a new runner (Opus 1–2, Gemini 2, 5)

**Runner `holdout/exam_runner.py`** (gatekeeper.py stays as-is for ≥ 2026-10):
- the range [2025-01-01, 2026-10-01);
- **refits inside the run**, monthly, as deployed (21 refits per leg);
- `exec_v2` book metrics on all lenses;
- a row budget large enough for the 1m VWAP5 inputs;
- sha256 manifests of the 2025–26 input files;
- a **one-use ledger**: an append-only `ledger.core.Chain` entry, with a lock file that refuses a second run.

The runner is dry-run on 2022–24 with identical code, and its hash is recorded in `PREREG_V1.md`.

**Reference arms:** L1 baseline book, EW_Universe_Net, EW_MicroCap_Q1_Net, EW_SizeMatched_Net, the size-matched random-30 null, and Const(ē).

**Decision tree for P_A, the default deployable (pre-declared)**

| Outcome | Condition | Consequence |
|---|---|---|
| **GO** | **Primary (powered):** mean daily RankIC > 0 with HAC t ≥ 2.0 (about 420 days); **and** LogG excess over EW_SizeMatched_Net > 0 under both VWAP5 and NearLimit50; **and** MDD ≤ the MDD of EW_MicroCap_Q1_Net | Eligible for live trading after ≥ 3 months of clean shadow |
| **CONDITIONAL** | Primary passes, one of the book floors fails | Shadow only, no money; re-evaluate after 6 months of forward data |
| **NO-GO** | Primary fails | Back to research; the shadow continues as a record |

**P_A versus P_B is descriptive only**, with no deployment choice from it. A power statement is included: the MDE on about 420 days.

**Descriptive overlays and metrics in the exam report**, all defined now:
1. **Target-vol overlay** on P_A's daily returns: exposure = min(1, σ_target/σ̂_{t−1}), σ̂ the 20-day realised vol of the book, σ_target its trailing 3-year median; compared against Const(ē). Logged as the first real test (Opus 11).
2. **Adaptivity:**
   - a post-switch curve, where a switch is the micro-cap Q1 versus CSI300 20-day excess crossing −1.5σ, reported for d1–5, d6–20 and d21–60;
   - the worst-quadrant floor over (micro-cap strong/weak × vol high/low, ex-ante);
   - whiplash lean_corr0 (Opus 12).

## 6. Shadow ledger (needs the user's sign-off: amendment to `HOLDOUT_POLICY.md`)

**Before the exam:**
- **Targets only.** The daily job, after the datahub QA-green publish, writes `targets_YYYYMMDD.parquet`: symbol, target_shares, score, rank, git_sha, data_hash, pit_check.
- No fills and no P&L. Integrity counts only.

**Models:** the archived models trained with label_end < 2025-01-01 minus purge, tagged `stale_pre_exam`. **No refit until the exam is done.**

**Store:**
- `D:\quant\research_reframe\holdout\data\shadow\`, hash-chained;
- gitignored and in the pre-push scan;
- **outside every research loader's search path**, with a unit test that loaders and `forbid_holdout` refuse it;
- shadow feature caches kept separate from research caches.

**Debugging:** only by replaying the job on pre-2025 dates, never by opening sealed-day outputs.

**After the exam:** a one-batch fill replay through `exec_v2` (deterministic, so nothing is lost). V1, with monthly refit, then replaces the stale models.

**Amendment text** for `HOLDOUT_POLICY.md`: "Mechanical read exception. The shadow job may read ≥ 2026-10 data to compute features and targets under the conditions of V1-CONVERGE v0.2 §6. No outcome metric may be computed before the V1 exam completes."

## 7. Order and stops

1. **In parallel:**
   - S0c engine fixes;
   - N_V1 generalisation and the VRAM profile;
   - the exam runner, dry-run on 2022–24;
   - the shadow job skeleton, built and replay-tested on 2024 dates; it goes live only after the user signs off.
2. S0a (once R002 arrives on 12-15) and S0b, then **stop for architect review**.
3. `PREREG_V1.md` (sha256, including the runner hash), then the discovery run, then **stop for architect review**.
4. Freeze, then the exam (one run), then **stop**, then report to the user.

**Compute:**
- L_V1 is 5 seeds × about 105 refits on CPU (≤ 24 threads, or Kaggle).
- N_V1 is 3 seeds on the 4060 or Colab L4, after the profile gate.
- One process per worker; never a subprocess per fit.

## 8. Deferred (post-V1, each needs its own design)

- The state module (low-DOF gate, synthetic W3 first).
- Regime-similarity weights.
- A FiLM NN on tree residuals, judged by blend gain.
- Minute structure after Epps/lag descriptives.
- ETF ballast at the allocation layer (needs the user's MDD target).

## 9. Amendment A1 (2026-12-10, after the E065 step-1 report, before any discovery result)

**Why:** the N_V1 profile gate failed locally. One late-2024 fold takes 76 min, reserves 7.5 GiB of VRAM and pages RAM. Monthly refits × 3 seeds would cost about 300 GPU-hours on the 4060.

**Changes:**
1. **N_V1 refit is quarterly** (first trading day of Jan/Apr/Jul/Oct). L_V1 stays monthly. B_V1 blends the latest available N_V1 and L_V1 predictions.
   - Justification: E057 measures a frozen-model decay of about 4% of IC per year, so quarterly versus monthly costs well under 1% of IC.
   - The exam runner uses the same policy.
2. **N_V1 runs on Colab L4** (two Pro accounts, detached jobs, self-unassign), with a GPU-resident dataset and **no row subsample**.
   - The local 4060 is not used for N_V1 folds.
   - The profile gate is re-run on L4 for the late-2024 fold and must show VRAM ≤ 20 GiB and train GPU utilisation ≥ 70%.
3. **Predictions may be generated before `PREREG_V1.md` is frozen**, because the model spec is fixed by v0.2 plus A1. The walk-forward OOS predictions for L_V1, N_V1 and the descriptive z-MSE arm, 2013-04..2024-12, are written with sha256 to a manifest. **No IC, book or any outcome metric is computed on them until the prereg hash is recorded.** The prereg records the prediction-manifest hash.

## 10. 修订 A2（2026-12-11，Block F 输入口径；只依据数据侧探测，没有看任何收益）

数据侧确认：Tushare 的 income 表在 2018–21 年有 64–85% 的多版本数值完全相同，无法区分"首发值被源端覆盖"和"修订没有改动利润表"；康美 FY2018 已确认是覆盖。因此 §4 中"只用首发值"的要求改为三层：
- **主特征（首发口径）：**
  - 业绩预告和业绩快报的意外值，相对上年同期和相对卖方一致预期（`report_rc`，要求发布日 ≤ t）；
  - daily_basic 的估值字段，需先通过时点抽查。
- **次特征（保守可用日口径）：** income 和 fina_indicator 的 ROE、CFO/NI、亏损标记。可用日为 max(ann_date, f_ann_date) 的下一个交易日，并附缺失或推迟标记。
- **只作描述：** 2022 年以后的 income 首发 SUE，以及 balancesheet 类特征。

正交增量检验和截止日期 2026-12-31 都不变。主特征和次特征作为两个子族，分别报告；入选规则仍以 §2 为准。

## 11. 修订 A3（2026-12-11，假设审计之后、盲考规格冻结之前；依据只有 S0b 的发现期和 2022–24 结果，没有看任何盲考数据）

**背景：**
- 审计（`reviews/ASSUMPTION_AUDIT_20261210.md`）指出两点：
  - 以 `EW_MicroCap_Q1_Net` 为基准时，发现期超额约为 0。这个基准是约 1,000 只股票、每日再平衡的篮子，30 万资金无法复制，而且分散带来的低波动拖累对它有利。
  - 盲考的 "RankIC HAC t ≥ 2" 几乎必然通过，几乎没有检验力。
- S0b（`l7/v1_converge/results/s0b/REPORT_S0B.md`，250 次规模和流动性匹配的随机 30 只抽取）显示：
  - L1 M=30 在发现期 ALL 超额 +29.3pp/年，排在零分布第 100 百分位；
  - 12 年中 10 年领先；
  - 2022–24 超额 +13.5pp，ex-2024-09..11 为 +16.0pp，同样在第 100 百分位；
  - 但 **S3（2019–21）只有 +0.4pp，排在第 56 百分位**：2020、2021 两年落后。

**盲考 GO 规则改为：**
1. **主判据：** B_V1 的 P_A 书在 VWAP5 和 NearLimit50 两个镜头下，同时满足：
   - LogG 超过**规模和流动性匹配的随机 30 只零分布**的中位数；
   - 排在零分布 **≥ 80 百分位**。

   零分布至少 250 次抽取，构造方法与 S0b 的 `make_matched_random_signals` 相同，代码冻结并记录哈希。
2. **风险：** MDD ≤ 零分布 MDD 的中位数，并且 ≤ `EW_MicroCap_Q1_Net`。
3. **RankIC HAC t ≥ 2** 降为健全性检查，不再作为 GO 条件。
4. **功效声明：** 在预注册中写明，按盲考期长度（约 420 个交易日）推算，主判据能检测到的最小超额（MDE80）。数值依据 S0b 零分布的离散度估算。
5. `EW_SizeMatched_Net` 和 `EW_MicroCap_Q1_Net` 保留为描述性基准。

**附带结论：** S3 没有优势，说明选股能力并非在所有阶段都成立。预注册时，S3 和 2020–21 要作为已知的弱段写明，不能事后再解释。

**A2 补充（2026-12-11）：** daily_basic 的时点抽查没有通过：獐子岛 pe 有 75 天对不上，康得新 ps 全部对不上（见 `datahub/_raw/tushare/PROBE_DAILY_BASIC_PIT.md`）。因此估值主特征改为数据侧新建的 `reference/valuation_pit` 表中的 ep_ttm、bp、sp_ttm：
- **分子**：fund_pit 中当日可见的 TTM 值，按保守可用日规则取，每一行都带所用的财报版本键；
- **分母**：已验证为时点值的总市值。

估值特征因此也继承了"保守可用日"的口径，从主特征层降为**次特征层**。主特征层只剩业绩预告和快报的意外值（相对上年同期、相对卖方一致预期）。daily_basic 的 pe、pb、ps 不进入任何特征。

## 12. 修订 A4（2026-12-11，实现更正：训练标签）

- **问题**：E065 的 `load_2011_2024_107_matrix()` 拿原始 `hold_resid5` 作训练目标。这是一个无界的原始收益，右尾达 +53σ。此前所有 L1/N1/N2/N4 模型用的都是 `y_rank5`，即日内横截面分位数减 0.5，取值在 [−0.5, 0.5]。
- **后果**：
  - L_V1 在 2022–24 只有 −2.9%（L1_orig 为 +18.5%），把即将退市的 ST 股排在了前面。
  - 单独换回标签的对照实验确认了这一点：同一配置下，`y_rank5` 得 +15.3%，`hold_resid5` 得 +0.3%（`l7/v1_converge/results/lv1_diag/REPORT_LV1_DIAG.md`）。
- **处理**：
  - L_V1 和 N_V1 的训练目标一律改为 `y_rank5`，并用单测强制；`hold_resid5` 只用于评估和组合计算。
  - 旧的 L_V1 和 N_V1 预测、断点全部标记为 INVALID，重新运行（运维作业单 J003）。
  - 规格的其余部分不变。这属于实现与既有规格不一致的更正，不算新的设计选择。

## 13. 披露（2026-12-11，代码审计 F07）

L_V1 诊断报告（`l7/v1_converge/results/lv1_diag/REPORT_LV1_DIAG.md` §4）中，2024-06-03 那张前 30 名表格的退市日期列取自没有做日期过滤的 `securities_master`，因此显示了其中几只股票在 2025–26 年的退市日期。这是盲考期的结果信息。

- **接触范围**：架构师只看过诊断报告的摘要，没有据此做任何设计选择。V1 规格的所有修订（A1–A4）都发生在这次接触之前，或者与这项信息无关。
- **补救**：`securities_master` 改为只能通过时点视图读取（审计 F07/F08，由研究实施修复）。这份诊断报告不再引用，PREREG_V1 中会如实披露此事。

## 14. 用户下单规则（2026-12-11，依据审计行动 6 的结果；不改变盲考规格）

**实盘下单规则：**
- **买入：** 在 09:20–09:25 的集合竞价中，挂**涨停价**限价买单，按开盘撮合价成交。
- **卖出：** 在竞价中挂跌停价，即按开盘价卖出。

这正是 canonical 和 VWAP5 镜头所假设的成交方式。若买入限价封顶在 +1% 到 +5%，发现期 LogG 会从 +48.9% 降到 +27–29%：漏掉的恰好是高开的强势股，它们 5 日平均收益 +8% 到 +18%。2022–24 期间的损失较小，从 12.1% 降到 10–11%。（`l7/v1_converge/results/realism/REPORT_REALISM.md`）

**"−3% 限价卖出"变体只作描述：** 它在两个时期都略有改善（发现期 +2.3pp，2022–24 期 +1.7pp）。但这是从 10 个格子里挑出来的，不进入盲考规格。是否采用，由用户决定。

**另外，审计行动 7 的结论：** ML 相对透明规则（CH4 四因子等权）有明显增量。发现期增加约 38pp/年，2022–24 增加约 15pp/年。透明规则本身只略好于随机 30 只。

## 15. 修订 A5（2026-12-11，用户裁定）

依据 `RESEARCH_PLAN_v2.md`：
- **§9 A1.3 解除：** 在发现期和 2022–24 上，可以随时计算 L_V1 / N_V1 / B_V1 的任何指标。考试窗口仍然只能经由 exam_runner 运行一次。
- **§3 的"P_A 不通过即硬暂停"作废：** 不通过时进入组合搜索（COMBO）继续迭代。
