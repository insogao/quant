# L7 IND1 — Final Study Verdict (`IND1_FINAL.md`)

- **Closed Date:** `2026-12-08`
- **Authoritative Spec:** [`L7_IND1_SYNTHESIS_v0.2.md`](file:///D:/quant/research_reframe/l7_design/L7_IND1_SYNTHESIS_v0.2.md)
- **Hard Data Boundary:** `<= 2024-12-31` asserted on every stock & CB load (`D:\quant\qmt`, `2025`, and `2026-10+` untouched).
- **Execution Baseline:** Canonical `EXEC_v2` ([`common/exec_v2.py`](file:///D:/quant/research_reframe/common/exec_v2.py)) + mandatory `VWAP5` (`09:31–09:35`) and `NearLimit50` reporting lenses.
- **Protocol Notice (verbatim):**
  > 2022–2024 is used as a development set, but 44 prior results on this period were visible to the architect, so it is not a blind validation of those earlier conclusions.

---

## 1. Final `m = 4` Holm–Bonferroni Primary Family

| Primary Hypothesis | Part / Idea / Exp | Primary Statistic | Raw `p` | **Holm `p_adj` (`m = 4`)** | Statistical Verdict | Final Disposition |
|---|---|---|---:|---:|---|---|
| **D: CB → Stock Residual Lead** | Part D / `I050` / `E051` | `β = +0.02611`, 2-way `t = +4.03` (`5/5` yrs `+`, RW `p = 0.001`) | `5.66e-5` | **`0.000226` (`0.00023`)** | **`PASS` (statistical)** | **`FEATURE_ONLY` via `I063`** |
| **C: Theme Contagion (`Cori R_t`)** | Part C / `I049` / `E052` | Disc `t = +2.08` (RW `0.153`); Rep `t = +1.49` (RW `0.426`) | `0.0376` | **`0.1128` (`0.11`)** | **FAIL** | **`FAIL_CLOSED`** |
| **B-a: CB-Implied Vol Alpha (`sigma_imp_neut`)** | Part B / `I048` / `E055` | `2022–24` orth-IC `+0.01213`, `t = +1.377` (RW `0.527`); `20–21` `t = +0.138` | `0.1685` | **`0.3371` (`0.34`)** | **FAIL** | **`FAIL_CLOSED`** |
| **B-c: CB-Implied Vol Crash Filter** | Part B / `I048` / `E055` | `EXEC_v2` `ΔLogG = -1.47 pp`, `ΔCalmar = -0.011`, perm pct `17.2%` (`B=1000`) | `0.8551` | **`0.8551` (`0.86`)** | **FAIL** | **`FAIL_CLOSED`** |

---

## 2. Part-by-Part Final Dispositions

1. **Part A — Data Integrity Audit (`I047` / `E050`, [`AUDIT.md`](file:///D:/quant/research_reframe/l7/ind1/AUDIT.md)): `PASS_GATE`.**
   - Confirmed delisting coverage (`4/4` external CB-issuer delistings + `200/200` circulating-sample endpoints present in minute archive; `P1-19` logged), fixed four `at_limit` defects, extracted canonical `EXEC_v2` to [`common/exec_v2.py`](file:///D:/quant/research_reframe/common/exec_v2.py), and published the `E045`/`E046` re-baseline note (`< 2 RMB` & `D1` universe filters queued separately under `I057`).
2. **Part B — CB-Implied Volatility (`I048` / `E055`, [`REPORT_B.md`](file:///D:/quant/research_reframe/l7/ind1/results/ind1_b/REPORT_B.md), [`PREREG_B.md`](file:///D:/quant/research_reframe/l7/ind1/PREREG_B.md) `sha256: a900a08913c340938ac27852ac463d1da7ec4ff3dfe4e5f291513bec57ee5b67`): `FAIL_CLOSED`.**
   - Executed on cloud CPU (`2020–2024`, `192,354 / 505,025` eligible CB-days, `r = 5%` non-solve rate `1.85%`, prospectus coupons and Eastmoney `PUREBONDVALUE` loaded).
   - **B-a (Alpha):** `2022–2024` orthogonal RankIC vs `hold_resid5` (net of `-RV20`, `abn_prem`, `L1_expanding_M`) is `+0.01213` (`HAC t = +1.377`, raw `p = 0.1685`, Holm `p_adj = 0.3371`, 7-spec RW `p = 0.5273`; `2020–2021` no-L1 `+0.00109, t = +0.138`; shuffle control `+0.00118, t = +0.392`). None of the 7 declared specs (`{4%, 5%, 6%, Eastmoney}`, standalone, `Δ5d`, `abn_prem`) survives Romano–Wolf (`min rw_p = 0.4743`).
   - **B-c (Crash Filter):** Excluding the top-20% `sigma_imp_neut` names on the `EXEC_v2` `M = 20, h = 5` CB-issuer sleeve hurts returns and Calmar across every execution and period lens (`Full ΔLogG = -1.47 pp, ΔCalmar = -0.011`, perm pct `17.2%`; `ex-2024-09..11 ΔLogG = -1.29 pp, ΔCalmar = -0.005`, perm pct `45.2%`; `ex-BSE ΔLogG = -1.47 pp, ΔCalmar = -0.011`, perm pct `15.8%`; `VWAP5` and `NearLimit50` match).
   - Architect review accepted `FAIL_CLOSED`; no extension budget or re-spec.
3. **Part C — Theme Contagion (`I049` / `E052`, [`REPORT_C.md`](file:///D:/quant/research_reframe/l7/ind1/REPORT_C.md)): `FAIL_CLOSED`.**
   - Fails discovery (`t = +2.08`, Holm `p_adj = 0.1128`, RW `p = 0.1528`), fails replication (`t = +1.49`, RW `p = 0.4256`), zero orthogonal IC vs `L1` (`-0.0007, t = -0.15`), and negative net economic returns across every spec (`EXEC_v2` `-4.5%` to `-14.5%`). Closed for the SW-L2 definition; no extension budget.
4. **Part D — CB → Stock Residual Lead (`I050` / `E051`, [`REPORT_D.md`](file:///D:/quant/research_reframe/l7/ind1/REPORT_D.md)): `PASS` (statistical) / `FEATURE_ONLY` via `I063`.**
   - Only primary in the IND1 `m = 4` Holm family to pass (`t = +4.03`, raw `p = 5.66e-5`, **Holm `p_adj = 0.000226`**); `PASS_CANDIDATE` is hereby promoted to **`PASS` (statistical)**.
   - Economic disposition remains **`FEATURE_ONLY`**: ~75% of the open-to-close spread decays by `09:31–09:35 VWAP5`, and standalone / equal-weight sleeves lose to turnover. Queued under **`I063`** (`cb_resid_lead` rank + `is_cb_issuer` indicator) as one candidate feature for a future pre-registered L1 feature-set amendment decided at the `2025` one-shot test.

---

**IND1 is formally closed.**
