# EXITLABEL Stage 0 pilot (L1_expanding_M, CPU) — descriptive

Folds 42 (2021-07..2024-12), top-N 20, trade-level approximation (bp per trade, net log).

| lens | dRankIC(A1-A0) mean / t | H1 A1E−A0E bp / t | H0-exit A0: E*−nostop bp / t | A1E−A0nostop bp / t | interaction bp / t |
|---|---|---|---|---|---|
| full | -0.0142 / -3.75 | -14.7 / -0.79 | +3.7 / +0.53 | -11.0 / -0.53 | -2.7 / -0.49 |
| ex_bse | -0.0147 / -3.92 | -17.9 / -1.05 | +5.7 / +0.74 | -12.1 / -0.64 | +2.0 / +0.41 |
| ex_ep | -0.0144 / -3.55 | -21.5 / -1.13 | +4.8 / +0.63 | -16.7 / -0.78 | -4.0 / -0.67 |

2×2 (full, 2022–2024), mean net log return per trade (bp):

| arm | E* | no-stop | norise3 | breakeven | structural |
|---|---|---|---|---|---|
| A0 | -12.3 | -16.0 | -4.2 | -13.4 | +4.6 |
| A1 | -27.0 | -28.0 | -15.9 | -25.6 | -7.6 |

IC vs y_real: A0 0.1190, A1 0.1049; IC vs y_base: A0 0.1117, A1 0.0947
MDE80 projected to 726d (from 2021H2): dIC 0.013061934135149937, H1 return 20.07467743517953 %/yr
**Stop rule:** {'dIC_mean': -0.01418679875453723, 'H0exit_mean': 0.00036954347981653845, 'STOP': False, 'rule': 'STOP iff tree dRankIC<=0 AND H0-exit negative (2022-2024 full)'}

## Architect decision (2026-12-07): STOP — GPU batch not launched

> The §4 stop rule was written as (ΔRankIC ≤ 0 AND H0-exit < 0). Read mechanically, it launches the batch, because H0-exit = +3.7 bp (t = 0.53, i.e. ≈ 0). The architect overrides it to STOP, for these reasons:
> - The pilot rejects the direction of H1-IC: ΔRankIC = −0.014, t between −3.55 and −3.92 in all three lenses. That is beyond the dIC MDE80 of 0.013.
> - The H1 return contrast is negative and underpowered: MDE ≈ 20%/yr.
> - A same-target NN reversing a significant tree result is implausible enough that 40–45 T4-h has low expected value.
>
> This is a resource-allocation override. It claims no result. The rule's AND was a design flaw: it should have been OR on "no improvement". I056 is closed as "exit-aware target harms ranking (tree pilot); GPU arm not run".

Descriptive lead (not a result, post-hoc on 2022–2024): on A0 the structural stop lens gives +4.6 bp/trade vs −16.0 no-stop and −12.3 ATR E*; norise3 −4.2. Carried to I061; any test must be pre-registered on 2011–2019 first.
