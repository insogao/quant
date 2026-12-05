# quant: A-share / convertible-bond research log

This is a research record: code, design docs, dual reviews, reports and experiment summaries. It exists for review and to keep track of dead ends ("踩坑").

**What is excluded:**
- market data (parquet);
- sealed holdout data;
- QMT adapters and configuration;
- model dumps and per-run artifacts.

## Where to start
- `ideas/ideas.csv`, `ideas/experiments.csv`: the master list of every idea (I###) and experiment (E###) with its verdict.
- `research_reframe/research_log/attempts.jsonl`: an append-only audit log of every fit and backtest.
- `research_reframe/common/`: the shared scaffold (loaders with date guards, ledger, statistics, reporting). Read its README first.
- `research_reframe/l7_design/`: design docs per round, their syntheses, and `reviews/` (independent Opus and Gemini reviews).
- `research_reframe/l7/<study>/REPORT*.md`: results per study (nsurf, cbx, lead, bdyn, o, mf, mft, conf, dr/DR1–DR11, nnopt, …).
- Earlier layers: `research_reframe/l4*`, `l5*`, `l6`, `reports/`. The CB line is in `cb_research/`.

## Protocol in brief
- Data at or after 2026-10-01 is sealed. The 2022–2024 validation years are "spent", so any result on them is candidate-only.
- Every result is reported in three lenses: full, ex-BSE, and ex-2024-09..11.
- Primary metrics are log-growth, max drawdown and Calmar, with 242-day annualisation.
- Analysis uses full parameter surfaces with family-wise correction (Holm, Romano–Wolf), not single hand-picked settings.
