# Historical missing-session impact audit

## Decision

Accept the 24 historical missing price rows for PCG and DD as documented data
quality exceptions. Do not backfill them, overwrite existing rows, or change
Supabase. Their absence is not a reason to block continued development.

This acceptance is conditional on the Alpha session-calendar correction in PR
#45 being merged and its regression test passing.

## Scope and inventory

The read-only Alpha history audit dated 2026-12-24 found:

- 52,768 expected SPY-calendar sessions across the 13 audited tickers;
- 52,744 stored ticker/session rows;
- 24 missing rows (18 PCG, 6 DD), all before the free one-year data window;
- 99.9545% aggregate row coverage.

The expected-session count uses stored SPY dates as a market-calendar proxy.
It is not proof that every constituent traded on every SPY session. The 24
candidate dates were checked with Yahoo read-only queries and bars were
returned, but no provider backfill was performed because price-basis and
corporate-action equivalence were not fully established.

## Code-path findings

### Alpha dataset

Before PR #45, `AlphaDatasetBuilder` calculated ticker features and
five-session forward labels directly on each ticker's available rows. A
missing ticker bar could therefore cause `shift` and `pct_change` to count
available observations rather than actual market sessions.

PR #45 changes the ticker frame to the benchmark's SPY session calendar within
the ticker's observed date range. Missing ticker bars remain NaN; return
calculations explicitly disable implicit filling. Rolling features and labels
that depend on a missing bar are consequently excluded by the existing
completeness filter rather than being silently bridged. A regression test
checks that the five-session return endpoint remains anchored to the fifth
market session after a missing ticker bar.

### Layer 1 market HMM

The daily market-regime classifier is warmed up using the market benchmark
history (SPY by default), not constituent-specific PCG or DD history. These
24 constituent gaps therefore do not directly enter Layer 1's feature
matrix. The HMM's rolling features are calculated on the supplied SPY bars.
A separate missing-SPY-calendar audit is outside the scope of this incident.

### Layer 2 stock risk / beta

Layer 2 joins each stock history to market history on exact dates and computes
returns from the joined sequence. A missing stock date in a recent risk window
could reduce the number of paired observations and make consecutive joined
observations span more than one market session. The live daily allocation job
uses a bounded recent history (160 stock bars by default); the 24 known PCG/DD
gaps are from 2000–2010 and are outside that live window. They do not affect
the currently operating daily allocation path. This path should receive a
separate hardening/test if the project later uses Layer 2 on long historical
series or if recent missing sessions appear.

### Walk-forward evaluation

The walk-forward protocol purges training rows whose forward label endpoint
reaches the OOS boundary. PR #45 makes the Alpha label endpoint use the market
session calendar, so the five-session horizon is not compressed around a
missing constituent bar. The existing purging logic remains unchanged.

## Acceptance criteria

- Preserve all existing Supabase rows; no insert/update/delete for this issue.
- Keep the 24 missing keys visible in data-quality reporting.
- Merge PR #45 only after CI passes.
- Re-run the Alpha dataset tests and full test suite after merge.
- Keep the Layer 2 historical-gap hardening as a separate follow-up, not a
  blocker for accepting these 24 old missing bars or for the current daily
  allocation job.

## Next project phase

After PR #45 is merged and tests pass, proceed to the next Alpha research
milestone: a reproducible full-universe walk-forward evaluation with persisted
OOS predictions, baseline comparisons, outlier sensitivity, and documented
coverage. Do not interpret aggregate price-row coverage as a model-accuracy
estimate; judge model quality using out-of-sample metrics and realistic
portfolio backtesting.
