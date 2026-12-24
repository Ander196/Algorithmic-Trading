# Alpha EODHD backfill planning audit

## Purpose

This read-only job identifies the exact candidate S&P 500 trading sessions
missing from Supabase for the ticker list exported by Alpha evaluation. It
separates missing sessions inside EODHD's configured free one-year history
window from older missing sessions that require a historical subscription.

The job is a planning tool only:
- reads the local Alpha missing-ticker CSV;
- reads existing `stock_prices` ticker/date keys from Supabase;
- uses dates already stored for SPY as the reference trading calendar;
- applies point-in-time S&P 500 membership windows and curated last-trade-date
  boundaries;
- writes CSV reports locally;
- makes no EODHD requests and performs no Supabase writes.

It does not repair prices or decide whether a ticker's historical identity is
safe to backfill.

## Inputs

Default input:

```text
reports/alpha_missing_tickers.csv
```

The file must contain a `ticker` column. It is the failure list from the
Alpha evaluation, not the complete historical universe. The tool also reads
`data/sp500_membership.csv` and applies `get_sp500_price_periods()`.

The Alpha-only data-quality quarantine (currently CPWR, EP, GR and PARA) is
reported as `excluded_alpha_data_quality` and is not included in backfill
counts. This does not modify the operational exclusion blocklist.

## Run

From the repository root with the virtual environment active and
`.env.secrets` containing the Supabase credentials:

```powershell
python -m jobs.audit_alpha_eodhd_backfill_plan
```

Optional examples:

```powershell
python -m jobs.audit_alpha_eodhd_backfill_plan --max-tickers 25
python -m jobs.audit_alpha_eodhd_backfill_plan --as-of-date 2026-12-24
python -m jobs.audit_alpha_eodhd_backfill_plan --write-missing-sessions
python -m jobs.audit_alpha_eodhd_backfill_plan --calls-per-day 20
```

The default free-history window is the calendar year immediately preceding the
audit date, inclusive of the start date. The daily API call limit defaults to
20. Both assumptions are explicit CLI/configuration values and must be checked
against the user's active EODHD plan before running a downloader.

## How expected sessions are estimated

For every non-quarantined ticker, the job:
1. loads all point-in-time S&P 500 membership intervals;
2. clips each interval to the audit date and any curated original-security
   last-trade date;
3. selects SPY dates in those intervals;
4. compares those expected dates with the ticker's dates already present in
   `stock_prices`;
5. splits the missing dates at the free-window boundary.

SPY is a practical stored market-calendar proxy, not proof that every
constituent traded on every SPY session. Ticker-specific halts, suspensions,
corporate-action transitions, and earlier final trading dates can make the
proxy overstate required sessions when they are not represented in curated
metadata. Review `calendar_warning` and the ticker's issuer/security history
before downloading or inserting any candidate rows. The audit also reports the
first/last SPY calendar dates available in Supabase; it cannot detect dates
missing from SPY's own stored history.

The plan counts a session as stored if a row exists for the ticker/date. It
does not validate price quality or detect invalid rows. The separate Alpha
price-quality audit remains responsible for that work.

## Existing-history inventory and preservation

The job also inventories every stored date for each input ticker from
`2000-01-01` through the audit date, including Alpha-quarantined tickers and
tickers without a matching S&P 500 membership interval. This is intentionally
separate from the missing-session calculation.

The per-ticker plan includes:
- `total_stored_dates`, `first_stored_date`, and `last_stored_date`;
- stored dates inside and outside the curated membership/last-trade windows;
- first/last dates for each group;
- dates inside membership that do not appear in the stored SPY calendar proxy.

A stored date outside membership is not automatically considered corrupt: it
may be legitimate trading history before index entry or after index removal.
It is reported for review and is never deleted or substituted for an expected
in-window date. Dates inside membership but absent from the SPY calendar are
also reported separately instead of being silently treated as expected or
missing.

The missing-session list is based on exact `(ticker, price_date)` keys that
are absent from Supabase on SPY reference sessions inside the curated price
membership windows. The audit is read-only. It does not update, delete, or
insert price rows.

Any future repair must re-query Supabase immediately before insertion and
insert only keys that are still absent. Existing rows must never be updated
with EODHD data or overwritten by Yahoo/EODHD backfill. Price-basis and
issuer/security identity checks remain separate prerequisites.

## Free-plan request estimate

The estimate is one EODHD EOD request per ticker with at least one missing
session in the free one-year window. A single from/to request can cover
multiple missing ranges for one ticker; the eventual downloader must filter
the response to approved membership windows and insert only missing dates.

The estimated number of calendar days at the configured daily limit is
`ceil(requests / calls_per_day)`. It is a lower-bound scheduling estimate:
it does not include retries, failed requests, symbol-resolution checks,
provider throttling, or plan-specific extra limits.

A ticker with only missing sessions older than the free window is marked
`paid_history_required`; the free plan cannot be considered sufficient for
those dates even when that ticker also has some already stored observations.

## Outputs

Written under `reports/alpha_eodhd_backfill_plan/`:

- `alpha_eodhd_backfill_plan.csv`: one row per input ticker, expected/stored/
  missing sessions, complete stored-history counts inside/outside membership,
  date boundaries, status, and calendar warnings.
- `alpha_eodhd_missing_ranges.csv`: compressed consecutive missing date
  ranges by ticker, membership interval, and free/older classification.
- `alpha_eodhd_backfill_summary.csv`: overall counts, estimated API requests,
  minimum days at the configured daily quota, SPY calendar coverage, status
  counts, and totals for the existing-history inventory.
- `alpha_eodhd_existing_history_inventory.csv`: compact per-ticker inventory
  of all stored dates, split inside/outside membership and first/last dates.
- `alpha_eodhd_missing_sessions.csv`: optional one-row-per-missing-session
  detail, generated with `--write-missing-sessions`.

Statuses:

- `excluded_alpha_data_quality`: ticker is in the Alpha-only data-quality
  quarantine; no recovery is planned.
- `not_in_sp500_membership`: no point-in-time membership interval exists.
- `no_reference_calendar_sessions`: no SPY session intersects its membership.
- `complete_against_spy_calendar`: every reference session already has a row.
- `free_plan_candidate`: all missing reference sessions are inside the free
  one-year window.
- `mixed_free_and_paid_history`: missing sessions exist both inside and
  before the free window.
- `paid_history_required`: all missing sessions predate the free window.

## Safety and next step

The job never inserts, updates, or deletes database records. It never calls
EODHD, and it does not add a `data_source` column or otherwise change the
Supabase schema.

After reviewing the reports, the next separate step is to validate symbol
identity and price basis for the small set of tickers with genuine missing
sessions. A future downloader should be dry-run first and then insert only
missing ticker/date keys, preserving every existing Yahoo row. Do not mix
EODHD-adjusted fields with Yahoo-adjusted OHLC until an overlap-based price
basis and corporate-action validation has passed.
