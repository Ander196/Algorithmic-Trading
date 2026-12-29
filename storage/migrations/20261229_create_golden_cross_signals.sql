-- Golden Cross screener event store.
-- Apply this migration in Supabase before enabling the scheduled scanner.
create table if not exists public.golden_cross_signals (
    ticker varchar(10) not null references public.stocks(ticker) on delete cascade,
    cross_date date not null,
    scan_date date not null,
    sessions_since_cross integer not null check (sessions_since_cross between 0 and 4),
    close numeric(14, 4),
    sma50 numeric(14, 4),
    sma200 numeric(14, 4),
    spread_pct numeric(12, 6),
    distance_from_sma200_pct numeric(12, 6),
    return_52w_pct numeric(12, 6),
    volume bigint,
    volume_sma20 numeric(20, 2),
    volume_ratio_20 numeric(12, 6),
    is_recent boolean not null default true,
    is_active boolean not null default false,
    scanned_at timestamptz not null default now(),
    created_at timestamptz not null default now(),
    updated_at timestamptz not null default now(),
    constraint pk_golden_cross_signals primary key (ticker, cross_date)
);

create index if not exists idx_golden_cross_recent_scan
    on public.golden_cross_signals (is_recent, scan_date desc, cross_date desc);

create index if not exists idx_golden_cross_active
    on public.golden_cross_signals (is_active, cross_date desc)
    where is_recent = true;

comment on table public.golden_cross_signals is
    'Historical daily 50/200-session SMA Golden Cross events; recent status is refreshed by the daily scanner.';
comment on column public.golden_cross_signals.sessions_since_cross is
    'Trading sessions elapsed since the crossing bar; 0 means the latest session.';
