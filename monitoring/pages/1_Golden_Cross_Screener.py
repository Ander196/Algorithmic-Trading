"""Golden Cross daily screener and chart dashboard."""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from data.indicators import calculateGoldenCross
from jobs.common import fetch_price_history, get_supabase_client

TABLE_NAME = "golden_cross_signals"


@st.cache_data(ttl=900)
def load_recent_signals() -> pd.DataFrame:
    client = get_supabase_client()
    response = (
        client.table(TABLE_NAME)
        .select("*")
        .eq("is_recent", True)
        .order("cross_date", desc=True)
        .limit(1000)
        .execute()
    )
    return pd.DataFrame(response.data or [])


@st.cache_data(ttl=900)
def load_ticker_history(ticker: str) -> pd.DataFrame:
    return fetch_price_history(get_supabase_client(), ticker, limit=500)


def render_signal_table(frame: pd.DataFrame) -> None:
    columns = [
        "ticker", "cross_date", "sessions_since_cross", "close",
        "sma50", "sma200", "spread_pct", "distance_from_sma200_pct",
        "return_52w_pct", "volume_ratio_20",
    ]
    available = [column for column in columns if column in frame.columns]
    display = frame[available].copy()
    display = display.rename(columns={
        "ticker": "Ticker",
        "cross_date": "Fecha cruce",
        "sessions_since_cross": "Sesiones desde cruce",
        "close": "Precio",
        "sma50": "SMA 50",
        "sma200": "SMA 200",
        "spread_pct": "Spread SMA (%)",
        "distance_from_sma200_pct": "Distancia a SMA200 (%)",
        "return_52w_pct": "Rentabilidad 52W (%)",
        "volume_ratio_20": "Volumen / media 20",
    })
    st.dataframe(display, use_container_width=True, hide_index=True)


def build_price_chart(history: pd.DataFrame, event_dates: list[str]) -> go.Figure:
    frame = calculateGoldenCross(history.sort_values("price_date").reset_index(drop=True))
    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True,
        vertical_spacing=0.04, row_heights=[0.72, 0.28],
        subplot_titles=("Precio y medias móviles simples", "Volumen"),
    )
    dates = pd.to_datetime(frame["price_date"])
    fig.add_trace(go.Candlestick(
        x=dates, open=frame["open"], high=frame["high"],
        low=frame["low"], close=frame["close"], name="Precio",
    ), row=1, col=1)
    fig.add_trace(go.Scatter(
        x=dates, y=frame["sma50"], mode="lines", name="SMA 50",
        line={"width": 1.8},
    ), row=1, col=1)
    fig.add_trace(go.Scatter(
        x=dates, y=frame["sma200"], mode="lines", name="SMA 200",
        line={"width": 1.8},
    ), row=1, col=1)
    if "volume" in frame.columns:
        fig.add_trace(go.Bar(
            x=dates, y=frame["volume"], name="Volumen", opacity=0.55,
        ), row=2, col=1)

    # Use layout shapes rather than add_vline: Plotly's add_vline may
    # perform arithmetic on pandas Timestamp values when annotating a
    # datetime axis, which is unsupported by newer pandas versions.
    for event_date in sorted(set(event_dates)):
        fig.add_shape(
            type="line",
            x0=event_date,
            x1=event_date,
            y0=0,
            y1=1,
            xref="x",
            yref="y domain",
            line={"dash": "dash", "width": 1},
        )
        fig.add_annotation(
            x=event_date,
            y=1,
            xref="x",
            yref="y domain",
            text=f"Golden Cross {event_date}",
            showarrow=False,
            yshift=10,
            textangle=0,
        )
    fig.update_layout(
        template="plotly_dark", height=650,
        xaxis_rangeslider_visible=False,
        legend={"orientation": "h", "y": 1.02, "x": 1, "xanchor": "right"},
        margin={"l": 35, "r": 25, "t": 70, "b": 35},
    )
    fig.update_yaxes(title_text="Precio", row=1, col=1)
    fig.update_yaxes(title_text="Acciones", row=2, col=1)
    return fig


def main() -> None:
    st.title("Golden Cross Screener")
    st.caption(
        "Cruce alcista de SMA 50 y SMA 200 calculadas sobre sesiones diarias. "
        "Ventana reciente: últimas cinco sesiones bursátiles."
    )
    try:
        signals = load_recent_signals()
    except Exception as exc:
        st.error(
            "No se pudo leer golden_cross_signals. Comprueba que la migración "
            f"SQL se haya aplicado y que Supabase esté configurado. Detalle: {exc}"
        )
        return

    if signals.empty:
        st.info("No hay Golden Cross en las últimas cinco sesiones.")
        return

    signals["is_active"] = signals["is_active"].fillna(False).astype(bool)
    recent = signals.sort_values(["cross_date", "ticker"], ascending=[False, True])
    active = recent.loc[recent["is_active"]].copy()

    first, second, third = st.columns(3)
    first.metric("Cruces recientes", int(recent["ticker"].nunique()))
    second.metric("Cruces recientes vigentes", int(active["ticker"].nunique()))
    third.metric("Eventos recientes", len(recent))

    recent_tab, active_tab = st.tabs([
        "Todos los cruces recientes",
        "Cruces recientes aún vigentes",
    ])
    with recent_tab:
        st.subheader("Todos los cruces de las últimas cinco sesiones")
        st.caption(
            "Incluye cruces aunque la SMA 50 haya vuelto a situarse por debajo "
            "de la SMA 200."
        )
        render_signal_table(recent)
    with active_tab:
        st.subheader("Cruces recientes que siguen activos")
        st.caption("La SMA 50 continúa por encima de la SMA 200 en la última sesión.")
        if active.empty:
            st.info("No hay cruces recientes que sigan vigentes.")
        else:
            render_signal_table(active)

    st.divider()
    st.subheader("Evolución del ticker")
    tickers = sorted(recent["ticker"].dropna().unique().tolist())
    selected = st.selectbox("Selecciona una acción", tickers)
    ticker_events = recent.loc[recent["ticker"] == selected]
    event_dates = ticker_events["cross_date"].astype(str).tolist()

    selected_row = ticker_events.sort_values("cross_date").iloc[-1]
    metric_cols = st.columns(5)
    metric_cols[0].metric("Último precio", f"${selected_row['close']:.2f}" if pd.notna(selected_row.get("close")) else "N/D")
    metric_cols[1].metric("SMA 50", f"${selected_row['sma50']:.2f}" if pd.notna(selected_row.get("sma50")) else "N/D")
    metric_cols[2].metric("SMA 200", f"${selected_row['sma200']:.2f}" if pd.notna(selected_row.get("sma200")) else "N/D")
    metric_cols[3].metric("Spread", f"{selected_row['spread_pct']:.2f}%" if pd.notna(selected_row.get("spread_pct")) else "N/D")
    metric_cols[4].metric("Sesiones desde cruce", int(selected_row["sessions_since_cross"]))

    try:
        history = load_ticker_history(selected)
        st.plotly_chart(
            build_price_chart(history, event_dates),
            use_container_width=True,
        )
    except Exception as exc:
        st.warning(f"No se pudo cargar el gráfico de {selected}: {exc}")

    st.caption(
        "Los eventos se generan con precios diarios guardados en stock_prices. "
        "Se requieren al menos 201 sesiones válidas para calcular y confirmar "
        "el cruce. Las medias existentes EMA 50/200 no se modifican."
    )


if __name__ == "__main__":
    main()
