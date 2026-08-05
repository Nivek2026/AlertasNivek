"""
Pivot 5m + EMA Cross + Divergencia RSI 1H (Structural)
--------------------------------------------------------
Puerto a Python/Streamlit del indicador Pine Script v6 original.

IMPORTANTE — Limitaciones honestas de esta migración:
  * Pine Script corre en tiempo real dentro de TradingView, con acceso a datos
    tick-a-tick y a la función request.security() para leer 1H sin repintado.
    Aquí usamos datos históricos descargados vía yfinance, así que:
      - Los pivotes de 5m sólo están disponibles para ~60 días atrás (límite
        de Yahoo Finance para ese intervalo).
      - La detección de divergencias 1H es una réplica fiel de la lógica de
        estado (anchor low/high, expiración por horas, etc.) pero se calcula
        sobre velas cerradas, no en cada tick.
      - No hay ejecución de órdenes: esto es un panel de señales, no un bot.
  * Esta app es una herramienta informativa/educativa. No constituye consejo
    financiero ni garantiza resultados de trading.

Estructura:
  1. Descarga de datos (5m y 1h) vía yfinance
  2. Recreación de la lógica de pivotes (equivalente a ta.pivothigh/pivotlow)
  3. Cruce de EMA
  4. Motor de divergencia RSI 1H estructural (traducción directa del Pine)
  5. Combinación de filtros (AND/OR) y generación de señales LONG/SHORT
  6. Dashboard Streamlit: métricas, gráfico y tabla de historial
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

# ────────────────────────────────────────────────────────────────
# Configuración de página
# ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Pivot 5m + Div RSI 1H",
    page_icon="📈",
    layout="wide",
)

# ────────────────────────────────────────────────────────────────
# Funciones de indicadores
# ────────────────────────────────────────────────────────────────


def compute_rsi(close: pd.Series, length: int = 14) -> pd.Series:
    """RSI clásico (Wilder), equivalente a ta.rsi() de Pine."""
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / length, min_periods=length, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / length, min_periods=length, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return rsi.fillna(50)


def pivot_high(high: pd.Series, left: int, right: int) -> pd.Series:
    """Equivalente a ta.pivothigh(high, left, right): el valor sólo se
    confirma 'right' barras después de formarse (igual que en Pine)."""
    out = pd.Series(np.nan, index=high.index)
    vals = high.values
    n = len(vals)
    for i in range(left, n - right):
        window = vals[i - left : i + right + 1]
        center = vals[i]
        if center == window.max() and np.sum(window == center) == 1:
            out.iloc[i + right] = center  # se confirma 'right' barras después
    return out


def pivot_low(low: pd.Series, left: int, right: int) -> pd.Series:
    """Equivalente a ta.pivotlow(low, left, right)."""
    out = pd.Series(np.nan, index=low.index)
    vals = low.values
    n = len(vals)
    for i in range(left, n - right):
        window = vals[i - left : i + right + 1]
        center = vals[i]
        if center == window.min() and np.sum(window == center) == 1:
            out.iloc[i + right] = center
    return out


def eval_divergence_1h(df1h: pd.DataFrame, rsi_len: int, os_lvl: float,
                        ob_lvl: float, max_dist_bars: int):
    """Traducción directa de f_eval_1h() del Pine Script.

    Mantiene un 'punto ancla' (mínimo con RSI<=os_lvl, o máximo con
    RSI>=ob_lvl) y evalúa divergencia estructural contra ese ancla mientras
    no expire (max_dist_bars horas en TF 1H).
    """
    rsi = compute_rsi(df1h["Close"], rsi_len)

    bull_div = np.zeros(len(df1h), dtype=bool)
    bear_div = np.zeros(len(df1h), dtype=bool)
    bull_t2 = [pd.NaT] * len(df1h)
    bear_t2 = [pd.NaT] * len(df1h)

    anchor_low_price = np.nan
    anchor_low_rsi = np.nan
    anchor_low_time = None

    anchor_high_price = np.nan
    anchor_high_rsi = np.nan
    anchor_high_time = None

    times = df1h.index
    lows = df1h["Low"].values
    highs = df1h["High"].values
    max_delta = pd.Timedelta(hours=max_dist_bars)

    for i in range(len(df1h)):
        t = times[i]
        low, high, r = lows[i], highs[i], rsi.iloc[i]

        # ── Punto A alcista (ancla en sobreventa) ──
        if r <= os_lvl:
            if np.isnan(anchor_low_price) or low < anchor_low_price:
                anchor_low_price, anchor_low_rsi, anchor_low_time = low, r, t

        # ── Evaluación Punto B alcista ──
        if (anchor_low_time is not None and t > anchor_low_time
                and (t - anchor_low_time) <= max_delta):
            if low <= anchor_low_price * 1.002 and r > anchor_low_rsi:
                bull_div[i] = True
                bull_t2[i] = t

        if anchor_low_time is not None and (t - anchor_low_time) > max_delta:
            anchor_low_price = np.nan

        # ── Punto A bajista (ancla en sobrecompra) ──
        if r >= ob_lvl:
            if np.isnan(anchor_high_price) or high > anchor_high_price:
                anchor_high_price, anchor_high_rsi, anchor_high_time = high, r, t

        # ── Evaluación Punto B bajista ──
        if (anchor_high_time is not None and t > anchor_high_time
                and (t - anchor_high_time) <= max_delta):
            if high >= anchor_high_price * 0.998 and r < anchor_high_rsi:
                bear_div[i] = True
                bear_t2[i] = t

        if anchor_high_time is not None and (t - anchor_high_time) > max_delta:
            anchor_high_price = np.nan

    result = pd.DataFrame(
        {
            "rsi1h": rsi.values,
            "bullDiv1h_raw": bull_div,
            "bearDiv1h_raw": bear_div,
        },
        index=df1h.index,
    )
    return result


@st.cache_data(ttl=300, show_spinner=False)
def download_data(symbol: str, interval: str, period: str) -> pd.DataFrame:
    df = yf.download(symbol, interval=interval, period=period, progress=False)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    df = df.dropna()
    return df


def build_signals(symbol: str, ema_len: int, fb_l: int, fb_r: int, expiry: int,
                   rsi_len: int, os_lvl: float, ob_lvl: float, max_dist: int,
                   use_div: bool, use_ob: bool, mode_and: bool,
                   period_5m: str, period_1h: str):
    df5 = download_data(symbol, "5m", period_5m)
    df1h = download_data(symbol, "60m", period_1h)

    if df5.empty or df1h.empty:
        return None, None, "No se pudieron descargar datos para este símbolo/intervalo."

    # ── EMA ──
    df5 = df5.copy()
    df5["ema"] = df5["Close"].ewm(span=ema_len, adjust=False).mean()

    # ── Pivotes 5m (equivalente a la lógica fbPH/fbPL del Pine) ──
    df5["pivot_high"] = pivot_high(df5["High"], fb_l, fb_r)
    df5["pivot_low"] = pivot_low(df5["Low"], fb_l, fb_r)

    # ── Armado de señales (lastPH/lastPL + expiry) ──
    armed_short = False
    armed_long = False
    last_ph = np.nan
    last_ph_idx = None
    last_pl = np.nan
    last_pl_idx = None

    n = len(df5)
    armed_short_arr = np.zeros(n, dtype=bool)
    armed_long_arr = np.zeros(n, dtype=bool)

    close = df5["Close"].values
    high = df5["High"].values
    low = df5["Low"].values
    ph = df5["pivot_high"].values
    pl = df5["pivot_low"].values

    for i in range(n):
        if not np.isnan(ph[i]):
            last_ph, last_ph_idx, armed_short = ph[i], i, True
        if not np.isnan(pl[i]):
            last_pl, last_pl_idx, armed_long = pl[i], i, True

        if armed_short and last_ph_idx is not None:
            if (i - last_ph_idx > expiry) or (high[i] > last_ph):
                armed_short = False
        if armed_long and last_pl_idx is not None:
            if (i - last_pl_idx > expiry) or (low[i] < last_pl):
                armed_long = False

        armed_short_arr[i] = armed_short
        armed_long_arr[i] = armed_long

    df5["armed_short"] = armed_short_arr
    df5["armed_long"] = armed_long_arr

    # ── Cruce de EMA ──
    ema = df5["ema"].values
    op = df5["Open"].values
    cross_up = (low < ema) | (op < ema)
    cross_up &= close > ema
    cross_down = (high > ema) | (op > ema)
    cross_down &= close < ema
    df5["cross_up"] = cross_up
    df5["cross_down"] = cross_down

    # ── Divergencia + OB/OS en 1H ──
    div1h = eval_divergence_1h(df1h, rsi_len, os_lvl, ob_lvl, max_dist)

    # Mapear 1H -> 5m con "as of" (último valor 1H cerrado disponible),
    # equivalente al comportamiento sin repintado de request.security.
    div1h_reset = div1h.reset_index().rename(columns={"index": "time", "Datetime": "time"})
    time_col = div1h_reset.columns[0]
    div1h_reset = div1h_reset.rename(columns={time_col: "time"})

    df5_time = df5.index.to_series().rename("time")
    merged = pd.merge_asof(
        df5_time.reset_index(drop=True).to_frame(),
        div1h_reset.sort_values("time"),
        on="time",
        direction="backward",
    )
    merged.index = df5.index
    df5["rsi1h"] = merged["rsi1h"].values
    bull_raw = merged["bullDiv1h_raw"].fillna(False).values.astype(bool)
    bear_raw = merged["bearDiv1h_raw"].fillna(False).values.astype(bool)

    # activeBullDiv1H / activeBearDiv1H: se mantiene "activa" 2 horas tras la
    # última divergencia confirmada en 1H (igual que en el Pine original).
    last_bull_time = None
    last_bear_time = None
    active_bull = np.zeros(n, dtype=bool)
    active_bear = np.zeros(n, dtype=bool)
    times5 = df5.index

    for i in range(n):
        if bull_raw[i]:
            last_bull_time = times5[i]
        if bear_raw[i]:
            last_bear_time = times5[i]
        active_bull[i] = bull_raw[i] or (
            last_bull_time is not None and (times5[i] - last_bull_time) <= pd.Timedelta(hours=2)
        )
        active_bear[i] = bear_raw[i] or (
            last_bear_time is not None and (times5[i] - last_bear_time) <= pd.Timedelta(hours=2)
        )

    df5["bull_div_active"] = active_bull
    df5["bear_div_active"] = active_bear

    os_ok = use_ob & (df5["rsi1h"] <= os_lvl)
    ob_ok = use_ob & (df5["rsi1h"] >= ob_lvl)

    if mode_and:
        long_filter = (~use_div | df5["bull_div_active"]) & (~use_ob | os_ok)
        short_filter = (~use_div | df5["bear_div_active"]) & (~use_ob | ob_ok)
    else:
        no_filters = (not use_div) and (not use_ob)
        long_filter = df5["bull_div_active"] | os_ok | no_filters
        short_filter = df5["bear_div_active"] | ob_ok | no_filters

    long_raw = df5["armed_long"] & df5["cross_up"]
    short_raw = df5["armed_short"] & df5["cross_down"]

    df5["long_signal"] = long_raw & long_filter
    df5["short_signal"] = short_raw & short_filter

    return df5, div1h, None


# ────────────────────────────────────────────────────────────────
# Sidebar — parámetros (equivalentes a los inputs del Pine Script)
# ────────────────────────────────────────────────────────────────
st.sidebar.header("⚙️ Parámetros")

symbol = st.sidebar.text_input("Símbolo (formato Yahoo Finance)", value="BTC-USD",
                                help="Ej: BTC-USD, ETH-USD, AAPL, EURUSD=X")

st.sidebar.subheader("Pivotes / EMA (5m)")
ema_len = st.sidebar.number_input("EMA", min_value=1, value=12)
fb_l = st.sidebar.number_input("Respaldo: barras izq", min_value=1, value=3)
fb_r = st.sidebar.number_input("Respaldo: barras der", min_value=1, value=3)
expiry = st.sidebar.number_input("Validez máxima del pivote (velas)", min_value=1, value=100)

st.sidebar.subheader("Filtro RSI / Divergencias 1H")
rsi_len = st.sidebar.number_input("Longitud RSI", min_value=2, value=14)
os_lvl = st.sidebar.slider("Sobreventa (Umbral 1H)", 0.0, 50.0, 30.0)
ob_lvl = st.sidebar.slider("Sobrecompra (Umbral 1H)", 50.0, 100.0, 70.0)
max_dist = st.sidebar.number_input("Distancia máxima entre picos (horas)", min_value=2, value=48)

st.sidebar.subheader("Condiciones exigidas")
use_div = st.sidebar.checkbox("Usar divergencia 1H", value=True)
use_ob = st.sidebar.checkbox("Usar sobrecompra/sobreventa 1H", value=True)
mode = st.sidebar.radio("Combinación de filtros", ["Cualquiera (OR)", "Todas (AND)"])

st.sidebar.subheader("Rango de datos")
period_5m = st.sidebar.selectbox("Histórico 5m (límite Yahoo: 60d)", ["5d", "15d", "30d", "60d"], index=2)
period_1h = st.sidebar.selectbox("Histórico 1h", ["30d", "60d", "180d", "365d"], index=2)

run = st.sidebar.button("🔄 Actualizar datos", use_container_width=True)

# ────────────────────────────────────────────────────────────────
# Encabezado
# ────────────────────────────────────────────────────────────────
st.title("📈 Pivot 5m + EMA Cross + Divergencia RSI 1H")
st.caption(
    "Panel de señales basado en la migración del indicador Pine Script v6 "
    "'Pivot 5m Exacto (pupupu) + Div 1H Structural'. Uso informativo/educativo, "
    "no es asesoría financiera."
)

# ────────────────────────────────────────────────────────────────
# Cálculo
# ────────────────────────────────────────────────────────────────
with st.spinner("Descargando datos y calculando señales..."):
    df5, div1h, error = build_signals(
        symbol=symbol, ema_len=ema_len, fb_l=fb_l, fb_r=fb_r, expiry=expiry,
        rsi_len=rsi_len, os_lvl=os_lvl, ob_lvl=ob_lvl, max_dist=max_dist,
        use_div=use_div, use_ob=use_ob, mode_and=(mode == "Todas (AND)"),
        period_5m=period_5m, period_1h=period_1h,
    )

if error:
    st.error(error)
    st.stop()

# ────────────────────────────────────────────────────────────────
# Métricas
# ────────────────────────────────────────────────────────────────
last_row = df5.iloc[-1]
signals = df5[df5["long_signal"] | df5["short_signal"]].copy()
signals["type"] = np.where(signals["long_signal"], "LONG", "SHORT")

col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("Último precio", f"{last_row['Close']:.4f}")
col2.metric("EMA actual", f"{last_row['ema']:.4f}")
col3.metric("RSI 1H", f"{last_row['rsi1h']:.1f}" if not np.isnan(last_row['rsi1h']) else "—")
col4.metric("Estado", "Armado LONG" if last_row["armed_long"] else (
    "Armado SHORT" if last_row["armed_short"] else "Sin armar"))
last_signal_txt = "—"
if not signals.empty:
    last_sig = signals.iloc[-1]
    last_signal_txt = f"{last_sig['type']} @ {last_sig.name.strftime('%Y-%m-%d %H:%M')}"
col5.metric("Última señal", last_signal_txt)

# ────────────────────────────────────────────────────────────────
# Gráfico
# ────────────────────────────────────────────────────────────────
st.subheader("Gráfico de precio, EMA y señales (5m)")

fig = go.Figure()
fig.add_trace(go.Candlestick(
    x=df5.index, open=df5["Open"], high=df5["High"], low=df5["Low"], close=df5["Close"],
    name="Precio",
))
fig.add_trace(go.Scatter(x=df5.index, y=df5["ema"], name=f"EMA {ema_len}",
                          line=dict(color="orange", width=2)))

longs = df5[df5["long_signal"]]
shorts = df5[df5["short_signal"]]
fig.add_trace(go.Scatter(x=longs.index, y=longs["Low"] * 0.999, mode="markers",
                          name="LONG", marker=dict(symbol="triangle-up", size=12, color="teal")))
fig.add_trace(go.Scatter(x=shorts.index, y=shorts["High"] * 1.001, mode="markers",
                          name="SHORT", marker=dict(symbol="triangle-down", size=12, color="red")))

fig.update_layout(height=550, xaxis_rangeslider_visible=False,
                   margin=dict(l=10, r=10, t=30, b=10))
st.plotly_chart(fig, use_container_width=True)

# ────────────────────────────────────────────────────────────────
# Tabla / historial de señales
# ────────────────────────────────────────────────────────────────
st.subheader("Historial de señales")

if signals.empty:
    st.info("No se generaron señales LONG/SHORT en el rango de datos seleccionado.")
else:
    hist = signals[["type", "Close", "rsi1h", "bull_div_active", "bear_div_active"]].copy()
    hist = hist.rename(columns={
        "Close": "Precio",
        "rsi1h": "RSI 1H",
        "bull_div_active": "Div. alcista activa",
        "bear_div_active": "Div. bajista activa",
    })
    hist.index.name = "Fecha/Hora"
    hist = hist.sort_index(ascending=False)
    st.dataframe(hist, use_container_width=True)

    csv = hist.to_csv().encode("utf-8")
    st.download_button("⬇️ Descargar historial (CSV)", csv, "senales.csv", "text/csv")

with st.expander("Ver datos crudos 5m (debug)"):
    st.dataframe(df5.tail(200), use_container_width=True)

st.caption(
    "⚠️ Los datos provienen de Yahoo Finance vía yfinance y pueden tener retraso, "
    "huecos o límites de historial. Verifica siempre contra tu fuente de datos "
    "de referencia antes de operar."
)
