"""
Pivot 5m + EMA Cross + Divergencia RSI 1H (Structural) — Bitunix Perpetuos + Telegram
----------------------------------------------------------------------------------------
Puerto a Python/Streamlit del indicador Pine Script v6 original. Fuente de datos:
API pública de futuros perpetuos (USDT-M) de Bitunix (fapi.bitunix.com), no Yahoo
Finance — para que el análisis refleje el mismo mercado de perpetuos que usas en
TradingView contra Bitunix.

LIMITACIONES HONESTAS:
  * La API pública de Bitunix devuelve máximo 200 velas por request; para pedir
    más historial la app pagina hacia atrás automáticamente (varias llamadas).
    Pedir demasiadas velas para muchos símbolos a la vez puede tardar o toparse
    con el límite de 10 req/seg/IP de Bitunix — por eso el escaneo rápido usa
    rangos cortos por defecto, y el detalle permite pedir más para un símbolo.
  * Las alertas de Telegram sólo se disparan mientras la app se está
    re-ejecutando activamente (pestaña abierta / con tráfico reciente). No es
    un bot 24/7 en background.
  * Esta app es informativa/educativa. No es asesoría financiera ni ejecuta
    órdenes reales en tu cuenta de Bitunix.
"""

import time
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
from streamlit_autorefresh import st_autorefresh

# ────────────────────────────────────────────────────────────────
# Configuración de página
# ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Scanner Bitunix Perp — Pivot 5m + Div RSI 1H",
    page_icon="📈",
    layout="wide",
)

BITUNIX_KLINE_URL = "https://fapi.bitunix.com/api/v1/futures/market/kline"

# Lista por defecto de ~40 perpetuos USDT-M en formato Bitunix (BASEUSDT)
DEFAULT_SYMBOLS = [
    "BTCUSDT", "ETHUSDT", "BNBUSDT", "XRPUSDT", "ADAUSDT", "SOLUSDT",
    "DOGEUSDT", "TRXUSDT", "DOTUSDT", "MATICUSDT", "LTCUSDT", "SHIBUSDT",
    "AVAXUSDT", "LINKUSDT", "ATOMUSDT", "XLMUSDT", "ETCUSDT", "BCHUSDT",
    "FILUSDT", "HBARUSDT", "APTUSDT", "ARBUSDT", "VETUSDT", "NEARUSDT",
    "OPUSDT", "ICPUSDT", "ALGOUSDT", "GRTUSDT", "AAVEUSDT", "MKRUSDT",
    "SANDUSDT", "MANAUSDT", "EOSUSDT", "XTZUSDT", "THETAUSDT", "EGLDUSDT",
    "KAVAUSDT", "RUNEUSDT", "CRVUSDT", "SNXUSDT",
]

# ────────────────────────────────────────────────────────────────
# Cliente Bitunix (futuros perpetuos, endpoint público de klines)
# ────────────────────────────────────────────────────────────────


def to_bitunix_symbol(user_symbol: str) -> str:
    """Normaliza símbolos tipo 'BTC-USD', 'BTC/USDT', 'btcusdt' a 'BTCUSDT'."""
    s = user_symbol.upper().replace("/", "").replace("-", "").replace("_", "").replace(" ", "")
    if s.endswith("USDT"):
        return s
    if s.endswith("USD"):
        return s[:-3] + "USDT"
    return s + "USDT"


@st.cache_data(ttl=120, show_spinner=False)
def fetch_bitunix_klines(symbol: str, interval: str, total_bars: int,
                          kline_type: str = "LAST_PRICE") -> pd.DataFrame:
    """Descarga velas de futuros perpetuos de Bitunix, paginando hacia atrás
    si total_bars > 200 (límite máximo por request de la API)."""
    all_rows = []
    end_time = None
    remaining = total_bars
    safety_counter = 0

    while remaining > 0 and safety_counter < 30:
        safety_counter += 1
        limit = min(200, remaining)
        params = {"symbol": symbol, "interval": interval, "limit": limit, "type": kline_type}
        if end_time is not None:
            params["endTime"] = end_time
        try:
            resp = requests.get(BITUNIX_KLINE_URL, params=params, timeout=10)
            payload = resp.json()
        except Exception:
            break

        if payload.get("code") != 0:
            break
        rows = payload.get("data", [])
        if not rows:
            break

        all_rows = rows + all_rows
        earliest = min(int(row["time"]) for row in rows)
        end_time = earliest - 1
        remaining -= len(rows)
        if len(rows) < limit:
            break
        time.sleep(0.05)  # cortesía con el rate limit de 10 req/seg/IP

    if not all_rows:
        return pd.DataFrame()

    df = pd.DataFrame(all_rows)
    df = df.drop_duplicates(subset="time").sort_values("time")
    df["time"] = pd.to_datetime(df["time"].astype(np.int64), unit="ms", utc=True)
    df = df.set_index("time")
    for col in ["open", "high", "low", "close"]:
        df[col] = df[col].astype(float)
    df = df.rename(columns={"open": "Open", "high": "High", "low": "Low", "close": "Close"})
    return df[["Open", "High", "Low", "Close"]]


# ────────────────────────────────────────────────────────────────
# Indicadores (misma lógica estructural del Pine Script)
# ────────────────────────────────────────────────────────────────


def compute_rsi(close: pd.Series, length: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.ewm(alpha=1 / length, min_periods=length, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1 / length, min_periods=length, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return rsi.fillna(50)


def pivot_high(high: pd.Series, left: int, right: int) -> pd.Series:
    out = pd.Series(np.nan, index=high.index)
    vals = high.values
    n = len(vals)
    for i in range(left, n - right):
        window = vals[i - left : i + right + 1]
        center = vals[i]
        if center == window.max() and np.sum(window == center) == 1:
            out.iloc[i + right] = center
    return out


def pivot_low(low: pd.Series, left: int, right: int) -> pd.Series:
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
    rsi = compute_rsi(df1h["Close"], rsi_len)

    bull_div = np.zeros(len(df1h), dtype=bool)
    bear_div = np.zeros(len(df1h), dtype=bool)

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

        if r <= os_lvl:
            if np.isnan(anchor_low_price) or low < anchor_low_price:
                anchor_low_price, anchor_low_rsi, anchor_low_time = low, r, t

        if (anchor_low_time is not None and t > anchor_low_time
                and (t - anchor_low_time) <= max_delta):
            if low <= anchor_low_price * 1.002 and r > anchor_low_rsi:
                bull_div[i] = True

        if anchor_low_time is not None and (t - anchor_low_time) > max_delta:
            anchor_low_price = np.nan

        if r >= ob_lvl:
            if np.isnan(anchor_high_price) or high > anchor_high_price:
                anchor_high_price, anchor_high_rsi, anchor_high_time = high, r, t

        if (anchor_high_time is not None and t > anchor_high_time
                and (t - anchor_high_time) <= max_delta):
            if high >= anchor_high_price * 0.998 and r < anchor_high_rsi:
                bear_div[i] = True

        if anchor_high_time is not None and (t - anchor_high_time) > max_delta:
            anchor_high_price = np.nan

    return pd.DataFrame(
        {"rsi1h": rsi.values, "bullDiv1h_raw": bull_div, "bearDiv1h_raw": bear_div},
        index=df1h.index,
    )


def build_signals(user_symbol: str, ema_len: int, fb_l: int, fb_r: int, expiry: int,
                   rsi_len: int, os_lvl: float, ob_lvl: float, max_dist: int,
                   use_div: bool, use_ob: bool, mode_and: bool,
                   bars_5m: int, bars_1h: int):
    symbol = to_bitunix_symbol(user_symbol)
    df5 = fetch_bitunix_klines(symbol, "5m", bars_5m)
    df1h = fetch_bitunix_klines(symbol, "1h", bars_1h)

    if df5.empty or df1h.empty or len(df5) < (fb_l + fb_r + 2) or len(df1h) < 5:
        return None, "Sin datos suficientes en Bitunix para este símbolo"

    df5 = df5.copy()
    df5["ema"] = df5["Close"].ewm(span=ema_len, adjust=False).mean()
    df5["pivot_high"] = pivot_high(df5["High"], fb_l, fb_r)
    df5["pivot_low"] = pivot_low(df5["Low"], fb_l, fb_r)

    armed_short = False
    armed_long = False
    last_ph, last_ph_idx = np.nan, None
    last_pl, last_pl_idx = np.nan, None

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

    ema = df5["ema"].values
    op = df5["Open"].values
    cross_up = ((low < ema) | (op < ema)) & (close > ema)
    cross_down = ((high > ema) | (op > ema)) & (close < ema)
    df5["cross_up"] = cross_up
    df5["cross_down"] = cross_down

    div1h = eval_divergence_1h(df1h, rsi_len, os_lvl, ob_lvl, max_dist)
    div1h_reset = div1h.reset_index()
    div1h_reset.columns = ["time"] + list(div1h_reset.columns[1:])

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

    last_bull_time, last_bear_time = None, None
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

    return df5, None


# ────────────────────────────────────────────────────────────────
# Telegram
# ────────────────────────────────────────────────────────────────


def send_telegram_message(token: str, chat_id: str, text: str) -> bool:
    if not token or not chat_id:
        return False
    url = f"https://api.telegram.org/bot{token}/sendMessage"
    try:
        r = requests.post(url, data={"chat_id": chat_id, "text": text}, timeout=10)
        return r.status_code == 200
    except Exception:
        return False


# ────────────────────────────────────────────────────────────────
# Sidebar — parámetros
# ────────────────────────────────────────────────────────────────
st.sidebar.header("⚙️ Parámetros")

st.sidebar.subheader("Símbolos a monitorear (perpetuos Bitunix)")
symbols_text = st.sidebar.text_area(
    "Lista (formato BASEUSDT, separados por coma)",
    value=", ".join(DEFAULT_SYMBOLS),
    height=120,
    help="Ej: BTCUSDT, ETHUSDT. También acepta 'BTC-USD' y lo convierte solo.",
)
symbols = [s.strip().upper() for s in symbols_text.split(",") if s.strip()]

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

st.sidebar.subheader("Rango de datos (escaneo rápido)")
scan_bars_5m = st.sidebar.slider("Velas 5m por símbolo (escaneo)", 100, 600, 200, step=50)
scan_bars_1h = st.sidebar.slider("Velas 1h por símbolo (escaneo)", 100, 400, 200, step=50)

st.sidebar.subheader("🕒 Zona horaria")
TZ_OPTIONS = ["Europe/Rome", "Europe/Madrid", "UTC", "America/Bogota", "America/Mexico_City",
              "America/Argentina/Buenos_Aires", "America/New_York"]
tz_name = st.sidebar.selectbox("Mostrar horas en", TZ_OPTIONS, index=0,
                                help="Los datos llegan en UTC; aquí se convierten a tu hora local.")
LOCAL_TZ = ZoneInfo(tz_name)


def to_local(ts: pd.Timestamp) -> pd.Timestamp:
    """Convierte un timestamp (naive o UTC) a la zona horaria elegida."""
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    return ts.tz_convert(LOCAL_TZ)


st.sidebar.subheader("📲 Alertas de Telegram")
tg_enabled = st.sidebar.checkbox("Activar alertas a Telegram", value=False)
tg_token = st.sidebar.text_input("Token del bot", type="password",
                                  help="Lo obtienes de @BotFather en Telegram")
tg_chat_id = st.sidebar.text_input("Chat ID de Telegram",
                                    help="Tu ID numérico, lo obtienes de @userinfobot")

st.sidebar.subheader("Actualización automática")
autorefresh_on = st.sidebar.checkbox("Refrescar automáticamente", value=True)
refresh_seconds = st.sidebar.slider("Cada cuántos segundos", 30, 300, 60)

if autorefresh_on:
    st_autorefresh(interval=refresh_seconds * 1000, key="auto_refresh")

# ────────────────────────────────────────────────────────────────
# Encabezado
# ────────────────────────────────────────────────────────────────
st.title("📈 Scanner Bitunix Perpetuos — Pivot 5m + EMA Cross + Divergencia RSI 1H")
st.caption(
    "Datos de futuros perpetuos USDT-M de Bitunix (fapi.bitunix.com). Migración "
    "del indicador Pine Script v6 'Pivot 5m Exacto (pupupu) + Div 1H Structural', "
    "con escaneo multi-símbolo y alertas por Telegram. Uso informativo/educativo, "
    "no es asesoría financiera."
)

if tg_enabled and (not tg_token or not tg_chat_id):
    st.sidebar.warning("Completa el token y el Chat ID para activar las alertas.")

# ────────────────────────────────────────────────────────────────
# Estado de sesión para deduplicar alertas
# ────────────────────────────────────────────────────────────────
if "alerted" not in st.session_state:
    st.session_state["alerted"] = set()  # {(symbol, tipo, timestamp)}

# ────────────────────────────────────────────────────────────────
# Escaneo de todos los símbolos
# ────────────────────────────────────────────────────────────────
results = {}
errors = {}

progress = st.progress(0.0, text="Escaneando símbolos en Bitunix...")
for idx, sym in enumerate(symbols):
    df5, err = build_signals(
        user_symbol=sym, ema_len=ema_len, fb_l=fb_l, fb_r=fb_r, expiry=expiry,
        rsi_len=rsi_len, os_lvl=os_lvl, ob_lvl=ob_lvl, max_dist=max_dist,
        use_div=use_div, use_ob=use_ob, mode_and=(mode == "Todas (AND)"),
        bars_5m=scan_bars_5m, bars_1h=scan_bars_1h,
    )
    if err:
        errors[sym] = err
    else:
        results[sym] = df5
    progress.progress((idx + 1) / max(len(symbols), 1), text=f"Escaneando {sym}...")
progress.empty()

# ────────────────────────────────────────────────────────────────
# Disparo de alertas de Telegram para señales nuevas
# ────────────────────────────────────────────────────────────────
new_alerts = []
for sym, df5 in results.items():
    last = df5.iloc[-1]
    ts = df5.index[-1]
    if last["long_signal"]:
        key = (sym, "LONG", ts)
        if key not in st.session_state["alerted"]:
            st.session_state["alerted"].add(key)
            new_alerts.append((sym, "LONG", ts, last["Close"]))
    if last["short_signal"]:
        key = (sym, "SHORT", ts)
        if key not in st.session_state["alerted"]:
            st.session_state["alerted"].add(key)
            new_alerts.append((sym, "SHORT", ts, last["Close"]))

if new_alerts and tg_enabled and tg_token and tg_chat_id:
    for sym, tipo, ts, price in new_alerts:
        emoji = "🟢" if tipo == "LONG" else "🔴"
        ts_local = to_local(ts)
        msg = (
            f"{emoji} {tipo} — {sym} (PERP)\n"
            f"Precio: {price:.4f}\n"
            f"Hora: {ts_local.strftime('%Y-%m-%d %H:%M')} ({tz_name})"
        )
        send_telegram_message(tg_token, tg_chat_id, msg)

if new_alerts:
    st.toast(f"{len(new_alerts)} señal(es) nueva(s) detectada(s)", icon="🚨")

# ────────────────────────────────────────────────────────────────
# Tabla resumen
# ────────────────────────────────────────────────────────────────
st.subheader("Resumen por símbolo (perpetuos Bitunix)")

rows = []
for sym in symbols:
    if sym in errors:
        rows.append({
            "Símbolo": sym, "Precio": "—", "RSI 1H": "—",
            "Estado": f"⚠️ {errors[sym]}", "Última señal": "—",
        })
        continue
    df5 = results[sym]
    last = df5.iloc[-1]
    sig_rows = df5[df5["long_signal"] | df5["short_signal"]]
    last_sig_txt = "—"
    if not sig_rows.empty:
        s = sig_rows.iloc[-1]
        tipo = "LONG" if s["long_signal"] else "SHORT"
        last_sig_txt = f"{tipo} @ {to_local(sig_rows.index[-1]).strftime('%m-%d %H:%M')}"

    estado = "Armado LONG 🟢" if last["armed_long"] else (
        "Armado SHORT 🔴" if last["armed_short"] else "Sin armar ⚪")

    rows.append({
        "Símbolo": sym,
        "Precio": round(float(last["Close"]), 4),
        "RSI 1H": round(float(last["rsi1h"]), 1) if not np.isnan(last["rsi1h"]) else None,
        "Estado": estado,
        "Última señal": last_sig_txt,
    })

summary_df = pd.DataFrame(rows)
st.dataframe(summary_df, use_container_width=True, hide_index=True)

col_a, col_b, col_c = st.columns(3)
col_a.metric("Símbolos monitoreados", len(symbols))
col_b.metric("Con señal activa ahora", int(sum(
    1 for sym in results if results[sym].iloc[-1]["long_signal"] or results[sym].iloc[-1]["short_signal"]
)))
col_c.metric("Alertas enviadas esta sesión", len(st.session_state["alerted"]))

# ────────────────────────────────────────────────────────────────
# Vista detallada de un símbolo
# ────────────────────────────────────────────────────────────────
st.subheader("Detalle de un símbolo")

valid_symbols = [s for s in symbols if s in results]
if valid_symbols:
    selected = st.selectbox("Elige un símbolo para ver el gráfico completo", valid_symbols)
    detail_bars_5m = st.select_slider("Velas 5m (detalle)", options=[300, 600, 1000, 1500], value=600)
    detail_bars_1h = st.select_slider("Velas 1h (detalle)", options=[200, 400, 700, 1000], value=400)

    df5_detail, err_detail = build_signals(
        user_symbol=selected, ema_len=ema_len, fb_l=fb_l, fb_r=fb_r, expiry=expiry,
        rsi_len=rsi_len, os_lvl=os_lvl, ob_lvl=ob_lvl, max_dist=max_dist,
        use_div=use_div, use_ob=use_ob, mode_and=(mode == "Todas (AND)"),
        bars_5m=detail_bars_5m, bars_1h=detail_bars_1h,
    )

    if err_detail:
        st.error(err_detail)
    else:
        df5_detail = df5_detail.copy()
        df5_detail.index = df5_detail.index.map(to_local).tz_localize(None)

        fig = go.Figure()
        fig.add_trace(go.Candlestick(
            x=df5_detail.index, open=df5_detail["Open"], high=df5_detail["High"],
            low=df5_detail["Low"], close=df5_detail["Close"], name="Precio",
            increasing=dict(line=dict(color="#3B82F6"), fillcolor="#3B82F6"),  # velas alcistas: azules
            decreasing=dict(line=dict(color="#FFFFFF"), fillcolor="#FFFFFF"),  # velas bajistas: blancas
        ))
        fig.add_trace(go.Scatter(x=df5_detail.index, y=df5_detail["ema"], name=f"EMA {ema_len}",
                                  line=dict(color="#FFFFFF", width=2, shape="hv")))  # EMA blanca escalonada
        longs = df5_detail[df5_detail["long_signal"]]
        shorts = df5_detail[df5_detail["short_signal"]]
        fig.add_trace(go.Scatter(x=longs.index, y=longs["Low"] * 0.999, mode="markers",
                                  name="LONG", marker=dict(symbol="triangle-up", size=12, color="teal")))
        fig.add_trace(go.Scatter(x=shorts.index, y=shorts["High"] * 1.001, mode="markers",
                                  name="SHORT", marker=dict(symbol="triangle-down", size=12, color="orange")))
        fig.update_layout(
            height=550,
            xaxis_rangeslider_visible=False,
            margin=dict(l=10, r=10, t=30, b=10),
            paper_bgcolor="#000000",
            plot_bgcolor="#000000",
            font=dict(color="#FFFFFF"),
            xaxis=dict(gridcolor="#222222", zerolinecolor="#222222"),
            yaxis=dict(gridcolor="#222222", zerolinecolor="#222222"),
            legend=dict(font=dict(color="#FFFFFF")),
        )
        st.plotly_chart(fig, use_container_width=True)

        sig_hist = df5_detail[df5_detail["long_signal"] | df5_detail["short_signal"]].copy()
        if not sig_hist.empty:
            sig_hist["Tipo"] = np.where(sig_hist["long_signal"], "LONG", "SHORT")
            hist = sig_hist[["Tipo", "Close", "rsi1h"]].rename(
                columns={"Close": "Precio", "rsi1h": "RSI 1H"})
            hist.index = hist.index.map(to_local).tz_localize(None)
            hist.index.name = f"Fecha/Hora ({tz_name})"
            st.dataframe(hist.sort_index(ascending=False), use_container_width=True)
        else:
            st.info("Sin señales en el rango seleccionado para este símbolo.")
else:
    st.info("No hay símbolos con datos disponibles todavía.")

st.caption(
    "⚠️ Datos de futuros perpetuos vía API pública de Bitunix (fapi.bitunix.com). "
    "Las alertas de Telegram sólo se disparan mientras esta app se está "
    "ejecutando activamente (no es un proceso 24/7 en background)."
)
