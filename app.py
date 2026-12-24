from datetime import datetime, timedelta
import json
import os
import threading
import time
from urllib.parse import quote
from bs4 import BeautifulSoup
from dotenv import load_dotenv
import FinanceDataReader as fdr
import numpy as np
import opendartreader
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import requests
import streamlit as st
import streamlit.components.v1 as components

# WebSocket 라이브러리 체크
try:
    import websocket
    WS_AVAILABLE = True
except ImportError:
    WS_AVAILABLE = False

# 1. 페이지 기본 설정 (모바일을 위해 사이드바 기본 접힘)
st.set_page_config(
    page_title="한국 주식 통합 분석기 (모바일 MTS + 고승률 타점)",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="collapsed",
)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(BASE_DIR, ".env"))

DART_KEY = os.getenv("DART_API_KEY")
dart = opendartreader.OpenDartReader(DART_KEY) if DART_KEY else None

KIS_APP_KEY = os.getenv("KIS_APP_KEY")
KIS_APP_SECRET = os.getenv("KIS_APP_SECRET")
KIS_BASE_URL = "https://openapi.koreainvestment.com:9443"


# --- [KIS WebSocket + REST 토큰 전역 저장소] ---
@st.cache_resource
def get_kis_manager():
    return {
        "live_data": {},
        "current_code": None,
        "ws": None,
        "thread": None,
        "approval_key": None,
        "access_token": None,
        "token_expire": 0,
        "connected": False,
        "error": None,
    }


def fetch_kis_approval_key(app_key, app_secret):
    url = f"{KIS_BASE_URL}/oauth2/Approval"
    headers = {"content-type": "application/json; charset=utf-8"}
    body = {
        "grant_type": "client_credentials",
        "appkey": app_key,
        "secretkey": app_secret,
    }
    res = requests.post(url, headers=headers, data=json.dumps(body), timeout=5)
    res.raise_for_status()
    return res.json()["approval_key"]


def get_kis_access_token():
    if not (KIS_APP_KEY and KIS_APP_SECRET):
        return None
    mgr = get_kis_manager()
    now = time.time()
    if mgr["access_token"] and now < mgr["token_expire"] - 60:
        return mgr["access_token"]
    try:
        url = f"{KIS_BASE_URL}/oauth2/tokenP"
        headers = {"content-type": "application/json; charset=utf-8"}
        body = {
            "grant_type": "client_credentials",
            "appkey": KIS_APP_KEY,
            "appsecret": KIS_APP_SECRET,
        }
        res = requests.post(url, headers=headers, data=json.dumps(body), timeout=5)
        res.raise_for_status()
        data = res.json()
        mgr["access_token"] = data["access_token"]
        mgr["token_expire"] = now + int(data.get("expires_in", 86400))
        return mgr["access_token"]
    except Exception:
        return None


def fetch_kis_price_info(code: str) -> dict:
    token = get_kis_access_token()
    if not token:
        return {}
    try:
        url = f"{KIS_BASE_URL}/uapi/domestic-stock/v1/quotations/inquire-price"
        headers = {
            "content-type": "application/json; charset=utf-8",
            "authorization": f"Bearer {token}",
            "appkey": KIS_APP_KEY,
            "appsecret": KIS_APP_SECRET,
            "tr_id": "FHKST01010100",
        }
        params = {"FID_COND_MRKT_DIV_CODE": "J", "FID_INPUT_ISCD": code}
        res = requests.get(url, headers=headers, params=params, timeout=5)
        if res.status_code == 200:
            return res.json().get("output", {}) or {}
    except Exception:
        pass
    return {}


def fetch_kis_investor_df(code: str) -> pd.DataFrame:
    token = get_kis_access_token()
    if not token:
        return pd.DataFrame()
    try:
        url = f"{KIS_BASE_URL}/uapi/domestic-stock/v1/quotations/inquire-investor"
        headers = {
            "content-type": "application/json; charset=utf-8",
            "authorization": f"Bearer {token}",
            "appkey": KIS_APP_KEY,
            "appsecret": KIS_APP_SECRET,
            "tr_id": "FHKST01010900",
        }
        params = {"FID_COND_MRKT_DIV_CODE": "J", "FID_INPUT_ISCD": code}
        res = requests.get(url, headers=headers, params=params, timeout=5)
        if res.status_code == 200:
            output = res.json().get("output", [])
            if output:
                return pd.DataFrame(output)
    except Exception:
        pass
    return pd.DataFrame()


def start_kis_websocket(code):
    mgr = get_kis_manager()
    if not (WS_AVAILABLE and KIS_APP_KEY and KIS_APP_SECRET):
        return
    if mgr["current_code"] == code and mgr["connected"]:
        return

    if mgr["ws"] is not None:
        try:
            mgr["ws"].close()
        except Exception:
            pass
        mgr["ws"] = None
        mgr["connected"] = False

    mgr["current_code"] = code
    mgr["error"] = None

    def _run():
        try:
            if not mgr["approval_key"]:
                mgr["approval_key"] = fetch_kis_approval_key(KIS_APP_KEY, KIS_APP_SECRET)

            ws_url = "ws://ops.koreainvestment.com:21000"

            def on_open(ws):
                mgr["connected"] = True
                sub_msg = {
                    "header": {
                        "approval_key": mgr["approval_key"],
                        "custtype": "P",
                        "tr_type": "1",
                        "content-type": "utf-8",
                    },
                    "body": {
                        "input": {
                            "tr_id": "H0STCNT0",
                            "tr_key": code,
                        }
                    },
                }
                ws.send(json.dumps(sub_msg))

            def on_message(ws, message):
                if message.startswith("{"):
                    try:
                        data = json.loads(message)
                        if data.get("header", {}).get("tr_id") == "PINGPONG":
                            ws.send(message)
                    except Exception:
                        pass
                    return

                parts = message.split("|")
                if len(parts) >= 4 and parts[1] == "H0STCNT0":
                    fields = parts[3].split("^")
                    if len(fields) > 13:
                        try:
                            tr_code = fields[0]
                            tr_time = fields[1]
                            price = int(fields[2])
                            sign = fields[3]
                            diff = int(fields[4])
                            if sign in ("4", "5"):
                                diff = -abs(diff)
                            rate = float(fields[5])
                            acml_vol = int(fields[13])
                            mgr["live_data"][tr_code] = {
                                "price": price,
                                "diff": diff,
                                "rate": rate,
                                "vol": acml_vol,
                                "time": f"{tr_time[:2]}:{tr_time[2:4]}:{tr_time[4:6]}",
                            }
                        except Exception:
                            pass

            def on_error(ws, error):
                mgr["error"] = str(error)
                mgr["connected"] = False

            def on_close(ws, close_status_code, close_msg):
                mgr["connected"] = False

            ws_app = websocket.WebSocketApp(
                ws_url,
                on_open=on_open,
                on_message=on_message,
                on_error=on_error,
                on_close=on_close,
            )
            mgr["ws"] = ws_app
            ws_app.run_forever()
        except Exception as e:
            mgr["error"] = str(e)
            mgr["connected"] = False

    t = threading.Thread(target=_run, daemon=True)
    mgr["thread"] = t
    t.start()


# 화이트 모드 + 모바일 반응형 CSS
st.markdown(
    """
<style>
    .stApp { background-color: #ffffff; color: #1a1f27; }
    [data-testid="stSidebar"] { background-color: #f7f9fc; }
    div[data-testid="stMetric"] {
        background-color: #f8fafc;
        border: 1px solid #e5e9f0;
        padding: 10px 12px;
        border-radius: 10px;
    }
    div[data-testid="stMetricLabel"] {
        font-size: 13px !important;
        white-space: normal !important;
        line-height: 1.25 !important;
    }
    div[data-testid="stMetricLabel"] p {
        font-size: 13px !important;
        white-space: normal !important;
        overflow: visible !important;
        text-overflow: unset !important;
    }
    div[data-testid="stMetricValue"] {
        font-size: 19px !important;
        font-weight: 700 !important;
        white-space: normal !important;
        overflow: visible !important;
        text-overflow: unset !important;
    }
    div[data-testid="stMetricValue"] > div {
        white-space: normal !important;
        overflow: visible !important;
        text-overflow: unset !important;
    }
    /* 모바일(갤럭시 폴드 접은 화면 등) 최적화 */
    @media (max-width: 768px) {
        .block-container {
            padding-top: 1.2rem !important;
            padding-left: 0.6rem !important;
            padding-right: 0.6rem !important;
        }
        h1 { font-size: 1.35rem !important; }
        div[data-testid="stMetric"] { padding: 6px 8px !important; }
        div[data-testid="stMetricLabel"] p { font-size: 11px !important; }
        div[data-testid="stMetricValue"] { font-size: 15px !important; }
    }
</style>
""",
    unsafe_allow_html=True,
)

if "unified_results" not in st.session_state:
    st.session_state["unified_results"] = None
if "unified_mode_label" not in st.session_state:
    st.session_state["unified_mode_label"] = ""
if "selected_target" not in st.session_state:
    st.session_state["selected_target"] = "삼성전자"


def round_to_krx_tick(price):
    if price < 2000:
        tick = 1
    elif price < 5000:
        tick = 5
    elif price < 20000:
        tick = 10
    elif price < 50000:
        tick = 50
    elif price < 200000:
        tick = 100
    elif price < 500000:
        tick = 500
    else:
        tick = 1000
    return int(round(price / tick) * tick)


@st.cache_data(ttl=3600)
def get_krx_list():
    return fdr.StockListing("KRX")


@st.cache_data(ttl=1800)
def get_market_index_data(start_date: str):
    out = {}
    for m_key, ticker in [("KOSPI", "KS11"), ("KOSDAQ", "KQ11")]:
        try:
            idx_df = fdr.DataReader(ticker, start_date)
            if not idx_df.empty and len(idx_df) >= 25:
                idx_df = idx_df.copy()
                idx_df["MA20"] = idx_df["Close"].rolling(20).mean()
                idx_df["Bullish"] = idx_df["Close"] >= idx_df["MA20"]
                out[m_key] = idx_df
        except Exception:
            pass
    return out


def is_market_bullish(market_name: str, index_dict: dict, ref_date=None) -> bool:
    m_key = "KOSDAQ" if "KOSDAQ" in str(market_name).upper() else "KOSPI"
    idx_df = index_dict.get(m_key)
    if idx_df is None or idx_df.empty:
        return True
    try:
        if ref_date is not None:
            sub = idx_df[idx_df.index <= ref_date]
            if not sub.empty:
                val = sub["Bullish"].iloc[-1]
                return bool(val) if pd.notna(val) else True
        val = idx_df["Bullish"].iloc[-1]
        return bool(val) if pd.notna(val) else True
    except Exception:
        return True


def get_cross_points(series_a, series_b):
    up_cross = (series_a.shift(1) <= series_b.shift(1)) & (series_a > series_b)
    down_cross = (series_a.shift(1) >= series_b.shift(1)) & (series_a < series_b)
    return up_cross, down_cross


def evaluate_entry_timing(df: pd.DataFrame, vp_lookback: int = 120, use_atr: bool = True) -> dict | None:
    if df is None or len(df) < 65:
        return None

    curr = df.iloc[-1]
    prev = df.iloc[-2]
    close = float(curr["Close"])
    prev_close = float(prev["Close"])
    open_p = float(curr["Open"])
    chg_today = ((close - prev_close) / prev_close) * 100 if prev_close > 0 else 0.0

    ma5 = float(curr["MA5"]) if pd.notna(curr["MA5"]) else close
    ma10 = float(curr["MA10"]) if pd.notna(curr["MA10"]) else close
    ma20 = float(curr["MA20"]) if pd.notna(curr["MA20"]) else close
    ma60 = float(curr["MA60"]) if pd.notna(curr["MA60"]) else close
    ma60_prev = float(df["MA60"].iloc[-6]) if len(df) >= 66 and pd.notna(df["MA60"].iloc[-6]) else ma60
    disparity_20 = (close / ma20) * 100 if ma20 > 0 else 100.0

    atr = float(curr["ATR"]) if ("ATR" in df.columns and pd.notna(curr["ATR"])) else (close * 0.025)

    rsi = float(curr["RSI"]) if pd.notna(curr["RSI"]) else 50.0
    stoch_k = float(curr["Stoch_K"]) if pd.notna(curr["Stoch_K"]) else 50.0
    stoch_d = float(curr["Stoch_D"]) if pd.notna(curr["Stoch_D"]) else 50.0
    prev_stoch_k = float(prev["Stoch_K"]) if pd.notna(prev["Stoch_K"]) else 50.0
    prev_stoch_d = float(prev["Stoch_D"]) if pd.notna(prev["Stoch_D"]) else 50.0

    if chg_today >= 12.0 or disparity_20 >= 110.0 or (stoch_k >= 80.0 and rsi >= 70.0):
        return None

    vol_ma20 = float(df["Volume"].iloc[-21:-1].mean()) if len(df) >= 21 else float(df["Volume"].mean())
    vol_ratio = (float(curr["Volume"]) / vol_ma20) if vol_ma20 > 0 else 1.0

    vp = calc_volume_profile(df.tail(min(vp_lookback, len(df))), bins=20)
    poc_price = vp["poc_price"] if vp else ma20
    poc_high = vp["poc_high"] if vp else ma20

    found_tags = []
    reasons = []
    stop_loss = round_to_krx_tick(close - atr * 2.0) if use_atr else round_to_krx_tick(float(df["Low"].iloc[-5:].min()) * 0.98)
    target_price = round_to_krx_tick(close * 1.06)

    is_uptrend = (close > ma20) and (close > ma60) and (ma60 >= ma60_prev * 0.995)
    hma_turn_up = bool((not prev["HMA_Up"]) and curr["HMA_Up"]) if pd.notna(prev["HMA_Up"]) and pd.notna(curr["HMA_Up"]) else False
    near_support = (
        abs(close - ma5) / ma5 <= 0.03
        or abs(close - ma10) / ma10 <= 0.03
        or abs(close - poc_price) / poc_price <= 0.03
    )
    stoch_gold_low = (stoch_k <= 42) and (prev_stoch_k <= prev_stoch_d) and (stoch_k > stoch_d)
    rsi_turn = (40 <= rsi <= 60) and (rsi > float(prev["RSI"])) if pd.notna(prev["RSI"]) else False

    if is_uptrend and near_support and (hma_turn_up or stoch_gold_low or rsi_turn):
        found_tags.append("눌림목")
        sub = []
        if hma_turn_up:
            sub.append("HMA상승전환")
        if stoch_gold_low:
            sub.append("스토캐골든")
        if rsi_turn:
            sub.append("RSI반등")
        reasons.append("정배열 지지(" + "+".join(sub) + ")")
        if use_atr:
            stop_loss = round_to_krx_tick(close - atr * 2.0)
            target_price = round_to_krx_tick(max(close * 1.06, close + atr * 2.5))
        else:
            stop_loss = round_to_krx_tick(min(ma20, float(df["Low"].iloc[-5:].min())) * 0.98)
            target_price = round_to_krx_tick(max(float(df["High"].iloc[-60:].max()), close * 1.09))

    poc_break = (prev_close <= poc_high) and (close > poc_high) and (close > open_p)
    macd_good = (
        pd.notna(curr["MACD"]) and pd.notna(prev["MACD"])
        and ((prev["MACD"] <= prev["MACD_Signal"] and curr["MACD"] > curr["MACD_Signal"]) or (prev["MACD_Hist"] <= 0 and curr["MACD_Hist"] > 0))
    )
    adx_good = pd.notna(curr["ADX"]) and curr["ADX"] >= 18 and curr["Plus_DI"] > curr["Minus_DI"]

    if poc_break and vol_ratio >= 1.5 and (macd_good or adx_good):
        found_tags.append("POC돌파")
        reasons.append(f"POC({int(round(poc_price)):,}원) 거래량 {vol_ratio:.1f}배 돌파")
        if use_atr:
            stop_loss = round_to_krx_tick(min(poc_price * 0.98, close - atr * 1.8))
            target_price = round_to_krx_tick(max(close * 1.07, close + atr * 2.8))
        else:
            stop_loss = round_to_krx_tick(poc_price * 0.97)
            target_price = round_to_krx_tick(close * 1.12)

    dd_20 = float(curr["Drawdown_20"]) if pd.notna(curr["Drawdown_20"]) else 0.0
    bb_rebound = pd.notna(curr["BB_Lower"]) and pd.notna(prev["BB_Lower"]) and prev_close <= float(prev["BB_Lower"]) and close > float(curr["BB_Lower"])
    rsi_oversold_turn = (rsi <= 35) and (rsi > float(prev["RSI"])) if pd.notna(prev["RSI"]) else False
    stoch_oversold_gold = (stoch_k <= 28) and (prev_stoch_k <= prev_stoch_d) and (stoch_k > stoch_d)

    if dd_20 <= -12.0 and (close > open_p) and (bb_rebound or rsi_oversold_turn or stoch_oversold_gold):
        found_tags.append("낙폭반등")
        sub = []
        if bb_rebound:
            sub.append("BB하단복귀")
        if rsi_oversold_turn:
            sub.append("RSI과매도반등")
        if stoch_oversold_gold:
            sub.append("스토캐바닥골든")
        reasons.append(f"20일낙폭 {dd_20:.1f}%(" + "+".join(sub) + ")")
        if use_atr:
            stop_loss = round_to_krx_tick(close - atr * 1.8)
            target_price = round_to_krx_tick(max(close * 1.055, min(ma20, close + atr * 2.5)))
        else:
            stop_loss = round_to_krx_tick(float(df["Low"].iloc[-3:].min()) * 0.98)
            target_price = round_to_krx_tick(max(ma20, close * 1.07))

    if not found_tags:
        return None

    risk = max(1.0, close - stop_loss)
    reward = max(0.0, target_price - close)
    rr_ratio = round(reward / risk, 2)
    risk_pct = round((risk / close) * 100, 1)

    return {
        "tags": ", ".join(found_tags),
        "tag_list": found_tags,
        "tag_count": len(found_tags),
        "stop_loss": stop_loss,
        "risk_pct": risk_pct,
        "target_price": target_price,
        "rr_ratio": rr_ratio,
        "disparity_20": round(disparity_20, 1),
        "vol_ratio": round(vol_ratio, 2),
        "reasons": " / ".join(reasons),
    }


def run_entry_timing_backtest(
    df_ind: pd.DataFrame,
    market_name: str,
    index_dict: dict,
    lookback_days: int = 250,
    hold_days: int = 10,
    min_rr: float = 1.0,
    selected_types: list = None,
    use_market_filter: bool = True,
    use_atr: bool = True,
    use_partial_tp: bool = True,
    cooldown_days: int = 5,
):
    FEE_RATE = 0.0025
    selected_types = selected_types or ["눌림목", "POC돌파", "낙폭반등"]
    if len(df_ind) < 90:
        return [], {}, pd.DataFrame()

    trades = []
    start_idx = max(65, len(df_ind) - lookback_days)
    end_idx = len(df_ind) - hold_days - 1
    last_entry_idx = -999

    for i in range(start_idx, end_idx):
        if i - last_entry_idx < cooldown_days:
            continue

        if use_market_filter and not is_market_bullish(market_name, index_dict, ref_date=df_ind.index[i]):
            continue

        sub_df = df_ind.iloc[: i + 1]
        res = evaluate_entry_timing(sub_df, vp_lookback=120, use_atr=use_atr)
        if not res or res["rr_ratio"] < min_rr:
            continue

        matched = [t for t in selected_types if t in res["tag_list"]]
        if not matched:
            continue

        entry_idx = i + 1
        entry_date = df_ind.index[entry_idx].strftime("%Y-%m-%d")
        entry_price = float(df_ind["Open"].iloc[entry_idx])
        if entry_price <= 0:
            continue

        stop_loss = res["stop_loss"]
        target_price = res["target_price"]
        half_tp_price = round_to_krx_tick(entry_price * 1.05)

        if entry_price >= target_price:
            target_price = round_to_krx_tick(entry_price * 1.06)
            stop_loss = min(stop_loss, round_to_krx_tick(entry_price * 0.96))
        if entry_price <= stop_loss:
            continue

        exit_price = float(df_ind["Close"].iloc[entry_idx + hold_days])
        exit_date = df_ind.index[entry_idx + hold_days].strftime("%Y-%m-%d")
        exit_reason = f"만기({hold_days}일)"
        partial_taken = False
        active_stop = stop_loss

        for j in range(entry_idx, entry_idx + hold_days + 1):
            day_low = float(df_ind["Low"].iloc[j])
            day_high = float(df_ind["High"].iloc[j])

            if day_low <= active_stop:
                exit_price = active_stop
                exit_date = df_ind.index[j].strftime("%Y-%m-%d")
                exit_reason = "본전청산(분할익절후)" if partial_taken else "손절"
                break

            if use_partial_tp and (not partial_taken) and day_high >= half_tp_price:
                partial_taken = True
                active_stop = entry_price

            if day_high >= target_price:
                exit_price = target_price
                exit_date = df_ind.index[j].strftime("%Y-%m-%d")
                exit_reason = "완전익절" if partial_taken else "익절"
                break

        if partial_taken:
            ret_half1 = (half_tp_price - entry_price) / entry_price
            ret_half2 = (exit_price - entry_price) / entry_price
            net_return = (0.5 * ret_half1 + 0.5 * ret_half2) - FEE_RATE
        else:
            net_return = (exit_price - entry_price) / entry_price - FEE_RATE

        trades.append({
            "진입일": entry_date,
            "타점유형": ", ".join(matched),
            "진입가": int(round(entry_price)),
            "손절가": stop_loss,
            "목표가": target_price,
            "청산일": exit_date,
            "청산가": int(round(exit_price)),
            "청산사유": exit_reason,
            "수익률(%)": round(net_return * 100, 2),
        })
        last_entry_idx = entry_idx

    if not trades:
        return [], {"message": "설정한 조건에 포착된 타점 매매 기록이 없습니다. 지수 필터를 끄거나 최소 손익비를 낮춰보세요."}, pd.DataFrame()

    tdf = pd.DataFrame(trades)
    wins = tdf[tdf["수익률(%)"] > 0]
    losses = tdf[tdf["수익률(%)"] <= 0]
    win_rate = (len(wins) / len(tdf)) * 100
    avg_ret = tdf["수익률(%)"].mean()
    profit_factor = abs(wins["수익률(%)"].sum() / losses["수익률(%)"].sum()) if len(losses) > 0 and losses["수익률(%)"].sum() != 0 else np.inf
    equity = (1 + tdf["수익률(%)"] / 100).cumprod()
    mdd = ((equity - equity.cummax()) / equity.cummax()).min() * 100

    summary = {
        "total_trades": len(tdf),
        "win_rate": round(win_rate, 1),
        "avg_ret": round(avg_ret, 2),
        "profit_factor": round(profit_factor, 2) if np.isfinite(profit_factor) else 99.9,
        "mdd": round(mdd, 2),
    }

    by_type_rows = []
    for t_name in ["눌림목", "POC돌파", "낙폭반등"]:
        sub = tdf[tdf["타점유형"].str.contains(t_name, na=False)]
        if not sub.empty:
            t_win = (len(sub[sub["수익률(%)"] > 0]) / len(sub)) * 100
            by_type_rows.append({
                "타점 유형": t_name,
                "매매 횟수": len(sub),
                "승률(%)": round(t_win, 1),
                "평균 수익률(%)": round(sub["수익률(%)"].mean(), 2),
            })
    by_type_df = pd.DataFrame(by_type_rows)

    return trades, summary, by_type_df


def calculate_stock_score(df: pd.DataFrame, investor_df: pd.DataFrame = None, price_info: dict = None) -> dict:
    if df is None or len(df) < 60:
        return {"total_score": 0, "reasons": "데이터 부족", "stop_loss": 0, "target_price": 0, "rsi": 50.0, "vol_ratio": 0.0, "disparity_20": 100.0}

    price_info = price_info or {}
    score = 0
    reasons = []

    close = df["Close"].astype(float)
    high = df["High"].astype(float)
    low = df["Low"].astype(float)
    volume = df["Volume"].astype(float)

    curr_price = float(close.iloc[-1])
    ma20 = float(close.rolling(20).mean().iloc[-1])
    ma60 = float(close.rolling(60).mean().iloc[-1])
    ma120 = float(close.rolling(120).mean().iloc[-1]) if len(df) >= 120 else ma60

    if curr_price > ma20 > ma60 > ma120:
        score += 15
        reasons.append("정배열(20>60>120)")
    elif curr_price > ma60 and curr_price > ma120:
        score += 10
        reasons.append("장기이평(60/120) 상단")

    disparity_20 = (curr_price / ma20) * 100 if ma20 > 0 else 100.0
    if 100.0 <= disparity_20 <= 107.0:
        score += 10
        reasons.append(f"20일선 이격 적정({disparity_20:.1f}%)")

    vol_ma20 = float(volume.iloc[-21:-1].mean()) if len(volume) >= 21 else float(volume.mean())
    curr_vol = float(volume.iloc[-1])
    vol_ratio = (curr_vol / vol_ma20) * 100 if vol_ma20 > 0 else 0.0

    if vol_ratio >= 200:
        score += 15
        reasons.append(f"거래량 폭발({vol_ratio:.0f}%)")
    elif vol_ratio >= 130:
        score += 8
        reasons.append(f"거래량 증가({vol_ratio:.0f}%)")

    w52_high_api = float(price_info.get("w52_hgpr", 0) or 0)
    w52_high = w52_high_api if w52_high_api > 0 else float(high.tail(250).max())
    if w52_high > 0 and (curr_price / w52_high) >= 0.85:
        score += 10
        reasons.append("52주 신고가 근접")

    if investor_df is not None and not investor_df.empty and "frgn_ntby_qty" in investor_df.columns:
        recent_5 = investor_df.head(5)
        frgn_sum = pd.to_numeric(recent_5["frgn_ntby_qty"], errors="coerce").fillna(0).sum()
        orgn_sum = pd.to_numeric(recent_5["orgn_ntby_qty"], errors="coerce").fillna(0).sum()
        if frgn_sum > 0 and orgn_sum > 0:
            score += 30
            reasons.append("최근5일 외인·기관 양매수")
        elif frgn_sum > 0 or orgn_sum > 0:
            score += 15
            who = "외국인" if frgn_sum > 0 else "기관"
            reasons.append(f"최근5일 {who} 순매수")
    else:
        recent_5_bull = (df["Close"].iloc[-5:] > df["Open"].iloc[-5:]).sum()
        if recent_5_bull >= 4:
            score += 15
            reasons.append("최근5일 양봉우세(수급대체)")
        elif recent_5_bull >= 3:
            score += 8

    delta = close.diff()
    gain = delta.where(delta > 0, 0).rolling(14).mean().iloc[-1]
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean().iloc[-1]
    rs = gain / loss if loss and loss != 0 else 100.0
    rsi_14 = 100.0 - (100.0 / (1.0 + rs))
    if pd.isna(rsi_14):
        rsi_14 = 50.0

    if 45.0 <= rsi_14 <= 68.0:
        score += 10
        reasons.append(f"RSI 적정({rsi_14:.1f})")

    per = float(price_info.get("per", 0) or 0)
    if 0 < per <= 25:
        score += 10
        reasons.append(f"흑자·적정PER({per:.1f})")
    elif per == 0:
        score += 5

    stop_loss = round_to_krx_tick(min(ma20, float(low.iloc[-5:].min())) * 0.98)
    target_price = round_to_krx_tick(curr_price * 1.12)

    return {
        "total_score": int(score),
        "rsi": round(float(rsi_14), 1),
        "vol_ratio": round(float(vol_ratio), 1),
        "disparity_20": round(float(disparity_20), 1),
        "stop_loss": stop_loss,
        "target_price": target_price,
        "reasons": " / ".join(reasons) if reasons else "기준 미달",
    }


def run_100pt_backtest(df: pd.DataFrame, score_threshold: int = 50, hold_days: int = 10, cooldown_days: int = 5):
    FEE_RATE = 0.0025
    if len(df) < 160:
        return [], {"message": "백테스팅에 필요한 최소 일봉(160일 이상)이 부족합니다."}

    trades = []
    start_idx = max(120, len(df) - 125)
    end_idx = len(df) - hold_days - 1
    last_entry_idx = -999

    for i in range(start_idx, end_idx):
        if i - last_entry_idx < cooldown_days:
            continue

        sub_df = df.iloc[: i + 1]
        w52_high = float(df["High"].iloc[max(0, i - 249) : i + 1].max())
        res = calculate_stock_score(sub_df, investor_df=None, price_info={"w52_hgpr": w52_high, "per": 0})

        if res["total_score"] >= score_threshold:
            entry_idx = i + 1
            entry_date = df.index[entry_idx].strftime("%Y-%m-%d")
            entry_price = float(df["Open"].iloc[entry_idx])
            if entry_price <= 0:
                continue

            stop_loss = res["stop_loss"]
            target_price = res["target_price"]

            if entry_price >= target_price:
                target_price = round_to_krx_tick(entry_price * 1.12)
                stop_loss = min(stop_loss, round_to_krx_tick(entry_price * 0.96))
            if entry_price <= stop_loss:
                continue

            exit_price = float(df["Close"].iloc[entry_idx + hold_days])
            exit_date = df.index[entry_idx + hold_days].strftime("%Y-%m-%d")
            exit_reason = f"만기({hold_days}일)"

            for j in range(entry_idx, entry_idx + hold_days + 1):
                if float(df["Low"].iloc[j]) <= stop_loss:
                    exit_price = stop_loss
                    exit_date = df.index[j].strftime("%Y-%m-%d")
                    exit_reason = "손절"
                    break
                elif float(df["High"].iloc[j]) >= target_price:
                    exit_price = target_price
                    exit_date = df.index[j].strftime("%Y-%m-%d")
                    exit_reason = "익절"
                    break

            net_return = (exit_price - entry_price) / entry_price - FEE_RATE
            trades.append({
                "진입일": entry_date,
                "진입가": int(round(entry_price)),
                "점수": res["total_score"],
                "청산일": exit_date,
                "청산가": int(round(exit_price)),
                "청산사유": exit_reason,
                "수익률(%)": round(net_return * 100, 2),
            })
            last_entry_idx = entry_idx

    if not trades:
        return [], {"message": f"최근 6개월간 {score_threshold}점 이상 포착된 구간이 없습니다. 기준 점수를 낮춰보세요."}

    tdf = pd.DataFrame(trades)
    wins = tdf[tdf["수익률(%)"] > 0]
    losses = tdf[tdf["수익률(%)"] <= 0]
    win_rate = (len(wins) / len(tdf)) * 100
    avg_ret = tdf["수익률(%)"].mean()
    profit_factor = abs(wins["수익률(%)"].sum() / losses["수익률(%)"].sum()) if len(losses) > 0 and losses["수익률(%)"].sum() != 0 else np.inf
    equity = (1 + tdf["수익률(%)"] / 100).cumprod()
    mdd = ((equity - equity.cummax()) / equity.cummax()).min() * 100

    summary = {
        "total_trades": len(tdf),
        "win_rate": round(win_rate, 1),
        "avg_ret": round(avg_ret, 2),
        "profit_factor": round(profit_factor, 2) if np.isfinite(profit_factor) else 99.9,
        "mdd": round(mdd, 2),
    }
    return trades, summary


def resample_ohlcv(df, timeframe):
    if timeframe == "일":
        return df.copy()
    rule = "W-FRI" if timeframe == "주" else "ME"
    return df.resample(rule).agg({
        "Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"
    }).dropna(subset=["Open", "Close"])


def calc_wma(series, period):
    weights = np.arange(1, period + 1)
    return series.rolling(period).apply(lambda x: np.dot(x, weights) / weights.sum(), raw=True)


def calc_hma(series, period=9):
    half_len = max(1, int(period / 2))
    sqrt_len = max(1, int(np.sqrt(period)))
    return calc_wma(2 * calc_wma(series, half_len) - calc_wma(series, period), sqrt_len)


def calc_volume_profile(df, bins=20):
    price_min = df["Low"].min()
    price_max = df["High"].max()
    if pd.isna(price_min) or pd.isna(price_max) or price_min >= price_max:
        return None
    edges = np.linspace(price_min, price_max, bins + 1)
    centers = (edges[:-1] + edges[1:]) / 2
    vol_by_bin = np.zeros(bins)
    typical_price = (df["High"] + df["Low"] + df["Close"]) / 3.0
    bin_idx = np.clip(np.digitize(typical_price, edges) - 1, 0, bins - 1)
    for i, vol in zip(bin_idx, df["Volume"]):
        vol_by_bin[i] += vol
    poc_idx = int(np.argmax(vol_by_bin))
    vp_df = pd.DataFrame({
        "price_center": centers,
        "low": edges[:-1],
        "high": edges[1:],
        "volume": vol_by_bin,
        "ratio_pct": (vol_by_bin / vol_by_bin.sum() * 100) if vol_by_bin.sum() > 0 else 0,
        "is_poc": [i == poc_idx for i in range(bins)],
    })
    return {
        "vp_df": vp_df,
        "poc_price": float(centers[poc_idx]),
        "poc_low": float(edges[poc_idx]),
        "poc_high": float(edges[poc_idx + 1]),
        "max_vol": float(vol_by_bin.max()),
    }


def evaluate_vp_signal(df, lookback, bins, vol_mult):
    if len(df) < max(lookback, 25):
        return None
    vp = calc_volume_profile(df.tail(lookback), bins=bins)
    if vp is None:
        return None
    curr, prev = df.iloc[-1], df.iloc[-2]
    vol_ma20 = df["Volume"].iloc[-21:-1].mean()
    vol_ratio = (curr["Volume"] / vol_ma20) if vol_ma20 > 0 else 0.0
    poc, poc_high = vp["poc_price"], vp["poc_high"]
    dist_from_poc = ((curr["Close"] - poc) / poc) * 100
    signals = []
    if prev["Close"] <= poc_high and curr["Close"] > poc_high:
        signals.append("POC 상향돌파")
    elif -3.0 <= dist_from_poc <= 5.0 and curr["Close"] > curr["Open"]:
        signals.append("POC 지지·양봉")
    elif curr["Close"] > poc_high and dist_from_poc <= 15.0:
        signals.append("매물대 위 안착")
    if vol_ratio >= vol_mult:
        signals.append(f"거래량 {vol_ratio:.1f}배")
    if not signals:
        return None
    return {"poc_price": int(round(poc)), "dist_poc_pct": round(float(dist_from_poc), 1), "vol_ratio": round(float(vol_ratio), 2), "signals": signals, "vp": vp}


def evaluate_short_swing(df, vol_mult=2.0, pullback_margin=0.03, vcp_max_range=0.12, strict_200ma=True):
    min_len = 200 if strict_200ma else 60
    if len(df) < min_len:
        return None
    d = df.copy()
    d["MA5"] = d["Close"].rolling(5).mean()
    d["MA10"] = d["Close"].rolling(10).mean()
    d["MA20"] = d["Close"].rolling(20).mean()
    d["MA50"] = d["Close"].rolling(50).mean()
    d["MA200"] = d["Close"].rolling(200).mean()
    d["VOL_MA20"] = d["Volume"].rolling(20).mean()
    today, prev = d.iloc[-1], d.iloc[-2]
    close = float(today["Close"])
    if strict_200ma:
        is_uptrend = close > today["MA20"] > today["MA50"] > today["MA200"]
    else:
        is_uptrend = close > today["MA20"] > today["MA50"]
    if not is_uptrend:
        return None
    vol_ma20 = today["VOL_MA20"]
    vol_ratio = (today["Volume"] / vol_ma20) if vol_ma20 > 0 else 0.0
    prev_vol_ma20 = d["VOL_MA20"].iloc[-2]
    recent_3d_max_vol_ratio = (d["Volume"].iloc[-4:-1].max() / prev_vol_ma20) if prev_vol_ma20 > 0 else 0.0
    is_breakout_vol = vol_ratio >= vol_mult
    is_pullback_vol = (recent_3d_max_vol_ratio >= vol_mult) and (today["Volume"] < prev["Volume"])
    if not (is_breakout_vol or is_pullback_vol):
        return None
    patterns = []
    if ((abs(close - today["MA5"]) / today["MA5"] <= pullback_margin) or (abs(close - today["MA10"]) / today["MA10"] <= pullback_margin)) and is_pullback_vol:
        patterns.append("눌림목(5·10일선)")
    recent_10 = d.iloc[-10:]
    high_10, low_10 = recent_10["High"].max(), recent_10["Low"].min()
    if (((high_10 - low_10) / low_10) if low_10 > 0 else 999) <= vcp_max_range and close >= high_10 * 0.96:
        patterns.append("VCP/돌파임박")
    if not patterns:
        return None
    stop_loss = float(d["Low"].iloc[-5:].min())
    risk = close - stop_loss
    if risk <= 0:
        stop_loss = close * 0.96
        risk = close - stop_loss
    target_price = max(float(d["High"].iloc[-60:].max()), close * 1.08)
    return {"patterns": ", ".join(patterns), "vol_ratio": round(float(vol_ratio), 2), "stop_loss": round_to_krx_tick(stop_loss), "risk_pct": round(float((risk / close) * 100), 1), "target_price": round_to_krx_tick(target_price), "rr_ratio": round((target_price - close) / risk, 2) if risk > 0 else 0.0}


def add_technical_indicators(df, params):
    df = df.copy()
    close, high, low = df["Close"], df["High"], df["Low"]
    df["MA5"] = close.rolling(5).mean()
    df["MA10"] = close.rolling(10).mean()
    df["MA20"] = close.rolling(20).mean()
    df["MA60"] = close.rolling(60).mean()
    bb_mid = close.rolling(params["bb_period"]).mean()
    bb_std = close.rolling(params["bb_period"]).std()
    df["BB_Upper"] = bb_mid + (bb_std * params["bb_std"])
    df["BB_Lower"] = bb_mid - (bb_std * params["bb_std"])
    df["HMA"] = calc_hma(close, params["hma_period"])
    df["HMA_Up"] = df["HMA"] >= df["HMA"].shift(1)
    delta = close.diff()
    gain = delta.where(delta > 0, 0).rolling(params["rsi_period"]).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(params["rsi_period"]).mean()
    df["RSI"] = 100 - (100 / (1 + (gain / loss.replace(0, np.nan))))
    df["RSI_Signal"] = df["RSI"].rolling(params["rsi_sig"]).mean()
    ema_fast = close.ewm(span=params["macd_fast"], adjust=False).mean()
    ema_slow = close.ewm(span=params["macd_slow"], adjust=False).mean()
    df["MACD"] = ema_fast - ema_slow
    df["MACD_Signal"] = df["MACD"].ewm(span=params["macd_sig"], adjust=False).mean()
    df["MACD_Hist"] = df["MACD"] - df["MACD_Signal"]

    prev_close = close.shift(1)
    tr = pd.concat([high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1).max(axis=1)
    df["ATR"] = tr.rolling(14).mean()

    adx_p = params["adx_period"]
    up_move, down_move = high.diff(), -low.diff()
    plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
    tr_n = pd.Series(tr, index=df.index).ewm(alpha=1 / adx_p, adjust=False).mean()
    plus_dm_n = pd.Series(plus_dm, index=df.index).ewm(alpha=1 / adx_p, adjust=False).mean()
    minus_dm_n = pd.Series(minus_dm, index=df.index).ewm(alpha=1 / adx_p, adjust=False).mean()
    df["Plus_DI"] = 100 * (plus_dm_n / tr_n.replace(0, np.nan))
    df["Minus_DI"] = 100 * (minus_dm_n / tr_n.replace(0, np.nan))
    dx = 100 * ((df["Plus_DI"] - df["Minus_DI"]).abs() / (df["Plus_DI"] + df["Minus_DI"]).replace(0, np.nan))
    df["ADX"] = dx.ewm(alpha=1 / adx_p, adjust=False).mean()
    low_n = low.rolling(params["stoch_k"]).min()
    high_n = high.rolling(params["stoch_k"]).max()
    fast_k = 100 * ((close - low_n) / (high_n - low_n).replace(0, np.nan))
    df["Stoch_K"] = fast_k.rolling(params["stoch_smooth_k"]).mean()
    df["Stoch_D"] = df["Stoch_K"].rolling(params["stoch_d"]).mean()
    df["Drawdown_20"] = ((close - high.rolling(20).max()) / high.rolling(20).max().replace(0, np.nan)) * 100
    df["Vol_MA5"] = df["Volume"].rolling(5).mean()
    df["Vol_Ratio5"] = df["Volume"] / df["Vol_MA5"].replace(0, np.nan)
    df["Low_3"] = low.shift(1).rolling(3).min()
    df["Is_Bullish"] = close > df["Open"]
    return df


def analyze_past_rebound_patterns(df, forward_days=5, target_pct=2.0):
    d = df.copy()
    cond_rsi = (d["RSI"] <= 35) & (d["RSI"] > d["RSI"].shift(1))
    cond_stoch = (d["Stoch_K"] <= 35) & (d["Stoch_K"].shift(1) <= d["Stoch_D"].shift(1)) & (d["Stoch_K"] > d["Stoch_D"])
    cond_ma5 = (d["Drawdown_20"] <= -8.0) & (d["Close"].shift(1) < d["MA5"].shift(1)) & (d["Close"] >= d["MA5"]) & d["Is_Bullish"]
    d["Past_Signal"] = (cond_rsi | cond_stoch | cond_ma5).fillna(False)
    signal_indices = []
    last_i = -forward_days - 1
    for i, flag in enumerate(d["Past_Signal"].to_numpy()):
        if flag and (i - last_i >= forward_days):
            signal_indices.append(i)
            last_i = i
    d["Rebound_Success"] = False
    d["Rebound_Fail"] = False
    returns, success_cnt = [], 0
    for i in signal_indices:
        if i + forward_days < len(d):
            ret = ((float(d["Close"].iloc[i + forward_days]) - float(d["Close"].iloc[i])) / float(d["Close"].iloc[i])) * 100
            returns.append(ret)
            idx_label = d.index[i]
            if ret >= target_pct:
                d.loc[idx_label, "Rebound_Success"] = True
                success_cnt += 1
            else:
                d.loc[idx_label, "Rebound_Fail"] = True
    total_cnt = len(returns)
    return d, {"total_cnt": total_cnt, "success_cnt": success_cnt, "win_rate": round((success_cnt / total_cnt * 100) if total_cnt > 0 else 0.0, 1), "avg_ret": round(float(np.mean(returns)) if total_cnt > 0 else 0.0, 2), "forward_days": forward_days}


def add_hma_colored_traces(fig, plot_df, x_labels, hma_period=9, row=1, col=1):
    hma_vals, hma_up = plot_df["HMA"], plot_df["HMA_Up"]
    up_y, down_y = np.where(hma_up, hma_vals, np.nan), np.where(~hma_up, hma_vals, np.nan)
    up_mask, down_mask = hma_up.fillna(False).to_numpy(), (~hma_up.fillna(False)).to_numpy()
    for i in range(1, len(x_labels)):
        if up_mask[i] and not up_mask[i - 1]:
            up_y[i - 1] = hma_vals.iloc[i - 1]
        if down_mask[i] and not down_mask[i - 1]:
            down_y[i - 1] = hma_vals.iloc[i - 1]
    fig.add_trace(go.Scatter(x=x_labels, y=up_y, mode="lines", name=f"HMA{hma_period}(상승)", line=dict(color="#00b050", width=2.2), connectgaps=False, hovertemplate=f"HMA{hma_period}(상승): %{{y:,.0f}}원<extra></extra>"), row=row, col=col)
    fig.add_trace(go.Scatter(x=x_labels, y=down_y, mode="lines", name=f"HMA{hma_period}(하락)", line=dict(color="#0066ff", width=2.2), connectgaps=False, hovertemplate=f"HMA{hma_period}(하락): %{{y:,.0f}}원<extra></extra>"), row=row, col=col)


def evaluate_rebound_signals(df):
    if len(df) < 60:
        return [], {}
    curr, prev = df.iloc[-1], df.iloc[-2]
    signals = []
    chg_today = ((curr["Close"] - prev["Close"]) / prev["Close"]) * 100
    if pd.notna(curr["MACD"]) and pd.notna(prev["MACD"]):
        if prev["MACD"] <= prev["MACD_Signal"] and curr["MACD"] > curr["MACD_Signal"]:
            signals.append("MACD 골든크로스")
        elif prev["MACD_Hist"] <= 0 and curr["MACD_Hist"] > 0:
            signals.append("MACD 양전환")
    if pd.notna(curr["ADX"]) and curr["ADX"] >= 20 and curr["Plus_DI"] > curr["Minus_DI"]:
        signals.append("ADX 상승추세")
    if pd.notna(curr["Stoch_K"]) and pd.notna(curr["Stoch_D"]):
        if curr["Stoch_K"] <= 35 and prev["Stoch_K"] <= prev["Stoch_D"] and curr["Stoch_K"] > curr["Stoch_D"]:
            signals.append("스토캐스틱 저점 돌파")
        elif curr["Stoch_K"] <= 25:
            signals.append("스토캐스틱 과매도")
    if pd.notna(curr["MA5"]) and prev["Close"] < prev["MA5"] and curr["Close"] >= curr["MA5"]:
        signals.append("5일선 회복")
    if pd.notna(curr["Drawdown_20"]) and (-35.0 <= curr["Drawdown_20"] <= -10.0) and curr["Is_Bullish"] and (0.5 <= chg_today <= 7.0):
        signals.append(f"낙폭과대 양봉({curr['Drawdown_20']:.1f}%)")
    if pd.notna(curr["RSI"]) and pd.notna(prev["RSI"]) and curr["RSI"] <= 40 and curr["RSI"] > prev["RSI"]:
        signals.append("RSI 저점 반등")
    if pd.notna(curr["Vol_Ratio5"]) and curr["Vol_Ratio5"] >= 1.3 and curr["Is_Bullish"]:
        signals.append(f"저점 수급({curr['Vol_Ratio5']:.1f}배)")
    if pd.notna(curr["HMA"]) and pd.notna(prev["HMA"]) and (not prev["HMA_Up"]) and curr["HMA_Up"]:
        signals.append("HMA 상승전환")
    if pd.notna(curr["BB_Lower"]) and pd.notna(prev["BB_Lower"]) and prev["Close"] <= prev["BB_Lower"] and curr["Close"] > curr["BB_Lower"]:
        signals.append("볼린저 하단 반등")
    return signals, {"MACD": curr["MACD"], "MACD_Signal": curr["MACD_Signal"], "ADX": curr["ADX"], "Plus_DI": curr["Plus_DI"], "Minus_DI": curr["Minus_DI"], "Stoch_K": curr["Stoch_K"], "Stoch_D": curr["Stoch_D"], "RSI": curr["RSI"], "RSI_Signal": curr["RSI_Signal"], "Drawdown_20": curr["Drawdown_20"], "Low_3": curr["Low_3"], "Vol_Ratio5": curr["Vol_Ratio5"]}


# --- [모바일 터치 십자선 + 툴바 초기화 + 스크롤 줌 해제] ---
def render_plotly_with_full_crosshair(fig, height=1350):
    html_str = fig.to_html(
        include_plotlyjs="cdn",
        full_html=False,
        config={
            "responsive": True,
            "scrollZoom": False,
            "displayModeBar": True,
            "displaylogo": False,
            "modeBarButtonsToRemove": [
                "select2d", "lasso2d", "autoScale2d", "zoomIn2d", "zoomOut2d"
            ],
        },
    )
    custom_html = f"""
    <div id="chart-wrap" style="position:relative; width:100%; height:{height}px; touch-action:pan-y;">
        {html_str}
        <div id="full-vline" style="position:absolute;top:0;bottom:0;width:1px;border-left:1px dashed #334155;pointer-events:none;display:none;z-index:9999;"></div>
        <div id="full-hline" style="position:absolute;left:0;right:0;height:1px;border-top:1px dotted #94a3b8;pointer-events:none;display:none;z-index:9998;"></div>
    </div>
    <script>
        (function() {{
            const wrap = document.getElementById('chart-wrap');
            const vline = document.getElementById('full-vline');
            const hline = document.getElementById('full-hline');

            function moveCrosshair(clientX, clientY) {{
                const rect = wrap.getBoundingClientRect();
                const x = clientX - rect.left;
                const y = clientY - rect.top;
                if (x >= 0 && x <= rect.width && y >= 0 && y <= rect.height) {{
                    vline.style.display = 'block';
                    hline.style.display = 'block';
                    vline.style.left = x + 'px';
                    hline.style.top = y + 'px';
                }}
            }}

            function hideCrosshair() {{
                vline.style.display = 'none';
                hline.style.display = 'none';
            }}

            wrap.addEventListener('mousemove', function(e) {{
                moveCrosshair(e.clientX, e.clientY);
            }});
            wrap.addEventListener('mouseleave', hideCrosshair);

            wrap.addEventListener('touchstart', function(e) {{
                if (e.touches && e.touches.length > 0) {{
                    moveCrosshair(e.touches[0].clientX, e.touches[0].clientY);
                }}
            }}, {{ passive: true }});

            wrap.addEventListener('touchmove', function(e) {{
                if (e.touches && e.touches.length > 0) {{
                    moveCrosshair(e.touches[0].clientX, e.touches[0].clientY);
                }}
            }}, {{ passive: true }});
        }})();
    </script>
    """
    components.html(custom_html, height=height + 20, scrolling=False)


@st.fragment(run_every=1)
def render_live_header(code, name, market, marcap, fallback_close, fallback_diff, fallback_pct):
    mgr = get_kis_manager()
    live = mgr["live_data"].get(code)
    if live:
        price, diff, rate = live["price"], live["diff"], live["rate"]
        status_badge = f"<span style='font-size:12px; background:#dcfce7; color:#15803d; padding:2px 8px; border-radius:999px; font-weight:700;'>● KIS 실시간 ({live['time']})</span>"
    else:
        price, diff, rate = fallback_close, fallback_diff, fallback_pct
        if not WS_AVAILABLE:
            status_badge = "<span style='font-size:12px; background:#fee2e2; color:#b91c1c; padding:2px 8px; border-radius:999px;'>websocket-client 미설치</span>"
        elif not (KIS_APP_KEY and KIS_APP_SECRET):
            status_badge = "<span style='font-size:12px; background:#fef3c7; color:#b45309; padding:2px 8px; border-radius:999px;'>KIS API 키 미설정 (종가 기준)</span>"
        elif mgr["error"]:
            status_badge = f"<span style='font-size:12px; background:#fee2e2; color:#b91c1c; padding:2px 8px; border-radius:999px;'>WS 오류: {mgr['error'][:25]}</span>"
        else:
            status_badge = "<span style='font-size:12px; background:#e0f2fe; color:#0369a1; padding:2px 8px; border-radius:999px;'>○ KIS 체결 대기중</span>"
    chg_color = "#e53935" if diff > 0 else ("#1e88e5" if diff < 0 else "#424242")
    chg_sign = "▲" if diff > 0 else ("▼" if diff < 0 else "-")
    st.markdown(f"""
    <div style="display:flex; align-items:baseline; gap:10px; padding:4px 0 8px 0; border-bottom:2px solid #e8edf2; margin-bottom:10px; flex-wrap:wrap;">
        <span style="font-size:24px; font-weight:800; color:#111827;">{name}</span>
        <span style="font-size:13px; color:#6b7280;">{code} · {market} · 시총 {marcap:,}억</span>
        {status_badge}
        <span style="font-size:22px; font-weight:800; color:{chg_color}; margin-left:auto;">{price:,}원</span>
        <span style="font-size:14px; font-weight:700; color:{chg_color};">{chg_sign} {abs(diff):,} ({rate:+.2f}%)</span>
    </div>
    """, unsafe_allow_html=True)


# --- 화면 구성 ---
st.title("📈 한국 주식 통합 분석기")
df_krx = get_krx_list()
index_start = (datetime.now() - timedelta(days=365 * 3)).strftime("%Y-%m-%d")
market_indices = get_market_index_data(index_start)

with st.sidebar:
    st.header("🎯 통합 종목 스캐너")
    scan_mode = st.radio(
        "검색 전략 선택",
        [
            "🎯 고승률 실전 타점 스캐너",
            "🔥 100점 스코어링 스캐너 (수급+추세+모멘텀)",
            "반등 초입 스캐너 (지표 기반)",
            "매물대·거래량 돌파/지지 검색",
            "3~5일 단기 스윙 검색",
        ],
    )

    if scan_mode == "🎯 고승률 실전 타점 스캐너":
        et_scan_count = st.slider("스캔 대상 (거래대금 상위 N개)", 20, 150, 60, step=10, key="et_scan_cnt")
        et_min_amt_eok = st.number_input("최소 거래대금 (억 원)", min_value=0, max_value=5000, value=100, step=50, key="et_min_amt")
        et_filter_types = st.multiselect(
            "찾을 타점 유형",
            ["눌림목", "POC돌파", "낙폭반등"],
            default=["눌림목", "POC돌파", "낙폭반등"],
            key="et_types",
        )
        et_use_market = st.checkbox("지수 20일선 상승장 필터 적용", value=True, key="et_use_mkt")
        et_use_atr = st.checkbox("ATR 변동성 기반 손절/목표가 적용", value=True, key="et_use_atr")
        et_min_rr = st.slider("최소 손익비 필터", 0.5, 3.0, 1.0, step=0.1, key="et_min_rr")
        run_unified_btn = st.button("실전 타점 검색 시작", type="primary", use_container_width=True)

    elif scan_mode == "🔥 100점 스코어링 스캐너 (수급+추세+모멘텀)":
        sc_scan_count = st.slider("스캔 대상 (거래대금 상위 N개)", 20, 120, 50, step=10, key="sc_scan_cnt")
        sc_min_marcap_eok = st.number_input("최소 시총 (억 원)", min_value=0, max_value=50000, value=1500, step=500, key="sc_min_mc")
        sc_min_amt_eok = st.number_input("최소 거래대금 (억 원)", min_value=0, max_value=5000, value=100, step=50, key="sc_min_amt")
        sc_max_chg = st.slider("당일 등락률 상한(고점 추격 방지 %)", 5, 30, 15, step=1, key="sc_max_chg")
        sc_min_score = st.slider("최소 통과 점수 (100점 만점)", 20, 95, 50, step=5, key="sc_min_score")
        run_unified_btn = st.button("100점 스코어링 검색 시작", type="primary", use_container_width=True)

    elif scan_mode == "반등 초입 스캐너 (지표 기반)":
        reb_scan_count = st.slider("스캔 대상 (거래대금 상위 N개)", 20, 150, 50, step=10, key="reb_scan_cnt")
        reb_min_match = st.selectbox("최소 일치 지표 수", [1, 2, 3, 4], index=1, format_func=lambda x: f"{x}개 이상 일치", key="reb_min_match")
        run_unified_btn = st.button("반등 초입 검색 시작", type="primary", use_container_width=True)

    elif scan_mode == "매물대·거래량 돌파/지지 검색":
        vp_scan_count = st.slider("스캔 대상 (거래대금 상위)", 20, 150, 60, step=10, key="vp_scan_cnt")
        vp_lookback = st.slider("매물대 기간(일)", 60, 240, 120, step=20, key="vp_lookback")
        vp_bins = st.slider("가격 구간 수(칸)", 10, 40, 20, step=5, key="vp_bins")
        vp_vol_mult = st.slider("최소 거래량 배수(20일 대비)", 1.0, 5.0, 1.5, step=0.1, key="vp_vol_mult")
        only_breakout = st.checkbox("POC 돌파 또는 지지 양봉만 보기", value=True, key="vp_only_bo")
        run_unified_btn = st.button("매물대·거래량 검색 시작", type="primary", use_container_width=True)

    else:
        sw_scan_count = st.slider("스캔 대상 (거래대금 상위)", 30, 150, 80, step=10, key="sw_scan_cnt")
        sw_min_amount_eok = st.number_input("최소 거래대금 (억 원)", min_value=0, max_value=5000, value=500, step=5, key="sw_min_amt")
        sw_vol_mult = st.slider("거래량 급증 배수 (20일 평균)", 1.2, 5.0, 2.0, step=0.1, key="sw_vol_mult")
        sw_vcp_range = st.slider("10일 VCP 최대 변동폭 (%)", 5, 25, 12, step=1, key="sw_vcp_pct") / 100.0
        sw_strict_200 = st.checkbox("200일선 포함 완전 정배열 적용", value=True, key="sw_strict_200")
        sw_min_rr = st.checkbox("손익비 1:1.5 이상만 보기", value=False, key="sw_min_rr")
        run_unified_btn = st.button("단기 스윙 검색 시작", type="primary", use_container_width=True)

    st.divider()
    st.header("🔍 개별 종목 직접 분석")
    manual_target = st.text_input("종목명 또는 6자리 코드 입력", value=st.session_state["selected_target"])
    if st.button("개별 종목 분석", use_container_width=True) and manual_target.strip():
        st.session_state["selected_target"] = manual_target.strip()

    st.divider()
    st.header("⚙️ 차트 및 지표 설정")
    history_years = st.selectbox("차트 과거 데이터 조회 기간", [1, 2, 3, 5], index=2, format_func=lambda x: f"최근 {x}년")
    with st.expander("🔧 지표 수치 직접 변경", expanded=False):
        hma_period = st.number_input("HMA 기간", 3, 60, 9, 1)
        bb_period = st.number_input("볼린저밴드 기간", 5, 60, 20, 1)
        bb_std = st.number_input("볼린저밴드 표준편차(σ)", 1.0, 4.0, 2.0, 0.5)
        macd_fast = st.number_input("MACD 단기", 2, 50, 12, 1)
        macd_slow = st.number_input("MACD 장기", 5, 100, 26, 1)
        macd_sig = st.number_input("MACD 시그널", 2, 30, 9, 1)
        adx_period = st.number_input("ADX 기간", 5, 50, 14, 1)
        stoch_k = st.number_input("스토캐스틱 Fast %K", 5, 50, 12, 1)
        stoch_smooth_k = st.number_input("스토캐스틱 Slow %K", 1, 20, 5, 1)
        stoch_d = st.number_input("스토캐스틱 Slow %D", 1, 20, 5, 1)
        rsi_period = st.number_input("RSI 기간", 2, 50, 14, 1)
        rsi_sig = st.number_input("RSI 시그널 기간", 2, 30, 9, 1)

    params = {
        "hma_period": int(hma_period), "bb_period": int(bb_period), "bb_std": float(bb_std),
        "macd_fast": int(macd_fast), "macd_slow": int(macd_slow), "macd_sig": int(macd_sig),
        "adx_period": int(adx_period), "stoch_k": int(stoch_k), "stoch_smooth_k": int(stoch_smooth_k),
        "stoch_d": int(stoch_d), "rsi_period": int(rsi_period), "rsi_sig": int(rsi_sig),
    }

kp_ok = is_market_bullish("KOSPI", market_indices)
kq_ok = is_market_bullish("KOSDAQ", market_indices)
st.caption(
    f"🧭 **현재 시장 지수(20일선):** "
    f"KOSPI {'🟢 상승장' if kp_ok else '🔴 조정장'} | "
    f"KOSDAQ {'🟢 상승장' if kq_ok else '🔴 조정장'}"
)

if run_unified_btn:
    found = []
    chg_col = "ChangesRatio" if "ChangesRatio" in df_krx.columns else ("ChagesRatio" if "ChagesRatio" in df_krx.columns else None)

    if scan_mode == "🎯 고승률 실전 타점 스캐너":
        base_df = df_krx.copy()
        if "Amount" in base_df.columns:
            base_df = base_df[base_df["Amount"] >= et_min_amt_eok * 1_0000_0000]
        base_df = base_df[~base_df["Name"].str.contains("스팩|ETN|ETF|리츠", na=False)]
        candidates = base_df.sort_values(by="Amount", ascending=False).head(et_scan_count)

        start_et_day = (datetime.now() - timedelta(days=260)).strftime("%Y-%m-%d")
        prog = st.progress(0, text="고승률 실전 타점(지수필터+ATR) 분석 중...")
        total = len(candidates)

        for idx, (_, row) in enumerate(candidates.iterrows()):
            e_code, e_name = row["Code"], row["Name"]
            e_mkt = row["Market"] if "Market" in row else "KOSPI"
            chg_val = round(float(row[chg_col]), 2) if chg_col and pd.notna(row[chg_col]) else 0.0

            if et_use_market and not is_market_bullish(e_mkt, market_indices):
                prog.progress((idx + 1) / max(1, total), text=f"지수필터 제외: {e_name} ({e_mkt})")
                continue

            try:
                e_ohlcv = fdr.DataReader(e_code, start_et_day)
                if not e_ohlcv.empty and len(e_ohlcv) >= 65:
                    df_e = add_technical_indicators(e_ohlcv, params)
                    res_e = evaluate_entry_timing(df_e, vp_lookback=120, use_atr=et_use_atr)
                    if res_e and res_e["rr_ratio"] >= et_min_rr:
                        matched_tags = [t for t in et_filter_types if t in res_e["tags"]]
                        if matched_tags:
                            found.append({
                                "종목명": e_name,
                                "시장": e_mkt,
                                "코드": e_code,
                                "타점유형": res_e["tags"],
                                "현재가": int(e_ohlcv["Close"].iloc[-1]),
                                "등락률(%)": chg_val,
                                "20일이격(%)": res_e["disparity_20"],
                                "거래량배수": res_e["vol_ratio"],
                                "손절가": res_e["stop_loss"],
                                "손절폭(%)": f"-{res_e['risk_pct']}%",
                                "1차목표가": res_e["target_price"],
                                "손익비": res_e["rr_ratio"],
                                "포착근거": res_e["reasons"],
                            })
            except Exception:
                pass
            prog.progress((idx + 1) / max(1, total), text=f"실전 타점 스캔 ({idx + 1}/{total}): {e_name}")
        prog.empty()
        st.session_state["unified_mode_label"] = "🎯 고승률 실전 타점"
        st.session_state["unified_results"] = (
            pd.DataFrame(found).sort_values(by=["손익비", "거래량배수"], ascending=[False, False]).reset_index(drop=True)
            if found else pd.DataFrame()
        )

    elif scan_mode == "🔥 100점 스코어링 스캐너 (수급+추세+모멘텀)":
        base_df = df_krx.copy()
        if "Marcap" in base_df.columns:
            base_df = base_df[base_df["Marcap"] >= sc_min_marcap_eok * 1_0000_0000]
        if "Amount" in base_df.columns:
            base_df = base_df[base_df["Amount"] >= sc_min_amt_eok * 1_0000_0000]
        if chg_col:
            base_df = base_df[(base_df[chg_col] >= -3.0) & (base_df[chg_col] <= sc_max_chg)]

        base_df = base_df[~base_df["Name"].str.contains("스팩|ETN|ETF|리츠", na=False)]
        candidates = base_df.sort_values(by="Amount", ascending=False).head(sc_scan_count)

        kis_token_ok = get_kis_access_token() is not None
        st.caption(f"🔎 1차 필터 통과 후보: **{len(candidates)}개** | KIS REST API 토큰: **{'연결됨' if kis_token_ok else '미연결(수급대체 로직 사용)'}**")

        start_sc_day = (datetime.now() - timedelta(days=380)).strftime("%Y-%m-%d")
        prog = st.progress(0, text="100점 스코어링 정밀 분석 중...")
        total = len(candidates)
        all_scored = []

        for idx, (_, row) in enumerate(candidates.iterrows()):
            s_code, s_name = row["Code"], row["Name"]
            chg_val = round(float(row[chg_col]), 2) if chg_col and pd.notna(row[chg_col]) else 0.0
            try:
                s_ohlcv = fdr.DataReader(s_code, start_sc_day)
                if not s_ohlcv.empty and len(s_ohlcv) >= 120:
                    p_info = fetch_kis_price_info(s_code) if kis_token_ok else {}
                    inv_df = fetch_kis_investor_df(s_code) if kis_token_ok else pd.DataFrame()
                    if kis_token_ok:
                        time.sleep(0.08)
                    sc_res = calculate_stock_score(s_ohlcv, inv_df, p_info)
                    all_scored.append({
                        "종목명": s_name,
                        "코드": s_code,
                        "총점(100)": sc_res["total_score"],
                        "현재가": int(s_ohlcv["Close"].iloc[-1]),
                        "등락률(%)": chg_val,
                        "거래량비율(%)": sc_res["vol_ratio"],
                        "RSI(14)": sc_res["rsi"],
                        "손절가": sc_res["stop_loss"],
                        "1차목표가(+12%)": sc_res["target_price"],
                        "핵심근거": sc_res["reasons"],
                    })
            except Exception:
                pass
            prog.progress((idx + 1) / max(1, total), text=f"100점 스코어링 ({idx + 1}/{total}): {s_name}")
        prog.empty()

        found = [x for x in all_scored if x["총점(100)"] >= sc_min_score]
        if not found and all_scored:
            st.warning(f"{sc_min_score}점 이상 종목이 없어 점수 상위 10개 종목을 대신 표시합니다.")
            found = sorted(all_scored, key=lambda x: x["총점(100)"], reverse=True)[:10]

        st.session_state["unified_mode_label"] = "🔥 100점 스코어링"
        st.session_state["unified_results"] = (
            pd.DataFrame(found).sort_values(by=["총점(100)", "거래량비율(%)"], ascending=[False, False]).reset_index(drop=True)
            if found else pd.DataFrame()
        )

    elif scan_mode == "반등 초입 스캐너 (지표 기반)":
        candidates = df_krx.sort_values(by="Amount", ascending=False).head(reb_scan_count)
        start_day_scan = (datetime.now() - timedelta(days=180)).strftime("%Y-%m-%d")
        prog = st.progress(0, text="반등 초입 지표 계산 중...")
        total = len(candidates)
        for idx, (_, row) in enumerate(candidates.iterrows()):
            c_code, c_name = row["Code"], row["Name"]
            try:
                ohlcv_s = fdr.DataReader(c_code, start_day_scan)
                if not ohlcv_s.empty and len(ohlcv_s) >= 60:
                    df_ind = add_technical_indicators(ohlcv_s, params)
                    sigs, m_s = evaluate_rebound_signals(df_ind)
                    if len(sigs) >= reb_min_match:
                        found.append({
                            "종목명": c_name, "코드": c_code, "현재가": int(ohlcv_s["Close"].iloc[-1]),
                            "등락률(%)": round(float(row[chg_col]), 2) if chg_col and chg_col in row else 0.0,
                            "20일낙폭(%)": round(float(m_s["Drawdown_20"]), 1) if pd.notna(m_s["Drawdown_20"]) else None,
                            "일치 수": len(sigs), "포착 신호": ", ".join(sigs),
                            "스토캐스틱K": round(float(m_s["Stoch_K"]), 1) if pd.notna(m_s["Stoch_K"]) else None,
                            f"RSI{rsi_period}": round(float(m_s["RSI"]), 1) if pd.notna(m_s["RSI"]) else None,
                        })
            except Exception:
                pass
            prog.progress((idx + 1) / total, text=f"반등 초입 스캔 ({idx + 1}/{total}): {c_name}")
        prog.empty()
        st.session_state["unified_mode_label"] = "반등 초입"
        st.session_state["unified_results"] = pd.DataFrame(found).sort_values(by=["일치 수", "20일낙폭(%)"], ascending=[False, True]).reset_index(drop=True) if found else pd.DataFrame()

    elif scan_mode == "매물대·거래량 돌파/지지 검색":
        candidates = df_krx.sort_values(by="Amount", ascending=False).head(vp_scan_count)
        start_vp_day = (datetime.now() - timedelta(days=vp_lookback * 2 + 60)).strftime("%Y-%m-%d")
        prog = st.progress(0, text="매물대 및 거래량 분석 중...")
        total = len(candidates)
        for idx, (_, row) in enumerate(candidates.iterrows()):
            v_code, v_name = row["Code"], row["Name"]
            try:
                v_ohlcv = fdr.DataReader(v_code, start_vp_day)
                v_res = evaluate_vp_signal(v_ohlcv, vp_lookback, vp_bins, vp_vol_mult)
                if v_res and v_res["vol_ratio"] >= vp_vol_mult:
                    if (not only_breakout) or any(s in ["POC 상향돌파", "POC 지지·양봉"] for s in v_res["signals"]):
                        found.append({"종목명": v_name, "코드": v_code, "현재가": int(v_ohlcv["Close"].iloc[-1]), "등락률(%)": round(float(row[chg_col]), 2) if chg_col and chg_col in row else 0.0, "최대매물대(POC)": v_res["poc_price"], "POC 대비(%)": v_res["dist_poc_pct"], "거래량배수": v_res["vol_ratio"], "포착 신호": ", ".join(v_res["signals"])})
            except Exception:
                pass
            prog.progress((idx + 1) / total, text=f"매물대 스캔 ({idx + 1}/{total}): {v_name}")
        prog.empty()
        st.session_state["unified_mode_label"] = "매물대·거래량"
        st.session_state["unified_results"] = pd.DataFrame(found).sort_values(by="거래량배수", ascending=False).reset_index(drop=True) if found else pd.DataFrame()

    else:
        candidates = df_krx[df_krx["Amount"] >= sw_min_amount_eok * 1_0000_0000].sort_values(by="Amount", ascending=False).head(sw_scan_count)
        start_sw_day = (datetime.now() - timedelta(days=340)).strftime("%Y-%m-%d")
        prog = st.progress(0, text="단기 스윙 조건 스캔 중...")
        total = len(candidates)
        for idx, (_, row) in enumerate(candidates.iterrows()):
            s_code, s_name = row["Code"], row["Name"]
            try:
                s_ohlcv = fdr.DataReader(s_code, start_sw_day)
                s_res = evaluate_short_swing(s_ohlcv, vol_mult=sw_vol_mult, pullback_margin=0.03, vcp_max_range=sw_vcp_range, strict_200ma=sw_strict_200)
                if s_res and ((not sw_min_rr) or (s_res["rr_ratio"] >= 1.5)):
                    found.append({"종목명": s_name, "코드": s_code, "현재가": int(s_ohlcv["Close"].iloc[-1]), "등락률(%)": round(float(row[chg_col]), 2) if chg_col and chg_col in row else 0.0, "거래대금(억)": round(float(row["Amount"]) / 1_0000_0000, 0), "거래량배수": s_res["vol_ratio"], "타점 패턴": s_res["patterns"], "기준손절가(5일저점)": s_res["stop_loss"], "손절폭(%)": f"-{s_res['risk_pct']}%", "목표가(60일고점/+8%)": s_res["target_price"], "손익비": s_res["rr_ratio"]})
            except Exception:
                pass
            prog.progress((idx + 1) / max(1, total), text=f"스윙 스캔 ({idx + 1}/{total}): {s_name}")
        prog.empty()
        st.session_state["unified_mode_label"] = "3~5일 단기 스윙"
        st.session_state["unified_results"] = pd.DataFrame(found).sort_values(by=["손익비", "거래대금(억)"], ascending=[False, False]).reset_index(drop=True) if found else pd.DataFrame()

if st.session_state["unified_results"] is not None:
    u_df = st.session_state["unified_results"]
    u_label = st.session_state["unified_mode_label"]
    with st.expander(f"🔥 [{u_label}] 검색 결과 (총 {len(u_df)}개) — 행 클릭 시 차트 변경", expanded=True):
        if not u_df.empty:
            u_event = st.dataframe(u_df, use_container_width=True, hide_index=True, on_select="rerun", selection_mode="single-row", key="unified_table")
            if u_event.selection.rows:
                clicked_name = u_df.iloc[u_event.selection.rows[0]]["종목명"]
                if st.session_state["selected_target"] != clicked_name:
                    st.session_state["selected_target"] = clicked_name
                    st.rerun()
        else:
            st.info(f"[{u_label}] 조건에 맞는 종목이 없습니다. 왼쪽 사이드바에서 조건을 완화해 보세요.")
    st.divider()

# --- 개별 종목 상세 분석 ---
target = st.session_state["selected_target"]
if target:
    match = df_krx[df_krx["Code"] == target] if target.isdigit() else df_krx[df_krx["Name"] == target]
    if match.empty:
        st.error(f"'{target}' 종목을 찾을 수 없습니다. 정확한 종목명이나 6자리 코드를 입력해 주세요.")
        st.stop()

    code, name, market = match["Code"].iloc[0], match["Name"].iloc[0], match["Market"].iloc[0]
    marcap = int(match["Marcap"].iloc[0]) // 100000000 if ("Marcap" in match.columns and pd.notna(match["Marcap"].iloc[0])) else 0

    start_kis_websocket(code)
    start_day = (datetime.now() - timedelta(days=365 * history_years)).strftime("%Y-%m-%d")
    ohlcv = fdr.DataReader(code, start_day)
    if ohlcv.empty or len(ohlcv) < 60:
        st.warning("충분한 시세 데이터를 불러오지 못했습니다.")
        st.stop()

    df_daily_ind = add_technical_indicators(ohlcv, params)
    df_daily_ind, bt_stats = analyze_past_rebound_patterns(df_daily_ind, forward_days=5, target_pct=2.0)
    sigs, m = evaluate_rebound_signals(df_daily_ind)

    last_close, prev_close = int(df_daily_ind["Close"].iloc[-1]), int(df_daily_ind["Close"].iloc[-2])
    chg_val = last_close - prev_close
    chg_pct = (chg_val / prev_close) * 100
    chg_color = "#e53935" if chg_val > 0 else ("#1e88e5" if chg_val < 0 else "#424242")
    low3_stop = round_to_krx_tick(float(m["Low_3"])) if pd.notna(m["Low_3"]) else round_to_krx_tick(last_close * 0.96)

    render_live_header(code, name, market, marcap, last_close, chg_val, chg_pct)

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("20일 낙폭", f"{m['Drawdown_20']:.1f}%")
    col2.metric("손절가(3일저점)", f"{low3_stop:,}원")
    col3.metric("목표가(+8%)", f"{round_to_krx_tick(last_close * 1.08):,}원")
    col4.metric("수급배수(5일)", f"{m['Vol_Ratio5']:.2f}배")

    b1, b2, b3 = st.columns(3)
    b1.metric(f"과거 반등 승률({history_years}년·5일)", f"{bt_stats['win_rate']:.1f}%", f"성공 {bt_stats['success_cnt']} / {bt_stats['total_cnt']}회")
    b2.metric("5일 평균 수익률", f"{bt_stats['avg_ret']:+.2f}%")
    b3.metric("반등 패턴 조건", "RSI≤35 · 스토캐 · 5일선")

    et_curr = evaluate_entry_timing(df_daily_ind, vp_lookback=120, use_atr=True)
    if et_curr:
        st.success(
            f"🎯 **실전 타점 포착 [{et_curr['tags']}]:** {et_curr['reasons']} "
            f"| 손절가(ATR) {et_curr['stop_loss']:,}원 (-{et_curr['risk_pct']}%) "
            f"| 1차목표가 {et_curr['target_price']:,}원 (손익비 1:{et_curr['rr_ratio']})"
        )
    elif sigs:
        st.info(f"ℹ️ **보조 매수신호 ({len(sigs)}개):** " + " | ".join(sigs))
    else:
        st.info("ℹ️ 현재 기준으로 뚜렷한 3대 실전 타점(눌림목/POC돌파/낙폭반등)이 포착되지 않았습니다.")

    tab1, tab3, tab4, tab5, tab6 = st.tabs([
        "📉 1. MTS 통합 차트",
        "📊 2. 기본적 분석 (DART)",
        "🧠 3. 심리적 분석 (뉴스)",
        "🧪 4. 100점 백테스팅",
        "🎯 5. 3대 타점 백테스팅",
    ])

    with tab1:
        ctrl1, ctrl2 = st.columns([1.0, 2.2])
        with ctrl1:
            timeframe = st.radio("봉 주기", ["일", "주", "월"], horizontal=True, label_visibility="collapsed")
        with ctrl2:
            period_label = st.radio(
                "표시 기간",
                ["1개월", "3개월", "6개월", "1년", "전체"],
                index=2,
                horizontal=True,
                label_visibility="collapsed",
            )
        show_opts = st.multiselect(
            "보조 표시",
            ["이평선(5·10·20·60)", "볼린저밴드", "HMA", "매물대(VP) 배경", "돌파 화살표", "과거 반등 지점"],
            default=["이평선(5·10·20·60)", "볼린저밴드", "HMA", "매물대(VP) 배경", "돌파 화살표", "과거 반등 지점"],
            label_visibility="collapsed",
        )

        tf_ohlcv = resample_ohlcv(ohlcv, timeframe)
        tf_df = add_technical_indicators(tf_ohlcv, params) if len(tf_ohlcv) >= 30 else df_daily_ind.copy()
        tf_df, _ = analyze_past_rebound_patterns(tf_df, forward_days=5, target_pct=2.0)

        total_len = len(tf_df)
        period_bars = (
            {"1개월": 22, "3개월": 65, "6개월": 125, "1년": 250, "전체": total_len}[period_label]
            if timeframe == "일"
            else (
                {"1개월": 5, "3개월": 13, "6개월": 26, "1년": 52, "전체": total_len}[period_label]
                if timeframe == "주"
                else {"1개월": 3, "3개월": 6, "6개월": 12, "1년": 24, "전체": total_len}[period_label]
            )
        )
        default_start = max(0, total_len - period_bars)
        default_end = total_len - 1
        x_labels = tf_df.index.strftime("%y-%m-%d")
        visible_df = tf_df.iloc[default_start : default_end + 1]

        hi_pos, lo_pos = visible_df["High"].idxmax(), visible_df["Low"].idxmin()
        hi_val, lo_val = float(visible_df.loc[hi_pos, "High"]), float(visible_df.loc[lo_pos, "Low"])
        curr_price = float(tf_df["Close"].iloc[-1])

        y_pad = (hi_val - lo_val) * 0.08 if hi_val > lo_val else curr_price * 0.05
        y_min_price = max(0, lo_val - y_pad)
        y_max_price = hi_val + y_pad

        fig = make_subplots(
            rows=6,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.03,
            row_heights=[0.42, 0.11, 0.12, 0.12, 0.11, 0.12],
            subplot_titles=(
                "",
                "거래량",
                f"MACD ({macd_fast},{macd_slow},{macd_sig})",
                f"ADX ({adx_period})",
                f"스토캐스틱 Slow ({stoch_k},{stoch_smooth_k},{stoch_d})",
                f"RSI ({rsi_period}) / Signal ({rsi_sig})",
            ),
        )

        if "매물대(VP) 배경" in show_opts:
            vp_bg = calc_volume_profile(visible_df, bins=20)
            if vp_bg is not None:
                vdf = vp_bg["vp_df"]
                max_v = vp_bg["max_vol"]
                vis_len = len(visible_df)
                if max_v > 0 and vis_len > 0:
                    for _, vrow in vdf.iterrows():
                        ratio = float(vrow["volume"]) / max_v
                        bar_width = max(1, int(round(ratio * vis_len * 0.38)))
                        x0_idx = max(default_start, default_end - bar_width)
                        fill_c = "rgba(229,57,53,0.22)" if vrow["is_poc"] else "rgba(30,136,229,0.14)"
                        line_c = "rgba(229,57,53,0.45)" if vrow["is_poc"] else "rgba(30,136,229,0.20)"
                        fig.add_shape(
                            type="rect",
                            xref="x",
                            yref="y",
                            x0=x_labels[x0_idx],
                            x1=x_labels[default_end],
                            y0=float(vrow["low"]),
                            y1=float(vrow["high"]),
                            fillcolor=fill_c,
                            line=dict(color=line_c, width=0.5),
                            layer="below",
                            row=1,
                            col=1,
                        )
                    fig.add_hline(
                        y=vp_bg["poc_price"],
                        line_dash="dot",
                        line_color="rgba(229,57,53,0.65)",
                        line_width=1.1,
                        annotation_text=f"POC {int(round(vp_bg['poc_price'])):,}원",
                        annotation_position="top left",
                        annotation_font=dict(color="#e53935", size=11),
                        row=1,
                        col=1,
                    )

        if "볼린저밴드" in show_opts:
            fig.add_trace(go.Scatter(x=x_labels, y=tf_df["BB_Upper"], mode="lines", name="BB상단", line=dict(color="rgba(120,144,156,0.65)", width=1, dash="dot"), hovertemplate="BB상단: %{y:,.0f}원<extra></extra>"), row=1, col=1)
            fig.add_trace(go.Scatter(x=x_labels, y=tf_df["BB_Lower"], mode="lines", name="BB하단", line=dict(color="rgba(120,144,156,0.65)", width=1, dash="dot"), fill="tonexty", fillcolor="rgba(226,232,240,0.35)", hovertemplate="BB하단: %{y:,.0f}원<extra></extra>"), row=1, col=1)

        candle_hover = [
            f"시가: {o:,.0f}원<br>고가: {h:,.0f}원<br>저가: {l:,.0f}원<br>종가: {c:,.0f}원"
            for o, h, l, c in zip(tf_df["Open"], tf_df["High"], tf_df["Low"], tf_df["Close"])
        ]
        fig.add_trace(
            go.Candlestick(
                x=x_labels,
                open=tf_df["Open"],
                high=tf_df["High"],
                low=tf_df["Low"],
                close=tf_df["Close"],
                increasing_line_color="#e53935",
                increasing_fillcolor="#e53935",
                decreasing_line_color="#1e88e5",
                decreasing_fillcolor="#1e88e5",
                name="일봉/캔들",
                text=candle_hover,
                hoverinfo="x+text+name",
            ),
            row=1,
            col=1,
        )

        if "이평선(5·10·20·60)" in show_opts:
            for col_name, color in [("MA5", "#ff8f00"), ("MA10", "#00897b"), ("MA20", "#d81b60"), ("MA60", "#5e35b1")]:
                fig.add_trace(go.Scatter(x=x_labels, y=tf_df[col_name], mode="lines", name=col_name, line=dict(color=color, width=1.3), hovertemplate=f"{col_name}: %{{y:,.0f}}원<extra></extra>"), row=1, col=1)
        if "HMA" in show_opts:
            add_hma_colored_traces(fig, tf_df, x_labels, hma_period=hma_period, row=1, col=1)
        if "과거 반등 지점" in show_opts:
            if tf_df["Rebound_Success"].any():
                fig.add_trace(go.Scatter(x=x_labels[tf_df["Rebound_Success"]], y=tf_df["Low"][tf_df["Rebound_Success"]] * 0.96, mode="markers", name="과거반등 성공", marker=dict(symbol="diamond", size=10, color="#00b050", line=dict(width=1, color="white")), hovertemplate="과거반등 성공: %{y:,.0f}원<extra></extra>"), row=1, col=1)
            if tf_df["Rebound_Fail"].any():
                fig.add_trace(go.Scatter(x=x_labels[tf_df["Rebound_Fail"]], y=tf_df["Low"][tf_df["Rebound_Fail"]] * 0.96, mode="markers", name="과거반등 실패", marker=dict(symbol="x", size=9, color="#64748b", line=dict(width=1.5)), hovertemplate="과거반등 실패: %{y:,.0f}원<extra></extra>"), row=1, col=1)

        if "돌파 화살표" in show_opts:
            ma_up, ma_dn = get_cross_points(tf_df["MA5"], tf_df["MA20"])
            if ma_up.any():
                fig.add_trace(go.Scatter(x=x_labels[ma_up], y=tf_df["Low"][ma_up] * 0.97, mode="markers", name="이평 상향(5>20)", marker=dict(symbol="triangle-up", size=10, color="#e53935"), hovertemplate="이평 상향(5>20): %{y:,.0f}원<extra></extra>"), row=1, col=1)
            if ma_dn.any():
                fig.add_trace(go.Scatter(x=x_labels[ma_dn], y=tf_df["High"][ma_dn] * 1.03, mode="markers", name="이평 하향(5<20)", marker=dict(symbol="triangle-down", size=10, color="#1e88e5"), hovertemplate="이평 하향(5<20): %{y:,.0f}원<extra></extra>"), row=1, col=1)

        fig.add_hline(y=curr_price, line_dash="dash", line_color=chg_color, line_width=1, annotation_text=f" {int(round(curr_price)):,}원", annotation_position="right", annotation_font=dict(color="white", size=11), annotation_bgcolor=chg_color, row=1, col=1)
        fig.add_annotation(x=hi_pos.strftime("%y-%m-%d"), y=hi_val, text=f"최고 {int(round(hi_val)):,}원", showarrow=True, arrowhead=2, arrowcolor="#e53935", ax=0, ay=-22, font=dict(color="#e53935", size=11), row=1, col=1)
        fig.add_annotation(x=lo_pos.strftime("%y-%m-%d"), y=lo_val, text=f"최저 {int(round(lo_val)):,}원", showarrow=True, arrowhead=2, arrowcolor="#1e88e5", ax=0, ay=22, font=dict(color="#1e88e5", size=11), row=1, col=1)

        fig.add_trace(go.Bar(x=x_labels, y=tf_df["Volume"], name="거래량", marker_color=["#e53935" if c >= o else "#1e88e5" for o, c in zip(tf_df["Open"], tf_df["Close"])], showlegend=False, hovertemplate="거래량: %{y:,.0f}주<extra></extra>"), row=2, col=1)
        fig.add_trace(go.Scatter(x=x_labels, y=tf_df["Volume"].rolling(20).mean(), mode="lines", name="거래량 20일평균", line=dict(color="#ff8f00", width=1.2), showlegend=False, hovertemplate="거래량 20일평균: %{y:,.0f}주<extra></extra>"), row=2, col=1)

        fig.add_trace(go.Bar(x=x_labels, y=tf_df["MACD_Hist"], name="MACD 오실레이터", marker_color=["#e53935" if v >= 0 else "#1e88e5" for v in tf_df["MACD_Hist"].fillna(0)], opacity=0.35, showlegend=False, hovertemplate="오실레이터: %{y:,.2f}<extra></extra>"), row=3, col=1)
        fig.add_trace(go.Scatter(x=x_labels, y=tf_df["MACD"], mode="lines", name="MACD", line=dict(color="#e53935", width=1.4), showlegend=False, hovertemplate="MACD: %{y:,.2f}<extra></extra>"), row=3, col=1)
        fig.add_trace(go.Scatter(x=x_labels, y=tf_df["MACD_Signal"], mode="lines", name="MACD Signal", line=dict(color="#1e88e5", width=1.4), showlegend=False, hovertemplate="Signal: %{y:,.2f}<extra></extra>"), row=3, col=1)
        fig.add_hline(y=0, line_dash="dot", line_color="#94a3b8", line_width=0.9, row=3, col=1)
        if "돌파 화살표" in show_opts:
            m_span = visible_df["MACD"].max() - visible_df["MACD"].min()
            m_off = m_span * 0.14 if pd.notna(m_span) and m_span > 0 else 10
            m_up, m_dn = get_cross_points(tf_df["MACD"], tf_df["MACD_Signal"])
            if m_up.any():
                fig.add_trace(go.Scatter(x=x_labels[m_up], y=tf_df["MACD"][m_up] - m_off, mode="markers", name="MACD 골든크로스", marker=dict(symbol="triangle-up", size=10, color="#e53935"), showlegend=False, hovertemplate="MACD 골든크로스<extra></extra>"), row=3, col=1)
            if m_dn.any():
                fig.add_trace(go.Scatter(x=x_labels[m_dn], y=tf_df["MACD"][m_dn] + m_off, mode="markers", name="MACD 데드크로스", marker=dict(symbol="triangle-down", size=10, color="#1e88e5"), showlegend=False, hovertemplate="MACD 데드크로스<extra></extra>"), row=3, col=1)

        fig.add_trace(go.Scatter(x=x_labels, y=tf_df["ADX"], mode="lines", name="ADX", line=dict(color="#ff8f00", width=1.5), showlegend=False, hovertemplate="ADX: %{y:.2f}<extra></extra>"), row=4, col=1)
        fig.add_trace(go.Scatter(x=x_labels, y=tf_df["Plus_DI"], mode="lines", name="+DI", line=dict(color="#e53935", width=1.3), showlegend=False, hovertemplate="+DI: %{y:.2f}<extra></extra>"), row=4, col=1)
        fig.add_trace(go.Scatter(x=x_labels, y=tf_df["Minus_DI"], mode="lines", name="-DI", line=dict(color="#1e88e5", width=1.3), showlegend=False, hovertemplate="-DI: %{y:.2f}<extra></extra>"), row=4, col=1)
        if "돌파 화살표" in show_opts:
            a_up, a_dn = get_cross_points(tf_df["Plus_DI"], tf_df["Minus_DI"])
            if a_up.any():
                fig.add_trace(go.Scatter(x=x_labels[a_up], y=(tf_df["Plus_DI"][a_up] - 7.0).clip(lower=1), mode="markers", name="DI 상향(+DI>-DI)", marker=dict(symbol="triangle-up", size=10, color="#e53935"), showlegend=False, hovertemplate="DI 상향돌파<extra></extra>"), row=4, col=1)
            if a_dn.any():
                fig.add_trace(go.Scatter(x=x_labels[a_dn], y=tf_df["Plus_DI"][a_dn] + 7.0, mode="markers", name="DI 하향(+DI<-DI)", marker=dict(symbol="triangle-down", size=10, color="#1e88e5"), showlegend=False, hovertemplate="DI 하향돌파<extra></extra>"), row=4, col=1)

        fig.add_trace(go.Scatter(x=x_labels, y=tf_df["Stoch_K"], mode="lines", name="스토캐스틱 %K", line=dict(color="#e53935", width=1.4), showlegend=False, hovertemplate="Slow %%K: %{y:.2f}<extra></extra>"), row=5, col=1)
        fig.add_trace(go.Scatter(x=x_labels, y=tf_df["Stoch_D"], mode="lines", name="스토캐스틱 %D", line=dict(color="#1e88e5", width=1.4), showlegend=False, hovertemplate="Slow %%D: %{y:.2f}<extra></extra>"), row=5, col=1)
        fig.add_hline(y=80, line_dash="dash", line_color="rgba(229,57,53,0.6)", line_width=1, row=5, col=1)
        fig.add_hline(y=20, line_dash="dash", line_color="rgba(0,176,80,0.7)", line_width=1, row=5, col=1)
        if "돌파 화살표" in show_opts:
            s_up, s_dn = get_cross_points(tf_df["Stoch_K"], tf_df["Stoch_D"])
            if s_up.any():
                fig.add_trace(go.Scatter(x=x_labels[s_up], y=(tf_df["Stoch_K"][s_up] - 10.0).clip(lower=-4), mode="markers", name="스토캐 상향돌파", marker=dict(symbol="triangle-up", size=10, color="#e53935"), showlegend=False, hovertemplate="스토캐 상향돌파<extra></extra>"), row=5, col=1)
            if s_dn.any():
                fig.add_trace(go.Scatter(x=x_labels[s_dn], y=(tf_df["Stoch_K"][s_dn] + 10.0).clip(upper=104), mode="markers", name="스토캐 하향돌파", marker=dict(symbol="triangle-down", size=10, color="#1e88e5"), showlegend=False, hovertemplate="스토캐 하향돌파<extra></extra>"), row=5, col=1)

        fig.add_trace(go.Scatter(x=x_labels, y=tf_df["RSI"], mode="lines", name="RSI", line=dict(color="#7e57c2", width=1.6), showlegend=False, hovertemplate="RSI: %{y:.2f}<extra></extra>"), row=6, col=1)
        fig.add_trace(go.Scatter(x=x_labels, y=tf_df["RSI_Signal"], mode="lines", name="RSI Signal", line=dict(color="#ff8f00", width=1.4), showlegend=False, hovertemplate="RSI Signal: %{y:.2f}<extra></extra>"), row=6, col=1)
        fig.add_hline(y=70, line_dash="dash", line_color="rgba(229,57,53,0.6)", line_width=1, row=6, col=1)
        fig.add_hline(y=30, line_dash="dash", line_color="rgba(0,176,80,0.7)", line_width=1, row=6, col=1)
        if "돌파 화살표" in show_opts:
            r_up, r_dn = get_cross_points(tf_df["RSI"], tf_df["RSI_Signal"])
            if r_up.any():
                fig.add_trace(go.Scatter(x=x_labels[r_up], y=(tf_df["RSI"][r_up] - 9.0).clip(lower=-4), mode="markers", name="RSI 시그널 상향", marker=dict(symbol="triangle-up", size=10, color="#e53935"), showlegend=False, hovertemplate="RSI 시그널 상향<extra></extra>"), row=6, col=1)
            if r_dn.any():
                fig.add_trace(go.Scatter(x=x_labels[r_dn], y=(tf_df["RSI"][r_dn] + 9.0).clip(upper=104), mode="markers", name="RSI 시그널 하향", marker=dict(symbol="triangle-down", size=10, color="#1e88e5"), showlegend=False, hovertemplate="RSI 시그널 하향<extra></extra>"), row=6, col=1)

        # 모바일 MTS 레이아웃: 상단 가로 범례(겹침 방지) + dragmode="pan"
        fig.update_layout(
            height=1350,
            paper_bgcolor="#ffffff",
            plot_bgcolor="#ffffff",
            hovermode="x unified",
            dragmode="pan",
            xaxis_rangeslider_visible=False,
            margin=dict(l=8, r=55, t=95, b=20),
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.01,
                xanchor="left",
                x=0,
                font=dict(size=10),
                entrywidth=110,
                entrywidthmode="pixels",
            ),
            showlegend=True,
        )
        for r in range(1, 7):
            fig.update_xaxes(
                type="category",
                range=[default_start, default_end],
                matches="x",
                showgrid=True,
                gridcolor="#edf2f7",
                showspikes=True,
                spikemode="across",
                spikesnap="cursor",
                spikedash="dash",
                spikecolor="#64748b",
                spikethickness=1,
                row=r,
                col=1,
            )
            fig.update_yaxes(
                side="right",
                showgrid=True,
                gridcolor="#edf2f7",
                showspikes=False,
                fixedrange=True,
                row=r,
                col=1,
            )

        fig.update_yaxes(range=[y_min_price, y_max_price], row=1, col=1)
        vol_max = float(visible_df["Volume"].max())
        if vol_max > 0:
            fig.update_yaxes(range=[0, vol_max * 1.15], row=2, col=1)

        fig.update_xaxes(tickangle=-45, row=6, col=1)
        fig.update_yaxes(range=[-5, 105], row=5, col=1)
        fig.update_yaxes(range=[-5, 105], row=6, col=1)
        render_plotly_with_full_crosshair(fig, height=1350)

    with tab3:
        st.subheader("최근 DART 공시 (60일)")
        if dart:
            try:
                df_dart = dart.list(code, start=(datetime.now() - timedelta(days=60)).strftime("%Y-%m-%d"))
                if df_dart is not None and not df_dart.empty:
                    disp_df = df_dart[["rcept_dt", "report_nm", "flr_nm", "rcept_no"]].head(15).copy()
                    disp_df["원문 링크"] = disp_df["rcept_no"].apply(lambda x: f"https://dart.fss.or.kr/dsaf001/main.do?rcpNo={x}")
                    st.dataframe(disp_df[["rcept_dt", "report_nm", "flr_nm", "원문 링크"]], column_config={"rcept_dt": "접수일", "report_nm": "공시명", "flr_nm": "제출인", "원문 링크": st.column_config.LinkColumn("공시 원문", display_text="내용 보기")}, use_container_width=True, hide_index=True)
                else:
                    st.info("최근 60일 내 주요 DART 공시가 없습니다.")
            except Exception as e:
                st.warning(f"DART 공시 조회 오류: {e}")
        else:
            st.warning("DART_API_KEY가 설정되어 있지 않습니다.")

    with tab4:
        st.subheader("최신 뉴스 및 투자 심리 간이 진단")
        headers = {"User-Agent": "Mozilla/5.0"}
        news_items = []
        try:
            res = requests.get(f"https://finance.naver.com/item/news_news.nhn?code={code}", headers=headers, timeout=10)
            res.encoding = "euc-kr"
            soup = BeautifulSoup(res.text, "html.parser")
            for t in soup.select("td.title a")[:10]:
                href = t.get("href", "")
                news_items.append((t.text.strip(), href if href.startswith("http") else f"https://finance.naver.com{href}"))
        except Exception:
            pass
        if not news_items:
            try:
                res_rss = requests.get(f"https://news.google.com/rss/search?q={quote(name + ' 주가')}&hl=ko&gl=KR&ceid=KR:ko", headers=headers, timeout=10)
                soup_rss = BeautifulSoup(res_rss.text, "xml")
                for item in soup_rss.select("item")[:10]:
                    if item.title and item.link:
                        news_items.append((item.title.text.strip(), item.link.text.strip()))
            except Exception:
                pass
        pos_words = ["상승", "급등", "신고가", "수주", "계약", "호조", "흑자", "성장", "돌파", "기대", "상향", "매수", "반등", "회복", "개선", "최고"]
        neg_words = ["하락", "급락", "적자", "우려", "악재", "하향", "감소", "부진", "둔화", "리스크", "매도", "유상증자", "손실", "급감"]
        pos_cnt = sum(sum(1 for w in pos_words if w in title_text) for title_text, _ in news_items)
        neg_cnt = sum(sum(1 for w in neg_words if w in title_text) for title_text, _ in news_items)
        sentiment_ratio = (pos_cnt / (pos_cnt + neg_cnt)) * 100 if (pos_cnt + neg_cnt) > 0 else 50
        st.progress(int(sentiment_ratio), text=f"뉴스 긍정 심리 지수: {sentiment_ratio:.0f}% (긍정 {pos_cnt}건 / 부정 {neg_cnt}건)")
        for title_text, link in news_items:
            st.markdown(f"- [{title_text}]({link})")

    with tab5:
        st.subheader(f"🧪 {name} ({code}) — 100점 로직 백테스팅 (6개월)")
        st.caption("※ t일 종가로 점수를 계산하고, t+1일 시가에 매수하며 거래비용(0.25%)을 차감합니다.")
        bt_c1, bt_c2 = st.columns(2)
        with bt_c1:
            bt_thresh = st.slider("진입 기준 점수", 35, 80, 50, step=5, key="bt_thresh")
        with bt_c2:
            bt_hold = st.selectbox("최대 보유 기간(거래일)", [5, 10, 20], index=1, format_func=lambda x: f"{x}거래일", key="bt_hold")

        trades, bt_sum = run_100pt_backtest(ohlcv, score_threshold=bt_thresh, hold_days=bt_hold)
        if "message" in bt_sum:
            st.info(bt_sum["message"])
        else:
            k1, k2, k3, k4, k5 = st.columns(5)
            k1.metric("총 매매 횟수", f"{bt_sum['total_trades']}회")
            k2.metric("승률", f"{bt_sum['win_rate']}%")
            k3.metric("평균 수익률", f"{bt_sum['avg_ret']:+.2f}%")
            k4.metric("손익비(PF)", f"{bt_sum['profit_factor']}")
            k5.metric("누적 MDD", f"{bt_sum['mdd']}%")
            st.dataframe(pd.DataFrame(trades), use_container_width=True, hide_index=True)

    with tab6:
        st.subheader(f"🎯 {name} ({code}) — 고승률 3대 타점 백테스팅")
        st.caption("※ 지수 20일선 필터, ATR 변동성 손절/익절, +5% 분할 익절 후 본전 보호를 켜고 끄며 비교해 보세요.")

        opt1, opt2, opt3 = st.columns(3)
        with opt1:
            eb_use_mkt = st.checkbox("① 지수 20일선 상승장 필터", value=True, key="eb_use_mkt")
        with opt2:
            eb_use_atr = st.checkbox("② ATR 변동성 손절/목표가", value=True, key="eb_use_atr")
        with opt3:
            eb_use_ptp = st.checkbox("③ +5% 절반익절 + 본전보호", value=True, key="eb_use_ptp")

        eb1, eb2, eb3, eb4 = st.columns([1.4, 1.0, 1.0, 1.0])
        with eb1:
            eb_types = st.multiselect("테스트할 타점", ["눌림목", "POC돌파", "낙폭반등"], default=["눌림목", "POC돌파", "낙폭반등"], key="eb_types")
        with eb2:
            eb_lookback = st.selectbox("테스트 기간", [125, 250, 500], index=1, format_func=lambda x: f"최근 {x}거래일", key="eb_lookback")
        with eb3:
            eb_hold = st.selectbox("최대 보유일", [5, 10, 20], index=1, format_func=lambda x: f"{x}거래일", key="eb_hold")
        with eb4:
            eb_min_rr = st.slider("최소 손익비", 0.5, 3.0, 1.0, step=0.1, key="eb_min_rr")

        et_trades, et_sum, et_by_type = run_entry_timing_backtest(
            df_daily_ind,
            market_name=market,
            index_dict=market_indices,
            lookback_days=eb_lookback,
            hold_days=eb_hold,
            min_rr=eb_min_rr,
            selected_types=eb_types,
            use_market_filter=eb_use_mkt,
            use_atr=eb_use_atr,
            use_partial_tp=eb_use_ptp,
        )
        if "message" in et_sum:
            st.info(et_sum["message"])
        else:
            ek1, ek2, ek3, ek4, ek5 = st.columns(5)
            ek1.metric("총 매매 횟수", f"{et_sum['total_trades']}회")
            ek2.metric("승률", f"{et_sum['win_rate']}%")
            ek3.metric("평균 수익률", f"{et_sum['avg_ret']:+.2f}%")
            ek4.metric("손익비(PF)", f"{et_sum['profit_factor']}")
            ek5.metric("누적 MDD", f"{et_sum['mdd']}%")

            if not et_by_type.empty:
                st.markdown("#### 📊 타점 유형별 성과 비교")
                st.dataframe(et_by_type, use_container_width=True, hide_index=True)

            st.markdown("#### 📋 상세 매매 내역")
            st.dataframe(pd.DataFrame(et_trades), use_container_width=True, hide_index=True)
