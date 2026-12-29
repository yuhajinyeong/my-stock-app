from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from datetime import datetime, timedelta
import hashlib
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
import requests
import streamlit as st
import streamlit.components.v1 as components

try:
    import websocket
    WS_AVAILABLE = True
except ImportError:
    WS_AVAILABLE = False

st.set_page_config(
    page_title="한국 주식 통합 분석기 (모바일 MTS + Supabase 영구저장)",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="collapsed",
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(BASE_DIR, ".env"))


def get_secret_or_env(name: str, default=None):
    val = os.getenv(name)
    if val:
        return val
    try:
        if name in st.secrets:
            return st.secrets[name]
    except Exception:
        pass
    return default


DART_KEY = get_secret_or_env("DART_API_KEY")
KIS_APP_KEY = get_secret_or_env("KIS_APP_KEY")
KIS_APP_SECRET = get_secret_or_env("KIS_APP_SECRET")
KIS_BASE_URL = "https://openapi.koreainvestment.com:9443"

SETTINGS_PATH = os.path.join(BASE_DIR, "user_settings.json")
ALL_CHART_OPTS = [
    "이평선(5·10·20·60)",
    "볼린저밴드",
    "HMA",
    "반투명 매물대(POC)",
    "진입타점 마커",
    "매도타점 마커",
    "보조지표 화살표",
    "RSI",
    "MACD",
    "스토캐스틱",
    "ADX",
    "수급(외인·기관)",
]
DEFAULT_SETTINGS = {
    "favorites": ["삼성전자", "SK하이닉스"],
    "positions": {},
    "history_years": 3,
    "entry_sensitivity": "보통",
    "show_opts": ALL_CHART_OPTS.copy(),
    "timeframe": "일",
    "period_label": "3개월",
}

_DART_LOCK = threading.Lock()
_DART_CLIENT = None
_DART_TRIED = False


def get_dart():
    global _DART_CLIENT, _DART_TRIED
    if _DART_TRIED:
        return _DART_CLIENT
    with _DART_LOCK:
        if _DART_TRIED:
            return _DART_CLIENT
        _DART_TRIED = True
        if not DART_KEY:
            return None
        try:
            with ThreadPoolExecutor(max_workers=1) as ex:
                _DART_CLIENT = ex.submit(opendartreader.OpenDartReader, DART_KEY).result(timeout=8)
        except Exception:
            _DART_CLIENT = None
        return _DART_CLIENT


def get_supabase_creds():
    return get_secret_or_env("SUPABASE_URL"), get_secret_or_env("SUPABASE_KEY")


def make_user_key(username: str, pin: str) -> str:
    u = username.strip().lower()
    if not u:
        return "default"
    digest = hashlib.sha256(f"{u}:{pin.strip()}".encode("utf-8")).hexdigest()[:16]
    return f"{u}:{digest}"


def load_user_settings(user_id: str = "default") -> dict:
    url, key = get_supabase_creds()
    if url and key:
        try:
            endpoint = f"{str(url).rstrip('/')}/rest/v1/user_settings"
            headers = {"apikey": key, "Authorization": f"Bearer {key}"}
            params = {"user_id": f"eq.{user_id}", "select": "settings"}
            res = requests.get(endpoint, headers=headers, params=params, timeout=5)
            if res.status_code == 200:
                rows = res.json()
                if rows and isinstance(rows[0].get("settings"), dict):
                    merged = DEFAULT_SETTINGS.copy()
                    merged.update(rows[0]["settings"])
                    return merged
        except Exception:
            pass
    if user_id == "default" and os.path.exists(SETTINGS_PATH):
        try:
            with open(SETTINGS_PATH, "r", encoding="utf-8") as f:
                saved = json.load(f)
                merged = DEFAULT_SETTINGS.copy()
                merged.update(saved)
                return merged
        except Exception:
            pass
    return DEFAULT_SETTINGS.copy()


def save_user_settings(settings: dict, user_id: str = "default"):
    if user_id == "default":
        try:
            with open(SETTINGS_PATH, "w", encoding="utf-8") as f:
                json.dump(settings, f, ensure_ascii=False, indent=2)
        except Exception:
            pass
    url, key = get_supabase_creds()
    if url and key:
        try:
            endpoint = f"{str(url).rstrip('/')}/rest/v1/user_settings"
            headers = {
                "apikey": key,
                "Authorization": f"Bearer {key}",
                "Content-Type": "application/json",
                "Prefer": "resolution=merge-duplicates",
            }
            payload = {"user_id": user_id, "settings": settings}
            requests.post(endpoint, headers=headers, json=payload, timeout=5)
        except Exception:
            pass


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
    body = {"grant_type": "client_credentials", "appkey": app_key, "secretkey": app_secret}
    res = requests.post(url, headers={"content-type": "application/json; charset=utf-8"}, data=json.dumps(body), timeout=5)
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
        body = {"grant_type": "client_credentials", "appkey": KIS_APP_KEY, "appsecret": KIS_APP_SECRET}
        res = requests.post(url, headers={"content-type": "application/json; charset=utf-8"}, data=json.dumps(body), timeout=5)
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
        res = requests.get(url, headers=headers, params={"FID_COND_MRKT_DIV_CODE": "J", "FID_INPUT_ISCD": code}, timeout=5)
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
        res = requests.get(url, headers=headers, params={"FID_COND_MRKT_DIV_CODE": "J", "FID_INPUT_ISCD": code}, timeout=5)
        if res.status_code == 200:
            output = res.json().get("output", [])
            if output:
                return pd.DataFrame(output)
    except Exception:
        pass
    return pd.DataFrame()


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


def calc_investor_avg_prices(inv_df: pd.DataFrame) -> dict:
    periods = [("1주(5일)", 5), ("1개월(22일)", 22), ("3개월(65일)", 65)]
    if inv_df is None or inv_df.empty:
        return {
            "rows": [
                {"기간": lbl, "외인 순매수(주)": None, "외인 추정 평균단가": None, "기관 순매수(주)": None, "기관 추정 평균단가": None, "반영일수": 0}
                for lbl, _ in periods
            ],
            "available_days": 0,
        }
    d = inv_df.copy()
    if "stck_bsop_date" in d.columns:
        d = d.sort_values("stck_bsop_date", ascending=False).reset_index(drop=True)
    d["close_num"] = pd.to_numeric(d.get("stck_clpr", 0), errors="coerce").fillna(0.0)
    d["frgn_num"] = pd.to_numeric(d.get("frgn_ntby_qty", 0), errors="coerce").fillna(0.0)
    d["orgn_num"] = pd.to_numeric(d.get("orgn_ntby_qty", 0), errors="coerce").fillna(0.0)

    def _avg_buy(sub: pd.DataFrame, col: str):
        buy_sub = sub[(sub[col] > 0) & (sub["close_num"] > 0)]
        qty_sum = float(buy_sub[col].sum())
        if qty_sum <= 0:
            return None
        return round_to_krx_tick(float((buy_sub["close_num"] * buy_sub[col]).sum()) / qty_sum)

    rows = []
    for lbl, n_days in periods:
        sub = d.head(n_days)
        rows.append({
            "기간": lbl,
            "외인 순매수(주)": int(sub["frgn_num"].sum()),
            "외인 추정 평균단가": _avg_buy(sub, "frgn_num"),
            "기관 순매수(주)": int(sub["orgn_num"].sum()),
            "기관 추정 평균단가": _avg_buy(sub, "orgn_num"),
            "반영일수": len(sub),
        })
    return {"rows": rows, "available_days": len(d)}


@st.cache_data(ttl=86400, show_spinner=False)
def fetch_dart_company_profile(code: str) -> dict:
    dart = get_dart()
    if not dart:
        return {}
    try:
        info = dart.company(code)
        if not info:
            return {}
        return {
            "corp_name": info.get("corp_name", ""),
            "ceo_nm": info.get("ceo_nm", ""),
            "induty_code": info.get("induty_code", ""),
            "hm_url": info.get("hm_url", ""),
            "adres": info.get("adres", ""),
            "est_dt": info.get("est_dt", ""),
            "acc_mt": info.get("acc_mt", ""),
        }
    except Exception:
        return {}


@st.cache_data(ttl=86400, show_spinner=False)
def fetch_dart_financial_history(code: str, years: int = 5) -> pd.DataFrame:
    dart = get_dart()
    if not dart:
        return pd.DataFrame()
    current_year = datetime.now().year
    rows = []
    for y in range(current_year - 1, current_year - 1 - years, -1):
        try:
            fs = dart.finstate(code, y, reprt_code="11011")
            if fs is None or fs.empty:
                continue
            if "fs_div" in fs.columns:
                cfs = fs[fs["fs_div"] == "CFS"]
                fs = cfs if not cfs.empty else fs

            def get_amt(account_names, col="thstrm_amount"):
                for nm in account_names:
                    row = fs[fs["account_nm"].astype(str).str.contains(nm, na=False)]
                    if not row.empty and col in row.columns:
                        raw = str(row[col].iloc[0]).replace(",", "").strip()
                        try:
                            return float(raw)
                        except Exception:
                            pass
                return None

            rev = get_amt(["매출액", "영업수익"], "thstrm_amount")
            op = get_amt(["영업이익"], "thstrm_amount")
            op_prev = get_amt(["영업이익"], "frmtrm_amount")
            ni = get_amt(["당기순이익"], "thstrm_amount")
            debt = get_amt(["부채총계"], "thstrm_amount")
            equity = get_amt(["자본총계"], "thstrm_amount")

            op_growth = ((op - op_prev) / abs(op_prev) * 100.0) if (op is not None and op_prev not in (None, 0)) else None
            debt_ratio = (debt / equity * 100.0) if (debt is not None and equity and equity > 0) else None
            roe = (ni / equity * 100.0) if (ni is not None and equity and equity > 0) else None

            if any(v is not None for v in (rev, op, ni)):
                rows.append({
                    "사업연도": f"{y}년",
                    "매출액(억)": round(rev / 1e8, 0) if rev is not None else None,
                    "영업이익(억)": round(op / 1e8, 0) if op is not None else None,
                    "영업이익 증가율(%)": round(op_growth, 1) if op_growth is not None else None,
                    "당기순이익(억)": round(ni / 1e8, 0) if ni is not None else None,
                    "부채비율(%)": round(debt_ratio, 1) if debt_ratio is not None else None,
                    "ROE(%)": round(roe, 1) if roe is not None else None,
                })
        except Exception:
            continue
    return pd.DataFrame(rows)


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
    my_code = code

    def _run():
        try:
            if not mgr["approval_key"]:
                mgr["approval_key"] = fetch_kis_approval_key(KIS_APP_KEY, KIS_APP_SECRET)
            ws_url = "ws://ops.koreainvestment.com:21000"

            def on_open(ws):
                if mgr["current_code"] != my_code:
                    ws.close()
                    return
                mgr["connected"] = True
                mgr["error"] = None
                ws.send(json.dumps({
                    "header": {"approval_key": mgr["approval_key"], "custtype": "P", "tr_type": "1", "content-type": "utf-8"},
                    "body": {"input": {"tr_id": "H0STCNT0", "tr_key": my_code}},
                }))

            def on_message(ws, message):
                if mgr["current_code"] != my_code:
                    return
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
                                "price": price, "diff": diff, "rate": rate, "vol": acml_vol,
                                "time": f"{tr_time[:2]}:{tr_time[2:4]}:{tr_time[4:6]}", "ts": time.time(),
                            }
                        except Exception:
                            pass

            def on_error(ws, error):
                if mgr["current_code"] == my_code:
                    mgr["error"] = str(error)
                    mgr["connected"] = False

            def on_close(ws, close_status_code, close_msg):
                if mgr["current_code"] == my_code:
                    mgr["connected"] = False

            ws_app = websocket.WebSocketApp(ws_url, on_open=on_open, on_message=on_message, on_error=on_error, on_close=on_close)
            mgr["ws"] = ws_app
            ws_app.run_forever(ping_interval=30, ping_timeout=10)
        except Exception as e:
            if mgr["current_code"] == my_code:
                mgr["error"] = str(e)
                mgr["connected"] = False

    t = threading.Thread(target=_run, daemon=True)
    mgr["thread"] = t
    t.start()


def apply_live_price_to_df(df: pd.DataFrame, code: str) -> tuple[pd.DataFrame, str | None]:
    mgr = get_kis_manager()
    live = mgr["live_data"].get(code)
    if not live or df is None or df.empty:
        return df, None
    d = df.copy()
    today_ts = pd.Timestamp(datetime.now().date())
    p, v = float(live["price"]), float(live["vol"])
    if d.index[-1].date() == today_ts.date():
        idx = d.index[-1]
        d.loc[idx, "Close"] = p
        d.loc[idx, "High"] = max(float(d.loc[idx, "High"]), p)
        d.loc[idx, "Low"] = min(float(d.loc[idx, "Low"]), p)
        d.loc[idx, "Volume"] = max(float(d.loc[idx, "Volume"]), v)
    else:
        d = pd.concat([d, pd.DataFrame([{"Open": p, "High": p, "Low": p, "Close": p, "Volume": v}], index=[today_ts])])
    return d, live["time"]


st.markdown(
    """
<style>
    .stApp { background-color: #ffffff; color: #1a1f27; }
    [data-testid="stSidebar"] { background-color: #f7f9fc; }
    div[data-testid="stMetric"] {
        background-color: #f8fafc; border: 1px solid #e5e9f0;
        padding: 10px 12px; border-radius: 10px;
    }
    @media (max-width: 768px) {
        .block-container { padding-top: 1.0rem !important; padding-left: 0.5rem !important; padding-right: 0.5rem !important; }
        h1 { font-size: 1.3rem !important; }
    }
</style>
""",
    unsafe_allow_html=True,
)

for k, v in [
    ("user_id", "default"),
    ("user_label", "기본(공용)"),
    ("unified_results", None),
    ("unified_mode_label", ""),
    ("selected_target", "삼성전자"),
    ("current_page", "home"),
]:
    if k not in st.session_state:
        st.session_state[k] = v
if "user_settings" not in st.session_state:
    st.session_state["user_settings"] = load_user_settings(st.session_state["user_id"])


@st.cache_data(ttl=3600)
def get_krx_list():
    try:
        with ThreadPoolExecutor(max_workers=1) as ex:
            df = ex.submit(fdr.StockListing, "KRX").result(timeout=8)
            if df is not None and not df.empty:
                return df
    except (FuturesTimeoutError, Exception):
        pass
    return pd.DataFrame([
        {"Code": "005930", "Name": "삼성전자", "Market": "KOSPI", "Marcap": 0, "Amount": 0},
        {"Code": "000660", "Name": "SK하이닉스", "Market": "KOSPI", "Marcap": 0, "Amount": 0},
        {"Code": "035420", "Name": "NAVER", "Market": "KOSPI", "Marcap": 0, "Amount": 0},
        {"Code": "035720", "Name": "카카오", "Market": "KOSPI", "Marcap": 0, "Amount": 0},
        {"Code": "005380", "Name": "현대차", "Market": "KOSPI", "Marcap": 0, "Amount": 0},
        {"Code": "000270", "Name": "기아", "Market": "KOSPI", "Marcap": 0, "Amount": 0},
        {"Code": "373220", "Name": "LG에너지솔루션", "Market": "KOSPI", "Marcap": 0, "Amount": 0},
        {"Code": "207940", "Name": "삼성바이오로직스", "Market": "KOSPI", "Marcap": 0, "Amount": 0},
        {"Code": "068270", "Name": "셀트리온", "Market": "KOSPI", "Marcap": 0, "Amount": 0},
        {"Code": "247540", "Name": "에코프로비엠", "Market": "KOSDAQ", "Marcap": 0, "Amount": 0},
    ])


@st.cache_data(ttl=1800)
def get_market_index_data(start_date: str):
    out = {}
    for m_key, ticker in [("KOSPI", "KS11"), ("KOSDAQ", "KQ11")]:
        try:
            with ThreadPoolExecutor(max_workers=1) as ex:
                idx_df = ex.submit(fdr.DataReader, ticker, start_date).result(timeout=6)
            if idx_df is not None and not idx_df.empty and len(idx_df) >= 25:
                idx_df = idx_df.copy()
                idx_df["MA20"] = idx_df["Close"].rolling(20).mean()
                idx_df["Bullish"] = idx_df["Close"] >= idx_df["MA20"]
                out[m_key] = idx_df
        except (FuturesTimeoutError, Exception):
            pass
    return out


def is_market_bullish(market_name: str, index_dict: dict, ref_date=None) -> bool:
    m_key = "KOSDAQ" if "KOSDAQ" in str(market_name).upper() else "KOSPI"
    idx_df = index_dict.get(m_key)
    if idx_df is None or idx_df.empty:
        return True
    try:
        sub = idx_df[idx_df.index <= ref_date] if ref_date is not None else idx_df
        return bool(sub["Bullish"].iloc[-1]) if not sub.empty and pd.notna(sub["Bullish"].iloc[-1]) else True
    except Exception:
        return True


def resample_ohlcv(df, timeframe):
    if timeframe == "일":
        return df.copy()
    rule = "W-FRI" if timeframe == "주" else "ME"
    return df.resample(rule).agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}).dropna(subset=["Open", "Close"])


def calc_wma(series, period):
    weights = np.arange(1, period + 1)
    return series.rolling(period).apply(lambda x: np.dot(x, weights) / weights.sum(), raw=True)


def calc_hma(series, period=9):
    return calc_wma(2 * calc_wma(series, max(1, period // 2)) - calc_wma(series, period), max(1, int(np.sqrt(period))))


def calc_volume_profile(df, bins=20):
    price_min, price_max = df["Low"].min(), df["High"].max()
    if pd.isna(price_min) or pd.isna(price_max) or price_min >= price_max:
        return None
    edges = np.linspace(price_min, price_max, bins + 1)
    vol_by_bin = np.zeros(bins)
    typical_price = (df["High"] + df["Low"] + df["Close"]) / 3.0
    bin_idx = np.clip(np.digitize(typical_price, edges) - 1, 0, bins - 1)
    for i, vol in zip(bin_idx, df["Volume"]):
        vol_by_bin[i] += vol
    poc_idx = int(np.argmax(vol_by_bin))
    return {"poc_price": float(((edges[:-1] + edges[1:]) / 2)[poc_idx]), "poc_high": float(edges[poc_idx + 1])}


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
    dist_poc = ((curr["Close"] - poc) / poc) * 100
    signals = []
    if prev["Close"] <= poc_high and curr["Close"] > poc_high:
        signals.append("POC 상향돌파")
    elif -3.0 <= dist_poc <= 5.0 and curr["Close"] > curr["Open"]:
        signals.append("POC 지지·양봉")
    elif curr["Close"] > poc_high and dist_poc <= 15.0:
        signals.append("매물대 위 안착")
    if vol_ratio >= vol_mult:
        signals.append(f"거래량 {vol_ratio:.1f}배")
    if not signals:
        return None
    return {"poc_price": int(round(poc)), "dist_poc_pct": round(float(dist_poc), 1), "vol_ratio": round(float(vol_ratio), 2), "signals": signals}


def add_technical_indicators(df, params):
    df = df.copy()
    close, high, low = df["Close"], df["High"], df["Low"]
    df["MA5"] = close.rolling(5).mean()
    df["MA10"] = close.rolling(10).mean()
    df["MA20"] = close.rolling(20).mean()
    df["MA60"] = close.rolling(60).mean()
    bb_mid = close.rolling(params["bb_period"]).mean()
    bb_std = close.rolling(params["bb_period"]).std()
    df["BB_Upper"] = bb_mid + bb_std * params["bb_std"]
    df["BB_Lower"] = bb_mid - bb_std * params["bb_std"]
    df["HMA"] = calc_hma(close, params["hma_period"])
    df["HMA_Up"] = df["HMA"] >= df["HMA"].shift(1)

    delta = close.diff()
    gain = delta.where(delta > 0, 0).ewm(alpha=1 / params["rsi_period"], adjust=False).mean()
    loss = (-delta.where(delta < 0, 0)).ewm(alpha=1 / params["rsi_period"], adjust=False).mean()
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
    p_n = pd.Series(plus_dm, index=df.index).ewm(alpha=1 / adx_p, adjust=False).mean()
    m_n = pd.Series(minus_dm, index=df.index).ewm(alpha=1 / adx_p, adjust=False).mean()
    df["Plus_DI"] = 100 * (p_n / tr_n.replace(0, np.nan))
    df["Minus_DI"] = 100 * (m_n / tr_n.replace(0, np.nan))
    df["ADX"] = (100 * ((df["Plus_DI"] - df["Minus_DI"]).abs() / (df["Plus_DI"] + df["Minus_DI"]).replace(0, np.nan))).ewm(alpha=1 / adx_p, adjust=False).mean()

    low_n, high_n = low.rolling(params["stoch_k"]).min(), high.rolling(params["stoch_k"]).max()
    fast_k = 100 * ((close - low_n) / (high_n - low_n).replace(0, np.nan))
    df["Stoch_K"] = fast_k.rolling(params["stoch_smooth_k"]).mean()
    df["Stoch_D"] = df["Stoch_K"].rolling(params["stoch_d"]).mean()
    df["Drawdown_20"] = ((close - high.rolling(20).max()) / high.rolling(20).max().replace(0, np.nan)) * 100
    df["Vol_Ratio5"] = df["Volume"] / df["Volume"].rolling(5).mean().replace(0, np.nan)
    df["Is_Bullish"] = close > df["Open"]
    return df


def calc_dynamic_price_levels(df: pd.DataFrame, vp_lookback: int = 120) -> dict:
    curr = df.iloc[-1]
    close = float(curr["Close"])
    atr = float(curr["ATR"]) if ("ATR" in df.columns and pd.notna(curr["ATR"])) else (close * 0.025)

    stop_cands = [("ATR×1.8", close - atr * 1.8)]
    if len(df) >= 5:
        stop_cands.append(("5일저점", float(df["Low"].iloc[-5:].min()) * 0.99))
    if pd.notna(curr.get("MA20")):
        stop_cands.append(("20일선", float(curr["MA20"]) * 0.99))
    if pd.notna(curr.get("BB_Lower")):
        stop_cands.append(("BB하단", float(curr["BB_Lower"])))
    valid_stops = [(l, p) for l, p in stop_cands if close * 0.88 <= p <= close * 0.98]
    stop_label, raw_stop = max(valid_stops, key=lambda x: x[1]) if valid_stops else stop_cands[0]
    stop_loss = round_to_krx_tick(raw_stop)

    target_cands = [("ATR×2.5", close + atr * 2.5)]
    vp = calc_volume_profile(df.tail(min(vp_lookback, len(df))), bins=20)
    if vp and vp["poc_high"] > close * 1.03:
        target_cands.append(("POC저항", float(vp["poc_high"])))
    if pd.notna(curr.get("BB_Upper")):
        target_cands.append(("BB상단", float(curr["BB_Upper"])))
    if len(df) >= 20:
        target_cands.append(("20일고점", float(df["High"].iloc[-20:].max())))
    valid_targets = [(l, p) for l, p in target_cands if close * 1.04 <= p <= close * 1.35]
    target_label, raw_target = min(valid_targets, key=lambda x: x[1]) if valid_targets else target_cands[0]
    target_price = round_to_krx_tick(raw_target)

    risk = max(1.0, close - stop_loss)
    reward = max(0.0, target_price - close)
    return {
        "stop_loss": stop_loss,
        "stop_label": stop_label,
        "stop_pct": round(((stop_loss - close) / close) * 100, 1),
        "target_price": target_price,
        "target_label": target_label,
        "target_pct": round(((target_price - close) / close) * 100, 1),
        "rr_ratio": round(reward / risk, 2),
    }


def evaluate_entry_timing(df: pd.DataFrame, vp_lookback: int = 120, use_atr: bool = True, sensitivity: str = "보통") -> dict | None:
    if df is None or len(df) < 65:
        return None
    cfg = {
        "느슨함": {"vol": 1.1, "near": 0.045, "dd": -6.0, "wick": 0.65},
        "보통": {"vol": 1.3, "near": 0.035, "dd": -8.0, "wick": 0.55},
        "엄격": {"vol": 1.8, "near": 0.030, "dd": -12.0, "wick": 0.40},
    }.get(sensitivity, {"vol": 1.3, "near": 0.035, "dd": -8.0, "wick": 0.55})
    curr, prev = df.iloc[-1], df.iloc[-2]
    close, open_p, high_p, low_p = float(curr["Close"]), float(curr["Open"]), float(curr["High"]), float(curr["Low"])
    rng = max(1e-9, high_p - low_p)
    wick_ratio = (high_p - max(open_p, close)) / rng
    ma5, ma10, ma20, ma60 = float(curr["MA5"]), float(curr["MA10"]), float(curr["MA20"]), float(curr["MA60"])
    vol_ma20 = float(df["Volume"].iloc[-21:-1].mean())
    vol_ratio = (float(curr["Volume"]) / vol_ma20) if vol_ma20 > 0 else 1.0
    atr = float(curr["ATR"]) if pd.notna(curr["ATR"]) else close * 0.025
    vp = calc_volume_profile(df.tail(min(vp_lookback, len(df))), bins=20)
    tags, reasons = [], []
    stop_loss = round_to_krx_tick(close - atr * 2.0) if use_atr else round_to_krx_tick(float(df["Low"].iloc[-5:].min()) * 0.98)
    target_price = round_to_krx_tick(close * 1.06)

    if close > ma20 > ma60 and close > open_p and wick_ratio <= cfg["wick"] and (abs(close - ma5) / ma5 <= cfg["near"] or abs(close - ma10) / ma10 <= cfg["near"]):
        tags.append("눌림목")
        reasons.append("정배열 지지")
        stop_loss = round_to_krx_tick(close - atr * 2.0) if use_atr else round_to_krx_tick(ma20 * 0.98)
        target_price = round_to_krx_tick(max(close * 1.06, close + atr * 2.5))
    if vp and float(prev["Close"]) <= vp["poc_high"] < close and vol_ratio >= cfg["vol"]:
        tags.append("POC돌파")
        reasons.append(f"POC 돌파({vol_ratio:.1f}배)")
        stop_loss = round_to_krx_tick(min(vp["poc_price"] * 0.98, close - atr * 1.8)) if use_atr else round_to_krx_tick(vp["poc_price"] * 0.97)
        target_price = round_to_krx_tick(max(close * 1.07, close + atr * 2.8))
    if float(curr["Drawdown_20"]) <= cfg["dd"] and close > open_p and float(curr["RSI"]) > float(prev["RSI"]):
        tags.append("낙폭반등")
        reasons.append(f"낙폭 {float(curr['Drawdown_20']):.1f}%")
        stop_loss = round_to_krx_tick(close - atr * 1.8) if use_atr else round_to_krx_tick(float(df["Low"].iloc[-3:].min()) * 0.98)
        target_price = round_to_krx_tick(max(close * 1.055, ma20))
    if not tags:
        return None
    risk = max(1.0, close - stop_loss)
    return {
        "tags": ", ".join(tags), "tag_list": tags, "stop_loss": stop_loss, "target_price": target_price,
        "risk_pct": round(risk / close * 100, 1), "rr_ratio": round(max(0.0, target_price - close) / risk, 2),
        "disparity_20": round(close / ma20 * 100, 1), "vol_ratio": round(vol_ratio, 2), "reasons": " / ".join(reasons),
    }


def evaluate_base_candle_pullback(df: pd.DataFrame, sensitivity: str = "보통") -> dict | None:
    if df is None or len(df) < 30:
        return None
    cfg = {"느슨함": (8.0, 1.8, 0.45, 8), "보통": (10.0, 2.0, 0.35, 7), "엄격": (13.0, 2.5, 0.28, 5)}.get(sensitivity, (10.0, 2.0, 0.35, 7))
    min_chg, vol_mult, dry_ratio, lookback = cfg
    curr = df.iloc[-1]
    close, open_p, curr_vol = float(curr["Close"]), float(curr["Open"]), float(curr["Volume"])
    base_idx, best_vol = None, -1.0
    for k in range(2, min(lookback, len(df) - 22) + 2):
        cand = df.iloc[-k]
        prev_c = float(df["Close"].iloc[-k - 1])
        if prev_c > 0 and float(cand["Close"]) > float(cand["Open"]):
            chg = (float(cand["Close"]) - prev_c) / prev_c * 100
            vma = float(df["Volume"].iloc[-k - 20 : -k].mean())
            if vma > 0 and chg >= min_chg and float(cand["Volume"]) / vma >= vol_mult and float(cand["Volume"]) > best_vol:
                best_vol, base_idx = float(cand["Volume"]), -k
    if base_idx is None:
        return None
    base = df.iloc[base_idx]
    base_open, base_high, base_vol = float(base["Open"]), float(base["High"]), float(base["Volume"])
    if close < base_open or base_vol <= 0 or (curr_vol / base_vol) > dry_ratio:
        return None
    base_mid = (base_open + base_high) / 2.0
    if base_open * 1.01 <= close <= base_mid * 1.02:
        zone = "2차(중심값)"
    elif base_mid <= close <= base_high * 1.02:
        zone = "1차(상단)"
    else:
        return None
    stop_loss = round_to_krx_tick(base_open * 0.99)
    target_price = round_to_krx_tick(max(base_high, close * 1.06))
    risk = max(1.0, close - stop_loss)
    return {
        "tag": "기준봉눌림", "zone": zone, "base_date": df.index[base_idx].strftime("%m/%d"),
        "days_since": abs(base_idx) - 1, "vol_dry_pct": round(curr_vol / base_vol * 100, 1),
        "stop_loss": stop_loss, "target_price": target_price, "risk_pct": round(risk / close * 100, 1),
        "rr_ratio": round(max(0.0, target_price - close) / risk, 2),
        "reasons": f"기준봉({df.index[base_idx].strftime('%m/%d')}) {zone} 지지",
    }


def evaluate_chart_shape(df: pd.DataFrame) -> dict | None:
    if df is None or len(df) < 40:
        return None
    close, open_p, high_p, low_p = df["Close"].astype(float), df["Open"].astype(float), df["High"].astype(float), df["Low"].astype(float)
    shapes = []
    rng = max(1e-9, float(high_p.iloc[-1]) - float(low_p.iloc[-1]))
    if ((min(float(open_p.iloc[-1]), float(close.iloc[-1])) - float(low_p.iloc[-1])) / rng) >= 0.5:
        shapes.append("아랫꼬리 지지")
    r_prev = (float(high_p.iloc[-25:-10].max()) - float(low_p.iloc[-25:-10].min())) / max(1.0, float(low_p.iloc[-25:-10].min()))
    r_now = (float(high_p.iloc[-10:].max()) - float(low_p.iloc[-10:].min())) / max(1.0, float(low_p.iloc[-10:].min()))
    if r_prev > 0.08 and r_now <= r_prev * 0.65:
        shapes.append("수렴형 축소")
    if abs(float(low_p.iloc[-15:].min()) - float(low_p.iloc[-35:-15].min())) / max(1.0, float(low_p.iloc[-35:-15].min())) <= 0.03:
        shapes.append("이중바닥 리테스트")
    if not shapes:
        return None
    lv = calc_dynamic_price_levels(df)
    return {"shapes": ", ".join(shapes), "stop_loss": lv["stop_loss"], "target_price": lv["target_price"], "rr_ratio": lv["rr_ratio"]}


def evaluate_rebound_signals(df):
    if len(df) < 2:
        return [], {}
    curr, prev = df.iloc[-1], df.iloc[-2]
    sigs = []
    if pd.notna(curr["MACD"]) and prev["MACD"] <= prev["MACD_Signal"] and curr["MACD"] > curr["MACD_Signal"]:
        sigs.append("MACD 골든크로스")
    if pd.notna(curr["ADX"]) and curr["ADX"] >= 20 and curr["Plus_DI"] > curr["Minus_DI"]:
        sigs.append("ADX 상승추세")
    if pd.notna(curr["Stoch_K"]) and curr["Stoch_K"] <= 35 and prev["Stoch_K"] <= prev["Stoch_D"] and curr["Stoch_K"] > curr["Stoch_D"]:
        sigs.append("스토캐스틱 저점돌파")
    if pd.notna(curr["RSI"]) and curr["RSI"] <= 40 and curr["RSI"] > prev["RSI"]:
        sigs.append("RSI 반등")
    if pd.notna(curr["BB_Lower"]) and prev["Close"] <= prev["BB_Lower"] and curr["Close"] > curr["BB_Lower"]:
        sigs.append("BB하단 반등")
    return sigs, {"Drawdown_20": curr["Drawdown_20"], "Stoch_K": curr["Stoch_K"], "RSI": curr["RSI"], "Vol_Ratio5": curr["Vol_Ratio5"]}


def calculate_stock_score(df: pd.DataFrame, investor_df: pd.DataFrame = None, price_info: dict = None) -> dict:
    if df is None or len(df) < 60:
        return {"total_score": 0, "rsi": 50.0, "vol_ratio": 0.0, "stop_loss": 0, "target_price": 0, "reasons": "부족"}
    price_info = price_info or {}
    close, high, low, volume = df["Close"].astype(float), df["High"].astype(float), df["Low"].astype(float), df["Volume"].astype(float)
    curr_price = float(close.iloc[-1])
    ma20, ma60 = float(close.rolling(20).mean().iloc[-1]), float(close.rolling(60).mean().iloc[-1])
    ma120 = float(close.rolling(120).mean().iloc[-1]) if len(df) >= 120 else ma60
    score, reasons = 0, []
    if curr_price > ma20 > ma60 > ma120:
        score += 15; reasons.append("정배열")
    disp = curr_price / ma20 * 100 if ma20 > 0 else 100.0
    if 100.0 <= disp <= 107.0:
        score += 10; reasons.append("이격적정")
    vma20 = float(volume.iloc[-21:-1].mean()) if len(volume) >= 21 else float(volume.mean())
    vol_ratio = (float(volume.iloc[-1]) / vma20 * 100) if vma20 > 0 else 0.0
    if vol_ratio >= 200:
        score += 15; reasons.append("거래량폭발")
    elif vol_ratio >= 130:
        score += 8; reasons.append("거래량증가")
    if investor_df is not None and not investor_df.empty and "frgn_ntby_qty" in investor_df.columns:
        r5 = investor_df.head(5)
        f5 = pd.to_numeric(r5["frgn_ntby_qty"], errors="coerce").fillna(0).sum()
        o5 = pd.to_numeric(r5["orgn_ntby_qty"], errors="coerce").fillna(0).sum()
        if f5 > 0 and o5 > 0:
            score += 30; reasons.append("양매수")
        elif f5 > 0 or o5 > 0:
            score += 15; reasons.append("순매수")
    delta = close.diff()
    gain = delta.where(delta > 0, 0).ewm(alpha=1 / 14, adjust=False).mean().iloc[-1]
    loss = (-delta.where(delta < 0, 0)).ewm(alpha=1 / 14, adjust=False).mean().iloc[-1]
    rsi_14 = 100.0 - (100.0 / (1.0 + (gain / loss if loss and loss != 0 else 100.0)))
    if 45.0 <= rsi_14 <= 68.0:
        score += 10; reasons.append("RSI적정")
    lv = calc_dynamic_price_levels(df)
    return {"total_score": int(score), "rsi": round(float(rsi_14), 1), "vol_ratio": round(float(vol_ratio), 1), "stop_loss": lv["stop_loss"], "target_price": lv["target_price"], "reasons": " / ".join(reasons) or "기본"}


def run_100pt_backtest(df: pd.DataFrame, score_threshold: int = 50, hold_days: int = 10):
    if len(df) < 160:
        return [], {"message": "일봉(160일 이상)이 부족합니다."}
    trades, last_i = [], -999
    for i in range(max(120, len(df) - 125), len(df) - hold_days - 1):
        if i - last_i < 5:
            continue
        sc = calculate_stock_score(df.iloc[: i + 1])
        if sc["total_score"] >= score_threshold:
            entry_p = float(df["Open"].iloc[i + 1])
            if entry_p <= 0:
                continue
            stop_p, target_p = sc["stop_loss"], sc["target_price"]
            if entry_p <= stop_p or entry_p >= target_p:
                continue
            exit_p, exit_d, reason = float(df["Close"].iloc[i + 1 + hold_days]), df.index[i + 1 + hold_days].strftime("%Y-%m-%d"), f"만기({hold_days}일)"
            for j in range(i + 1, i + 1 + hold_days + 1):
                if float(df["Low"].iloc[j]) <= stop_p:
                    exit_p, exit_d, reason = stop_p, df.index[j].strftime("%Y-%m-%d"), "손절"
                    break
                if float(df["High"].iloc[j]) >= target_p:
                    exit_p, exit_d, reason = target_p, df.index[j].strftime("%Y-%m-%d"), "익절"
                    break
            trades.append({"진입일": df.index[i + 1].strftime("%Y-%m-%d"), "진입가": int(entry_p), "점수": sc["total_score"], "청산일": exit_d, "청산가": int(exit_p), "청산사유": reason, "수익률(%)": round((exit_p - entry_p) / entry_p * 100 - 0.25, 2)})
            last_i = i + 1
    if not trades:
        return [], {"message": "조건에 맞는 매매 기록이 없습니다."}
    tdf = pd.DataFrame(trades)
    wins, losses = tdf[tdf["수익률(%)"] > 0], tdf[tdf["수익률(%)"] <= 0]
    eq = (1 + tdf["수익률(%)"] / 100).cumprod()
    return trades, {
        "total_trades": len(tdf),
        "win_rate": round(len(wins) / len(tdf) * 100, 1),
        "avg_ret": round(float(tdf["수익률(%)"].mean()), 2),
        "profit_factor": round(float(abs(wins["수익률(%)"].sum() / losses["수익률(%)"].sum())), 2) if len(losses) and losses["수익률(%)"].sum() != 0 else 99.9,
        "mdd": round(float(((eq - eq.cummax()) / eq.cummax()).min() * 100), 2),
    }


def run_entry_timing_backtest(df_ind: pd.DataFrame, market_name: str, index_dict: dict, lookback_days: int = 250, hold_days: int = 10, min_rr: float = 1.0, selected_types=None, use_market_filter: bool = True, use_atr: bool = True, use_partial_tp: bool = True, sensitivity: str = "보통"):
    selected_types = selected_types or ["눌림목", "POC돌파", "낙폭반등"]
    if len(df_ind) < 90:
        return [], {"message": "일봉(90일 이상)이 부족합니다."}, pd.DataFrame()
    trades, last_i = [], -999
    for i in range(max(65, len(df_ind) - lookback_days), len(df_ind) - hold_days - 1):
        if i - last_i < 5:
            continue
        if use_market_filter and not is_market_bullish(market_name, index_dict, ref_date=df_ind.index[i]):
            continue
        res = evaluate_entry_timing(df_ind.iloc[: i + 1], use_atr=use_atr, sensitivity=sensitivity)
        if not res or res["rr_ratio"] < min_rr or not [t for t in selected_types if t in res["tag_list"]]:
            continue
        entry_p = float(df_ind["Open"].iloc[i + 1])
        stop_p, target_p = res["stop_loss"], res["target_price"]
        if entry_p <= 0 or entry_p <= stop_p or entry_p >= target_p:
            continue
        half_tp = round_to_krx_tick(entry_p * 1.05)
        partial_taken, active_stop = False, stop_p
        exit_p, exit_d, reason = float(df_ind["Close"].iloc[i + 1 + hold_days]), df_ind.index[i + 1 + hold_days].strftime("%Y-%m-%d"), f"만기({hold_days}일)"
        for j in range(i + 1, i + 1 + hold_days + 1):
            if float(df_ind["Low"].iloc[j]) <= active_stop:
                exit_p, exit_d, reason = active_stop, df_ind.index[j].strftime("%Y-%m-%d"), "본전청산" if partial_taken else "손절"
                break
            if use_partial_tp and not partial_taken and float(df_ind["High"].iloc[j]) >= half_tp:
                partial_taken, active_stop = True, entry_p
            if float(df_ind["High"].iloc[j]) >= target_p:
                exit_p, exit_d, reason = target_p, df_ind.index[j].strftime("%Y-%m-%d"), "완전익절" if partial_taken else "익절"
                break
        net_ret = (0.5 * (half_tp - entry_p) / entry_p + 0.5 * (exit_p - entry_p) / entry_p - 0.0025) if partial_taken else ((exit_p - entry_p) / entry_p - 0.0025)
        trades.append({"진입일": df_ind.index[i + 1].strftime("%Y-%m-%d"), "타점유형": res["tags"], "진입가": int(entry_p), "손절가": stop_p, "목표가": target_p, "청산일": exit_d, "청산가": int(exit_p), "청산사유": reason, "수익률(%)": round(net_ret * 100, 2)})
        last_i = i + 1
    if not trades:
        return [], {"message": "조건에 맞는 매매 기록이 없습니다."}, pd.DataFrame()
    tdf = pd.DataFrame(trades)
    wins, losses = tdf[tdf["수익률(%)"] > 0], tdf[tdf["수익률(%)"] <= 0]
    eq = (1 + tdf["수익률(%)"] / 100).cumprod()
    by_type = []
    for t_name in ["눌림목", "POC돌파", "낙폭반등"]:
        sub = tdf[tdf["타점유형"].str.contains(t_name, na=False)]
        if not sub.empty:
            by_type.append({"타점 유형": t_name, "매매 횟수": len(sub), "승률(%)": round(float((sub["수익률(%)"] > 0).mean() * 100), 1), "평균 수익률(%)": round(float(sub["수익률(%)"].mean()), 2)})
    return trades, {
        "total_trades": len(tdf),
        "win_rate": round(len(wins) / len(tdf) * 100, 1),
        "avg_ret": round(float(tdf["수익률(%)"].mean()), 2),
        "profit_factor": round(float(abs(wins["수익률(%)"].sum() / losses["수익률(%)"].sum())), 2) if len(losses) and losses["수익률(%)"].sum() != 0 else 99.9,
        "mdd": round(float(((eq - eq.cummax()) / eq.cummax()).min() * 100), 2),
    }, pd.DataFrame(by_type)


def run_base_candle_backtest(df_ind: pd.DataFrame, market_name: str, index_dict: dict, lookback_days: int = 250, hold_days: int = 3, use_market_filter: bool = True, sensitivity: str = "보통"):
    if len(df_ind) < 40:
        return [], {"message": "일봉(40일 이상)이 부족합니다."}
    trades, last_i = [], -999
    for i in range(max(30, len(df_ind) - lookback_days), len(df_ind) - hold_days - 1):
        if i - last_i < 3:
            continue
        if use_market_filter and not is_market_bullish(market_name, index_dict, ref_date=df_ind.index[i]):
            continue
        res = evaluate_base_candle_pullback(df_ind.iloc[: i + 1], sensitivity=sensitivity)
        if not res:
            continue
        entry_p = float(df_ind["Open"].iloc[i + 1])
        stop_p, target_p = res["stop_loss"], res["target_price"]
        if entry_p <= 0 or entry_p <= stop_p or entry_p >= target_p:
            continue
        exit_p, exit_d, reason = float(df_ind["Close"].iloc[i + 1 + hold_days]), df_ind.index[i + 1 + hold_days].strftime("%Y-%m-%d"), f"만기({hold_days}일)"
        for j in range(i + 1, i + 1 + hold_days + 1):
            if float(df_ind["Low"].iloc[j]) <= stop_p:
                exit_p, exit_d, reason = stop_p, df_ind.index[j].strftime("%Y-%m-%d"), "손절"
                break
            if float(df_ind["High"].iloc[j]) >= target_p:
                exit_p, exit_d, reason = target_p, df_ind.index[j].strftime("%Y-%m-%d"), "익절"
                break
        trades.append({"진입일": df_ind.index[i + 1].strftime("%Y-%m-%d"), "기준봉일자": res["base_date"], "구간": res["zone"], "진입가": int(entry_p), "손절가": stop_p, "목표가": target_p, "청산일": exit_d, "청산가": int(exit_p), "청산사유": reason, "수익률(%)": round((exit_p - entry_p) / entry_p * 100 - 0.25, 2)})
        last_i = i + 1
    if not trades:
        return [], {"message": "조건에 맞는 매매 기록이 없습니다."}
    tdf = pd.DataFrame(trades)
    wins, losses = tdf[tdf["수익률(%)"] > 0], tdf[tdf["수익률(%)"] <= 0]
    eq = (1 + tdf["수익률(%)"] / 100).cumprod()
    return trades, {
        "total_trades": len(tdf),
        "win_rate": round(len(wins) / len(tdf) * 100, 1),
        "avg_ret": round(float(tdf["수익률(%)"].mean()), 2),
        "profit_factor": round(float(abs(wins["수익률(%)"].sum() / losses["수익률(%)"].sum())), 2) if len(losses) and losses["수익률(%)"].sum() != 0 else 99.9,
        "mdd": round(float(((eq - eq.cummax()) / eq.cummax()).min() * 100), 2),
    }


def collect_trade_markers(df: pd.DataFrame, sensitivity: str = "보통", show_entry: bool = True, show_sell: bool = True, hold_days: int = 5):
    markers = []
    if df is None or len(df) < 65:
        return markers
    sell_by_idx, last_entry = {}, -999
    for i in range(65, len(df)):
        if i - last_entry < 5:
            continue
        res = evaluate_entry_timing(df.iloc[: i + 1], sensitivity=sensitivity)
        if not res:
            continue
        if show_entry:
            markers.append({"time": df.index[i].strftime("%Y-%m-%d"), "position": "belowBar", "color": "#16a34a", "shape": "arrowUp", "size": 1, "text": res["tag_list"][0]})
        last_entry = i
        if show_sell and i + 1 < len(df):
            exit_idx = min(len(df) - 1, i + hold_days)
            lbl, col = f"매도({hold_days}일)", "#2563eb"
            for j in range(i + 1, exit_idx + 1):
                if float(df["Low"].iloc[j]) <= res["stop_loss"]:
                    exit_idx, lbl, col = j, "손절청산", "#475569"
                    break
                if float(df["High"].iloc[j]) >= res["target_price"]:
                    exit_idx, lbl, col = j, "목표청산", "#0284c7"
                    break
            sell_by_idx[exit_idx] = (lbl, col)
    if show_sell:
        for i in range(1, len(df)):
            curr, prev = df.iloc[i], df.iloc[i - 1]
            if pd.notna(curr["RSI"]) and curr["RSI"] >= 65 and prev["RSI"] >= prev["RSI_Signal"] and curr["RSI"] < curr["RSI_Signal"] and i not in sell_by_idx:
                sell_by_idx[i] = ("과열매도", "#2563eb")
        for idx_s, (lbl_s, col_s) in sell_by_idx.items():
            markers.append({"time": df.index[idx_s].strftime("%Y-%m-%d"), "position": "aboveBar", "color": col_s, "shape": "arrowDown", "size": 1, "text": lbl_s})
    markers.sort(key=lambda x: x["time"])
    return markers


def render_chart_component(df: pd.DataFrame, visible_bars: int, show_opts: list, sensitivity: str):
    tf_df = df.tail(max(visible_bars + 40, 120))
    candles, ma5, ma20, ma60, rsi_d = [], [], [], [], []
    for ts, r in tf_df.iterrows():
        t = ts.strftime("%Y-%m-%d")
        candles.append({"time": t, "open": round(float(r["Open"])), "high": round(float(r["High"])), "low": round(float(r["Low"])), "close": round(float(r["Close"]))})
        if pd.notna(r["MA5"]): ma5.append({"time": t, "value": round(float(r["MA5"]))})
        if pd.notna(r["MA20"]): ma20.append({"time": t, "value": round(float(r["MA20"]))})
        if pd.notna(r["MA60"]): ma60.append({"time": t, "value": round(float(r["MA60"]))})
        if pd.notna(r["RSI"]): rsi_d.append({"time": t, "value": round(float(r["RSI"]), 2)})
    markers = collect_trade_markers(tf_df, sensitivity=sensitivity, show_entry=("진입타점 마커" in show_opts), show_sell=("매도타점 마커" in show_opts))
    show_ma = "이평선(5·10·20·60)" in show_opts
    show_rsi = "RSI" in show_opts
    from_idx = max(0, len(candles) - visible_bars)
    html = f"""
    <!DOCTYPE html><html><head>
      <script src="https://unpkg.com/lightweight-charts@4.2.0/dist/lightweight-charts.standalone.production.js"></script>
    </head><body style="margin:0;">
      <div id="main" style="height:360px;"></div>
      {"<div id='rsi' style='height:120px;margin-top:4px;'></div>" if show_rsi else ""}
      <script>
        const candles = {json.dumps(candles)};
        const chart = LightweightCharts.createChart(document.getElementById('main'), {{height:360, rightPriceScale:{{minimumWidth:72}}}});
        const cs = chart.addCandlestickSeries({{upColor:'#e53935', downColor:'#1e88e5', borderUpColor:'#e53935', borderDownColor:'#1e88e5', wickUpColor:'#e53935', wickDownColor:'#1e88e5'}});
        cs.setData(candles);
        const markers = {json.dumps(markers)};
        if (markers.length) cs.setMarkers(markers);
        if ({'true' if show_ma else 'false'}) {{
          chart.addLineSeries({{color:'#ff8f00', lineWidth:1.2}}).setData({json.dumps(ma5)});
          chart.addLineSeries({{color:'#d81b60', lineWidth:1.2}}).setData({json.dumps(ma20)});
          chart.addLineSeries({{color:'#5e35b1', lineWidth:1.2}}).setData({json.dumps(ma60)});
        }}
        chart.timeScale().setVisibleLogicalRange({{from:{from_idx}, to:{max(0, len(candles) - 1)} + 2}});
        if ({'true' if show_rsi else 'false'}) {{
          const rChart = LightweightCharts.createChart(document.getElementById('rsi'), {{height:120, rightPriceScale:{{minimumWidth:72}}}});
          rChart.addLineSeries({{color:'#7e57c2', lineWidth:1.4}}).setData({json.dumps(rsi_d)});
          chart.timeScale().subscribeVisibleLogicalRangeChange(r => rChart.timeScale().setVisibleLogicalRange(r));
        }}
      </script>
    </body></html>
    """
    components.html(html, height=510 if show_rsi else 390, scrolling=False)


def render_stock_detail_section(target, df_krx, saved_s, uid, params, market_indices, history_years, entry_sensitivity, key_prefix="detail"):
    if not target:
        return
    t_str = str(target).strip()
    t_lower = t_str.lower()
    if t_str.isdigit():
        match = df_krx[df_krx["Code"].astype(str) == t_str]
    else:
        match = df_krx[df_krx["Name"].astype(str).str.lower() == t_lower]
        if match.empty:
            match = df_krx[df_krx["Name"].astype(str).str.lower().str.contains(t_lower, na=False, regex=False)]
    if match.empty:
        st.error(f"'{target}' 종목을 찾을 수 없습니다.")
        return

    row_meta = match.iloc[0]
    code, name, market = str(row_meta["Code"]), str(row_meta["Name"]), str(row_meta.get("Market", "KOSPI"))
    marcap = int(pd.to_numeric(row_meta.get("Marcap", 0), errors="coerce") or 0) // 100000000
    sector_meta = str(row_meta.get("Sector", "") or row_meta.get("Dept", "") or "").strip()

    start_kis_websocket(code)
    try:
        ohlcv = fdr.DataReader(code) if history_years == 0 else fdr.DataReader(code, (datetime.now() - timedelta(days=365 * history_years)).strftime("%Y-%m-%d"))
    except Exception as e:
        st.error(f"시세 조회 오류 ({name}): {e}")
        return
    if ohlcv is None or ohlcv.empty:
        st.warning(f"'{name} ({code})' 시세 데이터가 없습니다.")
        return

    df_ind = add_technical_indicators(ohlcv, params)
    last_close = int(df_ind["Close"].iloc[-1])
    prev_close = int(df_ind["Close"].iloc[-2]) if len(df_ind) >= 2 else last_close
    diff = last_close - prev_close
    rate = (diff / prev_close * 100) if prev_close > 0 else 0.0
    lv = calc_dynamic_price_levels(df_ind)

    sign = "▲" if diff > 0 else ("▼" if diff < 0 else "-")
    color = "#e53935" if diff > 0 else ("#1e88e5" if diff < 0 else "#424242")
    st.markdown(
        f"<div style='display:flex;align-items:baseline;gap:10px;border-bottom:2px solid #e8edf2;padding-bottom:8px;flex-wrap:wrap;'>"
        f"<span style='font-size:22px;font-weight:800;'>{name}</span>"
        f"<span style='color:#6b7280;'>{code} · {market} · 시총 {marcap:,}억</span>"
        f"<span style='margin-left:auto;font-size:20px;font-weight:800;color:{color};'>{last_close:,}원 ({sign}{abs(diff):,}, {rate:+.2f}%)</span>"
        f"</div>",
        unsafe_allow_html=True,
    )

    fav_list = saved_s.get("favorites", [])
    is_fav = name in fav_list
    if st.button("💔 즐겨찾기 해제" if is_fav else "⭐ 즐겨찾기에 추가", key=f"{key_prefix}_fav_{code}"):
        if is_fav: fav_list.remove(name)
        else: fav_list.append(name)
        saved_s["favorites"] = fav_list
        save_user_settings(saved_s, uid)
        st.rerun()

    positions = saved_s.setdefault("positions", {})
    my_pos = positions.get(code, {"avg_price": 0, "qty": 0})
    with st.expander(f"💰 내 매수 정보 ({name})", expanded=int(my_pos.get("avg_price", 0)) > 0):
        c1, c2, c3 = st.columns([1.2, 1.0, 0.8])
        in_avg = c1.number_input("매수단가(원)", min_value=0, step=100, value=int(my_pos.get("avg_price", 0)), key=f"{key_prefix}_avg_{code}")
        in_qty = c2.number_input("보유수량(주)", min_value=0, step=1, value=int(my_pos.get("qty", 0)), key=f"{key_prefix}_qty_{code}")
        if c3.button("저장", key=f"{key_prefix}_save_{code}", use_container_width=True):
            if in_avg > 0 and in_qty > 0: positions[code] = {"avg_price": int(in_avg), "qty": int(in_qty)}
            else: positions.pop(code, None)
            saved_s["positions"] = positions
            save_user_settings(saved_s, uid)
            st.rerun()

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("20일 낙폭", f"{df_ind['Drawdown_20'].iloc[-1]:.1f}%")
    m2.metric(f"손절가({lv['stop_label']})", f"{lv['stop_loss']:,}원", f"{lv['stop_pct']:+.1f}%")
    m3.metric(f"1차 목표가({lv['target_label']})", f"{lv['target_price']:,}원", f"{lv['target_pct']:+.1f}% · 1:{lv['rr_ratio']}")
    if int(my_pos.get("avg_price", 0)) > 0 and int(my_pos.get("qty", 0)) > 0:
        buy_amt = int(my_pos["avg_price"]) * int(my_pos["qty"])
        pnl = last_close * int(my_pos["qty"]) - buy_amt
        m4.metric("평가손익", f"{pnl:+,}원", f"{((last_close - int(my_pos['avg_price'])) / int(my_pos['avg_price']) * 100):+.2f}%")
    else:
        m4.metric("수급배수(5일)", f"{df_ind['Vol_Ratio5'].iloc[-1]:.2f}배")

    tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "📉 1. 차트·수급", "📊 2. 기본적 분석(DART)", "🧠 3. 뉴스 심리",
        "🧪 4. 100점 백테스팅", "🎯 5. 3대 타점 백테스팅", "🔥 6. 기준봉 눌림 백테스팅",
    ])

    with tab1:
        tf = st.radio("봉 주기", ["일", "주", "월"], index=["일", "주", "월"].index(saved_s["timeframe"]), horizontal=True, key=f"{key_prefix}_tf_{code}")
        period_label = st.radio("기간", ["1개월", "3개월", "6개월", "1년", "전체"], index=["1개월", "3개월", "6개월", "1년", "전체"].index(saved_s["period_label"]), horizontal=True, key=f"{key_prefix}_pl_{code}")
        show_opts = st.multiselect("표시 항목", ALL_CHART_OPTS, default=[o for o in saved_s.get("show_opts", ALL_CHART_OPTS) if o in ALL_CHART_OPTS], key=f"{key_prefix}_opts_{code}")
        tf_df = add_technical_indicators(resample_ohlcv(ohlcv, tf), params)
        bars = {"1개월": 22, "3개월": 65, "6개월": 125, "1년": 250, "전체": max(1, len(tf_df))}[period_label]
        render_chart_component(tf_df, bars, show_opts, entry_sensitivity)
        inv_df = fetch_kis_investor_df(code)
        if inv_df is not None and not inv_df.empty and "frgn_ntby_qty" in inv_df.columns:
            avg_info = calc_investor_avg_prices(inv_df)
            st.markdown("##### 📐 1주·1개월·3개월 외인·기관 추정 평균단가")
            st.dataframe(pd.DataFrame(avg_info["rows"]), use_container_width=True, hide_index=True)

    with tab2:
        profile = fetch_dart_company_profile(code)
        sector_txt = sector_meta or (f"업종코드 {profile.get('induty_code')}" if profile.get("induty_code") else market)
        st.markdown(f"**사업분야:** {sector_txt} · **대표이사:** {profile.get('ceo_nm') or '-'} · **결산월:** {profile.get('acc_mt') or '-'}월")
        if profile.get("adres"): st.caption(f"본사: {profile['adres']}")
        p_info = fetch_kis_price_info(code)
        per, pbr, eps, bps = float(p_info.get("per", 0) or 0), float(p_info.get("pbr", 0) or 0), float(p_info.get("eps", 0) or 0), float(p_info.get("bps", 0) or 0)
        f1, f2, f3, f4 = st.columns(4)
        f1.metric("PER", f"{per:.2f}배" if per > 0 else "-", help="주가 ÷ EPS")
        f2.metric("PBR", f"{pbr:.2f}배" if pbr > 0 else "-", help="주가 ÷ BPS")
        f3.metric("EPS", f"{eps:,.0f}원" if eps != 0 else "-", help="주당순이익")
        f4.metric("BPS", f"{bps:,.0f}원" if bps > 0 else "-", help="주당순자산")
        fair_per10 = round_to_krx_tick(eps * 10) if eps > 0 else 0
        fair_graham = round_to_krx_tick((22.5 * eps * bps) ** 0.5) if (eps > 0 and bps > 0) else 0
        st.caption(f"💡 간이 적정주가 참고 — EPS×10배: {fair_per10:,}원 | 그레이엄: {fair_graham:,}원")
        with st.expander("📖 PER·PBR·EPS·BPS·ROE·부채비율 설명"):
            st.markdown("* **PER:** 이익 대비 주가 배수\n* **PBR:** 순자산 대비 주가 배수\n* **EPS:** 주당순이익\n* **BPS:** 주당순자산\n* **ROE:** 자기자본이익률\n* **부채비율:** 자본 대비 부채 비율")
        if get_dart():
            fs_hist = fetch_dart_financial_history(code, years=5)
            if not fs_hist.empty:
                st.dataframe(fs_hist, use_container_width=True, hide_index=True, column_config={"매출액(억)": st.column_config.NumberColumn("매출액(억)", format="%,d"), "영업이익(억)": st.column_config.NumberColumn("영업이익(억)", format="%,d"), "영업이익 증가율(%)": st.column_config.NumberColumn("영업이익 증가율(%)", format="%.1f%%"), "당기순이익(억)": st.column_config.NumberColumn("당기순이익(억)", format="%,d"), "부채비율(%)": st.column_config.NumberColumn("부채비율(%)", format="%.1f%%"), "ROE(%)": st.column_config.NumberColumn("ROE(%)", format="%.1f%%")})
            else: st.info("DART 사업보고서 재무데이터가 없습니다.")
        else: st.warning("DART_API_KEY가 없거나 연결이 지연되었습니다.")

    with tab3:
        news_items = []
        try:
            res = requests.get(f"https://news.google.com/rss/search?q={quote(name + ' 주가')}&hl=ko&gl=KR&ceid=KR:ko", headers={"User-Agent": "Mozilla/5.0"}, timeout=8)
            soup = BeautifulSoup(res.text, "xml")
            for item in soup.select("item")[:8]:
                if item.title and item.link: news_items.append((item.title.text.strip(), item.link.text.strip()))
        except Exception: pass
        for title_text, link in news_items: st.markdown(f"- [{title_text}]({link})")

    with tab4:
        bt_th = st.slider("기준 점수", 35, 80, 50, step=5, key=f"{key_prefix}_bt4_th_{code}")
        bt_hd = st.selectbox("보유일", [5, 10, 20], index=1, key=f"{key_prefix}_bt4_hd_{code}")
        tr, sm = run_100pt_backtest(ohlcv, bt_th, bt_hd)
        if "message" in sm: st.info(sm["message"])
        else:
            st.dataframe(pd.DataFrame([sm]), use_container_width=True, hide_index=True)
            st.dataframe(pd.DataFrame(tr), use_container_width=True, hide_index=True)

    with tab5:
        eb_types = st.multiselect("타점", ["눌림목", "POC돌파", "낙폭반등"], default=["눌림목", "POC돌파", "낙폭반등"], key=f"{key_prefix}_bt5_tp_{code}")
        eb_lb = st.selectbox("기간", [125, 250, 500], index=1, key=f"{key_prefix}_bt5_lb_{code}")
        tr, sm, bdt = run_entry_timing_backtest(df_ind, market, market_indices, eb_lb, 10, 1.0, eb_types, True, True, True, entry_sensitivity)
        if "message" in sm: st.info(sm["message"])
        else:
            st.dataframe(pd.DataFrame([sm]), use_container_width=True, hide_index=True)
            if not bdt.empty: st.dataframe(bdt, use_container_width=True, hide_index=True)
            st.dataframe(pd.DataFrame(tr), use_container_width=True, hide_index=True)

    with tab6:
        bc_lb = st.selectbox("기간", [125, 250, 500], index=1, key=f"{key_prefix}_bt6_lb_{code}")
        bc_hd = st.selectbox("보유일", [2, 3, 5], index=1, key=f"{key_prefix}_bt6_hd_{code}")
        tr, sm = run_base_candle_backtest(df_ind, market, market_indices, bc_lb, bc_hd, True, entry_sensitivity)
        if "message" in sm: st.info(sm["message"])
        else:
            st.dataframe(pd.DataFrame([sm]), use_container_width=True, hide_index=True)
            st.dataframe(pd.DataFrame(tr), use_container_width=True, hide_index=True)


st.title("📈 한국 주식 통합 분석기")
nav1, nav2, nav3 = st.columns(3)
if nav1.button("🏠 홈", type="primary" if st.session_state["current_page"] == "home" else "secondary", use_container_width=True):
    st.session_state["current_page"] = "home"; st.rerun()
if nav2.button("📋 스캐너 결과", type="primary" if st.session_state["current_page"] == "scanner" else "secondary", use_container_width=True):
    st.session_state["current_page"] = "scanner"; st.rerun()
if nav3.button(f"📈 {st.session_state['selected_target']}", type="primary" if st.session_state["current_page"] == "detail" else "secondary", use_container_width=True):
    st.session_state["current_page"] = "detail"; st.rerun()

df_krx = get_krx_list()
market_indices = get_market_index_data((datetime.now() - timedelta(days=365 * 3)).strftime("%Y-%m-%d"))
saved_s = st.session_state["user_settings"]
uid = st.session_state["user_id"]

with st.sidebar:
    st.header("👤 내 계정 (Supabase)")
    st.caption(f"현재: **{st.session_state['user_label']}**")
    in_uid = st.text_input("아이디", key="login_uid")
    in_pin = st.text_input("비밀번호", type="password", key="login_pin")
    if st.button("불러오기", use_container_width=True) and in_uid.strip() and in_pin.strip():
        new_id = make_user_key(in_uid, in_pin)
        st.session_state["user_id"], st.session_state["user_label"] = new_id, in_uid.strip()
        st.session_state["user_settings"] = load_user_settings(new_id); st.rerun()

    st.divider()
    st.header("🎯 통합 스캐너")
    scan_mode = st.radio("전략 선택", [
        "🔥 2~3일 스윙 기준봉 눌림목",
        "🏆 최종 매수 가능 종목 (자동 검증)",
        "🎯 고승률 실전 타점 스캐너",
        "🔥 100점 스코어링 스캐너",
        "반등 초입 스캐너",
        "매물대·거래량 돌파/지지 검색",
        "📐 차트 모양 기반 스캐너",
    ])
    scan_cnt = st.slider("스캔 대상 (거래대금 상위)", 20, 120, 40, step=10)
    run_scan = st.button("스캔 시작", type="primary", use_container_width=True)

    st.divider()
    manual_q = st.text_input("종목명/코드 검색", placeholder="예: 삼성전자, 005930")
    if st.button("종목 분석", use_container_width=True) and manual_q.strip():
        st.session_state["selected_target"] = manual_q.strip()
        st.session_state["current_page"] = "detail"; st.rerun()

    entry_sensitivity = st.radio("타점 민감도", ["느슨함", "보통", "엄격"], index=["느슨함", "보통", "엄격"].index(saved_s["entry_sensitivity"]), horizontal=True)
    history_years = st.selectbox("과거 조회 기간", [1, 2, 3, 5, 0], index=[1, 2, 3, 5, 0].index(saved_s["history_years"]), format_func=lambda x: "전체" if x == 0 else f"{x}년")

params = {"hma_period": 9, "bb_period": 20, "bb_std": 2.0, "macd_fast": 12, "macd_slow": 26, "macd_sig": 9, "adx_period": 14, "stoch_k": 5, "stoch_smooth_k": 3, "stoch_d": 3, "rsi_period": 14, "rsi_sig": 6}

if run_scan:
    found = []
    base = df_krx[~df_krx["Name"].astype(str).str.contains("스팩|ETN|ETF|리츠", na=False)].copy()
    if "Amount" in base.columns and pd.to_numeric(base["Amount"], errors="coerce").fillna(0).max() > 0:
        base = base.sort_values(by="Amount", ascending=False)
    cands = base.head(scan_cnt)
    start_s = (datetime.now() - timedelta(days=260)).strftime("%Y-%m-%d")
    prog = st.progress(0, text="스캔 중...")
    for idx, (_, r) in enumerate(cands.iterrows()):
        c_code, c_name = str(r["Code"]), str(r["Name"])
        try:
            df_s = fdr.DataReader(c_code, start_s)
            if df_s is None or len(df_s) < 65: continue
            df_i = add_technical_indicators(df_s, params)
            res = None
            if scan_mode == "🔥 2~3일 스윙 기준봉 눌림목": res = evaluate_base_candle_pullback(df_i, entry_sensitivity)
            elif scan_mode == "📐 차트 모양 기반 스캐너": res = evaluate_chart_shape(df_i)
            elif scan_mode == "🔥 100점 스코어링 스캐너":
                sc = calculate_stock_score(df_i)
                if sc["total_score"] >= 50: res = {"tags": f"{sc['total_score']}점", "stop_loss": sc["stop_loss"], "target_price": sc["target_price"], "rr_ratio": 1.5}
            elif scan_mode == "반등 초입 스캐너":
                sigs, _ = evaluate_rebound_signals(df_i)
                if len(sigs) >= 2: lv = calc_dynamic_price_levels(df_i); res = {"tags": ", ".join(sigs), "stop_loss": lv["stop_loss"], "target_price": lv["target_price"], "rr_ratio": lv["rr_ratio"]}
            elif scan_mode == "매물대·거래량 돌파/지지 검색":
                vp = evaluate_vp_signal(df_i, 120, 20, 1.5)
                if vp: lv = calc_dynamic_price_levels(df_i); res = {"tags": ", ".join(vp["signals"]), "stop_loss": lv["stop_loss"], "target_price": lv["target_price"], "rr_ratio": lv["rr_ratio"]}
            else: res = evaluate_entry_timing(df_i, sensitivity=entry_sensitivity)
            if res:
                found.append({"종목명": c_name, "코드": c_code, "신호": res.get("shapes") or res.get("tags"), "현재가": int(df_i["Close"].iloc[-1]), "손절가": res["stop_loss"], "1차목표가": res["target_price"], "손익비": res["rr_ratio"]})
        except Exception: pass
        prog.progress((idx + 1) / max(1, len(cands)))
    prog.empty()
    st.session_state["unified_mode_label"], st.session_state["unified_results"] = scan_mode, pd.DataFrame(found)
    st.session_state["current_page"] = "scanner"; st.rerun()

page = st.session_state["current_page"]
if page == "home":
    st.markdown("### ⭐ 내 즐겨찾기")
    favs = saved_s.get("favorites", [])
    if favs:
        cols = st.columns(min(4, len(favs)))
        for i, fname in enumerate(favs):
            if cols[i % len(cols)].button(f"⭐ {fname}", key=f"home_fav_{fname}", use_container_width=True):
                st.session_state["selected_target"], st.session_state["current_page"] = fname, "detail"; st.rerun()
    st.divider()
    st.markdown("### 🔥 거래대금 상위 20종목")
    top_df = df_krx[~df_krx["Name"].astype(str).str.contains("스팩|ETN|ETF|리츠", na=False)].copy()
    has_amt = "Amount" in top_df.columns and pd.to_numeric(top_df["Amount"], errors="coerce").fillna(0).max() > 0
    sort_col = "Amount" if has_amt else "Volume"
    if sort_col in top_df.columns:
        top_df = top_df.sort_values(by=sort_col, ascending=False).head(20).reset_index(drop=True)
        metric_name = "거래대금(억)" if has_amt else "거래량(백업)"
        metric_vals = (pd.to_numeric(top_df["Amount"], errors="coerce").fillna(0) / 1e8).round(0).astype(int) if has_amt else pd.to_numeric(top_df["Volume"], errors="coerce").fillna(0).astype(int)
        chg_col = "ChangesRatio" if "ChangesRatio" in top_df.columns else ("ChagesRatio" if "ChagesRatio" in top_df.columns else None)
        disp = pd.DataFrame({"순위": range(1, len(top_df) + 1), "종목명": top_df["Name"].astype(str), "코드": top_df["Code"].astype(str), "현재가": pd.to_numeric(top_df.get("Close", 0), errors="coerce").fillna(0).astype(int), "등락률(%)": pd.to_numeric(top_df[chg_col], errors="coerce").round(2).fillna(0.0) if chg_col else 0.0, metric_name: metric_vals})
        ev = st.dataframe(disp, use_container_width=True, hide_index=True, on_select="rerun", selection_mode="single-row", key="home_top20")
        if ev.selection.rows:
            st.session_state["selected_target"], st.session_state["current_page"] = disp.iloc[ev.selection.rows[0]]["종목명"], "detail"; st.rerun()
elif page == "scanner":
    u_df = st.session_state["unified_results"]
    if u_df is None: st.info("왼쪽 사이드바에서 스캔을 실행해 주세요.")
    elif u_df.empty: st.info("조건에 맞는 종목이 없습니다.")
    else:
        st.subheader(f"📋 [{st.session_state['unified_mode_label']}] 결과 ({len(u_df)}개)")
        ev = st.dataframe(u_df, use_container_width=True, hide_index=True, on_select="rerun", selection_mode="single-row", key="scanner_table")
        if ev.selection.rows:
            clicked = u_df.iloc[ev.selection.rows[0]]["종목명"]
            if st.session_state["selected_target"] != clicked: st.session_state["selected_target"] = clicked; st.rerun()
        st.divider()
        render_stock_detail_section(st.session_state["selected_target"], df_krx, saved_s, uid, params, market_indices, history_years, entry_sensitivity, key_prefix="scan_detail")
else:
    render_stock_detail_section(st.session_state["selected_target"], df_krx, saved_s, uid, params, market_indices, history_years, entry_sensitivity, key_prefix="detail")
