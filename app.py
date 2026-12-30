from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from datetime import datetime, timedelta
import hashlib
import json
import os
import threading
import time
from bs4 import BeautifulSoup
from dotenv import load_dotenv
import FinanceDataReader as fdr
import numpy as np
import opendartreader
import pandas as pd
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
    page_title="한국 주식 통합 분석기 (모바일 MTS + Supabase 영구저장)",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="collapsed",
)
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(BASE_DIR, ".env"))


def get_dart_key():
    k = os.getenv("DART_API_KEY")
    try:
        if not k and "DART_API_KEY" in st.secrets:
            k = st.secrets["DART_API_KEY"]
    except Exception:
        pass
    return k


DART_KEY = get_dart_key()


@st.cache_resource
def init_dart(api_key):
    if not api_key:
        return None
    try:
        with ThreadPoolExecutor(max_workers=1) as ex:
            return ex.submit(opendartreader.OpenDartReader, api_key).result(timeout=15)
    except Exception:
        return None


dart = init_dart(DART_KEY)

KIS_APP_KEY = os.getenv("KIS_APP_KEY")
KIS_APP_SECRET = os.getenv("KIS_APP_SECRET")
try:
    if not KIS_APP_KEY and "KIS_APP_KEY" in st.secrets:
        KIS_APP_KEY = st.secrets["KIS_APP_KEY"]
    if not KIS_APP_SECRET and "KIS_APP_SECRET" in st.secrets:
        KIS_APP_SECRET = st.secrets["KIS_APP_SECRET"]
except Exception:
    pass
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
    "정보창 툴팁",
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


def get_supabase_creds():
    url = os.getenv("SUPABASE_URL")
    key = os.getenv("SUPABASE_KEY")
    try:
        if not url and "SUPABASE_URL" in st.secrets:
            url = st.secrets["SUPABASE_URL"]
        if not key and "SUPABASE_KEY" in st.secrets:
            key = st.secrets["SUPABASE_KEY"]
    except Exception:
        pass
    return url, key


def make_user_key(username: str, pin: str) -> str:
    u = username.strip().lower()
    if not u:
        return "default"
    h = hashlib.sha256(f"{u}:{pin.strip()}".encode("utf-8")).hexdigest()[:16]
    return f"{u}:{h}"


def load_user_settings(user_id: str = "default") -> dict:
    url, key = get_supabase_creds()
    if url and key:
        try:
            endpoint = f"{url.rstrip('/')}/rest/v1/user_settings"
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
            endpoint = f"{url.rstrip('/')}/rest/v1/user_settings"
            headers = {
                "apikey": key,
                "Authorization": f"Bearer {key}",
                "Content-Type": "application/json",
                "Prefer": "resolution=merge-duplicates",
            }
            requests.post(endpoint, headers=headers, json={"user_id": user_id, "settings": settings}, timeout=5)
        except Exception:
            pass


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
    body = {"grant_type": "client_credentials", "appkey": app_key, "secretkey": app_secret}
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
        body = {"grant_type": "client_credentials", "appkey": KIS_APP_KEY, "secretkey": KIS_APP_SECRET}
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
                sub_msg = {
                    "header": {
                        "approval_key": mgr["approval_key"],
                        "custtype": "P",
                        "tr_type": "1",
                        "content-type": "utf-8",
                    },
                    "body": {"input": {"tr_id": "H0STCNT0", "tr_key": my_code}},
                }
                ws.send(json.dumps(sub_msg))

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
                            tr_code, tr_time = fields[0], fields[1]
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
                                "ts": time.time(),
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
    p = float(live["price"])
    v = float(live["vol"])
    if d.index[-1].date() == today_ts.date():
        idx = d.index[-1]
        d.loc[idx, "Close"] = p
        d.loc[idx, "High"] = max(float(d.loc[idx, "High"]), p)
        d.loc[idx, "Low"] = min(float(d.loc[idx, "Low"]), p)
        d.loc[idx, "Volume"] = max(float(d.loc[idx, "Volume"]), v)
    else:
        new_row = pd.DataFrame([{"Open": p, "High": p, "Low": p, "Close": p, "Volume": v}], index=[today_ts])
        d = pd.concat([d, new_row])
    return d, live["time"]


# 화이트 모드 + 모바일 반응형 CSS + 종목 헤더 상단 고정
st.markdown(
    """
<style>
    .stApp, section.main, [data-testid="stAppViewContainer"], [data-testid="stVerticalBlock"] { overflow: visible !important; }
    .stApp { background-color: #ffffff; color: #1a1f27; }
    [data-testid="stSidebar"] { background-color: #f7f9fc; }
    .mts-sticky-stock-header {
        position: sticky; top: 46px; z-index: 990;
        background-color: #ffffff; box-shadow: 0 2px 8px rgba(15, 23, 42, 0.08);
    }
    div[data-testid="stMetric"] {
        background-color: #f8fafc; border: 1px solid #e5e9f0;
        padding: 10px 12px; border-radius: 10px;
    }
    div[data-testid="stMetricLabel"], div[data-testid="stMetricLabel"] p {
        font-size: 13px !important; white-space: normal !important;
        line-height: 1.25 !important; overflow: visible !important; text-overflow: unset !important;
    }
    div[data-testid="stMetricValue"], div[data-testid="stMetricValue"] > div {
        font-size: 19px !important; font-weight: 700 !important;
        white-space: normal !important; overflow: visible !important; text-overflow: unset !important;
    }
    @media (max-width: 768px) {
        .block-container { padding-top: 1.1rem !important; padding-left: 0.5rem !important; padding-right: 0.5rem !important; }
        .mts-sticky-stock-header { top: 42px; }
        h1 { font-size: 1.3rem !important; }
        div[data-testid="stMetric"] { padding: 6px 8px !important; }
        div[data-testid="stMetricLabel"] p { font-size: 11px !important; }
        div[data-testid="stMetricValue"] { font-size: 15px !important; }
    }
</style>
""",
    unsafe_allow_html=True,
)

if "user_id" not in st.session_state:
    st.session_state["user_id"] = "default"
if "user_label" not in st.session_state:
    st.session_state["user_label"] = "기본(공용)"
if "user_settings" not in st.session_state:
    st.session_state["user_settings"] = load_user_settings(st.session_state["user_id"])
if "unified_results" not in st.session_state:
    st.session_state["unified_results"] = None
if "unified_mode_label" not in st.session_state:
    st.session_state["unified_mode_label"] = ""
if "selected_target" not in st.session_state:
    st.session_state["selected_target"] = "삼성전자"
if "current_page" not in st.session_state:
    st.session_state["current_page"] = "home"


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


def calc_dynamic_price_levels(df: pd.DataFrame, vp_lookback: int = 120) -> dict:
    curr = df.iloc[-1]
    close = float(curr["Close"])
    atr = float(curr["ATR"]) if ("ATR" in df.columns and pd.notna(curr["ATR"])) else (close * 0.025)

    stop_candidates = []
    if len(df) >= 5:
        stop_candidates.append(("5일저점", float(df["Low"].iloc[-5:].min()) * 0.99))
    if pd.notna(curr.get("MA20")):
        stop_candidates.append(("20일선", float(curr["MA20"]) * 0.99))
    if pd.notna(curr.get("BB_Lower")):
        stop_candidates.append(("BB하단", float(curr["BB_Lower"])))
    stop_candidates.append(("ATR×1.8", close - atr * 1.8))

    valid_stops = [(lbl, p) for lbl, p in stop_candidates if close * 0.88 <= p <= close * 0.98]
    stop_label, raw_stop = max(valid_stops, key=lambda x: x[1]) if valid_stops else ("ATR×1.8", close - atr * 1.8)
    stop_loss = round_to_krx_tick(raw_stop)

    target_candidates = []
    vp = calc_volume_profile(df.tail(min(vp_lookback, len(df))), bins=20)
    if vp and vp["poc_high"] > close * 1.03:
        target_candidates.append(("POC저항", float(vp["poc_high"])))
    if pd.notna(curr.get("BB_Upper")):
        target_candidates.append(("BB상단", float(curr["BB_Upper"])))
    if len(df) >= 20:
        target_candidates.append(("20일고점", float(df["High"].iloc[-20:].max())))
    if len(df) >= 60:
        target_candidates.append(("60일고점", float(df["High"].iloc[-60:].max())))
    target_candidates.append(("ATR×2.5", close + atr * 2.5))

    valid_targets = [(lbl, p) for lbl, p in target_candidates if close * 1.04 <= p <= close * 1.35]
    target_label, raw_target = min(valid_targets, key=lambda x: x[1]) if valid_targets else ("ATR×2.5", close + atr * 2.5)
    target_price = round_to_krx_tick(raw_target)

    stop_pct = ((stop_loss - close) / close) * 100.0 if close > 0 else 0.0
    target_pct = ((target_price - close) / close) * 100.0 if close > 0 else 0.0
    risk = max(1.0, close - stop_loss)
    reward = max(0.0, target_price - close)
    rr_ratio = round(reward / risk, 2)

    return {
        "stop_loss": stop_loss,
        "stop_label": stop_label,
        "stop_pct": round(stop_pct, 1),
        "target_price": target_price,
        "target_label": target_label,
        "target_pct": round(target_pct, 1),
        "rr_ratio": rr_ratio,
    }


@st.cache_data(ttl=3600)
def get_krx_list():
    def _fetch():
        return fdr.StockListing("KRX")

    try:
        with ThreadPoolExecutor(max_workers=1) as ex:
            df = ex.submit(_fetch).result(timeout=8)
            if df is not None and not df.empty:
                return df
    except (FuturesTimeoutError, Exception):
        pass

    fallback = [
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
    ]
    return pd.DataFrame(fallback)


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
        if ref_date is not None:
            sub = idx_df[idx_df.index <= ref_date]
            if not sub.empty:
                val = sub["Bullish"].iloc[-1]
                return bool(val) if pd.notna(val) else True
        val = idx_df["Bullish"].iloc[-1]
        return bool(val) if pd.notna(val) else True
    except Exception:
        return True


def evaluate_chart_shape(df: pd.DataFrame) -> dict | None:
    if df is None or len(df) < 40:
        return None
    close, open_p, high_p, low_p, vol = df["Close"].astype(float), df["Open"].astype(float), df["High"].astype(float), df["Low"].astype(float), df["Volume"].astype(float)
    shapes = []
    curr_c, curr_o, curr_h, curr_l = float(close.iloc[-1]), float(open_p.iloc[-1]), float(high_p.iloc[-1]), float(low_p.iloc[-1])
    rng = max(1e-9, curr_h - curr_l)

    if ((min(curr_o, curr_c) - curr_l) / rng) >= 0.5 and curr_c >= curr_o * 0.995:
        shapes.append("아랫꼬리 지지")
    r_prev = (float(high_p.iloc[-25:-10].max()) - float(low_p.iloc[-25:-10].min())) / max(1.0, float(low_p.iloc[-25:-10].min()))
    r_now = (float(high_p.iloc[-10:].max()) - float(low_p.iloc[-10:].min())) / max(1.0, float(low_p.iloc[-10:].min()))
    if r_prev > 0.08 and r_now <= r_prev * 0.65 and curr_c >= float(high_p.iloc[-10:].max()) * 0.96:
        shapes.append("수렴형 축소")
    low_seg1, low_seg2 = float(low_p.iloc[-35:-15].min()), float(low_p.iloc[-15:].min())
    if low_seg1 > 0 and abs(low_seg2 - low_seg1) / low_seg1 <= 0.03 and curr_c > curr_o and curr_c > low_seg2 * 1.03:
        shapes.append("이중바닥 리테스트")
    prev_body, prev_open = float(close.iloc[-3]) - float(open_p.iloc[-3]), float(open_p.iloc[-3])
    if prev_open > 0 and (prev_body / prev_open) >= 0.07 and float(vol.iloc[-1]) < float(vol.iloc[-3]) * 0.45 and curr_c >= prev_open * 1.02:
        shapes.append("기준봉 소화")
    if not shapes:
        return None
    stop_loss = round_to_krx_tick(min(float(low_p.iloc[-5:].min()), curr_l) * 0.99)
    target_price = round_to_krx_tick(max(float(high_p.iloc[-20:].max()), curr_c * 1.07))
    risk = max(1.0, curr_c - stop_loss)
    return {"shapes": ", ".join(shapes), "stop_loss": stop_loss, "target_price": target_price, "rr_ratio": round(max(0.0, target_price - curr_c) / risk, 2)}


def resample_ohlcv(df, timeframe):
    if timeframe == "일":
        return df.copy()
    rule = "W-FRI" if timeframe == "주" else "ME"
    return df.resample(rule).agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}).dropna(subset=["Open", "Close"])


def calc_wma(series, period):
    weights = np.arange(1, period + 1)
    return series.rolling(period).apply(lambda x: np.dot(x, weights) / weights.sum(), raw=True)


def calc_hma(series, period=9):
    return calc_wma(2 * calc_wma(series, max(1, int(period / 2))) - calc_wma(series, period), max(1, int(np.sqrt(period))))


def calc_volume_profile(df, bins=20):
    price_min, price_max = df["Low"].min(), df["High"].max()
    if pd.isna(price_min) or pd.isna(price_max) or price_min >= price_max:
        return None
    edges = np.linspace(price_min, price_max, bins + 1)
    centers = (edges[:-1] + edges[1:]) / 2
    vol_by_bin = np.zeros(bins)
    typical_price = (df["High"] + df["Low"] + df["Close"]) / 3.0
    for i, vol in zip(np.clip(np.digitize(typical_price, edges) - 1, 0, bins - 1), df["Volume"]):
        vol_by_bin[i] += vol
    poc_idx = int(np.argmax(vol_by_bin))
    return {"poc_price": float(centers[poc_idx]), "poc_low": float(edges[poc_idx]), "poc_high": float(edges[poc_idx + 1]), "max_vol": float(vol_by_bin.max())}


def add_technical_indicators(df, params):
    df = df.copy()
    close, high, low = df["Close"], df["High"], df["Low"]
    df["MA5"] = close.rolling(5).mean()
    df["MA10"] = close.rolling(10).mean()
    df["MA20"] = close.rolling(20).mean()
    df["MA60"] = close.rolling(60).mean()
    bb_mid, bb_std = close.rolling(params["bb_period"]).mean(), close.rolling(params["bb_period"]).std()
    df["BB_Upper"], df["BB_Lower"] = bb_mid + bb_std * params["bb_std"], bb_mid - bb_std * params["bb_std"]
    df["HMA"] = calc_hma(close, params["hma_period"])
    df["HMA_Up"] = df["HMA"] >= df["HMA"].shift(1)

    delta = close.diff()
    gain = delta.where(delta > 0, 0).ewm(alpha=1 / params["rsi_period"], adjust=False).mean()
    loss = (-delta.where(delta < 0, 0)).ewm(alpha=1 / params["rsi_period"], adjust=False).mean()
    df["RSI"] = 100 - (100 / (1 + (gain / loss.replace(0, np.nan))))
    df["RSI_Signal"] = df["RSI"].rolling(params["rsi_sig"]).mean()

    ema_fast, ema_slow = close.ewm(span=params["macd_fast"], adjust=False).mean(), close.ewm(span=params["macd_slow"], adjust=False).mean()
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
    df["Plus_DI"] = 100 * (pd.Series(plus_dm, index=df.index).ewm(alpha=1 / adx_p, adjust=False).mean() / tr_n.replace(0, np.nan))
    df["Minus_DI"] = 100 * (pd.Series(minus_dm, index=df.index).ewm(alpha=1 / adx_p, adjust=False).mean() / tr_n.replace(0, np.nan))
    dx = 100 * ((df["Plus_DI"] - df["Minus_DI"]).abs() / (df["Plus_DI"] + df["Minus_DI"]).replace(0, np.nan))
    df["ADX"] = dx.ewm(alpha=1 / adx_p, adjust=False).mean()

    low_n, high_n = low.rolling(params["stoch_k"]).min(), high.rolling(params["stoch_k"]).max()
    df["Stoch_K"] = (100 * ((close - low_n) / (high_n - low_n).replace(0, np.nan))).rolling(params["stoch_smooth_k"]).mean()
    df["Stoch_D"] = df["Stoch_K"].rolling(params["stoch_d"]).mean()
    df["Drawdown_20"] = ((close - high.rolling(20).max()) / high.rolling(20).max().replace(0, np.nan)) * 100
    df["Vol_MA5"] = df["Volume"].rolling(5).mean()
    df["Vol_Ratio5"] = df["Volume"] / df["Vol_MA5"].replace(0, np.nan)
    df["Low_3"] = low.shift(1).rolling(3).min()
    df["Is_Bullish"] = close > df["Open"]
    return df


def evaluate_rebound_signals(df):
    if len(df) < 2:
        curr = df.iloc[-1] if len(df) == 1 else pd.Series(dtype=float)
        return [], {k: curr.get(k, np.nan) for k in ["MACD", "MACD_Signal", "ADX", "Plus_DI", "Minus_DI", "Stoch_K", "Stoch_D", "RSI", "RSI_Signal", "Drawdown_20", "Low_3", "Vol_Ratio5"]}
    curr, prev = df.iloc[-1], df.iloc[-2]
    signals = []
    chg_today = ((curr["Close"] - prev["Close"]) / prev["Close"]) * 100 if prev["Close"] > 0 else 0.0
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
    if pd.notna(curr["MA5"]) and pd.notna(prev["MA5"]) and prev["Close"] < prev["MA5"] and curr["Close"] >= curr["MA5"]:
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
    return signals, {k: curr[k] for k in ["MACD", "MACD_Signal", "ADX", "Plus_DI", "Minus_DI", "Stoch_K", "Stoch_D", "RSI", "RSI_Signal", "Drawdown_20", "Low_3", "Vol_Ratio5"]}



# --- 추세추종 관찰 스캐너 (2019~2026 탐색적 검증: 판정기준 미통과, 관찰용) ---
# 검증 요약: 1,234거래, 승률 36.0%, 평균 +0.048R, PF 1.07, 비용 0.5%에서도 +0.028R,
# 4개 구간 중 3개 양수, 포트폴리오 +15.5%/MDD -20.6%. 단 PF>=1.15 기준 미달이라
# 실전 투입 근거가 아니며 페이퍼트레이딩으로 새 데이터 확인이 필요합니다.
TREND_SELL_RULE = "손절 도달 시 전량 / +2R에서 절반 / 나머지 고점-3ATR 트레일링 또는 20일선 종가 이탈 / 최대 120거래일"

def evaluate_trend_signal(df: pd.DataFrame, market_bullish: bool = True,
                          account_value: float = 10_000_000, risk_pct: float = 1.0) -> dict | None:
    """종가 확정 기준 추세추종 신호. 다음 거래일 지정가 진입 계획을 반환."""
    if df is None or len(df) < 65:
        return None
    curr, prev = df.iloc[-1], df.iloc[-2]
    close = float(curr["Close"])
    ma20, ma60 = float(curr["MA20"]), float(curr["MA60"])
    prev_close, prev_ma20, prev_ma60 = float(prev["Close"]), float(prev["MA20"]), float(prev["MA60"])
    atr = float(curr["ATR"]) if pd.notna(curr["ATR"]) else close * 0.025
    amt20 = float((df["Close"] * df["Volume"]).tail(20).mean())
    reasons = []
    if not market_bullish:
        return None
    if not (prev_close <= prev_ma20 and close > ma20):
        return None
    reasons.append("20일선 상향돌파")
    if not ma20 > ma60:
        return None
    reasons.append("20일선>60일선")
    if not ma60 > prev_ma60:
        return None
    reasons.append("60일선 상승")
    if amt20 < 1e10 or close < 1000:
        return None
    reasons.append(f"20일 평균 거래대금 {amt20/1e8:,.0f}억원")
    entry_limit = round_to_krx_tick(close * 1.005)
    cancel_price = round_to_krx_tick(close * 1.02)
    stop_loss = round_to_krx_tick(entry_limit - 2.5 * atr)
    risk_per_share = entry_limit - stop_loss
    if risk_per_share <= 0:
        return None
    risk_frac = risk_per_share / entry_limit
    if risk_frac > 0.10 or risk_frac < 0.015:
        return None
    target_price = round_to_krx_tick(entry_limit + 2.0 * risk_per_share)
    qty_by_risk = int((account_value * risk_pct / 100.0) // risk_per_share)
    qty_by_cap = int((account_value * 0.20) // entry_limit)  # 종목당 비중 상한 20%
    qty = max(0, min(qty_by_risk, qty_by_cap))
    return {
        "reasons": ", ".join(reasons),
        "entry_limit": entry_limit,
        "cancel_price": cancel_price,
        "stop_loss": stop_loss,
        "risk_pct": round(-risk_frac * 100, 1),
        "target_price": target_price,
        "rr_ratio": 2.0,
        "qty": qty,
        "position_value": qty * entry_limit,
        "qty_formula": f"수량=min(계좌×{risk_pct:g}%÷(진입가-손절가), 계좌×20%÷진입가)",
        "sell_rule": TREND_SELL_RULE,
    }


def collect_entry_markers(df: pd.DataFrame, market_name: str = "KOSPI", index_dict: dict = None, use_market_filter: bool = False, vp_lookback: int = 120, cooldown_days: int = 5, sensitivity: str = "보통", include_sell: bool = True, hold_days: int = 5):
    """남은 두 스캐너(반등초입·차트모양) 기준 진입/매도 마커."""
    markers = []
    if df is None or len(df) < 65:
        return markers

    sell_by_idx = {}
    last_idx = -999
    start_idx = max(65, len(df) - 250)
    for i in range(start_idx, len(df)):
        if i - last_idx < cooldown_days:
            continue
        if use_market_filter and index_dict:
            if not is_market_bullish(market_name, index_dict, ref_date=df.index[i]):
                continue
        sub_df = df.iloc[: i + 1]
        sigs, _ = evaluate_rebound_signals(sub_df)
        shape_res = evaluate_chart_shape(sub_df)

        tags = []
        if len(sigs) >= 2:
            tags.append("반등초입")
        if shape_res:
            tags.append("차트모양")
        if not tags:
            continue

        markers.append({
            "time": df.index[i].strftime("%Y-%m-%d"),
            "position": "belowBar",
            "color": "#16a34a" if tags[0] == "반등초입" else "#f59e0b",
            "shape": "arrowUp",
            "size": 1,
            "text": "+".join(tags),
        })
        last_idx = i

        if include_sell and (i + 1 < len(df)):
            lv = calc_dynamic_price_levels(sub_df, vp_lookback=vp_lookback)
            ref_stop, ref_target = lv["stop_loss"], lv["target_price"]
            exit_idx = min(len(df) - 1, i + hold_days)
            exit_lbl, exit_color = f"매도({hold_days}일)", "#2563eb"
            for j in range(i + 1, exit_idx + 1):
                if float(df["Low"].iloc[j]) <= ref_stop:
                    exit_idx, exit_lbl, exit_color = j, "손절청산", "#475569"
                    break
                if float(df["High"].iloc[j]) >= ref_target:
                    exit_idx, exit_lbl, exit_color = j, "목표청산", "#0284c7"
                    break
            sell_by_idx[exit_idx] = (exit_lbl, exit_color)

    if include_sell:
        for i in range(1, len(df)):
            curr, prev = df.iloc[i], df.iloc[i - 1]
            rsi_exit = pd.notna(curr["RSI"]) and pd.notna(curr["RSI_Signal"]) and curr["RSI"] >= 65 and prev["RSI"] >= prev["RSI_Signal"] and curr["RSI"] < curr["RSI_Signal"]
            stoch_exit = pd.notna(curr["Stoch_K"]) and pd.notna(curr["Stoch_D"]) and curr["Stoch_K"] >= 75 and prev["Stoch_K"] >= prev["Stoch_D"] and curr["Stoch_K"] < curr["Stoch_D"]
            if (rsi_exit or stoch_exit) and i not in sell_by_idx:
                sell_by_idx[i] = ("과열매도", "#2563eb")
        for idx_s, (lbl_s, col_s) in sell_by_idx.items():
            markers.append({
                "time": df.index[idx_s].strftime("%Y-%m-%d"),
                "position": "aboveBar",
                "color": col_s,
                "shape": "arrowDown",
                "size": 1,
                "text": lbl_s,
            })

    markers.sort(key=lambda x: x["time"])
    return markers


def collect_indicator_markers(df: pd.DataFrame):
    rsi_m, macd_m, stoch_m, adx_m = [], [], [], []
    if df is None or len(df) < 10:
        return rsi_m, macd_m, stoch_m, adx_m
    for i in range(max(1, len(df) - 250), len(df)):
        curr, prev, t_str = df.iloc[i], df.iloc[i - 1], df.index[i].strftime("%Y-%m-%d")
        if pd.notna(curr["RSI"]) and pd.notna(curr["RSI_Signal"]) and pd.notna(prev["RSI"]) and pd.notna(prev["RSI_Signal"]):
            if curr["RSI"] <= 45 and prev["RSI"] <= prev["RSI_Signal"] and curr["RSI"] > curr["RSI_Signal"]:
                rsi_m.append({"time": t_str, "position": "belowBar", "color": "#e53935", "shape": "arrowUp", "size": 1, "text": ""})
            elif curr["RSI"] >= 60 and prev["RSI"] >= prev["RSI_Signal"] and curr["RSI"] < curr["RSI_Signal"]:
                rsi_m.append({"time": t_str, "position": "aboveBar", "color": "#1e88e5", "shape": "arrowDown", "size": 1, "text": ""})
        if pd.notna(curr["MACD"]) and pd.notna(curr["MACD_Signal"]) and pd.notna(prev["MACD"]) and pd.notna(prev["MACD_Signal"]):
            if prev["MACD"] <= prev["MACD_Signal"] and curr["MACD"] > curr["MACD_Signal"]:
                macd_m.append({"time": t_str, "position": "belowBar", "color": "#e53935", "shape": "arrowUp", "size": 1, "text": ""})
            elif prev["MACD"] >= prev["MACD_Signal"] and curr["MACD"] < curr["MACD_Signal"]:
                macd_m.append({"time": t_str, "position": "aboveBar", "color": "#1e88e5", "shape": "arrowDown", "size": 1, "text": ""})
        if pd.notna(curr["Stoch_K"]) and pd.notna(curr["Stoch_D"]) and pd.notna(prev["Stoch_K"]) and pd.notna(prev["Stoch_D"]):
            if curr["Stoch_K"] <= 35 and prev["Stoch_K"] <= prev["Stoch_D"] and curr["Stoch_K"] > curr["Stoch_D"]:
                stoch_m.append({"time": t_str, "position": "belowBar", "color": "#e53935", "shape": "arrowUp", "size": 1, "text": ""})
            elif curr["Stoch_K"] >= 65 and prev["Stoch_K"] >= prev["Stoch_D"] and curr["Stoch_K"] < curr["Stoch_D"]:
                stoch_m.append({"time": t_str, "position": "aboveBar", "color": "#1e88e5", "shape": "arrowDown", "size": 1, "text": ""})
        if pd.notna(curr["Plus_DI"]) and pd.notna(curr["Minus_DI"]) and pd.notna(prev["Plus_DI"]) and pd.notna(prev["Minus_DI"]):
            if prev["Plus_DI"] <= prev["Minus_DI"] and curr["Plus_DI"] > curr["Minus_DI"]:
                adx_m.append({"time": t_str, "position": "belowBar", "color": "#e53935", "shape": "arrowUp", "size": 1, "text": ""})
            elif prev["Plus_DI"] >= prev["Minus_DI"] and curr["Plus_DI"] < curr["Minus_DI"]:
                adx_m.append({"time": t_str, "position": "aboveBar", "color": "#1e88e5", "shape": "arrowDown", "size": 1, "text": ""})
    return rsi_m, macd_m, stoch_m, adx_m


def render_mts_lightweight_chart(df: pd.DataFrame, market_name: str = "KOSPI", index_dict: dict = None, visible_bars: int = 125, show_opts: list = None, inv_df: pd.DataFrame = None, sensitivity: str = "보통"):
    show_opts = show_opts if show_opts is not None else ALL_CHART_OPTS
    show_ma = "이평선(5·10·20·60)" in show_opts
    show_bb = "볼린저밴드" in show_opts
    show_hma = "HMA" in show_opts
    show_vp = "반투명 매물대(POC)" in show_opts
    show_entry = "진입타점 마커" in show_opts
    show_sell = "매도타점 마커" in show_opts
    show_ind_arrows = "보조지표 화살표" in show_opts
    show_tooltip = "정보창 툴팁" in show_opts
    show_rsi, show_macd, show_stoch, show_adx = "RSI" in show_opts, "MACD" in show_opts, "스토캐스틱" in show_opts, "ADX" in show_opts
    show_supply_opt = "수급(외인·기관)" in show_opts

    frgn_map, orgn_map = {}, {}
    if inv_df is not None and not inv_df.empty and "stck_bsop_date" in inv_df.columns:
        for _, ir in inv_df.iterrows():
            raw_dt = str(ir.get("stck_bsop_date", "")).strip()
            if len(raw_dt) == 8:
                t_key = f"{raw_dt[:4]}-{raw_dt[4:6]}-{raw_dt[6:8]}"
                frgn_map[t_key] = int(pd.to_numeric(ir.get("frgn_ntby_qty", 0), errors="coerce") or 0)
                orgn_map[t_key] = int(pd.to_numeric(ir.get("orgn_ntby_qty", 0), errors="coerce") or 0)
    has_supply = show_supply_opt and (len(frgn_map) > 0 or len(orgn_map) > 0)

    candles, buy_vols, sell_vols = [], [], []
    ma5_d, ma10_d, ma20_d, ma60_d, bb_u_d, bb_l_d, hma_d = [], [], [], [], [], [], []
    rsi_d, rsi_sig_d, macd_d, macd_sig_d, macd_hist_d = [], [], [], [], []
    stoch_k_d, stoch_d_d, adx_d, pdi_d, mdi_d = [], [], [], [], []
    frgn_d, orgn_d = [], []

    for ts, row in df.iterrows():
        t_str = ts.strftime("%Y-%m-%d")
        o, h, l, c, v = float(row["Open"]), float(row["High"]), float(row["Low"]), float(row["Close"]), float(row["Volume"])
        candles.append({"time": t_str, "open": round(o), "high": round(h), "low": round(l), "close": round(c)})
        rng = h - l
        buy_ratio = max(0.0, min(1.0, (c - l) / rng if rng > 0 else (1.0 if c >= o else 0.0)))
        sell_vols.append({"time": t_str, "value": round(v), "color": "rgba(30, 136, 229, 0.55)"})
        buy_vols.append({"time": t_str, "value": round(v * buy_ratio), "color": "rgba(229, 57, 53, 0.72)"})
        for arr, col in [(ma5_d, "MA5"), (ma10_d, "MA10"), (ma20_d, "MA20"), (ma60_d, "MA60"), (bb_u_d, "BB_Upper"), (bb_l_d, "BB_Lower")]:
            arr.append({"time": t_str, "value": round(float(row[col]))} if pd.notna(row[col]) else {"time": t_str})
        hma_d.append({"time": t_str, "value": round(float(row["HMA"])), "color": "#00b050" if bool(row["HMA_Up"]) else "#0066ff"} if pd.notna(row["HMA"]) else {"time": t_str})
        for arr, col in [(rsi_d, "RSI"), (rsi_sig_d, "RSI_Signal"), (macd_d, "MACD"), (macd_sig_d, "MACD_Signal"), (stoch_k_d, "Stoch_K"), (stoch_d_d, "Stoch_D"), (adx_d, "ADX"), (pdi_d, "Plus_DI"), (mdi_d, "Minus_DI")]:
            arr.append({"time": t_str, "value": round(float(row[col]), 2)} if pd.notna(row[col]) else {"time": t_str})
        if pd.notna(row["MACD_Hist"]):
            hv = float(row["MACD_Hist"])
            macd_hist_d.append({"time": t_str, "value": round(hv, 2), "color": "rgba(229, 57, 53, 0.45)" if hv >= 0 else "rgba(30, 136, 229, 0.45)"})
        else:
            macd_hist_d.append({"time": t_str})
        if t_str in frgn_map:
            fv = frgn_map[t_str]
            frgn_d.append({"time": t_str, "value": fv, "color": "rgba(229, 57, 53, 0.72)" if fv >= 0 else "rgba(30, 136, 229, 0.72)"})
        else:
            frgn_d.append({"time": t_str})
        if t_str in orgn_map:
            ov = orgn_map[t_str]
            orgn_d.append({"time": t_str, "value": ov, "color": "rgba(229, 57, 53, 0.72)" if ov >= 0 else "rgba(30, 136, 229, 0.72)"})
        else:
            orgn_d.append({"time": t_str})

    all_pos_markers = collect_entry_markers(df, market_name=market_name, index_dict=index_dict, use_market_filter=False, vp_lookback=120, cooldown_days=5, sensitivity=sensitivity, include_sell=show_sell, hold_days=5) if (show_entry or show_sell) else []
    markers = [m for m in all_pos_markers if (m["position"] == "belowBar" and show_entry) or (m["position"] == "aboveBar" and show_sell)]
    rsi_markers, macd_markers, stoch_markers, adx_markers = collect_indicator_markers(df) if show_ind_arrows else ([], [], [], [])

    total_bars = len(candles)
    from_idx = max(0, total_bars - visible_bars)
    active_panes = [p for flag, p in [(show_rsi, "rsi"), (show_macd, "macd"), (show_stoch, "stoch"), (show_adx, "adx")] if flag]
    if has_supply:
        active_panes.extend(["frgn", "orgn"])
    last_pane = active_panes[-1] if active_panes else "main"
    total_height = 460 + sum(135 if p in ("frgn", "orgn") else 160 for p in active_panes)
    bottom_style = "border-bottom: 1px solid #e5e9f0; border-radius: 0 0 8px 8px;"
    panes_html = ""
    for p, title, h in [
        ("rsi", "RSI / Signal", 135),
        ("macd", "MACD", 135),
        ("stoch", "스토캐스틱 Slow", 135),
        ("adx", "ADX / +DI / -DI", 135),
        ("frgn", "외국인 순매수(주)", 115),
        ("orgn", "기관 순매수(주)", 115),
    ]:
        if p in active_panes:
            b = bottom_style if last_pane == p else ""
            panes_html += f'<div class="pane-title">{title} <span id="v-{p}" style="font-weight:500; margin-left:6px;"></span></div><div id="{p}-chart" class="chart-box" style="height: {h}px; {b}"></div>\n'
    main_wrap_bottom = "border-bottom: 1px solid #e5e9f0; border-radius: 8px;" if last_pane == "main" else "border-radius: 8px 8px 0 0;"

    html = f"""
    <!DOCTYPE html><html><head>
      <meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no">
      <script src="https://unpkg.com/lightweight-charts@4.2.0/dist/lightweight-charts.standalone.production.js"></script>
      <style>
        body {{ margin: 0; padding: 0; background: #ffffff; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }}
        .pane-title {{ font-size: 11px; font-weight: 700; color: #475569; background: #f8fafc; padding: 3px 8px; border-left: 1px solid #e5e9f0; border-right: 1px solid #e5e9f0; border-top: 1px solid #e5e9f0; }}
        .up {{ color: #e53935; font-weight: 700; }} .dn {{ color: #1e88e5; font-weight: 700; }}
        .chart-wrap {{ position: relative; width: 100%; border-left: 1px solid #e5e9f0; border-right: 1px solid #e5e9f0; border-top: 1px solid #e5e9f0; {main_wrap_bottom} overflow: hidden; }}
        #main-legend {{ position: absolute; top: 6px; left: 8px; z-index: 10; font-size: 10px; color: #475569; pointer-events: none; background: rgba(255,255,255,0.78); padding: 2px 6px; border-radius: 4px; }}
        #mts-tooltip {{ position: absolute; top: 28px; left: 10px; z-index: 20; display: none; min-width: 185px; background: rgba(20, 24, 31, 0.88); color: #f8fafc; border-radius: 6px; padding: 8px 10px; font-size: 11px; line-height: 1.45; box-shadow: 0 4px 14px rgba(0,0,0,0.28); backdrop-filter: blur(4px); pointer-events: auto; }}
        #mts-tooltip .tt-head {{ display: flex; justify-content: space-between; font-weight: 700; border-bottom: 1px solid rgba(255,255,255,0.16); padding-bottom: 3px; margin-bottom: 4px; }}
        #mts-tooltip .tt-close {{ cursor: pointer; color: #94a3b8; }}
        #mts-tooltip .tt-row {{ display: flex; justify-content: space-between; gap: 10px; }}
        #mts-tooltip .tt-lbl {{ color: #cbd5e1; }}
        #mts-tooltip .tt-sec {{ color: #94a3b8; font-size: 10px; margin-top: 4px; border-top: 1px solid rgba(255,255,255,0.10); padding-top: 3px; font-weight: 600; }}
        #mts-tooltip .tt-up {{ color: #ff6b6b; font-weight: 700; }} #mts-tooltip .tt-dn {{ color: #60a5fa; font-weight: 700; }}
        #vp-canvas {{ position: absolute; top: 0; left: 0; width: 100%; height: 100%; pointer-events: none; z-index: 1; }}
        #main-chart {{ position: relative; z-index: 2; width: 100%; height: 440px; }}
        .chart-box {{ width: 100%; border-left: 1px solid #e5e9f0; border-right: 1px solid #e5e9f0; }}
      </style>
    </head><body>
      <div class="chart-wrap" style="height: 440px;">
        <div id="main-legend"><span style="color:#ff8f00;">■</span>5 <span style="color:#00897b;">■</span>10 <span style="color:#d81b60;">■</span>20 <span style="color:#5e35b1;">■</span>60 <span style="color:#64748b;">■</span>BB(20,2)</div>
        <div id="mts-tooltip"><div class="tt-head"><span id="tt-date">-</span><span class="tt-close" id="tt-close">×</span></div><div id="tt-body"></div></div>
        <canvas id="vp-canvas"></canvas><div id="main-chart"></div>
      </div>
      {panes_html}
      <script>
        const candles = {json.dumps(candles)}, sellVols = {json.dumps(sell_vols)}, buyVols = {json.dumps(buy_vols)};
        const markers = {json.dumps(markers)}, rsiMarkers = {json.dumps(rsi_markers)}, macdMarkers = {json.dumps(macd_markers)}, stochMarkers = {json.dumps(stoch_markers)}, adxMarkers = {json.dumps(adx_markers)};
        const showVP = {'true' if show_vp else 'false'}, showTooltip = {'true' if show_tooltip else 'false'};
        const showRsi = {'true' if show_rsi else 'false'}, showMacd = {'true' if show_macd else 'false'}, showStoch = {'true' if show_stoch else 'false'}, showAdx = {'true' if show_adx else 'false'}, hasSupply = {'true' if has_supply else 'false'};
        const lastPane = {json.dumps(last_pane)};
        const ma5Data = {json.dumps(ma5_d)}, ma10Data = {json.dumps(ma10_d)}, ma20Data = {json.dumps(ma20_d)}, ma60Data = {json.dumps(ma60_d)};
        const bbUpperData = {json.dumps(bb_u_d)}, bbLowerData = {json.dumps(bb_l_d)}, hmaData = {json.dumps(hma_d)};
        const rsiData = {json.dumps(rsi_d)}, rsiSigData = {json.dumps(rsi_sig_d)}, macdData = {json.dumps(macd_d)}, macdSigData = {json.dumps(macd_sig_d)}, macdHistData = {json.dumps(macd_hist_d)};
        const stochKData = {json.dumps(stoch_k_d)}, stochDData = {json.dumps(stoch_d_d)}, adxData = {json.dumps(adx_d)}, pdiData = {json.dumps(pdi_d)}, mdiData = {json.dumps(mdi_d)};
        const frgnData = {json.dumps(frgn_d)}, orgnData = {json.dumps(orgn_d)};

        const baseOpts = (el, showTime, transparentBg = false) => ({{
          width: el.clientWidth, height: el.clientHeight,
          layout: {{ background: {{ type: 'solid', color: transparentBg ? 'transparent' : '#ffffff' }}, textColor: '#334155', fontSize: 10, attributionLogo: false }},
          grid: {{ vertLines: {{ color: '#f1f5f9' }}, horzLines: {{ color: '#f1f5f9' }} }},
          crosshair: {{ mode: LightweightCharts.CrosshairMode.Normal, vertLine: {{ visible: true, labelVisible: showTime }}, horzLine: {{ visible: true, labelVisible: true }} }},
          rightPriceScale: {{ borderColor: '#e2e8f0', minimumWidth: 72 }},
          timeScale: {{ borderColor: '#e2e8f0', visible: showTime, timeVisible: false, rightOffset: 6 }},
          handleScroll: {{ mouseWheel: true, pressedMouseMove: true, horzTouchDrag: true, vertTouchDrag: false }},
          handleScale: {{ axisPressedMouseMove: true, mouseWheel: true, pinch: true }},
        }});

        const mainEl = document.getElementById('main-chart');
        const mainChart = LightweightCharts.createChart(mainEl, baseOpts(mainEl, lastPane === 'main', true));
        mainChart.priceScale('right').applyOptions({{ scaleMargins: {{ top: 0.08, bottom: 0.25 }} }});
        const candleSeries = mainChart.addCandlestickSeries({{ upColor: '#e53935', downColor: '#1e88e5', borderUpColor: '#e53935', borderDownColor: '#1e88e5', wickUpColor: '#e53935', wickDownColor: '#1e88e5' }});
        candleSeries.setData(candles);
        if (markers.length) candleSeries.setMarkers(markers);

        const totalVolSeries = mainChart.addHistogramSeries({{ priceFormat: {{ type: 'volume' }}, priceScaleId: 'vol', lastValueVisible: false }});
        const buyVolSeries = mainChart.addHistogramSeries({{ priceFormat: {{ type: 'volume' }}, priceScaleId: 'vol', priceLineVisible: false, lastValueVisible: false }});
        mainChart.priceScale('vol').applyOptions({{ scaleMargins: {{ top: 0.80, bottom: 0.0 }} }});
        totalVolSeries.setData(sellVols); buyVolSeries.setData(buyVols);

        if ({'true' if show_ma else 'false'}) {{
          mainChart.addLineSeries({{ color: '#ff8f00', lineWidth: 1.2, priceLineVisible: false, lastValueVisible: false, crosshairMarkerVisible: false }}).setData(ma5Data);
          mainChart.addLineSeries({{ color: '#00897b', lineWidth: 1.2, priceLineVisible: false, lastValueVisible: false, crosshairMarkerVisible: false }}).setData(ma10Data);
          mainChart.addLineSeries({{ color: '#d81b60', lineWidth: 1.2, priceLineVisible: false, lastValueVisible: false, crosshairMarkerVisible: false }}).setData(ma20Data);
          mainChart.addLineSeries({{ color: '#5e35b1', lineWidth: 1.2, priceLineVisible: false, lastValueVisible: false, crosshairMarkerVisible: false }}).setData(ma60Data);
        }}
        if ({'true' if show_bb else 'false'}) {{
          mainChart.addLineSeries({{ color: 'rgba(100,116,139,0.55)', lineWidth: 1, lineStyle: 2, priceLineVisible: false, lastValueVisible: false, crosshairMarkerVisible: false }}).setData(bbUpperData);
          mainChart.addLineSeries({{ color: 'rgba(100,116,139,0.55)', lineWidth: 1, lineStyle: 2, priceLineVisible: false, lastValueVisible: false, crosshairMarkerVisible: false }}).setData(bbLowerData);
        }}
        if ({'true' if show_hma else 'false'}) {{
          mainChart.addLineSeries({{ lineWidth: 1.8, priceLineVisible: false, lastValueVisible: false, crosshairMarkerVisible: false }}).setData(hmaData);
        }}

        const vpCanvas = document.getElementById('vp-canvas');
        let pocLine = null;
        function drawVolumeProfile() {{
          const w = mainEl.clientWidth, h = mainEl.clientHeight;
          vpCanvas.width = w; vpCanvas.height = h;
          const ctx = vpCanvas.getContext('2d'); ctx.clearRect(0, 0, w, h);
          if (!showVP || !candles.length) {{ if (pocLine) {{ candleSeries.removePriceLine(pocLine); pocLine = null; }} return; }}
          const range = mainChart.timeScale().getVisibleLogicalRange();
          const startIdx = range ? Math.max(0, Math.floor(range.from)) : 0, endIdx = range ? Math.min(candles.length - 1, Math.ceil(range.to)) : candles.length - 1;
          if (endIdx <= startIdx) return;
          let minP = Infinity, maxP = -Infinity;
          for (let i = startIdx; i <= endIdx; i++) {{ if (candles[i].low < minP) minP = candles[i].low; if (candles[i].high > maxP) maxP = candles[i].high; }}
          if (!isFinite(minP) || !isFinite(maxP) || minP >= maxP) return;
          const bins = 20, step = (maxP - minP) / bins, volBins = new Array(bins).fill(0);
          for (let i = startIdx; i <= endIdx; i++) {{
            const c = candles[i], v = sellVols[i] ? sellVols[i].value : 0;
            volBins[Math.max(0, Math.min(bins - 1, Math.floor(((c.high + c.low + c.close) / 3.0 - minP) / step)))] += v;
          }}
          let maxV = 0, pocIdx = 0;
          for (let b = 0; b < bins; b++) {{ if (volBins[b] > maxV) {{ maxV = volBins[b]; pocIdx = b; }} }}
          if (maxV <= 0) return;
          const plotRight = w - 72, maxBarW = Math.min(plotRight * 0.28, 160);
          for (let b = 0; b < bins; b++) {{
            const yTop = candleSeries.priceToCoordinate(minP + (b + 1) * step), yBot = candleSeries.priceToCoordinate(minP + b * step);
            if (yTop === null || yBot === null) continue;
            ctx.fillStyle = (b === pocIdx) ? 'rgba(99, 102, 241, 0.28)' : 'rgba(148, 163, 184, 0.18)';
            ctx.fillRect(plotRight - (volBins[b] / maxV) * maxBarW, Math.min(yTop, yBot), (volBins[b] / maxV) * maxBarW, Math.max(1.5, Math.abs(yBot - yTop) - 1));
          }}
          if (pocLine) candleSeries.removePriceLine(pocLine);
          pocLine = candleSeries.createPriceLine({{ price: minP + (pocIdx + 0.5) * step, color: 'rgba(100, 116, 139, 0.55)', lineWidth: 1, lineStyle: 2, axisLabelVisible: true, title: '' }});
        }}

        const chartInfos = [{{ chart: mainChart, series: candleSeries, el: mainEl, data: candles }}];
        if (showRsi) {{ const el = document.getElementById('rsi-chart'), ch = LightweightCharts.createChart(el, baseOpts(el, lastPane === 'rsi')); const s = ch.addLineSeries({{ color: '#7e57c2', lineWidth: 1.4, priceLineVisible: false, crosshairMarkerVisible: false }}); s.setData(rsiData); if (rsiMarkers.length) s.setMarkers(rsiMarkers); ch.addLineSeries({{ color: '#ff8f00', lineWidth: 1.2, priceLineVisible: false, lastValueVisible: false, crosshairMarkerVisible: false }}).setData(rsiSigData); s.createPriceLine({{ price: 70, color: 'rgba(229,57,53,0.45)', lineWidth: 1, lineStyle: 2, axisLabelVisible: false }}); s.createPriceLine({{ price: 30, color: 'rgba(22,163,74,0.55)', lineWidth: 1, lineStyle: 2, axisLabelVisible: false }}); chartInfos.push({{ chart: ch, series: s, el, data: rsiData }}); }}
        if (showMacd) {{ const el = document.getElementById('macd-chart'), ch = LightweightCharts.createChart(el, baseOpts(el, lastPane === 'macd')); ch.addHistogramSeries({{ priceLineVisible: false, lastValueVisible: false }}).setData(macdHistData); const s = ch.addLineSeries({{ color: '#e53935', lineWidth: 1.3, priceLineVisible: false, crosshairMarkerVisible: false }}); s.setData(macdData); if (macdMarkers.length) s.setMarkers(macdMarkers); ch.addLineSeries({{ color: '#1e88e5', lineWidth: 1.2, priceLineVisible: false, lastValueVisible: false, crosshairMarkerVisible: false }}).setData(macdSigData); chartInfos.push({{ chart: ch, series: s, el, data: macdData }}); }}
        if (showStoch) {{ const el = document.getElementById('stoch-chart'), ch = LightweightCharts.createChart(el, baseOpts(el, lastPane === 'stoch')); const s = ch.addLineSeries({{ color: '#e53935', lineWidth: 1.3, priceLineVisible: false, crosshairMarkerVisible: false }}); s.setData(stochKData); if (stochMarkers.length) s.setMarkers(stochMarkers); ch.addLineSeries({{ color: '#1e88e5', lineWidth: 1.2, priceLineVisible: false, lastValueVisible: false, crosshairMarkerVisible: false }}).setData(stochDData); s.createPriceLine({{ price: 80, color: 'rgba(229,57,53,0.45)', lineWidth: 1, lineStyle: 2, axisLabelVisible: false }}); s.createPriceLine({{ price: 20, color: 'rgba(22,163,74,0.55)', lineWidth: 1, lineStyle: 2, axisLabelVisible: false }}); chartInfos.push({{ chart: ch, series: s, el, data: stochKData }}); }}
        if (showAdx) {{ const el = document.getElementById('adx-chart'), ch = LightweightCharts.createChart(el, baseOpts(el, lastPane === 'adx')); const s = ch.addLineSeries({{ color: '#ff8f00', lineWidth: 1.3, priceLineVisible: false, crosshairMarkerVisible: false }}); s.setData(adxData); const p = ch.addLineSeries({{ color: '#e53935', lineWidth: 1.2, priceLineVisible: false, lastValueVisible: false, crosshairMarkerVisible: false }}); p.setData(pdiData); if (adxMarkers.length) p.setMarkers(adxMarkers); ch.addLineSeries({{ color: '#1e88e5', lineWidth: 1.2, priceLineVisible: false, lastValueVisible: false, crosshairMarkerVisible: false }}).setData(mdiData); chartInfos.push({{ chart: ch, series: s, el, data: adxData }}); }}
        if (hasSupply) {{
          const fe = document.getElementById('frgn-chart'), fc = LightweightCharts.createChart(fe, baseOpts(fe, false)); const fs = fc.addHistogramSeries({{ priceFormat: {{ type: 'volume' }}, priceLineVisible: false, lastValueVisible: true }}); fs.setData(frgnData); chartInfos.push({{ chart: fc, series: fs, el: fe, data: frgnData }});
          const oe = document.getElementById('orgn-chart'), oc = LightweightCharts.createChart(oe, baseOpts(oe, true)); const os = oc.addHistogramSeries({{ priceFormat: {{ type: 'volume' }}, priceLineVisible: false, lastValueVisible: true }}); os.setData(orgnData); chartInfos.push({{ chart: oc, series: os, el: oe, data: orgnData }});
        }}

        let isSyncingRange = false;
        chartInfos.forEach(({{ chart }}) => chart.timeScale().subscribeVisibleLogicalRangeChange((range) => {{
          if (isSyncingRange || !range) return; isSyncingRange = true;
          chartInfos.forEach((o) => {{ if (o.chart !== chart) o.chart.timeScale().setVisibleLogicalRange(range); }});
          isSyncingRange = false; requestAnimationFrame(drawVolumeProfile);
        }}));
        if (candles.length > 0) mainChart.timeScale().setVisibleLogicalRange({{ from: {from_idx}, to: {total_bars - 1} + 3 }});
        setTimeout(drawVolumeProfile, 120);

        const fmt = (n) => n !== undefined && n !== null ? Number(n).toLocaleString('ko-KR') : '-';
        const byTime = (arr, t) => arr.find((x) => x.time === t);
        const ttEl = document.getElementById('mts-tooltip'), ttDate = document.getElementById('tt-date'), ttBody = document.getElementById('tt-body');
        document.getElementById('tt-close').addEventListener('click', () => {{ ttEl.style.display = 'none'; }});
        function pctStr(val, base) {{ if (val === undefined || !base) return ''; const p = ((val - base) / base) * 100; return `<span class="${{p > 0 ? 'tt-up' : (p < 0 ? 'tt-dn' : '')}}">${{p >= 0 ? '+' : ''}}${{p.toFixed(2)}}%</span>`; }}
        function updateTooltip(tStr, pointX) {{
          if (!showTooltip || !tStr) {{ ttEl.style.display = 'none'; return; }}
          const idx = candles.findIndex((x) => x.time === tStr); if (idx < 0) return;
          const c = candles[idx], prevC = idx > 0 ? candles[idx - 1].close : c.open, v = sellVols[idx], prevV = idx > 0 && sellVols[idx - 1] ? sellVols[idx - 1].value : 0;
          ttDate.innerText = tStr;
          let html = `<div class="tt-row"><span class="tt-lbl">종가</span><span>${{fmt(c.close)}} ${{pctStr(c.close, prevC)}}</span></div><div class="tt-row"><span class="tt-lbl">시가</span><span>${{fmt(c.open)}} ${{pctStr(c.open, prevC)}}</span></div><div class="tt-row"><span class="tt-lbl">고가</span><span>${{fmt(c.high)}} ${{pctStr(c.high, prevC)}}</span></div><div class="tt-row"><span class="tt-lbl">저가</span><span>${{fmt(c.low)}} ${{pctStr(c.low, prevC)}}</span></div>`;
          if (v) html += `<div class="tt-row"><span class="tt-lbl">거래량</span><span>${{fmt(v.value)}} ${{pctStr(v.value, prevV)}}</span></div>`;
          ttBody.innerHTML = html; ttEl.style.display = 'block';
          if (pointX !== undefined && pointX < mainEl.clientWidth * 0.5) {{ ttEl.style.left = 'auto'; ttEl.style.right = '82px'; }} else {{ ttEl.style.left = '10px'; ttEl.style.right = 'auto'; }}
        }}
        function updateAllInfo(tStr) {{
          if (!tStr && candles.length > 0) tStr = candles[candles.length - 1].time;
          if (showRsi) {{ const r = byTime(rsiData, tStr), rs = byTime(rsiSigData, tStr), el = document.getElementById('v-rsi'); if (el && r && r.value !== undefined) el.innerHTML = `<span style="color:#7e57c2;">${{r.value}}</span>` + (rs && rs.value !== undefined ? ` / <span style="color:#ff8f00;">Sig ${{rs.value}}</span>` : ''); }}
          if (showMacd) {{ const mc = byTime(macdData, tStr), ms = byTime(macdSigData, tStr), el = document.getElementById('v-macd'); if (el && mc && mc.value !== undefined) el.innerHTML = `<span style="color:#e53935;">${{mc.value}}</span>` + (ms && ms.value !== undefined ? ` / <span style="color:#1e88e5;">Sig ${{ms.value}}</span>` : ''); }}
          if (showStoch) {{ const sk = byTime(stochKData, tStr), sd = byTime(stochDData, tStr), el = document.getElementById('v-stoch'); if (el && sk && sk.value !== undefined) el.innerHTML = `<span style="color:#e53935;">%K ${{sk.value}}</span>` + (sd && sd.value !== undefined ? ` / <span style="color:#1e88e5;">%D ${{sd.value}}</span>` : ''); }}
          if (showAdx) {{ const ax = byTime(adxData, tStr), pd = byTime(pdiData, tStr), md = byTime(mdiData, tStr), el = document.getElementById('v-adx'); if (el && ax && ax.value !== undefined) el.innerHTML = `<span style="color:#ff8f00;">ADX ${{ax.value}}</span>` + (pd && pd.value !== undefined ? ` / <span style="color:#e53935;">+DI ${{pd.value}}</span>` : '') + (md && md.value !== undefined ? ` / <span style="color:#1e88e5;">-DI ${{md.value}}</span>` : ''); }}
          if (hasSupply) {{
            const fr = byTime(frgnData, tStr), fEl = document.getElementById('v-frgn'); if (fEl) fEl.innerHTML = fr && fr.value !== undefined ? `<span class="${{fr.value >= 0 ? 'up' : 'dn'}}">${{fr.value >= 0 ? '+' : ''}}${{fmt(fr.value)}}</span>` : '-';
            const og = byTime(orgnData, tStr), oEl = document.getElementById('v-orgn'); if (oEl) oEl.innerHTML = og && og.value !== undefined ? `<span class="${{og.value >= 0 ? 'up' : 'dn'}}">${{og.value >= 0 ? '+' : ''}}${{fmt(og.value)}}</span>` : '-';
          }}
        }}
        let isSyncingCrosshair = false;
        chartInfos.forEach(({{ chart }}) => chart.subscribeCrosshairMove((param) => {{
          if (isSyncingCrosshair) return; isSyncingCrosshair = true;
          if (!param || !param.time) {{ chartInfos.forEach((o) => {{ if (o.chart !== chart) o.chart.clearCrosshairPosition(); }}); updateAllInfo(null); updateTooltip(null); }}
          else {{
            const t = param.time;
            chartInfos.forEach((o) => {{ if (o.chart !== chart) {{ const pt = byTime(o.data, t); if (pt && (pt.value !== undefined || pt.close !== undefined)) o.chart.setCrosshairPosition(pt.value ?? pt.close, t, o.series); }} }});
            updateAllInfo(t); updateTooltip(t, param.point ? param.point.x : undefined);
          }}
          isSyncingCrosshair = false;
        }}));
        updateAllInfo(null);
        window.addEventListener('resize', () => {{ chartInfos.forEach(({{ chart, el }}) => chart.applyOptions({{ width: el.clientWidth }})); drawVolumeProfile(); }});
      </script>
    </body></html>
    """
    components.html(html, height=total_height + 20, scrolling=False)


def render_live_chart_section(code, ohlcv_df, params, market, index_dict, timeframe, period_bars, show_opts, inv_df, history_years, rsi_period, rsi_sig, stoch_k, stoch_smooth_k, stoch_d, sensitivity="보통"):
    df_live, live_time = apply_live_price_to_df(ohlcv_df, code)
    tf_df = add_technical_indicators(resample_ohlcv(df_live, timeframe), params)
    _, m_live = evaluate_rebound_signals(tf_df)
    if live_time:
        st.caption(f"🟢 **차트 스냅샷 ({live_time} 체결 기준)** — 스크롤/확대 위치 유지를 위해 차트는 자동 새로고침되지 않습니다.")
    render_mts_lightweight_chart(tf_df, market_name=market, index_dict=index_dict, visible_bars=period_bars, show_opts=show_opts, inv_df=inv_df, sensitivity=sensitivity)
    st.caption(f"📌 **현재 보조지표 요약:** RSI({rsi_period}/{rsi_sig}) **{m_live.get('RSI', 0):.1f}** | 스토캐({stoch_k},{stoch_smooth_k},{stoch_d}) %K **{m_live.get('Stoch_K', 0):.1f}** / %D **{m_live.get('Stoch_D', 0):.1f}** | ADX **{m_live.get('ADX', 0):.1f}** | 민감도 **{sensitivity}**")


@st.fragment(run_every=3)
def render_live_signal_banner(code, ohlcv_df, params, market, index_dict, sensitivity="보통"):
    df_live, live_time = apply_live_price_to_df(ohlcv_df, code)
    df_ind = add_technical_indicators(df_live, params)
    sigs, _ = evaluate_rebound_signals(df_ind)
    shape_res = evaluate_chart_shape(df_ind)
    trend_res = evaluate_trend_signal(df_ind, market_bullish=is_market_bullish(market, index_dict))
    lv = calc_dynamic_price_levels(df_ind, vp_lookback=120)
    mkt_ok = is_market_bullish(market, index_dict)
    prefix = f"🟢 **[장중 실시간 {live_time} 기준]** " if live_time else "📅 **[종가 확정 기준]** "
    mkt_note = "" if mkt_ok else " *(주의: 현재 지수 20일선 하회 조정장)*"
    plan_txt = f"손절 {lv['stop_loss']:,}원 ({lv['stop_pct']:+.1f}%) | 목표 {lv['target_price']:,}원 ({lv['target_pct']:+.1f}%) | 손익비 1:{lv['rr_ratio']}"
    if trend_res:
        st.warning(
            f"{prefix}🧭 **추세추종 관찰 신호(검증 미통과)** {trend_res['reasons']} | "
            f"다음날 지정가 상한 {trend_res['entry_limit']:,}원, 시가 {trend_res['cancel_price']:,}원 이상 갭이면 취소 | "
            f"손절 {trend_res['stop_loss']:,}원 ({trend_res['risk_pct']:+.1f}%) | 목표 {trend_res['target_price']:,}원 (1:{trend_res['rr_ratio']}) | "
            f"매도: {trend_res['sell_rule']}{mkt_note}"
        )
    if len(sigs) >= 2 or shape_res:
        parts = []
        if len(sigs) >= 2:
            parts.append(f"반등초입 {len(sigs)}개({', '.join(sigs)})")
        if shape_res:
            parts.append(f"차트모양({shape_res['shapes']})")
        st.success(f"{prefix}🎯 **{' + '.join(parts)}** | {plan_txt}{mkt_note}")
    elif sigs:
        st.info(f"{prefix}ℹ️ **보조 신호 ({len(sigs)}개):** " + " | ".join(sigs) + f" | {plan_txt}{mkt_note}")
    else:
        st.info(f"{prefix}현재 반등초입·차트모양 신호 미포착{mkt_note}")


@st.fragment(run_every=3)
def render_live_header(code, name, market, marcap, fallback_close, fallback_diff, fallback_pct):
    mgr = get_kis_manager()
    live = mgr["live_data"].get(code)
    if live and (time.time() - live.get("ts", 0) < 5):
        price, diff, rate = live["price"], live["diff"], live["rate"]
        status_badge = f"<span style='font-size:12px; background:#dcfce7; color:#15803d; padding:2px 8px; border-radius:999px; font-weight:700;'>● KIS 실시간 ({live['time']})</span>"
    else:
        p_info = fetch_kis_price_info(code) if (KIS_APP_KEY and KIS_APP_SECRET) else {}
        if p_info and p_info.get("stck_prpr"):
            price, diff, rate = int(p_info["stck_prpr"]), int(p_info.get("prdy_vrss", 0)), float(p_info.get("prdy_ctrt", 0.0))
            status_badge = "<span style='font-size:12px; background:#e0f2fe; color:#0369a1; padding:2px 8px; border-radius:999px; font-weight:700;'>● KIS REST 시세</span>"
        else:
            price, diff, rate = fallback_close, fallback_diff, fallback_pct
            status_badge = "<span style='font-size:12px; background:#fef3c7; color:#b45309; padding:2px 8px; border-radius:999px;'>KIS API 키 미설정 (종가 기준)</span>" if not (KIS_APP_KEY and KIS_APP_SECRET) else "<span style='font-size:12px; background:#f1f5f9; color:#475569; padding:2px 8px; border-radius:999px;'>○ 종가 기준</span>"
    chg_color = "#e53935" if diff > 0 else ("#1e88e5" if diff < 0 else "#424242")
    chg_sign = "▲" if diff > 0 else ("▼" if diff < 0 else "-")
    st.markdown(f"""
    <div class="mts-sticky-stock-header" style="display:flex; align-items:baseline; gap:10px; padding:6px 4px 8px 4px; border-bottom:2px solid #e8edf2; margin-bottom:10px; flex-wrap:wrap;">
        <span style="font-size:24px; font-weight:800; color:#111827;">{name}</span>
        <span style="font-size:13px; color:#6b7280;">{code} · {market} · 시총 {marcap:,}억</span>
        {status_badge}
        <span style="font-size:22px; font-weight:800; color:{chg_color}; margin-left:auto;">{price:,}원</span>
        <span style="font-size:14px; font-weight:700; color:{chg_color};">{chg_sign} {abs(diff):,} ({rate:+.2f}%)</span>
    </div>
    """, unsafe_allow_html=True)


# --- 화면 구성 ---
st.title("📈 한국 주식 통합 분석기")

nav1, nav2, nav3 = st.columns(3)
for col, page, label in [
    (nav1, "home", "🏠 홈"),
    (nav2, "scanner", "📋 스캐너 결과"),
    (nav3, "detail", f"📈 {st.session_state['selected_target']}"),
]:
    with col:
        if st.button(label, type="primary" if st.session_state["current_page"] == page else "secondary", use_container_width=True):
            st.session_state["current_page"] = page
            st.rerun()

df_krx = get_krx_list()
index_start = (datetime.now() - timedelta(days=365 * 3)).strftime("%Y-%m-%d")
market_indices = get_market_index_data(index_start)

with st.sidebar:
    st.header("👤 내 계정 (Supabase 영구 저장)")
    sb_url, sb_key = get_supabase_creds()
    st.caption(f"🟢 클라우드 연결됨 · 현재: **{st.session_state['user_label']}**" if (sb_url and sb_key) else "⚪ Supabase 키 미설정 (로컬 저장)")
    with st.expander("아이디 전환 / 로그인", expanded=False):
        in_uid = st.text_input("아이디(닉네임)", key="login_uid")
        in_pin = st.text_input("비밀번호", type="password", key="login_pin")
        lc1, lc2 = st.columns(2)
        with lc1:
            if st.button("불러오기", use_container_width=True) and in_uid.strip() and in_pin.strip():
                st.session_state["user_id"] = make_user_key(in_uid, in_pin)
                st.session_state["user_label"] = in_uid.strip()
                st.session_state["user_settings"] = load_user_settings(st.session_state["user_id"])
                st.rerun()
        with lc2:
            if st.button("기본으로", use_container_width=True):
                st.session_state["user_id"], st.session_state["user_label"] = "default", "기본(공용)"
                st.session_state["user_settings"] = load_user_settings("default")
                st.rerun()

    st.divider()
    st.header("🎯 종목 스캐너 (3종)")
    scan_mode = st.radio(
        "검색 전략 선택",
        ["🧭 추세추종 관찰 스캐너 (검증 미통과)", "반등 초입 스캐너 (지표 기반)", "📐 차트 모양 기반 스캐너"],
    )
    if scan_mode == "🧭 추세추종 관찰 스캐너 (검증 미통과)":
        st.caption("2019~2026 탐색적 검증에서 PF 기준 미달로 판정 미통과. 관찰·페이퍼트레이딩용입니다.")
        tr_scan_count = st.slider("스캔 대상 (거래대금 상위 N개)", 20, 300, 150, step=10, key="tr_scan_cnt")
        tr_min_amt_eok = st.number_input("최소 거래대금 (억 원)", min_value=0, max_value=5000, value=100, step=50, key="tr_min_amt")
        tr_account = st.number_input("계좌 금액 (원, 수량 계산용)", min_value=100000, value=10000000, step=1000000, key="tr_account")
        tr_risk_pct = st.number_input("거래당 리스크 (%)", min_value=0.1, max_value=3.0, value=1.0, step=0.1, key="tr_risk")
        run_unified_btn = st.button("추세추종 관찰 스캔 시작", type="primary", use_container_width=True)
    elif scan_mode == "반등 초입 스캐너 (지표 기반)":
        reb_scan_count = st.slider("스캔 대상 (거래대금 상위 N개)", 20, 150, 50, step=10, key="reb_scan_cnt")
        reb_min_match = st.selectbox("최소 일치 지표 수", [1, 2, 3, 4], index=1, format_func=lambda x: f"{x}개 이상 일치", key="reb_min_match")
        reb_min_amt_eok = st.number_input("최소 거래대금 (억 원)", min_value=0, max_value=5000, value=100, step=50, key="reb_min_amt")
        run_unified_btn = st.button("반등 초입 검색 시작", type="primary", use_container_width=True)
    else:
        sh_scan_count = st.slider("스캔 대상 (거래대금 상위 N개)", 20, 150, 80, step=10, key="sh_scan_cnt")
        sh_min_amt_eok = st.number_input("최소 거래대금 (억 원)", min_value=0, max_value=5000, value=200, step=50, key="sh_min_amt")
        run_unified_btn = st.button("차트 모양 스캔 시작", type="primary", use_container_width=True)

    st.divider()
    st.header("🔍 개별 종목 직접 분석")
    manual_target = st.text_input("종목명 또는 6자리 코드 입력", value="", placeholder="예: 삼성전자, 005930", key="manual_search_input")
    q = manual_target.strip()
    if q:
        q_lower = q.lower()
        name_s, code_s = df_krx["Name"].astype(str), df_krx["Code"].astype(str)
        matched_df = df_krx[name_s.str.lower().str.contains(q_lower, na=False, regex=False) | code_s.str.lower().str.contains(q_lower, na=False, regex=False)].copy()
        if not matched_df.empty:
            matched_df["_exact"] = (name_s.loc[matched_df.index].str.lower() == q_lower) | (code_s.loc[matched_df.index] == q)
            matched_df["_prefix"] = name_s.loc[matched_df.index].str.lower().str.startswith(q_lower)
            for _, m_row in matched_df.sort_values(by=["_exact", "_prefix"], ascending=[False, False]).head(8).iterrows():
                if st.button(f"{m_row['Name']} ({m_row['Code']})", key=f"pick_{m_row['Code']}", use_container_width=True):
                    st.session_state["selected_target"] = str(m_row["Name"])
                    st.session_state["current_page"] = "detail"
                    st.rerun()

    saved_s, uid = st.session_state["user_settings"], st.session_state["user_id"]
    st.divider()
    st.header("⚙️ 차트 및 지표 설정")
    sens_opts = ["느슨함", "보통", "엄격"]
    entry_sensitivity = st.radio("🎯 타점 마커 민감도", sens_opts, index=sens_opts.index(saved_s["entry_sensitivity"]) if saved_s["entry_sensitivity"] in sens_opts else 1, horizontal=True, key="entry_sensitivity")
    if entry_sensitivity != saved_s["entry_sensitivity"]:
        saved_s["entry_sensitivity"] = entry_sensitivity
        save_user_settings(saved_s, uid)

    hy_opts = [1, 2, 3, 5, 0]
    history_years = st.selectbox("차트 조회 기간", hy_opts, index=hy_opts.index(saved_s["history_years"]) if saved_s["history_years"] in hy_opts else 2, format_func=lambda x: "상장 전체" if x == 0 else f"최근 {x}년")
    if history_years != saved_s["history_years"]:
        saved_s["history_years"] = history_years
        save_user_settings(saved_s, uid)

    with st.expander("🔧 지표 수치 직접 변경", expanded=False):
        hma_period = st.number_input("HMA 기간", 3, 60, 9, 1)
        bb_period = st.number_input("볼린저밴드 기간", 5, 60, 20, 1)
        bb_std = st.number_input("볼린저밴드 표준편차(σ)", 1.0, 4.0, 2.0, 0.5)
        macd_fast = st.number_input("MACD 단기", 2, 50, 12, 1)
        macd_slow = st.number_input("MACD 장기", 5, 100, 26, 1)
        macd_sig = st.number_input("MACD 시그널", 2, 30, 9, 1)
        adx_period = st.number_input("ADX 기간", 5, 50, 14, 1)
        stoch_k = st.number_input("스토캐스틱 Fast %K", 5, 50, 5, 1)
        stoch_smooth_k = st.number_input("스토캐스틱 Slow %K", 1, 20, 3, 1)
        stoch_d = st.number_input("스토캐스틱 Slow %D", 1, 20, 3, 1)
        rsi_period = st.number_input("RSI 기간", 2, 50, 14, 1)
        rsi_sig = st.number_input("RSI 시그널 기간", 2, 30, 6, 1)

    params = {
        "hma_period": int(hma_period), "bb_period": int(bb_period), "bb_std": float(bb_std),
        "macd_fast": int(macd_fast), "macd_slow": int(macd_slow), "macd_sig": int(macd_sig),
        "adx_period": int(adx_period), "stoch_k": int(stoch_k), "stoch_smooth_k": int(stoch_smooth_k),
        "stoch_d": int(stoch_d), "rsi_period": int(rsi_period), "rsi_sig": int(rsi_sig),
    }

saved_s, uid = st.session_state["user_settings"], st.session_state["user_id"]
st.caption(f"🧭 **지수(20일선):** KOSPI {'🟢 상승장' if is_market_bullish('KOSPI', market_indices) else '🔴 조정장'} | KOSDAQ {'🟢 상승장' if is_market_bullish('KOSDAQ', market_indices) else '🔴 조정장'} | 👤 **{st.session_state['user_label']}**")

# --- 스캐너 실행 (3종) ---
if run_unified_btn:
    found = []
    chg_col = "ChangesRatio" if "ChangesRatio" in df_krx.columns else ("ChagesRatio" if "ChagesRatio" in df_krx.columns else None)

    if scan_mode == "🧭 추세추종 관찰 스캐너 (검증 미통과)":
        base_df = df_krx[~df_krx["Name"].astype(str).str.contains("스팩|ETN|ETF|리츠", na=False)].copy()
        if "Amount" in base_df.columns:
            base_df = base_df[base_df["Amount"] >= tr_min_amt_eok * 1_0000_0000]
            candidates = base_df.sort_values(by="Amount", ascending=False).head(tr_scan_count)
        else:
            candidates = base_df.head(tr_scan_count)
        start_tr_day = (datetime.now() - timedelta(days=400)).strftime("%Y-%m-%d")
        prog = st.progress(0, text="추세추종 관찰 스캔 중...")
        for idx, (_, row) in enumerate(candidates.iterrows()):
            t_code, t_name = row["Code"], row["Name"]
            t_mkt = row["Market"] if "Market" in row else "KOSPI"
            try:
                t_ohlcv = fdr.DataReader(t_code, start_tr_day)
                if not t_ohlcv.empty and len(t_ohlcv) >= 65:
                    df_t = add_technical_indicators(t_ohlcv, params)
                    tr_res = evaluate_trend_signal(
                        df_t,
                        market_bullish=is_market_bullish(t_mkt, market_indices),
                        account_value=float(tr_account),
                        risk_pct=float(tr_risk_pct),
                    )
                    if tr_res:
                        found.append({
                            "종목명": t_name, "코드": t_code, "시장": t_mkt,
                            "현재가": int(t_ohlcv["Close"].iloc[-1]),
                            "등락률(%)": round(float(row[chg_col]), 2) if chg_col and pd.notna(row[chg_col]) else 0.0,
                            "신호 근거": tr_res["reasons"],
                            "진입 지정가 상한": tr_res["entry_limit"],
                            "취소 가격(시가 갭)": tr_res["cancel_price"],
                            "손절가": tr_res["stop_loss"], "손절폭(%)": tr_res["risk_pct"],
                            "1차목표가(+2R)": tr_res["target_price"], "손익비": tr_res["rr_ratio"],
                            "권장 수량(주)": tr_res["qty"], "예상 투입금액": tr_res["position_value"],
                            "수량 계산식": tr_res["qty_formula"],
                            "매도 규칙": tr_res["sell_rule"],
                        })
            except Exception:
                pass
            prog.progress((idx + 1) / max(1, len(candidates)), text=f"추세추종 스캔 ({idx+1}/{len(candidates)}): {t_name}")
        prog.empty()
        st.session_state["unified_mode_label"] = "🧭 추세추종 관찰 (검증 미통과)"
        st.session_state["unified_results"] = pd.DataFrame(found).reset_index(drop=True) if found else pd.DataFrame()
    elif scan_mode == "반등 초입 스캐너 (지표 기반)":
        base_df = df_krx[~df_krx["Name"].astype(str).str.contains("스팩|ETN|ETF|리츠", na=False)].copy()
        if "Amount" in base_df.columns:
            base_df = base_df[base_df["Amount"] >= reb_min_amt_eok * 1_0000_0000]
            candidates = base_df.sort_values(by="Amount", ascending=False).head(reb_scan_count)
        else:
            candidates = base_df.head(reb_scan_count)
        start_day_scan = (datetime.now() - timedelta(days=180)).strftime("%Y-%m-%d")
        prog = st.progress(0, text="반등 초입 지표 계산 중...")
        for idx, (_, row) in enumerate(candidates.iterrows()):
            c_code, c_name = row["Code"], row["Name"]
            try:
                ohlcv_s = fdr.DataReader(c_code, start_day_scan)
                if not ohlcv_s.empty and len(ohlcv_s) >= 60:
                    df_ind = add_technical_indicators(ohlcv_s, params)
                    sigs, m_s = evaluate_rebound_signals(df_ind)
                    if len(sigs) >= reb_min_match:
                        lv_r = calc_dynamic_price_levels(df_ind, vp_lookback=120)
                        found.append({
                            "종목명": c_name, "코드": c_code, "현재가": int(ohlcv_s["Close"].iloc[-1]),
                            "등락률(%)": round(float(row[chg_col]), 2) if chg_col and chg_col in row else 0.0,
                            "20일낙폭(%)": round(float(m_s["Drawdown_20"]), 1) if pd.notna(m_s["Drawdown_20"]) else None,
                            "일치 수": len(sigs), "포착 신호": ", ".join(sigs),
                            "스토캐스틱K": round(float(m_s["Stoch_K"]), 1) if pd.notna(m_s["Stoch_K"]) else None,
                            f"RSI{rsi_period}": round(float(m_s["RSI"]), 1) if pd.notna(m_s["RSI"]) else None,
                            "손절가": lv_r["stop_loss"], "손절폭(%)": lv_r["stop_pct"],
                            "1차목표가": lv_r["target_price"], "손익비": lv_r["rr_ratio"],
                        })
            except Exception:
                pass
            prog.progress((idx + 1) / max(1, len(candidates)), text=f"반등 초입 스캔 ({idx+1}/{len(candidates)}): {c_name}")
        prog.empty()
        st.session_state["unified_mode_label"] = "반등 초입"
        st.session_state["unified_results"] = pd.DataFrame(found).sort_values(by=["일치 수", "20일낙폭(%)"], ascending=[False, True]).reset_index(drop=True) if found else pd.DataFrame()
    else:
        base_df = df_krx.copy()
        if "Amount" in base_df.columns:
            base_df = base_df[base_df["Amount"] >= sh_min_amt_eok * 1_0000_0000]
        base_df = base_df[~base_df["Name"].astype(str).str.contains("스팩|ETN|ETF|리츠", na=False)]
        candidates = base_df.sort_values(by="Amount", ascending=False).head(sh_scan_count) if "Amount" in base_df.columns else base_df.head(sh_scan_count)
        start_sh_day = (datetime.now() - timedelta(days=120)).strftime("%Y-%m-%d")
        prog = st.progress(0, text="차트 모양 기반 스캔 중...")
        for idx, (_, row) in enumerate(candidates.iterrows()):
            s_code, s_name = row["Code"], row["Name"]
            chg_val = round(float(row[chg_col]), 2) if chg_col and pd.notna(row[chg_col]) else 0.0
            try:
                s_ohlcv = fdr.DataReader(s_code, start_sh_day)
                s_res = evaluate_chart_shape(s_ohlcv)
                if s_res:
                    found.append({"종목명": s_name, "코드": s_code, "차트 모양": s_res["shapes"], "현재가": int(s_ohlcv["Close"].iloc[-1]), "등락률(%)": chg_val, "손절가": s_res["stop_loss"], "1차목표가": s_res["target_price"], "손익비": s_res["rr_ratio"]})
            except Exception:
                pass
            prog.progress((idx + 1) / max(1, len(candidates)), text=f"차트 모양 스캔 ({idx+1}/{len(candidates)}): {s_name}")
        prog.empty()
        st.session_state["unified_mode_label"] = "📐 차트 모양 기반"
        st.session_state["unified_results"] = pd.DataFrame(found).sort_values(by="손익비", ascending=False).reset_index(drop=True) if found else pd.DataFrame()

    st.session_state["current_page"] = "scanner"
    st.rerun()

# ==================== [1] 홈 화면 ====================
if st.session_state["current_page"] == "home":
    st.markdown("### ⭐ 내 즐겨찾기")
    fav_list = saved_s.get("favorites", [])
    if fav_list:
        fav_cols = st.columns(min(4, max(1, len(fav_list))))
        for i, f_name in enumerate(fav_list):
            with fav_cols[i % len(fav_cols)]:
                if st.button(f"⭐ {f_name}", key=f"fav_btn_{f_name}", use_container_width=True):
                    st.session_state["selected_target"] = f_name
                    st.session_state["current_page"] = "detail"
                    st.rerun()
    st.divider()
    st.markdown("### 🔥 거래대금 상위 20종목")
    top_df = df_krx[~df_krx["Name"].astype(str).str.contains("스팩|ETN|ETF|리츠", na=False)].copy()
    chg_col_main = "ChangesRatio" if "ChangesRatio" in top_df.columns else ("ChagesRatio" if "ChagesRatio" in top_df.columns else None)
    if "Amount" in top_df.columns and pd.to_numeric(top_df["Amount"], errors="coerce").fillna(0).max() > 0:
        top_df = top_df.sort_values(by="Amount", ascending=False).head(20).reset_index(drop=True)
        disp_top = pd.DataFrame({
            "순위": range(1, len(top_df) + 1),
            "종목명": top_df["Name"].astype(str),
            "코드": top_df["Code"].astype(str),
            "시장": top_df["Market"].astype(str) if "Market" in top_df.columns else "",
            "현재가": pd.to_numeric(top_df["Close"], errors="coerce").fillna(0).astype(int) if "Close" in top_df.columns else 0,
            "등락률(%)": pd.to_numeric(top_df[chg_col_main], errors="coerce").round(2).fillna(0.0) if chg_col_main else 0.0,
            "거래대금(억)": (pd.to_numeric(top_df["Amount"], errors="coerce").fillna(0) / 1_0000_0000).round(0).astype(int),
        })
        top_event = st.dataframe(disp_top, use_container_width=True, hide_index=True, on_select="rerun", selection_mode="single-row", key="top20_amt_table")
        if top_event.selection.rows:
            st.session_state["selected_target"] = disp_top.iloc[top_event.selection.rows[0]]["종목명"]
            st.session_state["current_page"] = "detail"
            st.rerun()

# ==================== [2] 스캐너 결과 화면 ====================
elif st.session_state["current_page"] == "scanner":
    if st.session_state["unified_results"] is None:
        st.info("왼쪽 사이드바(≫)에서 스캐너 전략을 선택하고 검색 버튼을 눌러주세요.")
    else:
        u_df, u_label = st.session_state["unified_results"], st.session_state["unified_mode_label"]
        st.subheader(f"📋 [{u_label}] 검색 결과 (총 {len(u_df)}개)")
        if not u_df.empty:
            u_event = st.dataframe(u_df, use_container_width=True, hide_index=True, on_select="rerun", selection_mode="single-row", key="unified_table")
            if u_event.selection.rows:
                clicked_name = u_df.iloc[u_event.selection.rows[0]]["종목명"]
                if st.session_state["selected_target"] != clicked_name:
                    st.session_state["selected_target"] = clicked_name
                    st.rerun()
            st.divider()
        else:
            st.info(f"[{u_label}] 조건에 맞는 종목이 없습니다.")

# ==================== [3] 개별 종목 상세 화면 (백테스트 3종 제거) ====================
if st.session_state["current_page"] == "detail" or (
    st.session_state["current_page"] == "scanner" and st.session_state["unified_results"] is not None and not st.session_state["unified_results"].empty
):
    target = st.session_state["selected_target"]
    if target:
        t_str, t_lower = str(target).strip(), str(target).strip().lower()
        match = df_krx[df_krx["Code"].astype(str) == t_str] if t_str.isdigit() else df_krx[df_krx["Name"].astype(str).str.lower() == t_lower]
        if match.empty:
            match = df_krx[df_krx["Name"].astype(str).str.lower().str.contains(t_lower, na=False, regex=False)]
        if match.empty:
            st.error(f"'{target}' 종목을 찾을 수 없습니다.")
            st.stop()

        row_meta = match.iloc[0]
        code, name, market = row_meta["Code"], row_meta["Name"], row_meta["Market"]
        marcap = int(row_meta["Marcap"]) // 100000000 if ("Marcap" in match.columns and pd.notna(row_meta["Marcap"])) else 0
        sector_meta = str(row_meta.get("Sector", "") or row_meta.get("Dept", "") or "").strip()

        start_kis_websocket(code)
        try:
            ohlcv = fdr.DataReader(code) if history_years == 0 else fdr.DataReader(code, (datetime.now() - timedelta(days=365 * history_years)).strftime("%Y-%m-%d"))
        except Exception as e:
            st.error(f"시세 조회 오류: {e}")
            st.stop()
        if ohlcv is None or ohlcv.empty:
            st.warning(f"'{name} ({code})' 시세 데이터가 없습니다.")
            st.stop()

        df_daily_ind = add_technical_indicators(ohlcv, params)
        _, m = evaluate_rebound_signals(df_daily_ind)
        last_close = int(df_daily_ind["Close"].iloc[-1])
        prev_close = int(df_daily_ind["Close"].iloc[-2]) if len(df_daily_ind) >= 2 else last_close
        lv = calc_dynamic_price_levels(df_daily_ind, vp_lookback=120)

        render_live_header(code, name, market, marcap, last_close, last_close - prev_close, ((last_close - prev_close) / prev_close * 100) if prev_close > 0 else 0.0)

        fav_list = saved_s.get("favorites", [])
        if st.button("💔 즐겨찾기 해제" if name in fav_list else "⭐ 즐겨찾기에 추가", key=f"toggle_fav_{code}"):
            fav_list.remove(name) if name in fav_list else fav_list.append(name)
            saved_s["favorites"] = fav_list
            save_user_settings(saved_s, uid)
            st.rerun()

        positions = saved_s.setdefault("positions", {})
        my_pos = positions.get(code, {"avg_price": 0, "qty": 0})
        with st.expander(f"💰 내 매수 정보 입력 ({name})", expanded=(my_pos.get("avg_price", 0) > 0)):
            p_c1, p_c2, p_c3 = st.columns([1.2, 1.0, 0.8])
            in_avg = p_c1.number_input("내 매수단가 (원)", min_value=0, step=100, value=int(my_pos.get("avg_price", 0)), key=f"avg_{code}")
            in_qty = p_c2.number_input("보유 수량 (주)", min_value=0, step=1, value=int(my_pos.get("qty", 0)), key=f"qty_{code}")
            with p_c3:
                st.write("")
                if st.button("저장", key=f"save_pos_{code}", use_container_width=True):
                    if in_avg > 0 and in_qty > 0:
                        positions[code] = {"avg_price": int(in_avg), "qty": int(in_qty)}
                    else:
                        positions.pop(code, None)
                    saved_s["positions"] = positions
                    save_user_settings(saved_s, uid)
                    st.rerun()

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("20일 낙폭", f"{m['Drawdown_20']:.1f}%" if pd.notna(m.get("Drawdown_20")) else "-")
        col2.metric(f"손절가({lv['stop_label']})", f"{lv['stop_loss']:,}원", f"{lv['stop_pct']:+.1f}%")
        col3.metric(f"1차 목표가({lv['target_label']})", f"{lv['target_price']:,}원", f"{lv['target_pct']:+.1f}% · 1:{lv['rr_ratio']}")
        col4.metric("수급배수(5일)", f"{m['Vol_Ratio5']:.2f}배" if pd.notna(m.get("Vol_Ratio5")) else "-")

        render_live_signal_banner(code, ohlcv, params, market, market_indices, sensitivity=entry_sensitivity)

        tab1, tab3, tab4 = st.tabs(["📉 1. MTS 통합 차트", "📊 2. 기본적 분석 (DART)", "🧠 3. 심리적 분석 (뉴스)"])

        with tab1:
            tf_opts, pl_opts = ["일", "주", "월"], ["1개월", "3개월", "6개월", "1년", "전체"]
            ctrl1, ctrl2, ctrl3 = st.columns([0.9, 1.8, 0.9])
            timeframe = ctrl1.radio("봉 주기", tf_opts, index=tf_opts.index(saved_s["timeframe"]) if saved_s["timeframe"] in tf_opts else 0, horizontal=True, label_visibility="collapsed", key=f"tf_{code}")
            period_label = ctrl2.radio("표시 기간", pl_opts, index=pl_opts.index(saved_s["period_label"]) if saved_s["period_label"] in pl_opts else 1, horizontal=True, label_visibility="collapsed", key=f"pl_{code}")
            if ctrl3.button("🔄 차트 최신가 반영", use_container_width=True, key=f"ref_{code}"):
                st.rerun()
            if timeframe != saved_s["timeframe"] or period_label != saved_s["period_label"]:
                saved_s["timeframe"], saved_s["period_label"] = timeframe, period_label
                save_user_settings(saved_s, uid)

            saved_opts = [o for o in saved_s.get("show_opts", ALL_CHART_OPTS) if o in ALL_CHART_OPTS]
            show_opts = st.multiselect("표시 항목", ALL_CHART_OPTS, default=saved_opts or ALL_CHART_OPTS, label_visibility="collapsed", key=f"opts_{code}")
            if show_opts != saved_s.get("show_opts"):
                saved_s["show_opts"] = show_opts
                save_user_settings(saved_s, uid)

            tf_len = len(resample_ohlcv(ohlcv, timeframe))
            period_bars = (
                {"1개월": 22, "3개월": 65, "6개월": 125, "1년": 250, "전체": max(1, tf_len)}[period_label]
                if timeframe == "일"
                else (
                    {"1개월": 5, "3개월": 13, "6개월": 26, "1년": 52, "전체": max(1, tf_len)}[period_label]
                    if timeframe == "주"
                    else {"1개월": 3, "3개월": 6, "6개월": 12, "1년": 24, "전체": max(1, tf_len)}[period_label]
                )
            )
            inv_df = fetch_kis_investor_df(code)
            render_live_chart_section(code, ohlcv, params, market, market_indices, timeframe, period_bars, show_opts, inv_df, history_years, rsi_period, rsi_sig, stoch_k, stoch_smooth_k, stoch_d, sensitivity=entry_sensitivity)

        with tab3:
            st.subheader(f"📊 {name} ({code}) 기본적 분석 & 재무상태")
            profile = fetch_dart_company_profile(code)
            c1, c2, c3 = st.columns(3)
            c1.metric("사업분야 / 시장", f"{sector_meta or market} · {market}")
            c2.metric("대표이사", profile.get("ceo_nm") or "-")
            c3.metric("결산월", f"{profile.get('acc_mt') or '-'}월")
            if dart:
                fs_hist = fetch_dart_financial_history(code, years=5)
                if not fs_hist.empty:
                    st.dataframe(fs_hist, use_container_width=True, hide_index=True)
                try:
                    df_dart = dart.list(code, start=(datetime.now() - timedelta(days=60)).strftime("%Y-%m-%d"))
                    if df_dart is not None and not df_dart.empty:
                        disp_df = df_dart[["rcept_dt", "report_nm", "flr_nm", "rcept_no"]].head(15).copy()
                        disp_df["원문 링크"] = disp_df["rcept_no"].apply(lambda x: f"https://dart.fss.or.kr/dsaf001/main.do?rcpNo={x}")
                        st.dataframe(disp_df[["rcept_dt", "report_nm", "flr_nm", "원문 링크"]], column_config={"원문 링크": st.column_config.LinkColumn("공시 원문", display_text="내용 보기")}, use_container_width=True, hide_index=True)
                except Exception as e:
                    st.warning(f"DART 공시 조회 오류: {e}")

        with tab4:
            st.subheader("최신 뉴스 및 투자 심리 간이 진단")
            headers = {"User-Agent": "Mozilla/5.0"}
            news_items = []
            try:
                res = requests.get(f"https://finance.naver.com/item/news_news.nhn?code={code}", headers=headers, timeout=10)
                res.encoding = "euc-kr"
                for t in BeautifulSoup(res.text, "html.parser").select("td.title a")[:10]:
                    href = t.get("href", "")
                    news_items.append((t.text.strip(), href if href.startswith("http") else f"https://finance.naver.com{href}"))
            except Exception:
                pass
            pos_words = ["상승", "급등", "신고가", "수주", "계약", "호조", "흑자", "성장", "돌파", "기대", "상향", "매수", "반등"]
            neg_words = ["하락", "급락", "적자", "우려", "악재", "하향", "감소", "부진", "둔화", "리스크", "매도", "유상증자", "손실"]
            pos_cnt = sum(sum(1 for w in pos_words if w in t) for t, _ in news_items)
            neg_cnt = sum(sum(1 for w in neg_words if w in t) for t, _ in news_items)
            ratio = (pos_cnt / (pos_cnt + neg_cnt)) * 100 if (pos_cnt + neg_cnt) > 0 else 50
            st.progress(int(ratio), text=f"뉴스 긍정 심리 지수: {ratio:.0f}% (긍정 {pos_cnt}건 / 부정 {neg_cnt}건)")
            for title_text, link in news_items:
                st.markdown(f"- [{title_text}]({link})")
