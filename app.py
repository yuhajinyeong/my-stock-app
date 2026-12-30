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

DEFAULT_FEE_RATE = 0.0045  # 수수료 + 세금 + 슬리피지 보수적 반영


def get_secret_or_env(key: str):
    val = os.getenv(key)
    try:
        if not val and key in st.secrets:
            val = st.secrets[key]
    except Exception:
        pass
    return val


def get_dart_key():
    return get_secret_or_env("DART_API_KEY")


DART_KEY = get_dart_key()


# --- DART 무한 대기 방지 (최대 15초 타임아웃) + Secrets 연동 ---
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

KIS_APP_KEY = get_secret_or_env("KIS_APP_KEY")
KIS_APP_SECRET = get_secret_or_env("KIS_APP_SECRET")
KIS_BASE_URL = "https://openapi.koreainvestment.com:9443"

TELEGRAM_BOT_TOKEN = get_secret_or_env("TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = get_secret_or_env("TELEGRAM_CHAT_ID")
DISCORD_WEBHOOK_URL = get_secret_or_env("DISCORD_WEBHOOK_URL")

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
    "fee_rate": DEFAULT_FEE_RATE,
}


def send_reading_alert(message: str) -> tuple[bool, str]:
    """텔레그램 또는 디스코드로 나만의 리딩 브리핑을 전송합니다."""
    sent = []
    errors = []
    if TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID:
        try:
            url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
            res = requests.post(
                url,
                json={"chat_id": TELEGRAM_CHAT_ID, "text": message},
                timeout=6,
            )
            if res.status_code == 200:
                sent.append("Telegram")
            else:
                errors.append(f"Telegram {res.status_code}")
        except Exception as e:
            errors.append(f"Telegram 오류: {e}")

    if DISCORD_WEBHOOK_URL:
        try:
            res = requests.post(DISCORD_WEBHOOK_URL, json={"content": message[:1900]}, timeout=6)
            if res.status_code in (200, 204):
                sent.append("Discord")
            else:
                errors.append(f"Discord {res.status_code}")
        except Exception as e:
            errors.append(f"Discord 오류: {e}")

    if sent:
        return True, f"전송 완료 ({', '.join(sent)})"
    if errors:
        return False, " / ".join(errors)
    return False, "알림 채널(.env 또는 Secrets에 TELEGRAM/DISCORD 설정)이 비어 있습니다."


def get_supabase_creds():
    return get_secret_or_env("SUPABASE_URL"), get_secret_or_env("SUPABASE_KEY")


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
            payload = {"user_id": user_id, "settings": settings}
            requests.post(endpoint, headers=headers, json=payload, timeout=5)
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

            ws_app = websocket.WebSocketApp(
                ws_url,
                on_open=on_open,
                on_message=on_message,
                on_error=on_error,
                on_close=on_close,
            )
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
    .stApp, section.main, [data-testid="stAppViewContainer"], [data-testid="stVerticalBlock"] {
        overflow: visible !important;
    }
    .stApp { background-color: #ffffff; color: #1a1f27; }
    [data-testid="stSidebar"] { background-color: #f7f9fc; }
    .mts-sticky-stock-header {
        position: sticky;
        top: 46px;
        z-index: 990;
        background-color: #ffffff;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.08);
    }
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
    @media (max-width: 768px) {
        .block-container {
            padding-top: 1.1rem !important;
            padding-left: 0.5rem !important;
            padding-right: 0.5rem !important;
        }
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

    def _fetch_one(ticker):
        return fdr.DataReader(ticker, start_date)

    for m_key, ticker in [("KOSPI", "KS11"), ("KOSDAQ", "KQ11")]:
        try:
            with ThreadPoolExecutor(max_workers=1) as ex:
                idx_df = ex.submit(_fetch_one, ticker).result(timeout=6)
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


def evaluate_entry_timing(df: pd.DataFrame, vp_lookback: int = 120, use_atr: bool = True, sensitivity: str = "보통") -> dict | None:
    if df is None or len(df) < 65:
        return None

    cfg = {
        "느슨함": {
            "max_chg": 18.0, "max_disp": 120.0, "stoch_hi": 90.0, "rsi_hi": 80.0,
            "wick_max": 0.65, "pb_trig": 1, "near_pct": 0.045, "stoch_pb": 60, "rsi_pb_lo": 35, "rsi_pb_hi": 70,
            "poc_vol": 1.1, "poc_both": False, "dd_lim": -6.0, "reb_vol": 0.8, "need_stop_fall": False,
        },
        "보통": {
            "max_chg": 15.0, "max_disp": 115.0, "stoch_hi": 85.0, "rsi_hi": 75.0,
            "wick_max": 0.55, "pb_trig": 1, "near_pct": 0.035, "stoch_pb": 50, "rsi_pb_lo": 38, "rsi_pb_hi": 65,
            "poc_vol": 1.3, "poc_both": False, "dd_lim": -8.0, "reb_vol": 1.0, "need_stop_fall": False,
        },
        "엄격": {
            "max_chg": 12.0, "max_disp": 110.0, "stoch_hi": 80.0, "rsi_hi": 70.0,
            "wick_max": 0.40, "pb_trig": 2, "near_pct": 0.030, "stoch_pb": 45, "rsi_pb_lo": 40, "rsi_pb_hi": 62,
            "poc_vol": 1.8, "poc_both": True, "dd_lim": -12.0, "reb_vol": 1.2, "need_stop_fall": True,
        },
    }.get(sensitivity) or {
        "max_chg": 15.0, "max_disp": 115.0, "stoch_hi": 85.0, "rsi_hi": 75.0,
        "wick_max": 0.55, "pb_trig": 1, "near_pct": 0.035, "stoch_pb": 50, "rsi_pb_lo": 38, "rsi_pb_hi": 65,
        "poc_vol": 1.3, "poc_both": False, "dd_lim": -8.0, "reb_vol": 1.0, "need_stop_fall": False,
    }

    curr, prev = df.iloc[-1], df.iloc[-2]
    close, prev_close = float(curr["Close"]), float(prev["Close"])
    open_p, high_p, low_p = float(curr["Open"]), float(curr["High"]), float(curr["Low"])
    chg_today = ((close - prev_close) / prev_close) * 100 if prev_close > 0 else 0.0

    is_bull = close > open_p
    candle_range = max(1e-9, high_p - low_p)
    upper_wick_ratio = (high_p - max(open_p, close)) / candle_range
    body = abs(close - open_p)
    upper_wick = high_p - max(open_p, close)

    ma5 = float(curr["MA5"]) if pd.notna(curr["MA5"]) else close
    ma10 = float(curr["MA10"]) if pd.notna(curr["MA10"]) else close
    ma20 = float(curr["MA20"]) if pd.notna(curr["MA20"]) else close
    ma20_prev = float(df["MA20"].iloc[-5]) if len(df) >= 25 and pd.notna(df["MA20"].iloc[-5]) else ma20
    ma60 = float(curr["MA60"]) if pd.notna(curr["MA60"]) else close
    ma60_prev = float(df["MA60"].iloc[-6]) if len(df) >= 66 and pd.notna(df["MA60"].iloc[-6]) else ma60
    disparity_20 = (close / ma20) * 100 if ma20 > 0 else 100.0

    atr = float(curr["ATR"]) if ("ATR" in df.columns and pd.notna(curr["ATR"])) else (close * 0.025)
    rsi = float(curr["RSI"]) if pd.notna(curr["RSI"]) else 50.0
    prev_rsi = float(prev["RSI"]) if pd.notna(prev["RSI"]) else rsi
    stoch_k = float(curr["Stoch_K"]) if pd.notna(curr["Stoch_K"]) else 50.0
    stoch_d = float(curr["Stoch_D"]) if pd.notna(curr["Stoch_D"]) else 50.0
    prev_stoch_k = float(prev["Stoch_K"]) if pd.notna(prev["Stoch_K"]) else 50.0
    prev_stoch_d = float(prev["Stoch_D"]) if pd.notna(prev["Stoch_D"]) else 50.0

    if chg_today >= cfg["max_chg"] or disparity_20 >= cfg["max_disp"] or (stoch_k >= cfg["stoch_hi"] and rsi >= cfg["rsi_hi"]):
        return None

    vol_ma20 = float(df["Volume"].iloc[-21:-1].mean()) if len(df) >= 21 else float(df["Volume"].mean())
    vol_ratio = (float(curr["Volume"]) / vol_ma20) if vol_ma20 > 0 else 1.0

    vp = calc_volume_profile(df.tail(min(vp_lookback, len(df))), bins=20)
    poc_price = vp["poc_price"] if vp else ma20
    poc_high = vp["poc_high"] if vp else ma20

    found_tags, reasons = [], []
    stop_loss = round_to_krx_tick(close - atr * 2.0) if use_atr else round_to_krx_tick(float(df["Low"].iloc[-5:].min()) * 0.98)
    target_price = round_to_krx_tick(close * 1.06)

    is_uptrend = (close > ma20) and (close > ma60) and (ma20 >= ma20_prev) and (ma60 >= ma60_prev * 0.995)
    hma_turn_up = bool((not prev["HMA_Up"]) and curr["HMA_Up"]) if pd.notna(prev["HMA_Up"]) and pd.notna(curr["HMA_Up"]) else False
    near_support = (
        abs(close - ma5) / ma5 <= cfg["near_pct"]
        or abs(close - ma10) / ma10 <= cfg["near_pct"]
        or abs(close - poc_price) / poc_price <= cfg["near_pct"]
    )
    stoch_gold_low = (stoch_k <= cfg["stoch_pb"]) and (prev_stoch_k <= prev_stoch_d) and (stoch_k > stoch_d)
    rsi_turn = (cfg["rsi_pb_lo"] <= rsi <= cfg["rsi_pb_hi"]) and (rsi > prev_rsi)
    pullback_triggers = []
    if hma_turn_up:
        pullback_triggers.append("HMA상승전환")
    if stoch_gold_low:
        pullback_triggers.append("스토캐골든")
    if rsi_turn:
        pullback_triggers.append("RSI반등")

    if is_uptrend and near_support and is_bull and (upper_wick_ratio <= cfg["wick_max"]) and (len(pullback_triggers) >= cfg["pb_trig"]):
        found_tags.append("눌림목")
        reasons.append("정배열 지지(" + "+".join(pullback_triggers) + ")")
        if use_atr:
            stop_loss = round_to_krx_tick(close - atr * 2.0)
            target_price = round_to_krx_tick(max(close * 1.06, close + atr * 2.5))
        else:
            stop_loss = round_to_krx_tick(min(ma20, float(df["Low"].iloc[-5:].min())) * 0.98)
            target_price = round_to_krx_tick(max(float(df["High"].iloc[-60:].max()), close * 1.09))

    poc_break = (prev_close <= poc_high) and (close > poc_high) and is_bull and (upper_wick <= body)
    macd_good = (
        pd.notna(curr["MACD"]) and pd.notna(prev["MACD"])
        and ((prev["MACD"] <= prev["MACD_Signal"] and curr["MACD"] > curr["MACD_Signal"]) or (prev["MACD_Hist"] <= 0 and curr["MACD_Hist"] > 0))
    )
    adx_good = pd.notna(curr["ADX"]) and curr["ADX"] >= 18 and curr["Plus_DI"] > curr["Minus_DI"]
    poc_ind_ok = (macd_good and adx_good) if cfg["poc_both"] else (macd_good or adx_good)

    if poc_break and (vol_ratio >= cfg["poc_vol"]) and poc_ind_ok:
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
    rsi_oversold_turn = (rsi <= 35) and (rsi > prev_rsi)
    stoch_oversold_gold = (stoch_k <= 28) and (prev_stoch_k <= prev_stoch_d) and (stoch_k > stoch_d)
    stop_falling = (close >= float(prev["High"])) or (prev_close < ma5 and close >= ma5)
    stop_fall_ok = stop_falling if cfg["need_stop_fall"] else True

    rebound_triggers = []
    if bb_rebound:
        rebound_triggers.append("BB하단복귀")
    if rsi_oversold_turn:
        rebound_triggers.append("RSI과매도반등")
    if stoch_oversold_gold:
        rebound_triggers.append("스토캐바닥골든")

    if (dd_20 <= cfg["dd_lim"]) and is_bull and (vol_ratio >= cfg["reb_vol"]) and stop_fall_ok and (len(rebound_triggers) >= 1):
        found_tags.append("낙폭반등")
        reasons.append(f"20일낙폭 {dd_20:.1f}%(" + "+".join(rebound_triggers) + ")")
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
    return {
        "tags": ", ".join(found_tags),
        "tag_list": found_tags,
        "tag_count": len(found_tags),
        "stop_loss": stop_loss,
        "risk_pct": round((risk / close) * 100, 1),
        "target_price": target_price,
        "rr_ratio": round(reward / risk, 2),
        "disparity_20": round(disparity_20, 1),
        "vol_ratio": round(vol_ratio, 2),
        "reasons": " / ".join(reasons),
    }


def evaluate_chart_shape(df: pd.DataFrame) -> dict | None:
    if df is None or len(df) < 40:
        return None
    close, open_p, high_p, low_p, vol = (
        df["Close"].astype(float), df["Open"].astype(float), df["High"].astype(float),
        df["Low"].astype(float), df["Volume"].astype(float),
    )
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


def evaluate_base_candle_pullback(df: pd.DataFrame, sensitivity: str = "보통") -> dict | None:
    if df is None or len(df) < 30:
        return None
    cfg = {
        "느슨함": {"min_chg": 8.0, "vol_mult": 1.8, "dry_ratio": 0.45, "lookback": 8},
        "보통": {"min_chg": 10.0, "vol_mult": 2.0, "dry_ratio": 0.35, "lookback": 7},
        "엄격": {"min_chg": 13.0, "vol_mult": 2.5, "dry_ratio": 0.28, "lookback": 5},
    }.get(sensitivity, {"min_chg": 10.0, "vol_mult": 2.0, "dry_ratio": 0.35, "lookback": 7})

    curr = df.iloc[-1]
    close, open_p, curr_vol = float(curr["Close"]), float(curr["Open"]), float(curr["Volume"])
    ma5 = float(curr["MA5"]) if pd.notna(curr["MA5"]) else close
    ma10 = float(curr["MA10"]) if pd.notna(curr["MA10"]) else close

    max_lookback = min(cfg["lookback"], len(df) - 22)
    if max_lookback < 1:
        return None

    base_idx, best_vol = None, -1.0
    for k in range(2, max_lookback + 2):
        cand = df.iloc[-k]
        prev_c = float(df["Close"].iloc[-k - 1])
        c_open, c_close, c_vol = float(cand["Open"]), float(cand["Close"]), float(cand["Volume"])
        if prev_c <= 0 or c_close <= c_open:
            continue
        chg_pct = ((c_close - prev_c) / prev_c) * 100.0
        vol_ma20 = float(df["Volume"].iloc[-k - 20 : -k].mean())
        if vol_ma20 > 0 and chg_pct >= cfg["min_chg"] and (c_vol / vol_ma20) >= cfg["vol_mult"] and c_vol > best_vol:
            best_vol, base_idx = c_vol, -k
    if base_idx is None:
        return None

    base = df.iloc[base_idx]
    base_open, base_high, base_vol = float(base["Open"]), float(base["High"]), float(base["Volume"])
    base_mid = (base_open + base_high) / 2.0
    base_upper_third = base_high - (base_high - base_open) * 0.33
    if close < base_open:
        return None
    vol_dry_ratio = (curr_vol / base_vol) if base_vol > 0 else 1.0
    if vol_dry_ratio > cfg["dry_ratio"]:
        return None

    near_1st = (base_mid <= close <= base_upper_third * 1.02) or (abs(close - ma5) / ma5 <= 0.025)
    near_2nd = (base_open * 1.01 <= close <= base_mid * 1.02) or (abs(close - ma10) / ma10 <= 0.025)
    if ((close - open_p) / open_p * 100 if open_p > 0 else 0.0) <= -3.5:
        return None
    if near_2nd:
        zone = "2차(중심값/10일선)"
    elif near_1st:
        zone = "1차(상단/5일선)"
    else:
        return None

    stop_loss = round_to_krx_tick(base_open * 0.99)
    target_price = round_to_krx_tick(max(base_high, close * 1.06))
    risk = max(1.0, close - stop_loss)
    return {
        "tag": "기준봉눌림",
        "zone": zone,
        "base_date": df.index[base_idx].strftime("%m/%d"),
        "days_since": abs(base_idx) - 1,
        "vol_dry_pct": round(vol_dry_ratio * 100, 1),
        "stop_loss": stop_loss,
        "risk_pct": round((risk / close) * 100, 1),
        "target_price": target_price,
        "rr_ratio": round(max(0.0, target_price - close) / risk, 2),
        "reasons": f"기준봉({df.index[base_idx].strftime('%m/%d')}, +{abs(base_idx)-1}일) {zone} 지지 · 거래량 {vol_dry_ratio*100:.0f}%",
    }


def calculate_stock_score(df: pd.DataFrame, investor_df: pd.DataFrame = None, price_info: dict = None) -> dict:
    if df is None or len(df) < 60:
        return {"total_score": 0, "reasons": "데이터 부족", "stop_loss": 0, "target_price": 0, "rsi": 50.0, "vol_ratio": 0.0, "disparity_20": 100.0}
    price_info = price_info or {}
    score, reasons = 0, []
    close, high, low, volume = df["Close"].astype(float), df["High"].astype(float), df["Low"].astype(float), df["Volume"].astype(float)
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
    vol_ratio = (float(volume.iloc[-1]) / vol_ma20) * 100 if vol_ma20 > 0 else 0.0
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
            reasons.append(f"최근5일 {'외국인' if frgn_sum > 0 else '기관'} 순매수")
    else:
        # 수급 미연동 시 최대 가점을 15점으로 제한해 백테스트 과장 방지
        recent_5_bull = (df["Close"].iloc[-5:] > df["Open"].iloc[-5:]).sum()
        if recent_5_bull >= 4:
            score += 15
            reasons.append("최근5일 양봉우세(수급대체)")
        elif recent_5_bull >= 3:
            score += 8

    delta = close.diff()
    gain = delta.where(delta > 0, 0).ewm(alpha=1 / 14, adjust=False).mean().iloc[-1]
    loss = (-delta.where(delta < 0, 0)).ewm(alpha=1 / 14, adjust=False).mean().iloc[-1]
    rsi_14 = 100.0 - (100.0 / (1.0 + (gain / loss if loss and loss != 0 else 100.0)))
    rsi_14 = 50.0 if pd.isna(rsi_14) else float(rsi_14)
    if 45.0 <= rsi_14 <= 68.0:
        score += 10
        reasons.append(f"RSI 적정({rsi_14:.1f})")

    per = float(price_info.get("per", 0) or 0)
    if 0 < per <= 25:
        score += 10
        reasons.append(f"흑자·적정PER({per:.1f})")
    elif per == 0:
        score += 5

    return {
        "total_score": int(score),
        "rsi": round(rsi_14, 1),
        "vol_ratio": round(vol_ratio, 1),
        "disparity_20": round(disparity_20, 1),
        "stop_loss": round_to_krx_tick(min(ma20, float(low.iloc[-5:].min())) * 0.98),
        "target_price": round_to_krx_tick(curr_price * 1.12),
        "reasons": " / ".join(reasons) if reasons else "기준 미달",
    }


def build_action_verdict(
    df_ind: pd.DataFrame,
    market_name: str,
    index_dict: dict,
    sensitivity: str = "보통",
    investor_df: pd.DataFrame | None = None,
    price_info: dict | None = None,
) -> dict:
    """자동매매 없이 사람이 바로 보고 결정하기 위한 3상태 요약."""
    mkt_ok = is_market_bullish(market_name, index_dict)
    bc = evaluate_base_candle_pullback(df_ind, sensitivity=sensitivity)
    et = evaluate_entry_timing(df_ind, vp_lookback=120, use_atr=True, sensitivity=sensitivity)
    score_info = calculate_stock_score(df_ind, investor_df=investor_df, price_info=price_info)
    levels = calc_dynamic_price_levels(df_ind, vp_lookback=120)

    curr = df_ind.iloc[-1]
    prev = df_ind.iloc[-2] if len(df_ind) >= 2 else curr
    overheated = (pd.notna(curr.get("RSI")) and curr["RSI"] >= 72) or (pd.notna(curr.get("Stoch_K")) and curr["Stoch_K"] >= 85)
    breakdown = pd.notna(curr.get("MA20")) and pd.notna(prev.get("MA20")) and prev["Close"] >= prev["MA20"] and curr["Close"] < curr["MA20"]

    checks = []
    if mkt_ok:
        checks.append("지수상승")
    if score_info["total_score"] >= 60:
        checks.append(f"점수{score_info['total_score']}")
    if bc or et:
        checks.append("타점포착")

    if breakdown or overheated:
        verdict = "매도·차익실현 주의"
        tone = "warning"
    elif len(checks) >= 3 and mkt_ok:
        verdict = "분할매수 검토"
        tone = "success"
    elif len(checks) >= 2:
        verdict = "관심·눌림대기"
        tone = "info"
    else:
        verdict = "관망(진입보류)"
        tone = "info"

    return {
        "verdict": verdict,
        "tone": tone,
        "market_ok": mkt_ok,
        "score": score_info["total_score"],
        "checks": checks,
        "signal_name": bc["tag"] if bc else (et["tags"] if et else "없음"),
        "stop_loss": bc["stop_loss"] if bc else (et["stop_loss"] if et else levels["stop_loss"]),
        "target_price": bc["target_price"] if bc else (et["target_price"] if et else levels["target_price"]),
    }


def build_position_guide(avg_price: int, qty: int, last_close: int, stop_loss: int, target_price: int, rsi_val: float) -> dict | None:
    if avg_price <= 0 or qty <= 0:
        return None
    pnl_pct = ((last_close - avg_price) / avg_price) * 100.0
    partial_tp_price = round_to_krx_tick(avg_price * 1.05)
    hard_stop_price = round_to_krx_tick(avg_price * 0.95)
    effective_stop = max(stop_loss, hard_stop_price)

    if last_close <= effective_stop:
        action = "🚨 손절선 이탈 — 비중 축소/손절 검토"
    elif last_close >= target_price:
        action = "💰 목표가 도달 — 차익실현/트레일링 검토"
    elif last_close >= partial_tp_price:
        action = "✂️ +5% 분할익절 구간 — 절반 익절 후 본전 보호"
    elif pd.notna(rsi_val) and rsi_val >= 70:
        action = "⚠️ 과열 구간 — 추격매수 금지, 분할매도 대기"
    else:
        action = "🛡️ 보유 유지 — 손절가 이탈 여부만 체크"

    return {
        "pnl_pct": round(pnl_pct, 2),
        "partial_tp_price": partial_tp_price,
        "effective_stop": effective_stop,
        "action": action,
    }


def run_base_candle_backtest(df_ind, market_name, index_dict, lookback_days=250, hold_days=3, use_market_filter=True, cooldown_days=3, sensitivity="보통", fee_rate=DEFAULT_FEE_RATE):
    if len(df_ind) < 40:
        return [], {"message": "백테스팅에 필요한 최소 일봉(40일 이상)이 부족합니다."}
    trades, start_idx, end_idx, last_entry_idx = [], max(30, len(df_ind) - lookback_days), len(df_ind) - hold_days - 1, -999
    for i in range(start_idx, end_idx):
        if i - last_entry_idx < cooldown_days:
            continue
        if use_market_filter and not is_market_bullish(market_name, index_dict, ref_date=df_ind.index[i]):
            continue
        res = evaluate_base_candle_pullback(df_ind.iloc[: i + 1], sensitivity=sensitivity)
        if not res:
            continue
        entry_idx = i + 1
        entry_price = float(df_ind["Open"].iloc[entry_idx])
        if entry_price <= 0 or entry_price <= res["stop_loss"]:
            continue
        target_price = res["target_price"] if entry_price < res["target_price"] else round_to_krx_tick(entry_price * 1.05)
        exit_price, exit_date, exit_reason = float(df_ind["Close"].iloc[entry_idx + hold_days]), df_ind.index[entry_idx + hold_days].strftime("%Y-%m-%d"), f"만기({hold_days}일)"
        for j in range(entry_idx, entry_idx + hold_days + 1):
            if float(df_ind["Low"].iloc[j]) <= res["stop_loss"]:
                exit_price, exit_date, exit_reason = res["stop_loss"], df_ind.index[j].strftime("%Y-%m-%d"), "손절(기준봉시가)"
                break
            if float(df_ind["High"].iloc[j]) >= target_price:
                exit_price, exit_date, exit_reason = target_price, df_ind.index[j].strftime("%Y-%m-%d"), "익절(전고점/목표가)"
                break
        net_return = (exit_price - entry_price) / entry_price - fee_rate
        trades.append({
            "진입일": df_ind.index[entry_idx].strftime("%Y-%m-%d"), "기준봉일자": res["base_date"], "타점구간": res["zone"],
            "거래량비율(%)": res["vol_dry_pct"], "진입가": int(round(entry_price)), "손절가": res["stop_loss"],
            "목표가": target_price, "청산일": exit_date, "청산가": int(round(exit_price)), "청산사유": exit_reason,
            "수익률(%)": round(net_return * 100, 2),
        })
        last_entry_idx = entry_idx
    if not trades:
        return [], {"message": f"최근 {lookback_days}거래일 내 조건(민감도:{sensitivity})에 포착된 기준봉 눌림목 매매가 없습니다."}
    tdf = pd.DataFrame(trades)
    wins, losses = tdf[tdf["수익률(%)"] > 0], tdf[tdf["수익률(%)"] <= 0]
    pf = abs(wins["수익률(%)"].sum() / losses["수익률(%)"].sum()) if len(losses) > 0 and losses["수익률(%)"].sum() != 0 else np.inf
    eq = (1 + tdf["수익률(%)"] / 100).cumprod()
    return trades, {
        "total_trades": len(tdf),
        "win_rate": round((len(wins) / len(tdf)) * 100, 1),
        "avg_ret": round(float(tdf["수익률(%)"].mean()), 2),
        "profit_factor": round(float(pf), 2) if np.isfinite(pf) else 99.9,
        "mdd": round(float(((eq - eq.cummax()) / eq.cummax()).min() * 100), 2),
    }


def run_entry_timing_backtest(df_ind, market_name, index_dict, lookback_days=250, hold_days=10, min_rr=1.0, selected_types=None, use_market_filter=True, use_atr=True, use_partial_tp=True, cooldown_days=5, sensitivity="보통", fee_rate=DEFAULT_FEE_RATE):
    selected_types = selected_types or ["눌림목", "POC돌파", "낙폭반등"]
    if len(df_ind) < 90:
        return [], {"message": "백테스팅에 필요한 최소 일봉(90일 이상)이 부족합니다."}, pd.DataFrame()
    trades, start_idx, end_idx, last_entry_idx = [], max(65, len(df_ind) - lookback_days), len(df_ind) - hold_days - 1, -999
    for i in range(start_idx, end_idx):
        if i - last_entry_idx < cooldown_days:
            continue
        if use_market_filter and not is_market_bullish(market_name, index_dict, ref_date=df_ind.index[i]):
            continue
        res = evaluate_entry_timing(df_ind.iloc[: i + 1], vp_lookback=120, use_atr=use_atr, sensitivity=sensitivity)
        if not res or res["rr_ratio"] < min_rr:
            continue
        matched = [t for t in selected_types if t in res["tag_list"]]
        if not matched:
            continue
        entry_idx = i + 1
        entry_price = float(df_ind["Open"].iloc[entry_idx])
        if entry_price <= 0:
            continue
        stop_loss, target_price = res["stop_loss"], res["target_price"]
        half_tp_price = round_to_krx_tick(entry_price * 1.05)
        if entry_price >= target_price:
            target_price = round_to_krx_tick(entry_price * 1.06)
            stop_loss = min(stop_loss, round_to_krx_tick(entry_price * 0.96))
        if entry_price <= stop_loss:
            continue
        exit_price, exit_date, exit_reason = float(df_ind["Close"].iloc[entry_idx + hold_days]), df_ind.index[entry_idx + hold_days].strftime("%Y-%m-%d"), f"만기({hold_days}일)"
        partial_taken, active_stop = False, stop_loss
        for j in range(entry_idx, entry_idx + hold_days + 1):
            if float(df_ind["Low"].iloc[j]) <= active_stop:
                exit_price, exit_date, exit_reason = active_stop, df_ind.index[j].strftime("%Y-%m-%d"), ("본전청산(분할익절후)" if partial_taken else "손절")
                break
            if use_partial_tp and (not partial_taken) and float(df_ind["High"].iloc[j]) >= half_tp_price:
                partial_taken, active_stop = True, entry_price
            if float(df_ind["High"].iloc[j]) >= target_price:
                exit_price, exit_date, exit_reason = target_price, df_ind.index[j].strftime("%Y-%m-%d"), ("완전익절" if partial_taken else "익절")
                break
        net_return = (0.5 * ((half_tp_price - entry_price) / entry_price) + 0.5 * ((exit_price - entry_price) / entry_price) - fee_rate) if partial_taken else ((exit_price - entry_price) / entry_price - fee_rate)
        trades.append({
            "진입일": df_ind.index[entry_idx].strftime("%Y-%m-%d"), "타점유형": ", ".join(matched), "진입가": int(round(entry_price)),
            "손절가": stop_loss, "목표가": target_price, "청산일": exit_date, "청산가": int(round(exit_price)),
            "청산사유": exit_reason, "수익률(%)": round(net_return * 100, 2),
        })
        last_entry_idx = entry_idx
    if not trades:
        return [], {"message": "설정한 조건에 포착된 타점 매매 기록이 없습니다."}, pd.DataFrame()
    tdf = pd.DataFrame(trades)
    wins, losses = tdf[tdf["수익률(%)"] > 0], tdf[tdf["수익률(%)"] <= 0]
    pf = abs(wins["수익률(%)"].sum() / losses["수익률(%)"].sum()) if len(losses) > 0 and losses["수익률(%)"].sum() != 0 else np.inf
    eq = (1 + tdf["수익률(%)"] / 100).cumprod()
    by_type_rows = []
    for t_name in ["눌림목", "POC돌파", "낙폭반등"]:
        sub = tdf[tdf["타점유형"].str.contains(t_name, na=False)]
        if not sub.empty:
            by_type_rows.append({"타점 유형": t_name, "매매 횟수": len(sub), "승률(%)": round((len(sub[sub["수익률(%)"] > 0]) / len(sub)) * 100, 1), "평균 수익률(%)": round(float(sub["수익률(%)"].mean()), 2)})
    return trades, {
        "total_trades": len(tdf),
        "win_rate": round((len(wins) / len(tdf)) * 100, 1),
        "avg_ret": round(float(tdf["수익률(%)"].mean()), 2),
        "profit_factor": round(float(pf), 2) if np.isfinite(pf) else 99.9,
        "mdd": round(float(((eq - eq.cummax()) / eq.cummax()).min() * 100), 2),
    }, pd.DataFrame(by_type_rows)


def run_100pt_backtest(df, score_threshold=60, hold_days=10, cooldown_days=5, fee_rate=DEFAULT_FEE_RATE, market_name="KOSPI", index_dict=None):
    if len(df) < 160:
        return [], {"message": "백테스팅에 필요한 최소 일봉(160일 이상)이 부족합니다."}
    trades, start_idx, end_idx, last_entry_idx = [], max(120, len(df) - 125), len(df) - hold_days - 1, -999
    for i in range(start_idx, end_idx):
        if i - last_entry_idx < cooldown_days:
            continue
        if index_dict and not is_market_bullish(market_name, index_dict, ref_date=df.index[i]):
            continue
        sub_df = df.iloc[: i + 1]
        w52_high = float(df["High"].iloc[max(0, i - 249) : i + 1].max())
        res = calculate_stock_score(sub_df, investor_df=None, price_info={"w52_hgpr": w52_high, "per": 0})
        if res["total_score"] >= score_threshold:
            entry_idx = i + 1
            entry_price = float(df["Open"].iloc[entry_idx])
            if entry_price <= 0 or entry_price <= res["stop_loss"]:
                continue
            target_price = res["target_price"] if entry_price < res["target_price"] else round_to_krx_tick(entry_price * 1.12)
            exit_price, exit_date, exit_reason = float(df["Close"].iloc[entry_idx + hold_days]), df.index[entry_idx + hold_days].strftime("%Y-%m-%d"), f"만기({hold_days}일)"
            for j in range(entry_idx, entry_idx + hold_days + 1):
                if float(df["Low"].iloc[j]) <= res["stop_loss"]:
                    exit_price, exit_date, exit_reason = res["stop_loss"], df.index[j].strftime("%Y-%m-%d"), "손절"
                    break
                if float(df["High"].iloc[j]) >= target_price:
                    exit_price, exit_date, exit_reason = target_price, df.index[j].strftime("%Y-%m-%d"), "익절"
                    break
            trades.append({
                "진입일": df.index[entry_idx].strftime("%Y-%m-%d"), "진입가": int(round(entry_price)), "점수": res["total_score"],
                "청산일": exit_date, "청산가": int(round(exit_price)), "청산사유": exit_reason,
                "수익률(%)": round(((exit_price - entry_price) / entry_price - fee_rate) * 100, 2),
            })
            last_entry_idx = entry_idx
    if not trades:
        return [], {"message": f"최근 6개월간 {score_threshold}점 이상(지수 필터 반영) 포착된 구간이 없습니다."}
    tdf = pd.DataFrame(trades)
    wins, losses = tdf[tdf["수익률(%)"] > 0], tdf[tdf["수익률(%)"] <= 0]
    pf = abs(wins["수익률(%)"].sum() / losses["수익률(%)"].sum()) if len(losses) > 0 and losses["수익률(%)"].sum() != 0 else np.inf
    eq = (1 + tdf["수익률(%)"] / 100).cumprod()
    return trades, {
        "total_trades": len(tdf),
        "win_rate": round((len(wins) / len(tdf)) * 100, 1),
        "avg_ret": round(float(tdf["수익률(%)"].mean()), 2),
        "profit_factor": round(float(pf), 2) if np.isfinite(pf) else 99.9,
        "mdd": round(float(((eq - eq.cummax()) / eq.cummax()).min() * 100), 2),
    }


def resample_ohlcv(df, timeframe):
    if timeframe == "일":
        return df.copy()
    rule = "W-FRI" if timeframe == "주" else "ME"
    return df.resample(rule).agg({"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}).dropna(subset=["Open", "Close"])


def calc_wma(series, period):
    weights = np.arange(1, period + 1)
    return series.rolling(period).apply(lambda x: np.dot(x, weights) / weights.sum(), raw=True)


def calc_hma(series, period=9):
    half_len = max(1, int(period / 2))
    sqrt_len = max(1, int(np.sqrt(period)))
    return calc_wma(2 * calc_wma(series, half_len) - calc_wma(series, period), sqrt_len)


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


def add_technical_indicators(df, params):
    df = df.copy()
    close, high, low = df["Close"], df["High"], df["Low"]
    df["MA5"], df["MA10"], df["MA20"], df["MA60"] = close.rolling(5).mean(), close.rolling(10).mean(), close.rolling(20).mean(), close.rolling(60).mean()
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
    plus_dm_n = pd.Series(plus_dm, index=df.index).ewm(alpha=1 / adx_p, adjust=False).mean()
    minus_dm_n = pd.Series(minus_dm, index=df.index).ewm(alpha=1 / adx_p, adjust=False).mean()
    df["Plus_DI"] = 100 * (plus_dm_n / tr_n.replace(0, np.nan))
    df["Minus_DI"] = 100 * (minus_dm_n / tr_n.replace(0, np.nan))
    dx = 100 * ((df["Plus_DI"] - df["Minus_DI"]).abs() / (df["Plus_DI"] + df["Minus_DI"]).replace(0, np.nan))
    df["ADX"] = dx.ewm(alpha=1 / adx_p, adjust=False).mean()

    low_n, high_n = low.rolling(params["stoch_k"]).min(), high.rolling(params["stoch_k"]).max()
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
    signal_indices, last_i = [], -forward_days - 1
    for i, flag in enumerate(d["Past_Signal"].to_numpy()):
        if flag and (i - last_i >= forward_days):
            signal_indices.append(i)
            last_i = i
    returns, success_cnt = [], 0
    for i in signal_indices:
        if i + forward_days < len(d):
            ret = ((float(d["Close"].iloc[i + forward_days]) - float(d["Close"].iloc[i])) / float(d["Close"].iloc[i])) * 100
            returns.append(ret)
            if ret >= target_pct:
                success_cnt += 1
    total_cnt = len(returns)
    return d, {"total_cnt": total_cnt, "success_cnt": success_cnt, "win_rate": round((success_cnt / total_cnt * 100) if total_cnt > 0 else 0.0, 1), "avg_ret": round(float(np.mean(returns)) if total_cnt > 0 else 0.0, 2), "forward_days": forward_days}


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


def collect_entry_markers(df, market_name="KOSPI", index_dict=None, use_market_filter=False, vp_lookback=120, cooldown_days=5, sensitivity="보통", include_sell=True, hold_days=5):
    markers = []
    if df is None or len(df) < 65:
        return markers
    color_map = {"기준봉": "#f59e0b", "눌림목": "#16a34a", "POC돌파": "#e53935", "낙폭반등": "#7c3aed"}
    sell_by_idx, last_idx = {}, -999
    for i in range(65, len(df)):
        if i - last_idx < cooldown_days:
            continue
        if use_market_filter and index_dict and not is_market_bullish(market_name, index_dict, ref_date=df.index[i]):
            continue
        sub_df = df.iloc[: i + 1]
        bc_res = evaluate_base_candle_pullback(sub_df, sensitivity=sensitivity)
        res = evaluate_entry_timing(sub_df, vp_lookback=vp_lookback, use_atr=True, sensitivity=sensitivity)
        tags, ref_stop, ref_target = [], None, None
        if bc_res:
            tags.append("기준봉")
            ref_stop, ref_target = bc_res["stop_loss"], bc_res["target_price"]
        if res:
            tags.extend(res["tag_list"])
            ref_stop = res["stop_loss"] if ref_stop is None else min(ref_stop, res["stop_loss"])
            ref_target = res["target_price"] if ref_target is None else max(ref_target, res["target_price"])
        if not tags:
            continue
        first_tag = tags[0]
        markers.append({
            "time": df.index[i].strftime("%Y-%m-%d"), "position": "belowBar", "color": color_map.get(first_tag, "#16a34a"),
            "shape": "arrowUp", "size": 1, "text": ("+".join(tags) if len(tags) > 1 else ("기준봉눌림" if first_tag == "기준봉" else first_tag)),
        })
        last_idx = i
        if include_sell and (i + 1 < len(df)):
            exit_idx, exit_lbl, exit_color = min(len(df) - 1, i + hold_days), f"매도({hold_days}일)", "#2563eb"
            for j in range(i + 1, exit_idx + 1):
                if ref_stop is not None and float(df["Low"].iloc[j]) <= ref_stop:
                    exit_idx, exit_lbl, exit_color = j, "손절청산", "#475569"
                    break
                if ref_target is not None and float(df["High"].iloc[j]) >= ref_target:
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
            markers.append({"time": df.index[idx_s].strftime("%Y-%m-%d"), "position": "aboveBar", "color": col_s, "shape": "arrowDown", "size": 1, "text": lbl_s})
    markers.sort(key=lambda x: x["time"])
    return markers


def collect_indicator_markers(df):
    rsi_m, macd_m, stoch_m, adx_m = [], [], [], []
    if df is None or len(df) < 10:
        return rsi_m, macd_m, stoch_m, adx_m
    for i in range(max(1, len(df) - 250), len(df)):
        curr, prev = df.iloc[i], df.iloc[i - 1]
        t_str = df.index[i].strftime("%Y-%m-%d")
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


def render_mts_lightweight_chart(df, market_name="KOSPI", index_dict=None, visible_bars=125, show_opts=None, inv_df=None, sensitivity="보통"):
    show_opts = show_opts if show_opts is not None else ALL_CHART_OPTS
    show_ma, show_bb, show_hma = "이평선(5·10·20·60)" in show_opts, "볼린저밴드" in show_opts, "HMA" in show_opts
    show_vp, show_entry, show_sell = "반투명 매물대(POC)" in show_opts, "진입타점 마커" in show_opts, "매도타점 마커" in show_opts
    show_ind_arrows, show_tooltip = "보조지표 화살표" in show_opts, "정보창 툴팁" in show_opts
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
    stoch_k_d, stoch_d_d, adx_d, pdi_d, mdi_d, frgn_d, orgn_d = [], [], [], [], [], [], []

    for ts, row in df.iterrows():
        t_str = ts.strftime("%Y-%m-%d")
        o, h, l, c, v = float(row["Open"]), float(row["High"]), float(row["Low"]), float(row["Close"]), float(row["Volume"])
        candles.append({"time": t_str, "open": round(o), "high": round(h), "low": round(l), "close": round(c)})
        rng = h - l
        buy_ratio = max(0.0, min(1.0, (c - l) / rng if rng > 0 else (1.0 if c >= o else 0.0)))
        sell_vols.append({"time": t_str, "value": round(v), "color": "rgba(30, 136, 229, 0.55)"})
        buy_vols.append({"time": t_str, "value": round(v * buy_ratio), "color": "rgba(229, 57, 53, 0.72)"})

        ma5_d.append({"time": t_str, "value": round(float(row["MA5"]))} if pd.notna(row["MA5"]) else {"time": t_str})
        ma10_d.append({"time": t_str, "value": round(float(row["MA10"]))} if pd.notna(row["MA10"]) else {"time": t_str})
        ma20_d.append({"time": t_str, "value": round(float(row["MA20"]))} if pd.notna(row["MA20"]) else {"time": t_str})
        ma60_d.append({"time": t_str, "value": round(float(row["MA60"]))} if pd.notna(row["MA60"]) else {"time": t_str})
        bb_u_d.append({"time": t_str, "value": round(float(row["BB_Upper"]))} if pd.notna(row["BB_Upper"]) else {"time": t_str})
        bb_l_d.append({"time": t_str, "value": round(float(row["BB_Lower"]))} if pd.notna(row["BB_Lower"]) else {"time": t_str})
        hma_d.append({"time": t_str, "value": round(float(row["HMA"])), "color": "#00b050" if bool(row["HMA_Up"]) else "#0066ff"} if pd.notna(row["HMA"]) else {"time": t_str})

        rsi_d.append({"time": t_str, "value": round(float(row["RSI"]), 2)} if pd.notna(row["RSI"]) else {"time": t_str})
        rsi_sig_d.append({"time": t_str, "value": round(float(row["RSI_Signal"]), 2)} if pd.notna(row["RSI_Signal"]) else {"time": t_str})
        macd_d.append({"time": t_str, "value": round(float(row["MACD"]), 2)} if pd.notna(row["MACD"]) else {"time": t_str})
        macd_sig_d.append({"time": t_str, "value": round(float(row["MACD_Signal"]), 2)} if pd.notna(row["MACD_Signal"]) else {"time": t_str})
        if pd.notna(row["MACD_Hist"]):
            hv = float(row["MACD_Hist"])
            macd_hist_d.append({"time": t_str, "value": round(hv, 2), "color": "rgba(229, 57, 53, 0.45)" if hv >= 0 else "rgba(30, 136, 229, 0.45)"})
        else:
            macd_hist_d.append({"time": t_str})

        stoch_k_d.append({"time": t_str, "value": round(float(row["Stoch_K"]), 2)} if pd.notna(row["Stoch_K"]) else {"time": t_str})
        stoch_d_d.append({"time": t_str, "value": round(float(row["Stoch_D"]), 2)} if pd.notna(row["Stoch_D"]) else {"time": t_str})
        adx_d.append({"time": t_str, "value": round(float(row["ADX"]), 2)} if pd.notna(row["ADX"]) else {"time": t_str})
        pdi_d.append({"time": t_str, "value": round(float(row["Plus_DI"]), 2)} if pd.notna(row["Plus_DI"]) else {"time": t_str})
        mdi_d.append({"time": t_str, "value": round(float(row["Minus_DI"]), 2)} if pd.notna(row["Minus_DI"]) else {"time": t_str})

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

    all_pos_markers = collect_entry_markers(df, market_name=market_name, index_dict=index_dict, sensitivity=sensitivity, include_sell=show_sell) if (show_entry or show_sell) else []
    markers = [m for m in all_pos_markers if (m["position"] == "belowBar" and show_entry) or (m["position"] == "aboveBar" and show_sell)]
    rsi_markers, macd_markers, stoch_markers, adx_markers = collect_indicator_markers(df) if show_ind_arrows else ([], [], [], [])

    total_bars = len(candles)
    from_idx = max(0, total_bars - visible_bars)
    active_panes = [p for p, flag in [("rsi", show_rsi), ("macd", show_macd), ("stoch", show_stoch), ("adx", show_adx)] if flag]
    if has_supply:
        active_panes.extend(["frgn", "orgn"])
    last_pane = active_panes[-1] if active_panes else "main"
    total_height = 460 + sum(135 if p in ("frgn", "orgn") else 160 for p in active_panes)
    bottom_style = "border-bottom: 1px solid #e5e9f0; border-radius: 0 0 8px 8px;"

    panes_html = ""
    if show_rsi:
        panes_html += f'<div class="pane-title">RSI / Signal <span id="v-rsi"></span></div><div id="rsi-chart" class="chart-box" style="height:135px; {bottom_style if last_pane=="rsi" else ""}"></div>\n'
    if show_macd:
        panes_html += f'<div class="pane-title">MACD <span id="v-macd"></span></div><div id="macd-chart" class="chart-box" style="height:135px; {bottom_style if last_pane=="macd" else ""}"></div>\n'
    if show_stoch:
        panes_html += f'<div class="pane-title">스토캐스틱 Slow <span id="v-stoch"></span></div><div id="stoch-chart" class="chart-box" style="height:135px; {bottom_style if last_pane=="stoch" else ""}"></div>\n'
    if show_adx:
        panes_html += f'<div class="pane-title">ADX / +DI / -DI <span id="v-adx"></span></div><div id="adx-chart" class="chart-box" style="height:135px; {bottom_style if last_pane=="adx" else ""}"></div>\n'
    if has_supply:
        panes_html += '<div class="pane-title">외국인 순매수(주) <span id="v-frgn"></span></div><div id="frgn-chart" class="chart-box" style="height:115px;"></div>\n'
        panes_html += f'<div class="pane-title">기관 순매수(주) <span id="v-orgn"></span></div><div id="orgn-chart" class="chart-box" style="height:115px; {bottom_style}"></div>\n'

    main_wrap_bottom = "border-bottom: 1px solid #e5e9f0; border-radius: 8px;" if last_pane == "main" else "border-radius: 8px 8px 0 0;"

    html = f"""
    <!DOCTYPE html><html><head>
      <meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no">
      <script src="https://unpkg.com/lightweight-charts@4.2.0/dist/lightweight-charts.standalone.production.js"></script>
      <style>
        body {{ margin:0; padding:0; background:#fff; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",sans-serif; }}
        .pane-title {{ font-size:11px; font-weight:700; color:#475569; background:#f8fafc; padding:3px 8px; border:1px solid #e5e9f0; border-bottom:none; }}
        .up {{ color:#e53935; font-weight:700; }} .dn {{ color:#1e88e5; font-weight:700; }}
        .chart-wrap {{ position:relative; width:100%; border:1px solid #e5e9f0; {main_wrap_bottom} overflow:hidden; }}
        #main-legend {{ position:absolute; top:6px; left:8px; z-index:10; font-size:10px; color:#475569; background:rgba(255,255,255,0.78); padding:2px 6px; border-radius:4px; }}
        #mts-tooltip {{ position:absolute; top:28px; left:10px; z-index:20; display:none; min-width:185px; background:rgba(20,24,31,0.88); color:#f8fafc; border-radius:6px; padding:8px 10px; font-size:11px; }}
        #vp-canvas {{ position:absolute; top:0; left:0; width:100%; height:100%; pointer-events:none; z-index:1; }}
        #main-chart {{ position:relative; z-index:2; width:100%; height:440px; }}
        .chart-box {{ width:100%; border-left:1px solid #e5e9f0; border-right:1px solid #e5e9f0; }}
      </style>
    </head><body>
      <div class="chart-wrap" style="height:440px;">
        <div id="main-legend"><span style="color:#ff8f00;">■</span>5 <span style="color:#00897b;">■</span>10 <span style="color:#d81b60;">■</span>20 <span style="color:#5e35b1;">■</span>60 <span style="color:#64748b;">■</span>BB</div>
        <div id="mts-tooltip"><div id="tt-date"></div><div id="tt-body"></div></div>
        <canvas id="vp-canvas"></canvas><div id="main-chart"></div>
      </div>
      {panes_html}
      <script>
        const candles = {json.dumps(candles)}, sellVols = {json.dumps(sell_vols)}, buyVols = {json.dumps(buy_vols)}, markers = {json.dumps(markers)};
        const showVP = {'true' if show_vp else 'false'}, showTooltip = {'true' if show_tooltip else 'false'};
        const lastPane = {json.dumps(last_pane)};
        const mainEl = document.getElementById('main-chart');
        const mainChart = LightweightCharts.createChart(mainEl, {{
          width: mainEl.clientWidth, height: mainEl.clientHeight,
          layout: {{ background: {{ type:'solid', color:'transparent' }}, textColor:'#334155', fontSize:10, attributionLogo:false }},
          grid: {{ vertLines:{{ color:'#f1f5f9' }}, horzLines:{{ color:'#f1f5f9' }} }},
          rightPriceScale: {{ borderColor:'#e2e8f0', minimumWidth:72 }},
          timeScale: {{ borderColor:'#e2e8f0', visible:lastPane==='main', rightOffset:6 }},
        }});
        const candleSeries = mainChart.addCandlestickSeries({{ upColor:'#e53935', downColor:'#1e88e5', borderUpColor:'#e53935', borderDownColor:'#1e88e5', wickUpColor:'#e53935', wickDownColor:'#1e88e5' }});
        candleSeries.setData(candles);
        if (markers.length) candleSeries.setMarkers(markers);
        const totalVolSeries = mainChart.addHistogramSeries({{ priceFormat:{{ type:'volume' }}, priceScaleId:'vol', lastValueVisible:false }});
        const buyVolSeries = mainChart.addHistogramSeries({{ priceFormat:{{ type:'volume' }}, priceScaleId:'vol', priceLineVisible:false, lastValueVisible:false }});
        mainChart.priceScale('vol').applyOptions({{ scaleMargins:{{ top:0.80, bottom:0.0 }} }});
        totalVolSeries.setData(sellVols); buyVolSeries.setData(buyVols);
        if ({'true' if show_ma else 'false'}) {{
          mainChart.addLineSeries({{ color:'#ff8f00', lineWidth:1.2, priceLineVisible:false, lastValueVisible:false }}).setData({json.dumps(ma5_d)});
          mainChart.addLineSeries({{ color:'#00897b', lineWidth:1.2, priceLineVisible:false, lastValueVisible:false }}).setData({json.dumps(ma10_d)});
          mainChart.addLineSeries({{ color:'#d81b60', lineWidth:1.2, priceLineVisible:false, lastValueVisible:false }}).setData({json.dumps(ma20_d)});
          mainChart.addLineSeries({{ color:'#5e35b1', lineWidth:1.2, priceLineVisible:false, lastValueVisible:false }}).setData({json.dumps(ma60_d)});
        }}
        if ({'true' if show_bb else 'false'}) {{
          mainChart.addLineSeries({{ color:'rgba(100,116,139,0.55)', lineWidth:1, lineStyle:2, priceLineVisible:false, lastValueVisible:false }}).setData({json.dumps(bb_u_d)});
          mainChart.addLineSeries({{ color:'rgba(100,116,139,0.55)', lineWidth:1, lineStyle:2, priceLineVisible:false, lastValueVisible:false }}).setData({json.dumps(bb_l_d)});
        }}
        if ({'true' if show_hma else 'false'}) {{
          mainChart.addLineSeries({{ lineWidth:1.8, priceLineVisible:false, lastValueVisible:false }}).setData({json.dumps(hma_d)});
        }}
        if (candles.length > 0) mainChart.timeScale().setVisibleLogicalRange({{ from:{from_idx}, to:{total_bars-1}+3 }});
      </script>
    </body></html>
    """
    components.html(html, height=total_height + 20, scrolling=False)


@st.fragment(run_every=3)
def render_live_header(code, name, market, marcap, fallback_close, fallback_diff, fallback_pct):
    mgr = get_kis_manager()
    live = mgr["live_data"].get(code)
    now_ts = time.time()
    if live and (now_ts - live.get("ts", 0) < 5):
        price, diff, rate = live["price"], live["diff"], live["rate"]
        badge = f"<span style='font-size:12px; background:#dcfce7; color:#15803d; padding:2px 8px; border-radius:999px; font-weight:700;'>● KIS 실시간 ({live['time']})</span>"
    else:
        p_info = fetch_kis_price_info(code) if (KIS_APP_KEY and KIS_APP_SECRET) else {}
        if p_info and p_info.get("stck_prpr"):
            price, diff, rate = int(p_info["stck_prpr"]), int(p_info.get("prdy_vrss", 0)), float(p_info.get("prdy_ctrt", 0.0))
            badge = "<span style='font-size:12px; background:#e0f2fe; color:#0369a1; padding:2px 8px; border-radius:999px; font-weight:700;'>● KIS REST 시세</span>"
        else:
            price, diff, rate = fallback_close, fallback_diff, fallback_pct
            badge = "<span style='font-size:12px; background:#f1f5f9; color:#475569; padding:2px 8px; border-radius:999px;'>○ 종가 기준</span>"
    chg_color = "#e53935" if diff > 0 else ("#1e88e5" if diff < 0 else "#424242")
    chg_sign = "▲" if diff > 0 else ("▼" if diff < 0 else "-")
    st.markdown(f"""
    <div class="mts-sticky-stock-header" style="display:flex; align-items:baseline; gap:10px; padding:6px 4px 8px 4px; border-bottom:2px solid #e8edf2; margin-bottom:10px; flex-wrap:wrap;">
        <span style="font-size:24px; font-weight:800; color:#111827;">{name}</span>
        <span style="font-size:13px; color:#6b7280;">{code} · {market} · 시총 {marcap:,}억</span>
        {badge}
        <span style="font-size:22px; font-weight:800; color:{chg_color}; margin-left:auto;">{price:,}원</span>
        <span style="font-size:14px; font-weight:700; color:{chg_color};">{chg_sign} {abs(diff):,} ({rate:+.2f}%)</span>
    </div>
    """, unsafe_allow_html=True)


# --- 화면 구성 ---
st.title("📈 한국 주식 통합 분석기")

nav1, nav2, nav3 = st.columns(3)
with nav1:
    if st.button("🏠 홈", type="primary" if st.session_state["current_page"] == "home" else "secondary", use_container_width=True):
        st.session_state["current_page"] = "home"
        st.rerun()
with nav2:
    if st.button("📋 스캐너 결과", type="primary" if st.session_state["current_page"] == "scanner" else "secondary", use_container_width=True):
        st.session_state["current_page"] = "scanner"
        st.rerun()
with nav3:
    if st.button(f"📈 {st.session_state['selected_target']}", type="primary" if st.session_state["current_page"] == "detail" else "secondary", use_container_width=True):
        st.session_state["current_page"] = "detail"
        st.rerun()

df_krx = get_krx_list()
index_start = (datetime.now() - timedelta(days=365 * 3)).strftime("%Y-%m-%d")
market_indices = get_market_index_data(index_start)
saved_s = st.session_state["user_settings"]
uid = st.session_state["user_id"]
fee_rate = float(saved_s.get("fee_rate", DEFAULT_FEE_RATE))

with st.sidebar:
    st.header("👤 내 계정 (Supabase 영구 저장)")
    sb_url, sb_key = get_supabase_creds()
    st.caption(f"🟢 클라우드 연결됨 · **{st.session_state['user_label']}**" if (sb_url and sb_key) else "⚪ 로컬/임시 저장")

    with st.expander("아이디 전환 / 로그인", expanded=False):
        in_uid = st.text_input("아이디(닉네임)", key="login_uid")
        in_pin = st.text_input("비밀번호", type="password", key="login_pin")
        lc1, lc2 = st.columns(2)
        if lc1.button("불러오기", use_container_width=True) and in_uid.strip() and in_pin.strip():
            new_id = make_user_key(in_uid, in_pin)
            st.session_state.update({"user_id": new_id, "user_label": in_uid.strip(), "user_settings": load_user_settings(new_id)})
            st.rerun()
        if lc2.button("기본으로", use_container_width=True):
            st.session_state.update({"user_id": "default", "user_label": "기본(공용)", "user_settings": load_user_settings("default")})
            st.rerun()

    st.divider()
    st.header("🎯 통합 종목 스캐너")
    scan_mode = st.radio(
        "검색 전략 선택",
        [
            "🔥 2~3일 스윙 기준봉 눌림목",
            "🏆 최종 매수 가능 종목 (자동 검증)",
            "🎯 고승률 실전 타점 스캐너",
            "🔥 100점 스코어링 스캐너 (수급+추세+모멘텀)",
            "반등 초입 스캐너 (지표 기반)",
            "매물대·거래량 돌파/지지 검색",
            "📐 차트 모양 기반 스캐너",
        ],
    )

    if scan_mode == "🔥 2~3일 스윙 기준봉 눌림목":
        bc_scan_count = st.slider("스캔 대상 (상위 N개)", 20, 150, 80, 10)
        bc_min_amt_eok = st.number_input("최소 거래대금 (억)", 0, 5000, 300, 50)
        bc_use_mkt = st.checkbox("지수 20일선 상승장 필터", value=True)
    elif scan_mode == "🏆 최종 매수 가능 종목 (자동 검증)":
        pro_scan_count = st.slider("스캔 대상 (상위 N개)", 20, 100, 40, 10)
        pro_min_score = st.slider("최소 100점 스코어", 30, 80, 60, 5)
        pro_min_win = st.slider("최소 백테스트 승률(%)", 30, 80, 55, 5)
        pro_min_pf = st.slider("최소 손익비(PF)", 0.8, 3.0, 1.3, 0.1)
        pro_use_mkt = st.checkbox("지수 20일선 상승장 필터", value=True)
    elif scan_mode == "🎯 고승률 실전 타점 스캐너":
        et_scan_count = st.slider("스캔 대상 (상위 N개)", 20, 150, 60, 10)
        et_min_amt_eok = st.number_input("최소 거래대금 (억)", 0, 5000, 100, 50)
        et_filter_types = st.multiselect("찾을 타점 유형", ["눌림목", "POC돌파", "낙폭반등"], default=["눌림목", "POC돌파", "낙폭반등"])
        et_use_market = st.checkbox("지수 20일선 상승장 필터", value=True)
        et_use_atr = st.checkbox("ATR 손절/목표가", value=True)
        et_min_rr = st.slider("최소 손익비", 0.5, 3.0, 1.2, 0.1)
    elif scan_mode == "🔥 100점 스코어링 스캐너 (수급+추세+모멘텀)":
        sc_scan_count = st.slider("스캔 대상 (상위 N개)", 20, 120, 50, 10)
        sc_min_marcap_eok = st.number_input("최소 시총 (억)", 0, 50000, 1500, 500)
        sc_min_amt_eok = st.number_input("최소 거래대금 (억)", 0, 5000, 100, 50)
        sc_max_chg = st.slider("당일 등락률 상한(%)", 5, 30, 15, 1)
        sc_min_score = st.slider("최소 통과 점수", 20, 95, 60, 5)
    elif scan_mode == "반등 초입 스캐너 (지표 기반)":
        reb_scan_count = st.slider("스캔 대상 (상위 N개)", 20, 150, 50, 10)
        reb_min_match = st.selectbox("최소 일치 지표 수", [1, 2, 3, 4], index=2)
    elif scan_mode == "매물대·거래량 돌파/지지 검색":
        vp_scan_count = st.slider("스캔 대상 (상위 N개)", 20, 150, 60, 10)
        vp_lookback = st.slider("매물대 기간(일)", 60, 240, 120, 20)
        vp_bins = st.slider("가격 구간 수", 10, 40, 20, 5)
        vp_vol_mult = st.slider("최소 거래량 배수", 1.0, 5.0, 1.5, 0.1)
        only_breakout = st.checkbox("POC 돌파/지지 양봉만", value=True)
    else:
        sh_scan_count = st.slider("스캔 대상 (상위 N개)", 20, 150, 80, 10)
        sh_min_amt_eok = st.number_input("최소 거래대금 (억)", 0, 5000, 200, 50)

    run_unified_btn = st.button("스캔 실행", type="primary", use_container_width=True)

    st.divider()
    st.header("⚙️ 설정 (자동 저장)")
    sens_opts = ["느슨함", "보통", "엄격"]
    entry_sensitivity = st.radio("진입타점 민감도", sens_opts, index=sens_opts.index(saved_s.get("entry_sensitivity", "보통")), horizontal=True)
    if entry_sensitivity != saved_s.get("entry_sensitivity"):
        saved_s["entry_sensitivity"] = entry_sensitivity
        save_user_settings(saved_s, uid)

    fee_pct_ui = st.slider("백테스트 비용(수수료+세금+슬리피지 %)", 0.10, 1.00, round(fee_rate * 100, 2), 0.05)
    if round(fee_pct_ui / 100, 4) != fee_rate:
        fee_rate = round(fee_pct_ui / 100, 4)
        saved_s["fee_rate"] = fee_rate
        save_user_settings(saved_s, uid)

    hy_opts = [1, 2, 3, 5, 0]
    history_years = st.selectbox("과거 조회 기간", hy_opts, index=hy_opts.index(saved_s.get("history_years", 3)), format_func=lambda x: "전체" if x == 0 else f"{x}년")
    if history_years != saved_s.get("history_years"):
        saved_s["history_years"] = history_years
        save_user_settings(saved_s, uid)

    params = {
        "hma_period": 9, "bb_period": 20, "bb_std": 2.0,
        "macd_fast": 12, "macd_slow": 26, "macd_sig": 9,
        "adx_period": 14, "stoch_k": 5, "stoch_smooth_k": 3, "stoch_d": 3,
        "rsi_period": 14, "rsi_sig": 6,
    }

# --- 스캐너 실행 ---
if run_unified_btn:
    found = []
    chg_col = "ChangesRatio" if "ChangesRatio" in df_krx.columns else ("ChagesRatio" if "ChagesRatio" in df_krx.columns else None)
    base_df = df_krx[~df_krx["Name"].astype(str).str.contains("스팩|ETN|ETF|리츠", na=False)].copy()

    if scan_mode == "🔥 2~3일 스윙 기준봉 눌림목":
        if "Amount" in base_df.columns:
            base_df = base_df[base_df["Amount"] >= bc_min_amt_eok * 1_0000_0000]
        candidates = base_df.sort_values(by="Amount", ascending=False).head(bc_scan_count)
        start_d = (datetime.now() - timedelta(days=120)).strftime("%Y-%m-%d")
        for _, row in candidates.iterrows():
            code_i, name_i, mkt_i = row["Code"], row["Name"], row.get("Market", "KOSPI")
            if bc_use_mkt and not is_market_bullish(mkt_i, market_indices):
                continue
            try:
                ohlcv_i = fdr.DataReader(code_i, start_d)
                if len(ohlcv_i) >= 35:
                    res = evaluate_base_candle_pullback(add_technical_indicators(ohlcv_i, params), sensitivity=entry_sensitivity)
                    if res:
                        found.append({"종목명": name_i, "시장": mkt_i, "코드": code_i, "타점": res["zone"], "거래량비율(%)": res["vol_dry_pct"], "현재가": int(ohlcv_i["Close"].iloc[-1]), "손절가": res["stop_loss"], "목표가": res["target_price"], "손익비": res["rr_ratio"]})
            except Exception:
                pass
        st.session_state["unified_mode_label"] = f"기준봉 눌림목 ({entry_sensitivity})"
        st.session_state["unified_results"] = pd.DataFrame(found).sort_values(by=["거래량비율(%)", "손익비"], ascending=[True, False]).reset_index(drop=True) if found else pd.DataFrame()

    elif scan_mode == "🏆 최종 매수 가능 종목 (자동 검증)":
        if "Amount" in base_df.columns:
            base_df = base_df[base_df["Amount"] >= 100 * 1_0000_0000]
        candidates = base_df.sort_values(by="Amount", ascending=False).head(pro_scan_count)
        start_d = (datetime.now() - timedelta(days=400)).strftime("%Y-%m-%d")
        for _, row in candidates.iterrows():
            code_i, name_i, mkt_i = row["Code"], row["Name"], row.get("Market", "KOSPI")
            if pro_use_mkt and not is_market_bullish(mkt_i, market_indices):
                continue
            try:
                ohlcv_i = fdr.DataReader(code_i, start_d)
                if len(ohlcv_i) < 120:
                    continue
                df_p = add_technical_indicators(ohlcv_i, params)
                res_et = evaluate_entry_timing(df_p, sensitivity=entry_sensitivity)
                sc = calculate_stock_score(ohlcv_i)
                if not res_et or sc["total_score"] < pro_min_score:
                    continue
                _, bt_sum, _ = run_entry_timing_backtest(df_p, mkt_i, market_indices, use_market_filter=pro_use_mkt, sensitivity=entry_sensitivity, fee_rate=fee_rate)
                if "message" not in bt_sum and bt_sum["win_rate"] >= pro_min_win and bt_sum["profit_factor"] >= pro_min_pf:
                    found.append({"종목명": name_i, "시장": mkt_i, "코드": code_i, "타점": res_et["tags"], "점수": sc["total_score"], "승률(%)": bt_sum["win_rate"], "PF": bt_sum["profit_factor"], "현재가": int(ohlcv_i["Close"].iloc[-1]), "손절가": res_et["stop_loss"], "목표가": res_et["target_price"]})
            except Exception:
                pass
        st.session_state["unified_mode_label"] = f"최종 매수 후보 (비용 {fee_rate*100:.2f}%)"
        st.session_state["unified_results"] = pd.DataFrame(found).sort_values(by=["승률(%)", "PF"], ascending=[False, False]).reset_index(drop=True) if found else pd.DataFrame()

    else:
        candidates = base_df.sort_values(by="Amount", ascending=False).head(60) if "Amount" in base_df.columns else base_df.head(60)
        start_d = (datetime.now() - timedelta(days=260)).strftime("%Y-%m-%d")
        for _, row in candidates.iterrows():
            code_i, name_i, mkt_i = row["Code"], row["Name"], row.get("Market", "KOSPI")
            try:
                ohlcv_i = fdr.DataReader(code_i, start_d)
                if len(ohlcv_i) >= 65:
                    df_e = add_technical_indicators(ohlcv_i, params)
                    res_e = evaluate_entry_timing(df_e, sensitivity=entry_sensitivity)
                    if res_e and res_e["rr_ratio"] >= 1.0:
                        found.append({"종목명": name_i, "시장": mkt_i, "코드": code_i, "타점": res_e["tags"], "현재가": int(ohlcv_i["Close"].iloc[-1]), "손절가": res_e["stop_loss"], "목표가": res_e["target_price"], "손익비": res_e["rr_ratio"]})
            except Exception:
                pass
        st.session_state["unified_mode_label"] = scan_mode
        st.session_state["unified_results"] = pd.DataFrame(found).sort_values(by="손익비", ascending=False).reset_index(drop=True) if found else pd.DataFrame()

    st.session_state["current_page"] = "scanner"
    st.rerun()

# --- [1] 홈 ---
if st.session_state["current_page"] == "home":
    fav_list = saved_s.get("favorites", [])
    if fav_list:
        cols = st.columns(min(4, len(fav_list)))
        for i, f_name in enumerate(fav_list):
            if cols[i % len(cols)].button(f"⭐ {f_name}", key=f"fav_{f_name}", use_container_width=True):
                st.session_state.update({"selected_target": f_name, "current_page": "detail"})
                st.rerun()
    st.divider()
    top_df = df_krx[~df_krx["Name"].astype(str).str.contains("스팩|ETN|ETF|리츠", na=False)].sort_values(by="Amount", ascending=False).head(20).reset_index(drop=True)
    disp_top = pd.DataFrame({
        "순위": range(1, len(top_df) + 1),
        "종목명": top_df["Name"].astype(str),
        "코드": top_df["Code"].astype(str),
        "현재가": pd.to_numeric(top_df.get("Close", 0), errors="coerce").fillna(0).astype(int),
        "거래대금(억)": (pd.to_numeric(top_df.get("Amount", 0), errors="coerce").fillna(0) / 1e8).round(0).astype(int),
    })
    ev = st.dataframe(disp_top, use_container_width=True, hide_index=True, on_select="rerun", selection_mode="single-row", key="top20_tbl")
    if ev.selection.rows:
        st.session_state.update({"selected_target": disp_top.iloc[ev.selection.rows[0]]["종목명"], "current_page": "detail"})
        st.rerun()

# --- [2] 스캐너 결과 + 리딩 알림 전송 ---
elif st.session_state["current_page"] == "scanner":
    u_df = st.session_state["unified_results"]
    if u_df is None:
        st.info("사이드바에서 스캔을 실행하세요.")
    elif u_df.empty:
        st.info("조건에 맞는 종목이 없습니다.")
    else:
        st.subheader(f"📋 [{st.session_state['unified_mode_label']}] ({len(u_df)}개)")
        brief_lines = [f"📈 [{st.session_state['unified_mode_label']}] 오늘의 후보"]
        for _, r in u_df.head(5).iterrows():
            brief_lines.append(f"- {r['종목명']}({r['코드']}) 현재가 {int(r['현재가']):,}원 / 손절 {int(r['손절가']):,} / 목표 {int(r['목표가']):,}")
        brief_txt = "\n".join(brief_lines)
        if st.button("📣 텔레그램/디스코드로 리딩 브리핑 보내기", use_container_width=True):
            ok, msg = send_reading_alert(brief_txt)
            (st.success if ok else st.warning)(msg)
        ev = st.dataframe(u_df, use_container_width=True, hide_index=True, on_select="rerun", selection_mode="single-row", key="uni_tbl")
        if ev.selection.rows:
            st.session_state["selected_target"] = u_df.iloc[ev.selection.rows[0]]["종목명"]
            st.rerun()

# --- [3] 종목 상세 + 3상태 판정 + 보유 종목 가이드 ---
if st.session_state["current_page"] == "detail" or (
    st.session_state["current_page"] == "scanner" and st.session_state["unified_results"] is not None and not st.session_state["unified_results"].empty
):
    target = str(st.session_state["selected_target"]).strip()
    match = df_krx[df_krx["Code"].astype(str) == target] if target.isdigit() else df_krx[df_krx["Name"].astype(str).str.lower() == target.lower()]
    if match.empty:
        match = df_krx[df_krx["Name"].astype(str).str.lower().str.contains(target.lower(), na=False, regex=False)]
    if match.empty:
        st.error(f"'{target}' 종목을 찾을 수 없습니다.")
        st.stop()

    row_meta = match.iloc[0]
    code, name, market = row_meta["Code"], row_meta["Name"], row_meta["Market"]
    marcap = int(row_meta["Marcap"]) // 100000000 if ("Marcap" in match.columns and pd.notna(row_meta["Marcap"])) else 0
    start_kis_websocket(code)

    start_day = (datetime.now() - timedelta(days=365 * max(1, history_years))).strftime("%Y-%m-%d") if history_years else None
    ohlcv = fdr.DataReader(code) if not start_day else fdr.DataReader(code, start_day)
    if ohlcv is None or ohlcv.empty:
        st.warning("시세 데이터가 없습니다.")
        st.stop()

    df_daily_ind = add_technical_indicators(ohlcv, params)
    _, m = evaluate_rebound_signals(df_daily_ind)
    inv_df = fetch_kis_investor_df(code)
    p_info = fetch_kis_price_info(code) if (KIS_APP_KEY and KIS_APP_SECRET) else {}
    verdict = build_action_verdict(df_daily_ind, market, market_indices, sensitivity=entry_sensitivity, investor_df=inv_df, price_info=p_info)

    last_close = int(df_daily_ind["Close"].iloc[-1])
    prev_close = int(df_daily_ind["Close"].iloc[-2]) if len(df_daily_ind) >= 2 else last_close
    render_live_header(code, name, market, marcap, last_close, last_close - prev_close, ((last_close - prev_close) / prev_close * 100) if prev_close else 0.0)

    # 3상태 판정 카드
    card_msg = (
        f"🧭 **오늘의 판정: {verdict['verdict']}** | 점수 {verdict['score']}점 | 타점: {verdict['signal_name']} "
        f"| 손절 {verdict['stop_loss']:,}원 | 목표 {verdict['target_price']:,}원"
    )
    getattr(st, verdict["tone"])(card_msg)

    # 보유 종목 입력 및 가이드
    positions = saved_s.setdefault("positions", {})
    my_pos = positions.get(code, {"avg_price": 0, "qty": 0})
    with st.expander(f"💰 내 매수 정보 & 보유 가이드 ({name})", expanded=(my_pos.get("avg_price", 0) > 0)):
        c1, c2, c3 = st.columns([1.2, 1.0, 0.8])
        in_avg = c1.number_input("내 매수단가 (원)", min_value=0, step=100, value=int(my_pos.get("avg_price", 0)), key=f"avg_{code}")
        in_qty = c2.number_input("보유 수량 (주)", min_value=0, step=1, value=int(my_pos.get("qty", 0)), key=f"qty_{code}")
        c3.write("")
        if c3.button("저장", key=f"save_pos_{code}", use_container_width=True):
            if in_avg > 0 and in_qty > 0:
                positions[code] = {"avg_price": int(in_avg), "qty": int(in_qty)}
            else:
                positions.pop(code, None)
            saved_s["positions"] = positions
            save_user_settings(saved_s, uid)
            st.rerun()

        guide = build_position_guide(int(in_avg), int(in_qty), last_close, verdict["stop_loss"], verdict["target_price"], float(m.get("RSI", 50.0)))
        if guide:
            st.info(
                f"{guide['action']} · 현재 수익률 **{guide['pnl_pct']:+.2f}%** "
                f"| +5% 분할익절가 **{guide['partial_tp_price']:,}원** | 보호손절가 **{guide['effective_stop']:,}원**"
            )

    tab1, tab2, tab3, tab4 = st.tabs(["📉 차트", "🧪 100점 백테스트", "🎯 3대 타점 백테스트", "🔥 기준봉 백테스트"])
    with tab1:
        render_mts_lightweight_chart(df_daily_ind, market_name=market, index_dict=market_indices, inv_df=inv_df, sensitivity=entry_sensitivity)
    with tab2:
        trades, bt_sum = run_100pt_backtest(ohlcv, fee_rate=fee_rate, market_name=market, index_dict=market_indices)
        if "message" in bt_sum:
            st.info(bt_sum["message"])
        else:
            st.write(bt_sum)
            st.dataframe(pd.DataFrame(trades), use_container_width=True, hide_index=True)
    with tab3:
        trades, bt_sum, by_type = run_entry_timing_backtest(df_daily_ind, market, market_indices, sensitivity=entry_sensitivity, fee_rate=fee_rate)
        if "message" in bt_sum:
            st.info(bt_sum["message"])
        else:
            st.write(bt_sum)
            if not by_type.empty:
                st.dataframe(by_type, use_container_width=True, hide_index=True)
            st.dataframe(pd.DataFrame(trades), use_container_width=True, hide_index=True)
    with tab4:
        trades, bt_sum = run_base_candle_backtest(df_daily_ind, market, market_indices, sensitivity=entry_sensitivity, fee_rate=fee_rate)
        if "message" in bt_sum:
            st.info(bt_sum["message"])
        else:
            st.write(bt_sum)
            st.dataframe(pd.DataFrame(trades), use_container_width=True, hide_index=True)
