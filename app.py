import calendar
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

# 1. 페이지 기본 설정
# 사이드바는 auto 대신 collapsed로 고정한다. auto는 화면 폭 판정에 따라
# 초기 상태가 달라져 모바일 첫 접속에서 접힘이 불안정할 수 있다.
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
    "이평선(5·10·20·25·60)",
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
    "minute_period_label": "당일",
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


# --- [KIS 투자자별 매매동향: 외국인·기관·개인 수급] ---
# 근거: KIS Developers 국내주식 기본시세 '주식현재가 투자자' 조회.
#  GET /uapi/domestic-stock/v1/quotations/inquire-investor, tr_id=FHKST01010900
#  파라미터: FID_COND_MRKT_DIV_CODE(J), FID_INPUT_ISCD(종목코드)
#  응답 output[] 일별 행: stck_bsop_date(영업일), stck_clpr(종가),
#   prsn/frgn/orgn_ntby_qty(개인/외국인/기관 순매수 수량, 주),
#   prsn/frgn/orgn_ntby_tr_pbmn(개인/외국인/기관 순매수 거래대금, 천원 단위).
# 주의: 이 환경에는 KIS 키가 없어 실제 호출 테스트를 하지 못했다. 키를 넣은 뒤
# 첫 실행에서 응답 필드와 금액 단위가 위와 같은지 반드시 확인할 것.
@st.cache_data(ttl=300, show_spinner=False)
def fetch_kis_investor_df(code: str) -> pd.DataFrame:
    """최근 영업일들의 투자자별 순매수 원본. 키가 없거나 실패하면 빈 DataFrame."""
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
            "custtype": "P",
        }
        res = requests.get(url, headers=headers, params={"FID_COND_MRKT_DIV_CODE": "J", "FID_INPUT_ISCD": code}, timeout=5)
        if res.status_code == 200:
            output = res.json().get("output", [])
            if output:
                return pd.DataFrame(output)
    except Exception:
        pass
    return pd.DataFrame()


def normalize_investor_df(inv_df: pd.DataFrame) -> pd.DataFrame:
    """KIS 수급 원본을 날짜 오름차순의 숫자 표로 정리한다.

    반환 열: Date, Close, PersonalQty/ForeignQty/InstitutionQty(주),
    PersonalAmount/ForeignAmount/InstitutionAmount(원, 천원 필드 환산).
    없는 필드는 NaN으로 두고 가짜 수치를 만들지 않는다.
    """
    cols = ["Date", "Close", "PersonalQty", "ForeignQty", "InstitutionQty",
            "PersonalAmount", "ForeignAmount", "InstitutionAmount"]
    if inv_df is None or inv_df.empty or "stck_bsop_date" not in inv_df.columns:
        return pd.DataFrame(columns=cols)
    d = inv_df.copy()
    out = pd.DataFrame(index=d.index)
    out["Date"] = pd.to_datetime(d["stck_bsop_date"].astype(str), format="%Y%m%d", errors="coerce")
    out["Close"] = pd.to_numeric(d.get("stck_clpr"), errors="coerce")
    for src, dst in [("prsn_ntby_qty", "PersonalQty"), ("frgn_ntby_qty", "ForeignQty"),
                     ("orgn_ntby_qty", "InstitutionQty")]:
        out[dst] = pd.to_numeric(d.get(src), errors="coerce")
    for src, dst in [("prsn_ntby_tr_pbmn", "PersonalAmount"), ("frgn_ntby_tr_pbmn", "ForeignAmount"),
                     ("orgn_ntby_tr_pbmn", "InstitutionAmount")]:
        # KIS 순매수 거래대금 필드는 천원 단위라 원으로 환산한다.
        out[dst] = pd.to_numeric(d.get(src), errors="coerce") * 1000.0
    out = out.dropna(subset=["Date"]).drop_duplicates(subset="Date", keep="last")
    return out.sort_values("Date").reset_index(drop=True)[cols]


def summarize_investor_flow(inv_df: pd.DataFrame) -> dict:
    """최신일 값과 최근 5/20영업일 합계를 반환한다. 데이터가 없으면 available=False."""
    d = normalize_investor_df(inv_df)
    if d.empty:
        return {"available": False, "available_days": 0, "table": d}
    actors = [("개인", "PersonalQty", "PersonalAmount"),
              ("외국인", "ForeignQty", "ForeignAmount"),
              ("기관", "InstitutionQty", "InstitutionAmount")]
    latest = d.iloc[-1]
    result = {
        "available": True,
        "available_days": len(d),
        "latest_date": latest["Date"],
        "table": d,
        "latest": {},
        "sum5": {},
        "sum20": {},
    }
    for label, qty_col, amt_col in actors:
        result["latest"][label] = {
            "qty": None if pd.isna(latest[qty_col]) else int(latest[qty_col]),
            "amount": None if pd.isna(latest[amt_col]) else float(latest[amt_col]),
        }
        for key, n in [("sum5", 5), ("sum20", 20)]:
            sub = d.tail(n)
            result[key][label] = {
                "qty": None if sub[qty_col].isna().all() else int(sub[qty_col].sum(skipna=True)),
                "amount": None if sub[amt_col].isna().all() else float(sub[amt_col].sum(skipna=True)),
                "days": len(sub),
            }
    return result


def _fmt_signed_qty(v) -> str:
    return "데이터 없음" if v is None else f"{int(v):+,}주"


def _fmt_signed_eok(v) -> str:
    return "데이터 없음" if v is None else f"{float(v) / 1e8:+,.1f}억원"


def render_investor_flow_section(inv_df: pd.DataFrame):
    """상세 차트 아래에 항상 보이는 외국인·기관·개인 수급 표.

    차트 표시 항목의 '수급(외인·기관)' 선택 여부와 무관하게 렌더링한다.
    """
    st.markdown("#### 👥 외국인·기관·개인 수급 (순매수)")
    summary = summarize_investor_flow(inv_df)
    if not summary["available"]:
        if KIS_APP_KEY and KIS_APP_SECRET:
            st.warning("수급 데이터 없음: KIS 투자자별 매매동향 응답이 비어 있습니다. 휴장일·장 시작 전이거나 API 응답 필드가 예상과 다를 수 있습니다.")
        else:
            st.warning("수급 데이터 없음: KIS API 키가 설정되지 않아 외국인·기관·개인 순매수를 조회할 수 없습니다.")
        return
    latest_date = summary["latest_date"].strftime("%Y-%m-%d")
    st.caption(f"기준 영업일 {latest_date} · 조회 가능 {summary['available_days']}영업일 · 양수는 순매수, 음수는 순매도 · 금액은 KIS 천원 단위 필드를 원으로 환산")
    cols = st.columns(3)
    for col, label in zip(cols, ["외국인", "기관", "개인"]):
        item = summary["latest"][label]
        col.metric(f"{label} 최신일 순매수", _fmt_signed_qty(item["qty"]),
                   _fmt_signed_eok(item["amount"]) if item["amount"] is not None else None)
    sum_rows = []
    for label in ["외국인", "기관", "개인"]:
        sum_rows.append({
            "투자자": label,
            "최근 5영업일 수량(주)": summary["sum5"][label]["qty"],
            "최근 5영업일 금액(억원)": None if summary["sum5"][label]["amount"] is None else round(summary["sum5"][label]["amount"] / 1e8, 1),
            "최근 20영업일 수량(주)": summary["sum20"][label]["qty"],
            "최근 20영업일 금액(억원)": None if summary["sum20"][label]["amount"] is None else round(summary["sum20"][label]["amount"] / 1e8, 1),
        })
    sum_df = pd.DataFrame(sum_rows)
    st.dataframe(sum_df, use_container_width=True, hide_index=True, column_config=_mobile_table_config(sum_df))
    recent = summary["table"].tail(10).iloc[::-1].copy()
    recent_disp = pd.DataFrame({
        "영업일": recent["Date"].dt.strftime("%Y-%m-%d"),
        "종가": recent["Close"],
        "외국인(주)": recent["ForeignQty"],
        "기관(주)": recent["InstitutionQty"],
        "개인(주)": recent["PersonalQty"],
        "외국인(억원)": (recent["ForeignAmount"] / 1e8).round(1),
        "기관(억원)": (recent["InstitutionAmount"] / 1e8).round(1),
        "개인(억원)": (recent["PersonalAmount"] / 1e8).round(1),
    })
    with st.expander("최근 10영업일 수급 추이", expanded=False):
        st.dataframe(recent_disp, use_container_width=True, hide_index=True, column_config=_mobile_table_config(recent_disp))



# --- [KIS 분봉 조회: 단타 스캐너용] ---
# 근거: KIS Developers 국내주식 기본시세
#  - 주식당일분봉조회: GET /uapi/domestic-stock/v1/quotations/inquire-time-itemchartprice
#    tr_id=FHKST03010200, 1회 최대 30건(1분봉), 당일만 조회 가능.
#    파라미터: FID_COND_MRKT_DIV_CODE(J), FID_INPUT_ISCD, FID_INPUT_HOUR_1(HHMMSS),
#              FID_PW_DATA_INCU_YN(N), FID_ETC_CLS_CODE("")
#  - 주식일별분봉조회: GET /uapi/domestic-stock/v1/quotations/inquire-time-dailychartprice
#    tr_id=FHKST03010230, 1회 최대 120건, FID_INPUT_DATE_1(YYYYMMDD)로 과거일자 지정
#    (보관 한도 약 1년으로 알려져 있음). RVOL 동시간대 기준선 계산에 사용.
#  - 응답 output2 필드: stck_bsop_date, stck_cntg_hour, stck_oprc, stck_hgpr,
#    stck_lwpr, stck_prpr(종가), cntg_vol, acml_tr_pbmn(누적 거래대금)
# 주의: 이 환경에는 KIS 키가 없어 실제 호출 테스트를 하지 못했다. 키를 넣은 뒤
# 첫 실행에서 응답 필드/건수 제한이 위와 같은지 반드시 확인할 것.
def _parse_kis_minute_rows(rows) -> pd.DataFrame:
    recs = []
    for r in rows or []:
        try:
            ts = pd.to_datetime(str(r.get("stck_bsop_date", "")) + str(r.get("stck_cntg_hour", "")).zfill(6),
                                format="%Y%m%d%H%M%S", errors="coerce")
            if pd.isna(ts):
                continue
            recs.append({
                "Time": ts,
                "Open": float(r.get("stck_oprc") or 0),
                "High": float(r.get("stck_hgpr") or 0),
                "Low": float(r.get("stck_lwpr") or 0),
                "Close": float(r.get("stck_prpr") or 0),
                "Volume": float(r.get("cntg_vol") or 0),
                "AcmlAmount": float(r.get("acml_tr_pbmn") or 0),
            })
        except (TypeError, ValueError):
            continue
    if not recs:
        return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume", "AcmlAmount"])
    df = pd.DataFrame(recs).drop_duplicates(subset="Time").sort_values("Time").set_index("Time")
    return df[(df["Close"] > 0)]


def fetch_kis_minute_bars(code: str, target_date: str = None, end_time: str = "153000",
                          max_calls: int = 16) -> pd.DataFrame:
    """1분봉 조회. target_date(YYYYMMDD)가 오늘이거나 None이면 당일 API,
    과거 날짜면 일별분봉 API를 쓴다. end_time까지의 봉만 반환한다."""
    token = get_kis_access_token()
    if not token:
        return pd.DataFrame()
    today_str = datetime.now().strftime("%Y%m%d")
    is_today = (target_date is None) or (str(target_date) == today_str)
    if is_today:
        url = f"{KIS_BASE_URL}/uapi/domestic-stock/v1/quotations/inquire-time-itemchartprice"
        tr_id = "FHKST03010200"
    else:
        url = f"{KIS_BASE_URL}/uapi/domestic-stock/v1/quotations/inquire-time-dailychartprice"
        tr_id = "FHKST03010230"
    headers = {
        "content-type": "application/json; charset=utf-8",
        "authorization": f"Bearer {token}",
        "appkey": KIS_APP_KEY,
        "appsecret": KIS_APP_SECRET,
        "tr_id": tr_id,
        "custtype": "P",
    }
    frames = []
    cursor = str(end_time).zfill(6)
    for _ in range(max_calls):
        if is_today:
            params = {
                "FID_COND_MRKT_DIV_CODE": "J",
                "FID_INPUT_ISCD": code,
                "FID_INPUT_HOUR_1": cursor,
                "FID_PW_DATA_INCU_YN": "N",
                "FID_ETC_CLS_CODE": "",
            }
        else:
            params = {
                "FID_COND_MRKT_DIV_CODE": "J",
                "FID_INPUT_ISCD": code,
                "FID_INPUT_DATE_1": str(target_date),
                "FID_INPUT_HOUR_1": cursor,
                "FID_PW_DATA_INCU_YN": "Y",
            }
        try:
            res = requests.get(url, headers=headers, params=params, timeout=5)
            if res.status_code != 200:
                break
            rows = res.json().get("output2", []) or []
        except Exception:
            break
        if not rows:
            break
        frames.append(_parse_kis_minute_rows(rows))
        oldest = min(str(r.get("stck_cntg_hour", "153000")).zfill(6) for r in rows)
        if oldest <= "090000":
            break
        # 다음 호출은 가장 이른 봉의 1분 전부터 거슬러 조회
        t = datetime.strptime(oldest, "%H%M%S") - timedelta(minutes=1)
        cursor = t.strftime("%H%M%S")
        time.sleep(0.05)  # 호출 간격(레이트리밋 완화용, 공식 한도는 계정별 확인 필요)
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames)
    df = df[~df.index.duplicated(keep="last")].sort_index()
    if not is_today:
        df = df[df.index.strftime("%Y%m%d") == str(target_date)]
    end_ts = pd.to_datetime((str(target_date) if target_date else today_str) + str(end_time).zfill(6),
                            format="%Y%m%d%H%M%S", errors="coerce")
    if pd.notna(end_ts):
        df = df[df.index <= end_ts]
    return df


@st.cache_data(ttl=60, show_spinner=False)
def fetch_kis_minute_bars_cached(code: str, target_date: str, end_time: str,
                                 max_calls: int = 16) -> pd.DataFrame:
    return fetch_kis_minute_bars(code, target_date=target_date, end_time=end_time,
                                 max_calls=max_calls)


def calc_investor_avg_prices(inv_df: pd.DataFrame) -> dict:
    """최근 5/20영업일 순매수와 순매수일 종가 가중 평균단가(추정)."""
    periods = [("1주(5일)", 5), ("1개월(20일)", 20)]
    d = normalize_investor_df(inv_df)
    if d.empty:
        return {
            "rows": [
                {"기간": lbl, "개인 순매수(주)": None, "외인 순매수(주)": None,
                 "외인 추정 평균단가": None, "기관 순매수(주)": None,
                 "기관 추정 평균단가": None, "반영일수": 0}
                for lbl, _ in periods
            ],
            "available_days": 0,
        }

    def _avg_buy(sub: pd.DataFrame, col: str):
        buy_sub = sub[(sub[col] > 0) & (sub["Close"] > 0)]
        qty_sum = float(buy_sub[col].sum())
        if qty_sum <= 0:
            return None
        return round_to_krx_tick(float((buy_sub["Close"] * buy_sub[col]).sum()) / qty_sum)

    rows = []
    for lbl, n_days in periods:
        sub = d.tail(n_days)
        rows.append({
            "기간": lbl,
            "개인 순매수(주)": int(sub["PersonalQty"].sum(skipna=True)),
            "외인 순매수(주)": int(sub["ForeignQty"].sum(skipna=True)),
            "외인 추정 평균단가": _avg_buy(sub, "ForeignQty"),
            "기관 순매수(주)": int(sub["InstitutionQty"].sum(skipna=True)),
            "기관 추정 평균단가": _avg_buy(sub, "InstitutionQty"),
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
# 주의: 배경만 흰색으로 바꾸면 Streamlit 다크 테마의 연한 글자색이 남아
# 사이드바/버튼 글자가 보이지 않으므로, 배경과 글자색을 항상 한 쌍으로 고정한다.
st.markdown(
    """
<style>
    :root { color-scheme: light; }
    html, body, .stApp, [data-testid="stAppViewContainer"] {
        background-color: #ffffff !important;
        color: #17202b !important;
    }
    /* overflow를 visible로 강제하면 접힌 사이드바가 본문 위로 비쳐 보일 수 있어 기본값을 둔다 */

    /* Streamlit 고정 헤더 아래로 제목이 들어가지 않게 본문 상단 여백 확보 */
    [data-testid="stHeader"] {
        background-color: rgba(255, 255, 255, 0.96) !important;
        color: #17202b !important;
    }
    .block-container {
        padding-top: 4.75rem !important;
        padding-bottom: 7rem !important; /* 하단 고정 버튼/배지가 마지막 카드를 가리지 않게 스크롤 여유 확보 */
        scroll-padding-bottom: 7rem;
    }
    .block-container h1 {
        color: #111827 !important;
        line-height: 1.25 !important;
        margin-top: 0 !important;
        padding-top: 0.15rem !important;
        overflow: visible !important;
    }

    /* 본문 일반 텍스트 */
    .stApp p, .stApp li, .stApp label, .stApp span,
    [data-testid="stMarkdownContainer"], [data-testid="stMarkdownContainer"] p,
    [data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p,
    [data-testid="stWidgetLabel"], [data-testid="stWidgetLabel"] p {
        color: #26313f !important;
    }
    .stApp h1, .stApp h2, .stApp h3, .stApp h4, .stApp h5, .stApp h6,
    .stApp strong, .stApp b { color: #111827 !important; }
    [data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p { color: #526173 !important; }
    .stApp a { color: #175cd3 !important; text-decoration-color: #84adff !important; }
    .stApp code, .stApp pre { background-color: #eef2f7 !important; color: #17202b !important; }

    /* 경고/정보 상자: 다크 테마 배경이 남으면 진한 글자와 겹쳐 읽을 수 없으므로
       종류별로 연한 배경 + 진한 글자를 한 쌍으로 고정한다 */
    [data-testid="stAlert"] {
        background-color: #f1f5f9 !important;
        color: #17202b !important;
        border: 1px solid #cbd5e1 !important;
    }
    [data-testid="stAlert"] p, [data-testid="stAlert"] span,
    [data-testid="stAlert"] li, [data-testid="stAlert"] strong,
    [data-testid="stAlert"] [data-testid="stMarkdownContainer"] p {
        color: #17202b !important;
    }
    [data-testid="stAlert"]:has([data-testid="stAlertContentInfo"]) {
        background-color: #eff6ff !important; border-color: #93c5fd !important;
    }
    [data-testid="stAlert"]:has([data-testid="stAlertContentWarning"]) {
        background-color: #fffbeb !important; border-color: #f59e0b !important;
    }
    [data-testid="stAlert"]:has([data-testid="stAlertContentError"]) {
        background-color: #fef2f2 !important; border-color: #f87171 !important;
    }
    [data-testid="stAlert"]:has([data-testid="stAlertContentSuccess"]) {
        background-color: #f0fdf4 !important; border-color: #4ade80 !important;
    }

    /* 사이드바: 배경과 모든 라벨/선택지 글자색을 함께 고정 */
    [data-testid="stSidebar"], [data-testid="stSidebar"] > div:first-child,
    [data-testid="stSidebarContent"], [data-testid="stSidebarUserContent"] {
        background-color: #f4f7fb !important;
        color: #17202b !important;
    }
    [data-testid="stSidebar"] p, [data-testid="stSidebar"] li,
    [data-testid="stSidebar"] label, [data-testid="stSidebar"] span,
    [data-testid="stSidebar"] h1, [data-testid="stSidebar"] h2,
    [data-testid="stSidebar"] h3, [data-testid="stSidebar"] h4,
    [data-testid="stSidebar"] [data-testid="stWidgetLabel"] p,
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {
        color: #26313f !important;
    }
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"] p { color: #526173 !important; }
    [data-testid="stSidebar"] div[role="radiogroup"] label,
    [data-testid="stSidebar"] div[role="radiogroup"] label p,
    [data-testid="stSidebar"] div[role="checkbox"] label,
    [data-testid="stSidebar"] div[role="checkbox"] label p {
        color: #17202b !important;
        opacity: 1 !important;
    }
    [data-testid="stSidebarCollapsedControl"], [data-testid="stSidebarCollapseButton"] {
        background-color: #ffffff !important;
        color: #17202b !important;
        border: 1px solid #cbd5e1 !important;
        border-radius: 999px !important;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.16) !important;
    }
    [data-testid="stSidebarCollapsedControl"] svg, [data-testid="stSidebarCollapseButton"] svg {
        fill: #17202b !important; color: #17202b !important;
    }

    /* 버튼: secondary는 흰 배경+진한 글자, primary는 빨간 배경+흰 글자로 고정 */
    .stButton > button, [data-testid="stBaseButton-secondary"],
    [data-testid="stFormSubmitButton"] button, [data-testid="stDownloadButton"] button {
        background-color: #ffffff !important;
        color: #17202b !important;
        border: 1px solid #b8c4d4 !important;
        box-shadow: none !important;
        opacity: 1 !important;
    }
    .stButton > button p, .stButton > button span,
    [data-testid="stBaseButton-secondary"] p, [data-testid="stBaseButton-secondary"] span {
        color: #17202b !important;
    }
    .stButton > button:hover, [data-testid="stBaseButton-secondary"]:hover {
        background-color: #eef4fb !important;
        color: #0f172a !important;
        border-color: #7c93ad !important;
    }
    [data-testid="stBaseButton-primary"], .stButton > button[kind="primary"] {
        background-color: #d92d20 !important;
        color: #ffffff !important;
        border: 1px solid #b42318 !important;
    }
    [data-testid="stBaseButton-primary"] p, [data-testid="stBaseButton-primary"] span,
    .stButton > button[kind="primary"] p, .stButton > button[kind="primary"] span {
        color: #ffffff !important;
    }
    [data-testid="stBaseButton-primary"]:hover, .stButton > button[kind="primary"]:hover {
        background-color: #b42318 !important; color: #ffffff !important;
    }
    .stButton > button:disabled, .stButton > button:disabled p {
        background-color: #e5e9f0 !important; color: #64748b !important;
    }

    /* 입력칸/선택칸/펼침 메뉴도 라이트 배경과 진한 글자를 한 쌍으로 고정 */
    [data-testid="stTextInput"] input, [data-testid="stNumberInput"] input,
    [data-testid="stTextArea"] textarea,
    [data-testid="stSelectbox"] div[data-baseweb="select"] > div,
    [data-testid="stMultiSelect"] div[data-baseweb="select"] > div {
        background-color: #ffffff !important;
        color: #17202b !important;
        border-color: #b8c4d4 !important;
        -webkit-text-fill-color: #17202b !important;
    }
    [data-testid="stTextInput"] input::placeholder, [data-testid="stTextArea"] textarea::placeholder {
        color: #718096 !important; -webkit-text-fill-color: #718096 !important; opacity: 1 !important;
    }
    div[data-baseweb="popover"], div[data-baseweb="menu"], ul[role="listbox"] {
        background-color: #ffffff !important; color: #17202b !important;
    }
    div[data-baseweb="popover"] li, ul[role="listbox"] li { color: #17202b !important; }
    [data-testid="stExpander"] details, [data-testid="stExpander"] summary {
        background-color: #ffffff !important; color: #17202b !important; border-color: #d7e0eb !important;
    }
    [data-testid="stExpander"] summary p, [data-testid="stExpander"] summary span { color: #17202b !important; }
    [data-testid="stTabs"] button, [data-testid="stTabs"] button p { color: #334155 !important; }
    [data-testid="stTabs"] button[aria-selected="true"], [data-testid="stTabs"] button[aria-selected="true"] p {
        color: #b42318 !important;
    }
    [data-testid="stSlider"] [data-testid="stTickBar"] div,
    [data-testid="stSlider"] [data-testid="stThumbValue"] { color: #334155 !important; }

    .mts-sticky-stock-header {
        position: sticky; top: 4.25rem; z-index: 990;
        background-color: #ffffff; box-shadow: 0 2px 8px rgba(15, 23, 42, 0.08);
    }
    div[data-testid="stMetric"] {
        background-color: #f8fafc; border: 1px solid #e5e9f0;
        padding: 10px 12px; border-radius: 10px;
    }
    div[data-testid="stMetricLabel"], div[data-testid="stMetricLabel"] p {
        color: #526173 !important;
        font-size: 13px !important; white-space: normal !important;
        line-height: 1.25 !important; overflow: visible !important; text-overflow: unset !important;
    }
    div[data-testid="stMetricValue"], div[data-testid="stMetricValue"] > div {
        color: #111827 !important;
        font-size: 19px !important; font-weight: 700 !important;
        white-space: normal !important; overflow: visible !important; text-overflow: unset !important;
    }

    /* 표는 컨테이너 폭 안에 두고, 내부 가로 스크롤 영역이 화면 밖으로 밀리지 않게 함 */
    [data-testid="stDataFrame"], [data-testid="stDataFrame"] > div {
        max-width: 100% !important;
        color: #17202b !important;
    }

    @media (max-width: 768px) {
        .block-container {
            padding-top: 4.5rem !important;
            padding-left: 0.65rem !important;
            padding-right: 0.65rem !important;
            padding-bottom: 9rem !important; /* 하단 Streamlit 배지가 표 마지막 행을 가리지 않게 */
        }
        .mts-sticky-stock-header { top: 4rem; }
        h1 { font-size: 1.35rem !important; }
        h2 { font-size: 1.15rem !important; }
        h3 { font-size: 1.02rem !important; }
        .stButton > button {
            min-height: 2.65rem !important;
            padding-left: 0.35rem !important;
            padding-right: 0.35rem !important;
            white-space: normal !important;
            line-height: 1.2 !important;
        }
        .stButton > button p { font-size: 0.86rem !important; line-height: 1.2 !important; }
        /* 펼친 상태에서만 너비를 지정한다. 접힌 상태에 min-width가 걸리면
           Streamlit의 음수 margin과 어긋나 왼쪽에 회색 띠 잔상이 남고 본문이 밀린다 */
        [data-testid="stSidebar"][aria-expanded="true"] {
            width: min(86vw, 340px) !important;
            min-width: min(86vw, 340px) !important;
            max-width: 340px !important;
        }
        [data-testid="stSidebar"][aria-expanded="false"] {
            min-width: 0 !important;
            box-shadow: none !important;
        }
        div[data-testid="stMetric"] { padding: 6px 8px !important; }
        div[data-testid="stMetricLabel"] p { font-size: 11px !important; }
        div[data-testid="stMetricValue"] { font-size: 15px !important; }
        [data-testid="stDataFrame"] { font-size: 12px !important; }
    }
</style>
""",
    unsafe_allow_html=True,
)


def _mobile_table_config(df):
    """모바일 표 열 너비만 조정한다. 값/행 선택 로직은 바꾸지 않는다."""
    config = {}
    for col in df.columns:
        name = str(col)
        # 셀 텍스트가 잘리지 않도록 넉넉히 잡는다. 열이 많은 표는
        # 가로 스크롤이 남는 대신 각 셀은 온전히 보이게 하는 쪽을 택했다.
        if name in ("신호 근거", "매도 규칙", "조건 근거", "쌍바닥 근거", "시장 국면 경고"):
            width = 190
        elif name in ("종목명",):
            width = 150
        elif name in ("차트 모양", "돌파 종류", "투자자", "영업일"):
            width = 130
        elif name in ("코드",):
            width = 78
        elif name in ("시장",):
            width = 86
        elif name in ("순위", "일치 수"):
            width = 54
        elif name in ("손익비",):
            width = 66
        elif "등락률" in name or "수익률" in name or "(%)" in name:
            width = 86
        elif "거래대금" in name or "현재가" in name or "손절" in name or "목표" in name:
            width = 98
        elif len(name) >= 9:
            width = 124
        else:
            width = 94
        config[col] = st.column_config.Column(width=width)
    return config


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
if "unified_notice" not in st.session_state:
    st.session_state["unified_notice"] = ""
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
                idx_df["MA60"] = idx_df["Close"].rolling(60).mean()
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



def get_market_regime(market_name: str, index_dict: dict):
    """(국면, 지수60일수익률) 반환. 상승=종가>20일선&20일선상승,
    하락=종가<60일선&60일선하락, 그 외 횡보. 데이터 없으면 (횡보, None)."""
    m_key = "KOSDAQ" if "KOSDAQ" in str(market_name).upper() else "KOSPI"
    idx_df = index_dict.get(m_key) if index_dict else None
    if idx_df is None or idx_df.empty or len(idx_df) < 65:
        return "횡보", None
    try:
        d = idx_df.copy()
        if "MA60" not in d.columns:
            d["MA60"] = d["Close"].rolling(60).mean()
        curr, prev5 = d.iloc[-1], d.iloc[-6]
        close, ma20, ma60 = float(curr["Close"]), float(curr["MA20"]), float(curr["MA60"])
        ret60 = close / float(d["Close"].iloc[-61]) - 1 if len(d) >= 61 else None
        if close > ma20 and ma20 > float(prev5["MA20"]):
            return "상승", ret60
        if close < ma60 and ma60 < float(prev5["MA60"]):
            return "하락", ret60
        return "횡보", ret60
    except Exception:
        return "횡보", None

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
    df["MA25"] = close.rolling(25).mean()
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



# --- 3단계 국면 스캐너 (제미나이 제안 반영, 가격 부분만 탐색적 검증) ---
# 검증 요약(2019~2026, 비용0.35%): 국면스위칭 825거래 승률40.1% 평균+0.161R
# PF1.25, 비용0.5%에서도 +0.141R. 단 구간 4개 중 2개만 양수, 포트폴리오
# CAGR+1.26%/MDD-38.4%, 생존편향·다중검정이라 실전 근거로 단정 불가.
# 펀더멘털(2단계)은 시점별 데이터가 없어 백테스트 제외, 앱에서는 현재
# 스냅샷 참고 표시만 하고 신호를 막지 않는다(데이터 없으면 '데이터 없음').
GEMINI_SELL_RULE = "손절 도달 시 전량 / +2R에서 절반 / 나머지 고점-3ATR 트레일링 또는 20일선 종가 이탈 / 최대 120거래일"

def evaluate_gemini_signal(df: pd.DataFrame, regime: str = "횡보", index_ret60=None,
                           account_value: float = 10_000_000, risk_pct: float = 1.0,
                           marcap_eok: float = 0, min_marcap_eok: float = 1000,
                           fundamental: dict = None) -> dict | None:
    """종가 확정 기준 3단계 국면 신호. 하락장이면 None(신규진입 중단)."""
    if df is None or len(df) < 210 or regime == "하락":
        return None
    close_s, vol_s = df["Close"].astype(float), df["Volume"].astype(float)
    curr, prev = df.iloc[-1], df.iloc[-2]
    close, prev_close = float(curr["Close"]), float(prev["Close"])
    ma20, ma60 = float(curr["MA20"]), float(curr["MA60"])
    prev_ma20 = float(prev["MA20"])
    atr = float(curr["ATR"]) if pd.notna(curr["ATR"]) else close * 0.025
    amt20 = float((close_s * vol_s).tail(20).mean())
    # 1단계 유니버스/유동성 (시총은 현재값이라 편향 있음, 모르면 막지 않음)
    stage1 = amt20 >= 1e10 and close >= 1000
    marcap_txt = "데이터 없음"
    if marcap_eok and marcap_eok > 0:
        marcap_txt = f"{marcap_eok:,.0f}억원"
        stage1 = stage1 and marcap_eok >= min_marcap_eok
    if not stage1:
        return None
    # 2단계 펀더멘털: 현재 스냅샷 참고용, 신호를 막지 않음(미검증)
    fundamental = fundamental or {}
    per = float(fundamental.get("per", 0) or 0)
    pbr = float(fundamental.get("pbr", 0) or 0)
    if per > 0 or pbr > 0:
        stage2 = "통과(참고)" if (0 < per <= 25 and 0 < pbr <= 2) else "미통과(참고)"
        fund_txt = f"PER {per:.1f} / PBR {pbr:.2f}"
    else:
        stage2, fund_txt = "데이터 없음", "PER/PBR 데이터 없음"
    # 3단계 기술적: 국면별 신호
    bb_mid = close_s.rolling(20).mean()
    bb_std = close_s.rolling(20).std()
    bb_upper = float(bb_mid.iloc[-1] + 2 * bb_std.iloc[-1])
    bw = (4 * bb_std) / bb_mid.replace(0, np.nan)
    squeeze_prev = bool(bw.iloc[-2] <= bw.shift(1).rolling(120).quantile(0.20).iloc[-1]) if len(bw.dropna()) >= 120 else False
    vol_ratio = float(curr["Volume"]) / float(vol_s.iloc[-21:-1].mean()) if float(vol_s.iloc[-21:-1].mean()) > 0 else 0.0
    ret60 = close / float(close_s.iloc[-61]) - 1 if len(close_s) >= 61 else 0.0
    daily_ret = close_s.pct_change()
    sharpe60 = float(daily_ret.tail(60).mean() / daily_ret.tail(60).std() * np.sqrt(252)) if float(daily_ret.tail(60).std() or 0) > 0 else 0.0
    chg = close / prev_close - 1 if prev_close > 0 else 0.0
    reasons = []
    if regime == "상승":
        if not (close > ma60 and ma20 > ma60 and squeeze_prev and close > bb_upper
                and vol_ratio >= 1.7 and chg <= 0.15
                and (index_ret60 is None or ret60 > index_ret60)):
            return None
        reasons = ["상승장", "스퀴즈 후 볼린저 상단 돌파", f"거래량 {vol_ratio:.1f}배",
                   f"상대강도60 {ret60*100:+.1f}%"]
    else:  # 횡보
        if not (prev_close <= prev_ma20 and close > ma20 and close > ma60
                and ma20 > ma60 and sharpe60 >= 1.0):
            return None
        reasons = ["횡보장", "20일선 상향돌파", f"샤프60 {sharpe60:.2f}", "60일선 위"]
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
    qty = max(0, min(int((account_value * risk_pct / 100.0) // risk_per_share),
                     int((account_value * 0.20) // entry_limit)))
    return {
        "regime": regime, "reasons": ", ".join(reasons),
        "stage1": f"통과(거래대금 {amt20/1e8:,.0f}억원, 시총 {marcap_txt})",
        "stage2": f"{stage2} · {fund_txt} · 신호 차단 안 함",
        "stage3": "통과",
        "entry_limit": entry_limit, "cancel_price": cancel_price,
        "stop_loss": stop_loss, "risk_pct": round(-risk_frac * 100, 1),
        "target_price": target_price, "rr_ratio": 2.0,
        "qty": qty, "position_value": qty * entry_limit,
        "qty_formula": f"수량=min(계좌×{risk_pct:g}%÷(진입가-손절가), 계좌×20%÷진입가)",
        "sell_rule": GEMINI_SELL_RULE, "sharpe60": round(sharpe60, 2),
    }


# --- 단타 스캐너 (제미나이안: RVOL+VWAP+ORB/볼린저 돌파, 검증 안 됨) ---
# 경고: 분봉 백테스트를 하지 않았다. 단타는 수수료·세금·슬리피지·호가 공백의
# 영향이 커서 일봉 전략보다 비용에 훨씬 민감하다. 승률/수익 주장은 근거가 없다.
DAYTRADE_SELL_RULE = ("손절 도달 시 전량 / +1.5R에서 절반 매도 / 나머지는 VWAP 종가 이탈 시 매도 / "
                      "돌파 후 30분 내 +0.5R 못 가면 청산 / 15:15까지 전량 청산(익일 보유 금지)")
DAYTRADE_WARNING = ("⚠️ 단타 스캐너는 검증 안 됨: 분봉 백테스트를 하지 않았고, 단타는 비용·슬리피지 "
                    "영향이 큽니다. 신호는 관찰·기록용으로만 보세요.")


def calc_vwap(minute_df: pd.DataFrame) -> float:
    """당일 VWAP = Σ(전형가격×거래량)/Σ거래량. 거래량이 0이면 NaN."""
    if minute_df is None or minute_df.empty:
        return float("nan")
    vol = minute_df["Volume"].astype(float)
    if vol.sum() <= 0:
        return float("nan")
    typical = (minute_df["High"].astype(float) + minute_df["Low"].astype(float)
               + minute_df["Close"].astype(float)) / 3.0
    return float((typical * vol).sum() / vol.sum())


def calc_rvol(today_cum_volume: float, baseline_cum_volumes) -> float:
    """RVOL = 오늘 동시간대 누적거래량 / 과거 동시간대 누적거래량 평균."""
    base = [float(v) for v in (baseline_cum_volumes or []) if v and float(v) > 0]
    if not base or today_cum_volume <= 0:
        return float("nan")
    return float(today_cum_volume) / (sum(base) / len(base))


def resample_5min(minute_df: pd.DataFrame) -> pd.DataFrame:
    if minute_df is None or minute_df.empty:
        return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])
    return minute_df.resample("5min").agg(
        {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}
    ).dropna(subset=["Open", "Close"])


def _daytrade_plan(current: float, breakout_bar_open: float, account_value: float,
                   risk_pct: float, market_bullish: bool) -> dict | None:
    """진입 상한/손절/목표/수량 계산. 손절은 진입가-3%와 돌파봉 시가 중
    높은 가격(더 타이트한 쪽), 단 손절폭이 0.7% 미만이면 노이즈로 보고 취소."""
    entry_limit = round_to_krx_tick(current * 1.003)  # 현재가 +0.3%까지만 추격
    stop_raw = max(entry_limit * 0.97, float(breakout_bar_open or 0))
    stop_loss = round_to_krx_tick(stop_raw)
    risk_per_share = entry_limit - stop_loss
    if risk_per_share <= 0 or risk_per_share / entry_limit < 0.007:
        return None
    if risk_per_share / entry_limit > 0.035:
        return None
    target_price = round_to_krx_tick(entry_limit + 1.5 * risk_per_share)
    eff_risk_pct = risk_pct if market_bullish else risk_pct * 0.5
    qty = max(0, min(int((account_value * eff_risk_pct / 100.0) // risk_per_share),
                     int((account_value * 0.10) // entry_limit)))  # 종목당 비중 상한 10%
    return {
        "entry_limit": entry_limit,
        "stop_loss": stop_loss,
        "stop_pct": round(-risk_per_share / entry_limit * 100, 2),
        "target_price": target_price,
        "rr_ratio": 1.5,
        "qty": qty,
        "position_value": qty * entry_limit,
        "qty_formula": (f"수량=min(계좌×{eff_risk_pct:g}%÷(진입가-손절가), 계좌×10%÷진입가)"
                        + ("" if market_bullish else " · 지수 20일선 아래라 리스크 절반")),
        "sell_rule": DAYTRADE_SELL_RULE,
    }


def evaluate_daytrade_signal(minute_df: pd.DataFrame, baseline_cum_volumes=None,
                             amount_rank: int = None, min_amount_eok: float = 300,
                             min_rvol: float = 3.0, chg_min: float = 3.0, chg_max: float = 12.0,
                             market_bullish: bool = True, account_value: float = 10_000_000,
                             risk_pct: float = 0.5, breakout_lookback_bars: int = 3) -> dict | None:
    """1분봉 DataFrame(당일, 인덱스=시각)으로 단타 신호를 평가한다.

    조건(제미나이안): 거래대금 300억 이상 또는 상위 30위, RVOL>=3,
    현재가>VWAP, 시가 대비 +3~+12%, 5분봉 ORB(장초반 30분 고가) 또는
    볼린저(20,2) 상단 돌파가 최근 3개 5분봉(15분) 안에 발생.
    baseline_cum_volumes: 과거 N일 동시간대 누적거래량 리스트(RVOL 분모).
    """
    if minute_df is None or len(minute_df) < 35:
        return None
    df = minute_df.sort_index()
    day_open = float(df["Open"].iloc[0])
    current = float(df["Close"].iloc[-1])
    if day_open <= 0 or current <= 0:
        return None
    chg_from_open = (current / day_open - 1) * 100
    if not (chg_min <= chg_from_open <= chg_max):
        return None
    # 거래대금: KIS 누적 거래대금이 있으면 그 값, 없으면 종가×거래량 합산 근사
    if "AcmlAmount" in df.columns and float(df["AcmlAmount"].iloc[-1]) > 0:
        amount = float(df["AcmlAmount"].iloc[-1])
        amount_src = "KIS 누적 거래대금"
    else:
        amount = float((df["Close"].astype(float) * df["Volume"].astype(float)).sum())
        amount_src = "종가×거래량 합산(근사)"
    amount_eok = amount / 1e8
    if not (amount_eok >= min_amount_eok or (amount_rank is not None and amount_rank <= 30)):
        return None
    rvol = calc_rvol(float(df["Volume"].astype(float).sum()), baseline_cum_volumes)
    if pd.isna(rvol) or rvol < min_rvol:
        return None
    vwap = calc_vwap(df)
    if pd.isna(vwap) or current <= vwap:
        return None
    bars5 = resample_5min(df)
    if len(bars5) < 7:  # ORB 30분(6봉) + 돌파 봉 최소 1개
        return None
    orb_high = float(bars5["High"].iloc[:6].max())
    bb_mid = bars5["Close"].rolling(20).mean()
    bb_upper = bb_mid + 2 * bars5["Close"].rolling(20).std()
    breakout = None
    start_i = max(6, len(bars5) - breakout_lookback_bars)
    for i in range(start_i, len(bars5)):
        prev_close = float(bars5["Close"].iloc[i - 1])
        bar_close = float(bars5["Close"].iloc[i])
        kinds = []
        if prev_close <= orb_high < bar_close:
            kinds.append("ORB 돌파")
        if pd.notna(bb_upper.iloc[i]) and prev_close <= float(bb_upper.iloc[i]) < bar_close:
            kinds.append("볼린저 상단 돌파")
        if kinds:
            breakout = (kinds, bars5.index[i], float(bars5["Open"].iloc[i]))
    if breakout is None or current <= orb_high and "ORB 돌파" in breakout[0]:
        # 돌파 후 이미 ORB 고가 아래로 되밀렸으면 무효
        if breakout is None:
            return None
        if "볼린저 상단 돌파" not in breakout[0]:
            return None
    kinds, breakout_time, breakout_open = breakout
    plan = _daytrade_plan(current, breakout_open, account_value, risk_pct, market_bullish)
    if plan is None:
        return None
    regime_warning = "" if market_bullish else "지수 20일선 아래: 알림 주의, 권장 수량 절반으로 축소"
    return {
        "current": int(current), "day_open": int(day_open),
        "chg_from_open_pct": round(chg_from_open, 2),
        "amount_eok": round(amount_eok, 0), "amount_rank": amount_rank,
        "amount_src": amount_src,
        "rvol": round(rvol, 2), "rvol_src": f"과거 {len([v for v in (baseline_cum_volumes or []) if v])}일 동시간대 평균 대비",
        "vwap": int(round(vwap)), "vwap_diff_pct": round((current / vwap - 1) * 100, 2),
        "breakout_kind": "+".join(kinds),
        "breakout_time": breakout_time.strftime("%H:%M"),
        "orb_high": int(round(orb_high)),
        "data_quality": "KIS 1분봉",
        "regime_warning": regime_warning,
        **plan,
    }


def _session_volume_fraction(now: datetime) -> float:
    """장중 누적 거래량 비중의 거친 근사(09:00~15:30). RVOL 근사용."""
    pts = [(9 * 60, 0.0), (9 * 60 + 30, 0.25), (10 * 60 + 30, 0.40),
           (12 * 60, 0.55), (14 * 60, 0.70), (15 * 60 + 30, 1.0)]
    t = now.hour * 60 + now.minute
    if t <= pts[0][0]:
        return 0.01
    for (t0, f0), (t1, f1) in zip(pts, pts[1:]):
        if t <= t1:
            return f0 + (f1 - f0) * (t - t0) / max(1, t1 - t0)
    return 1.0


def evaluate_daytrade_approx(current: float, day_open: float, day_high: float,
                             amount: float, volume: float, avg_daily_volume: float,
                             amount_rank: int = None, min_amount_eok: float = 300,
                             min_rvol: float = 3.0, chg_min: float = 3.0, chg_max: float = 12.0,
                             market_bullish: bool = True, account_value: float = 10_000_000,
                             risk_pct: float = 0.5, now: datetime = None) -> dict | None:
    """분봉 미연동 시 근사 평가. VWAP=거래대금/거래량, RVOL은 시간대 비중
    근사로 나눈 값, 돌파는 '당일 고점 근접'으로 대체한다. 정확하지 않다."""
    now = now or datetime.now()
    if not (current > 0 and day_open > 0 and volume > 0 and avg_daily_volume > 0):
        return None
    chg_from_open = (current / day_open - 1) * 100
    if not (chg_min <= chg_from_open <= chg_max):
        return None
    amount_eok = amount / 1e8
    if not (amount_eok >= min_amount_eok or (amount_rank is not None and amount_rank <= 30)):
        return None
    frac = _session_volume_fraction(now)
    rvol = volume / (avg_daily_volume * frac) if frac > 0 else float("nan")
    if pd.isna(rvol) or rvol < min_rvol:
        return None
    vwap = amount / volume if volume > 0 else float("nan")
    if pd.isna(vwap) or current <= vwap:
        return None
    if day_high <= 0 or current < day_high * 0.998:
        return None
    plan = _daytrade_plan(current, day_open, account_value, risk_pct, market_bullish)
    if plan is None:
        return None
    regime_warning = "" if market_bullish else "지수 20일선 아래: 알림 주의, 권장 수량 절반으로 축소"
    return {
        "current": int(current), "day_open": int(day_open),
        "chg_from_open_pct": round(chg_from_open, 2),
        "amount_eok": round(amount_eok, 0), "amount_rank": amount_rank,
        "amount_src": "상장목록 거래대금",
        "rvol": round(rvol, 2), "rvol_src": "분봉 미연동 근사(20일 평균거래량×시간대 비중)",
        "vwap": int(round(vwap)), "vwap_diff_pct": round((current / vwap - 1) * 100, 2),
        "breakout_kind": "당일 고점 근접(근사, ORB/볼린저 아님)",
        "breakout_time": now.strftime("%H:%M"),
        "orb_high": int(round(day_high)),
        "data_quality": "분봉 미연동 시 근사치",
        "regime_warning": regime_warning,
        **plan,
    }


# --- 박무에 스캐너 (3분봉 거래대금 + 일봉 25일선 + 일봉 쌍바닥 돌파, 검증 안 됨) ---
# 조건 해석(화면에도 동일하게 표시):
#  1) 3분봉 거래대금만 분봉 기준: KIS 1분봉을 3분봉으로 집계하고, 가장 최근
#     '완성된' 3분봉 거래대금이 3억 원 이상. 형성 중인 마지막 3분봉은 제외한다.
#  2) 25이평선은 일봉 기준: 현재가가 확정 일봉 최근 25일 종가 평균(25일선) 위.
#     장중이면 오늘 일봉은 미확정이라 제외하고 전일까지의 확정 일봉으로 계산한다.
#  3) 쌍바닥도 일봉 기준: 최근 120거래일 안에서 비슷한 두 저점(가격 차이 평균
#     대비 3% 이내, 간격 10~60거래일, 좌우 3일 스윙 저점)이 있고, 두 저점 사이
#     최고가인 넥라인(평균 저점보다 2~15% 높음)을 최근 5거래일 안에 일봉 종가로
#     상향 돌파했으며, 현재가도 넥라인 위에 있는 경우.
# 경고: 이 결합 조건은 백테스트를 하지 않았다. 승률/수익 주장은 근거가 없다.
BAKMUE_SELL_RULE = ("손절(넥라인 -2%) 도달 시 전량 / +1.5R에서 절반 매도 / 나머지는 "
                    "일봉 종가가 넥라인 또는 25일선 이탈 시 매도 / 최대 10거래일 보유")
BAKMUE_WARNING = ("⚠️ 박무에 스캐너는 검증 안 됨: 3분봉 거래대금 + 일봉 쌍바닥 결합 조건의 "
                  "백테스트를 하지 않았고, 비용·슬리피지 영향이 큽니다. 신호는 관찰·기록용으로만 보세요.")
BAKMUE_CONDITION_TEXT = ("조건: 최근 완성 3분봉 거래대금 3억 원 이상(분봉 기준) · 현재가가 "
                         "일봉 25일선 위 · 일봉 쌍바닥(최근 120일, 두 저점 차이 3% 이내·간격 "
                         "10~60일) 넥라인을 최근 5거래일 안에 일봉 종가로 돌파하고 현재가도 "
                         "넥라인 위. 장중에는 전일까지 확정 일봉 기준입니다. KIS 분봉이 없으면 "
                         "근사하지 않고 판정 불가로 표시합니다.")

def resample_minute_bars(minute_df: pd.DataFrame, minutes: int) -> pd.DataFrame:
    """1분봉을 지정 분봉으로 집계한다. Amount는 봉 거래대금(원)이다.

    KIS 누적 거래대금(AcmlAmount)이 있으면 1분봉별 차분으로 봉 거래대금을
    만들고, 없으면 종가×거래량으로 근사한다. Bars는 집계에 들어간 1분봉 수다.
    """
    cols = ["Open", "High", "Low", "Close", "Volume", "Amount", "Bars", "LastTime"]
    if minute_df is None or minute_df.empty or int(minutes) <= 0:
        return pd.DataFrame(columns=cols)
    df = minute_df.sort_index().copy()
    for col in ["Open", "High", "Low", "Close", "Volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["Open", "High", "Low", "Close"])
    if df.empty:
        return pd.DataFrame(columns=cols)
    approx_amount = df["Close"].astype(float) * df["Volume"].fillna(0).astype(float)
    if "AcmlAmount" in df.columns and pd.to_numeric(df["AcmlAmount"], errors="coerce").fillna(0).max() > 0:
        acml = pd.to_numeric(df["AcmlAmount"], errors="coerce").fillna(0).astype(float)
        bar_amount = acml.diff()
        if len(bar_amount):
            # 장 시작 봉이면 누적값 자체가 봉 거래대금이지만, 중간부터 받은
            # 데이터의 첫 봉은 누적 전체가 아니므로 종가×거래량으로 근사한다.
            first_ts = df.index[0]
            bar_amount.iloc[0] = (acml.iloc[0] if (first_ts.hour, first_ts.minute) <= (9, 1)
                                  else approx_amount.iloc[0])
        # 누적값이 날짜 경계에서 리셋되거나 비정상 차분이 생기면 근사값으로 대체
        df["Amount"] = bar_amount.where(bar_amount >= 0, approx_amount)
    else:
        df["Amount"] = approx_amount
    df["BarTime"] = df.index
    bars = df.resample(f"{int(minutes)}min").agg(
        Open=("Open", "first"), High=("High", "max"), Low=("Low", "min"),
        Close=("Close", "last"), Volume=("Volume", "sum"), Amount=("Amount", "sum"),
        Bars=("Close", "count"), LastTime=("BarTime", "max"),
    ).dropna(subset=["Open", "Close"])
    return bars[cols]


def completed_minute_bars(bars: pd.DataFrame, minutes: int) -> pd.DataFrame:
    """형성 중인 마지막 분봉을 제외한다.

    마지막 봉에 들어간 1분봉 수가 봉 주기보다 적으면 미완성으로 본다.
    중간 봉의 결측은 그대로 두어 과거 패턴 판정을 막지 않는다.
    """
    if bars is None or bars.empty:
        return bars
    if int(bars["Bars"].iloc[-1]) < int(minutes):
        return bars.iloc[:-1].copy()
    return bars.copy()


def find_daily_double_bottom_breakout(daily_df: pd.DataFrame, lookback: int = 120,
                                      breakout_recent_days: int = 5) -> dict | None:
    """확정 일봉에서 쌍바닥 넥라인 돌파를 찾는다.

    규칙: 최근 lookback거래일 탐색, 두 저점은 좌우 3일보다 낮거나 같은 스윙
    저점, 가격 차이 평균 대비 3% 이내, 간격 10~60거래일. 넥라인은 두 저점
    사이 최고가이며 평균 저점보다 2% 이상 15% 이하 높아야 한다. 첫 저점 전
    20일 안에 저점보다 3% 이상 높은 고점(하락 구간)이 있어야 하고, 두 번째
    저점 뒤 돌파 전까지 저점을 0.5% 넘게 깨지 않아야 한다. 돌파는 최근
    breakout_recent_days거래일 안에서 일봉 종가가 넥라인을 처음 상향 돌파한
    날이며, 돌파 후 종가가 넥라인 아래로 다시 마감한 적이 없어야 한다.
    """
    if daily_df is None or len(daily_df) < 80:
        return None
    df = daily_df.sort_index().tail(int(lookback)).copy()
    for col in ["High", "Low", "Close"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["High", "Low", "Close"])
    if len(df) < 80:
        return None
    lows = df["Low"].astype(float).to_numpy()
    highs = df["High"].astype(float).to_numpy()
    closes = df["Close"].astype(float).to_numpy()
    best = None
    first_breakout_i = max(40, len(df) - int(breakout_recent_days))
    for bi in range(len(df) - 1, first_breakout_i - 1, -1):
        swing = []
        for i in range(3, bi - 3):
            window = lows[i - 3:i + 4]
            if lows[i] <= window.min() + 1e-9 and lows[i] <= lows[i - 1] and lows[i] <= lows[i + 1]:
                if swing and i - swing[-1] <= 3:
                    if lows[i] < lows[swing[-1]]:
                        swing[-1] = i
                    continue
                swing.append(i)
        for a_pos in range(len(swing)):
            for b_pos in range(a_pos + 1, len(swing)):
                i1, i2 = swing[a_pos], swing[b_pos]
                gap = i2 - i1
                if gap < 10 or gap > 60:
                    continue
                low1, low2 = float(lows[i1]), float(lows[i2])
                if low1 <= 0 or low2 <= 0:
                    continue
                avg_low = (low1 + low2) / 2.0
                if abs(low2 - low1) / avg_low > 0.03:
                    continue
                neck_i = i1 + int(np.argmax(highs[i1:i2 + 1]))
                neckline = float(highs[neck_i])
                if neckline < avg_low * 1.02 or neckline > avg_low * 1.15:
                    continue
                pre_start = max(0, i1 - 20)
                if i1 - pre_start >= 5 and float(highs[pre_start:i1].max()) < low1 * 1.03:
                    continue
                if float(lows[i2:bi].min()) < min(low1, low2) * 0.995:
                    continue
                if not (closes[bi - 1] <= neckline * 1.001 < closes[bi]):
                    continue
                if float(closes[bi:].min()) <= neckline * 0.995:
                    continue
                score = abs(low2 - low1) / avg_low + (len(df) - 1 - bi) * 0.01 + (bi - i2) * 0.001
                cand = {
                    "low1_date": df.index[i1], "low1_price": low1,
                    "low2_date": df.index[i2], "low2_price": low2,
                    "neckline_date": df.index[neck_i], "neckline": neckline,
                    "breakout_date": df.index[bi], "breakout_close": float(closes[bi]),
                    "days_ago": int(len(df) - 1 - bi),
                    "avg_low": avg_low,
                    "score": score,
                }
                if best is None or score < best["score"]:
                    best = cand
        if best is not None and best["days_ago"] == len(df) - 1 - bi:
            break
    if best is not None:
        best.pop("score", None)
    return best


def evaluate_bakmue_signal(minute_df: pd.DataFrame, daily_df: pd.DataFrame,
                           min_amount_3m: float = 300_000_000,
                           market_bullish: bool = True, account_value: float = 10_000_000,
                           risk_pct: float = 0.5) -> dict | None:
    """박무에 조건을 평가한다.

    3분봉 거래대금만 분봉 기준이고, 25일선과 쌍바닥은 일봉 기준이다.
    장중(15:30 전)에 오늘 일봉이 섞여 있으면 미확정 봉으로 보고 제외해
    전일까지의 확정 일봉으로 25일선·쌍바닥을 판정한다. 데이터가 부족하면
    None(판정 불가/조건 미달)을 반환한다.
    """
    if minute_df is None or len(minute_df) < 3:
        return None
    if daily_df is None or len(daily_df) < 80:
        return None
    bars3 = completed_minute_bars(resample_minute_bars(minute_df, 3), 3)
    if bars3 is None or bars3.empty:
        return None
    latest_bar = bars3.iloc[-1]
    latest_amount = float(latest_bar["Amount"])
    if latest_amount < float(min_amount_3m):
        return None
    minute_sorted = minute_df.sort_index()
    current = float(minute_sorted["Close"].iloc[-1])
    minute_last = minute_sorted.index[-1]
    daily = daily_df.sort_index().copy()
    for col in ["Open", "High", "Low", "Close"]:
        if col in daily.columns:
            daily[col] = pd.to_numeric(daily[col], errors="coerce")
    daily = daily.dropna(subset=["High", "Low", "Close"])
    # 장중 오늘 일봉은 종가가 확정되지 않았으므로 제외(전일 확정 일봉 기준)
    if len(daily) and daily.index[-1].date() == minute_last.date() \
            and (minute_last.hour, minute_last.minute) < (15, 30):
        daily = daily.iloc[:-1]
    if len(daily) < 80:
        return None
    ma25_daily = float(daily["Close"].astype(float).tail(25).mean())
    if pd.isna(ma25_daily) or current <= ma25_daily:
        return None
    pattern = find_daily_double_bottom_breakout(daily)
    if pattern is None or current <= pattern["neckline"]:
        return None
    entry_limit = round_to_krx_tick(current * 1.003)
    # 손절은 일봉 넥라인 -2%(돌파 실패 기준). 진입 대비 손절폭이 0.7~6% 밖이면
    # 넥라인에서 너무 멀어 추격이 되거나 너무 가까워 제외한다.
    stop_loss = round_to_krx_tick(pattern["neckline"] * 0.98)
    risk_per_share = entry_limit - stop_loss
    if risk_per_share <= 0 or not (0.007 <= risk_per_share / entry_limit <= 0.06):
        return None
    target_price = round_to_krx_tick(entry_limit + 1.5 * risk_per_share)
    measured_move = round_to_krx_tick(pattern["neckline"] + (pattern["neckline"] - pattern["avg_low"]))
    eff_risk_pct = risk_pct if market_bullish else risk_pct * 0.5
    qty = max(0, min(int((account_value * eff_risk_pct / 100.0) // risk_per_share),
                     int((account_value * 0.10) // entry_limit)))
    regime_warning = "" if market_bullish else "지수 20일선 아래: 알림 주의, 권장 수량 절반으로 축소"
    return {
        "current": int(current),
        "signal_bar_time": bars3.index[-1].strftime("%H:%M"),
        "amount_3m_eok": round(latest_amount / 1e8, 1),
        "daily_asof": daily.index[-1].strftime("%Y-%m-%d"),
        "daily_close": int(round(float(daily["Close"].iloc[-1]))),
        "ma25_daily": int(round(ma25_daily)),
        "ma25_diff_pct": round((current / ma25_daily - 1) * 100, 2),
        "low1_date": pattern["low1_date"].strftime("%Y-%m-%d"),
        "low1_price": int(round(pattern["low1_price"])),
        "low2_date": pattern["low2_date"].strftime("%Y-%m-%d"),
        "low2_price": int(round(pattern["low2_price"])),
        "neckline": int(round(pattern["neckline"])),
        "breakout_date": pattern["breakout_date"].strftime("%Y-%m-%d"),
        "breakout_close": int(round(pattern["breakout_close"])),
        "measured_move": measured_move,
        "data_quality": "KIS 1분봉→3분봉 집계(완성봉) + 확정 일봉 기준",
        "regime_warning": regime_warning,
        "entry_limit": entry_limit,
        "stop_loss": stop_loss,
        "stop_pct": round(-risk_per_share / entry_limit * 100, 2),
        "target_price": target_price,
        "rr_ratio": 1.5,
        "qty": qty,
        "position_value": qty * entry_limit,
        "qty_formula": (f"수량=min(계좌×{eff_risk_pct:g}%÷(진입가-손절가), 계좌×10%÷진입가)"
                        + ("" if market_bullish else " · 지수 20일선 아래라 리스크 절반")),
        "sell_rule": BAKMUE_SELL_RULE,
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


def collect_indicator_markers(df: pd.DataFrame, intraday: bool = False):
    rsi_m, macd_m, stoch_m, adx_m = [], [], [], []
    if df is None or len(df) < 10:
        return rsi_m, macd_m, stoch_m, adx_m
    for i in range(max(1, len(df) - 250), len(df)):
        curr, prev = df.iloc[i], df.iloc[i - 1]
        t_str = int(calendar.timegm(df.index[i].timetuple())) if intraday else df.index[i].strftime("%Y-%m-%d")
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


def render_mts_lightweight_chart(df: pd.DataFrame, market_name: str = "KOSPI", index_dict: dict = None, visible_bars: int = 125, show_opts: list = None, inv_df: pd.DataFrame = None, sensitivity: str = "보통", intraday: bool = False):
    show_opts = show_opts if show_opts is not None else ALL_CHART_OPTS
    show_ma = ("이평선(5·10·20·25·60)" in show_opts or "이평선(5·10·20·60)" in show_opts)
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
    # 수급은 일별 데이터라 분봉 시간축에는 붙이지 않는다(아래 수급 표로 표시)
    has_supply = (not intraday) and show_supply_opt and (len(frgn_map) > 0 or len(orgn_map) > 0)

    candles, buy_vols, sell_vols = [], [], []
    ma5_d, ma10_d, ma20_d, ma25_d, ma60_d, bb_u_d, bb_l_d, hma_d = [], [], [], [], [], [], [], []
    time_labels = {}
    rsi_d, rsi_sig_d, macd_d, macd_sig_d, macd_hist_d = [], [], [], [], []
    stoch_k_d, stoch_d_d, adx_d, pdi_d, mdi_d = [], [], [], [], []
    frgn_d, orgn_d = [], []

    for ts, row in df.iterrows():
        # 분봉은 KST 벽시계 시각이 축에 그대로 보이도록 naive 시각을 UTC epoch로 넘긴다
        t_str = int(calendar.timegm(ts.timetuple())) if intraday else ts.strftime("%Y-%m-%d")
        time_labels[str(t_str)] = ts.strftime("%m/%d %H:%M") if intraday else t_str
        o, h, l, c, v = float(row["Open"]), float(row["High"]), float(row["Low"]), float(row["Close"]), float(row["Volume"])
        candles.append({"time": t_str, "open": round(o), "high": round(h), "low": round(l), "close": round(c)})
        rng = h - l
        buy_ratio = max(0.0, min(1.0, (c - l) / rng if rng > 0 else (1.0 if c >= o else 0.0)))
        sell_vols.append({"time": t_str, "value": round(v), "color": "rgba(30, 136, 229, 0.55)"})
        buy_vols.append({"time": t_str, "value": round(v * buy_ratio), "color": "rgba(229, 57, 53, 0.72)"})
        for arr, col in [(ma5_d, "MA5"), (ma10_d, "MA10"), (ma20_d, "MA20"), (ma25_d, "MA25"), (ma60_d, "MA60"), (bb_u_d, "BB_Upper"), (bb_l_d, "BB_Lower")]:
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

    # 진입/매도 마커는 일봉 신호 기준이라 분봉 차트에는 표시하지 않는다
    all_pos_markers = collect_entry_markers(df, market_name=market_name, index_dict=index_dict, use_market_filter=False, vp_lookback=120, cooldown_days=5, sensitivity=sensitivity, include_sell=show_sell, hold_days=5) if ((show_entry or show_sell) and not intraday) else []
    markers = [m for m in all_pos_markers if (m["position"] == "belowBar" and show_entry) or (m["position"] == "aboveBar" and show_sell)]
    rsi_markers, macd_markers, stoch_markers, adx_markers = collect_indicator_markers(df, intraday=intraday) if show_ind_arrows else ([], [], [], [])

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
        <div id="main-legend"><span style="color:#ff8f00;">■</span>5 <span style="color:#00897b;">■</span>10 <span style="color:#d81b60;">■</span>20 <span style="color:#3949ab;">■</span>25 <span style="color:#5e35b1;">■</span>60 <span style="color:#64748b;">■</span>BB(20,2)</div>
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
        const ma5Data = {json.dumps(ma5_d)}, ma10Data = {json.dumps(ma10_d)}, ma20Data = {json.dumps(ma20_d)}, ma25Data = {json.dumps(ma25_d)}, ma60Data = {json.dumps(ma60_d)};
        const timeLabels = {json.dumps(time_labels)};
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
          timeScale: {{ borderColor: '#e2e8f0', visible: showTime, timeVisible: {'true' if intraday else 'false'}, secondsVisible: false, rightOffset: 6 }},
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
          mainChart.addLineSeries({{ color: '#3949ab', lineWidth: 1.4, priceLineVisible: false, lastValueVisible: false, crosshairMarkerVisible: false }}).setData(ma25Data);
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
          ttDate.innerText = timeLabels[String(tStr)] || tStr;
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


MINUTE_TIMEFRAMES = {"1분": 1, "3분": 3, "5분": 5, "15분": 15, "60분": 60}


def fetch_chart_minute_bars(code: str, daily_df: pd.DataFrame, minutes: int) -> pd.DataFrame:
    """차트용 1분봉을 모은다. 긴 분봉일수록 이평 계산용으로 과거일을 더 받는다.

    오늘 분봉이 없으면(휴장/장 시작 전) 가장 최근 거래일 분봉을 쓴다.
    KIS 키가 없으면 빈 DataFrame을 반환해 화면에 데이터 없음으로 표시한다.
    """
    if not (KIS_APP_KEY and KIS_APP_SECRET):
        return pd.DataFrame()
    needed_days = {1: 1, 3: 1, 5: 2, 15: 3, 60: 10}.get(int(minutes), 1)
    today_str = datetime.now().strftime("%Y%m%d")
    candidates = [today_str]
    if daily_df is not None and not daily_df.empty:
        for ts in reversed(daily_df.index):
            d_str = pd.Timestamp(ts).strftime("%Y%m%d")
            if d_str not in candidates:
                candidates.append(d_str)
    frames = []
    for d_str in candidates:
        if len(frames) >= needed_days:
            break
        is_today = d_str == today_str
        end_time = datetime.now().strftime("%H%M%S") if is_today else "153000"
        part = fetch_kis_minute_bars_cached(code, d_str, end_time,
                                            max_calls=16 if is_today else 6)
        if part is not None and not part.empty:
            frames.append(part)
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames)
    return df[~df.index.duplicated(keep="last")].sort_index()


def render_live_chart_section(code, ohlcv_df, params, market, index_dict, timeframe, period_bars, show_opts, inv_df, history_years, rsi_period, rsi_sig, stoch_k, stoch_smooth_k, stoch_d, sensitivity="보통"):
    if timeframe in MINUTE_TIMEFRAMES:
        minutes = MINUTE_TIMEFRAMES[timeframe]
        minute_df = fetch_chart_minute_bars(code, ohlcv_df, minutes)
        if minute_df is None or minute_df.empty:
            if KIS_APP_KEY and KIS_APP_SECRET:
                st.warning(f"{timeframe}봉 데이터 없음: KIS 분봉 응답이 비어 있습니다. 휴장일·장 시작 전이거나 API 응답이 예상과 다를 수 있어 일봉을 참고용으로 표시합니다.")
            else:
                st.warning(f"{timeframe}봉 데이터 없음: KIS API 키가 없어 분봉을 조회할 수 없습니다. 일봉을 참고용으로 표시합니다.")
            tf_df = add_technical_indicators(resample_ohlcv(ohlcv_df, "일"), params)
            render_mts_lightweight_chart(tf_df, market_name=market, index_dict=index_dict,
                                         visible_bars=125, show_opts=show_opts, inv_df=inv_df,
                                         sensitivity=sensitivity)
            return
        bars = resample_minute_bars(minute_df, minutes)
        if bars is None or len(bars) < 2:
            st.warning(f"{timeframe}봉 데이터가 부족합니다({0 if bars is None else len(bars)}봉).")
            return
        tf_df = add_technical_indicators(bars, params)
        _, m_live = evaluate_rebound_signals(tf_df)
        ma25_now = tf_df["MA25"].iloc[-1] if "MA25" in tf_df.columns else float("nan")
        st.caption(
            f"🕐 **{timeframe}봉 차트** — KIS 1분봉 집계, {bars.index[0].strftime('%Y-%m-%d %H:%M')} ~ "
            f"{bars.index[-1].strftime('%Y-%m-%d %H:%M')} ({len(bars)}봉, 마지막 봉은 형성 중일 수 있음). "
            f"이평선은 분봉 기준이며 25기간선 현재값은 "
            f"{'데이터 부족' if pd.isna(ma25_now) else f'{ma25_now:,.0f}원'}입니다. "
            "일봉 진입/매도 마커와 일별 수급 패널은 분봉 차트에 표시하지 않습니다."
        )
        render_mts_lightweight_chart(tf_df, market_name=market, index_dict=index_dict,
                                     visible_bars=period_bars, show_opts=show_opts, inv_df=None,
                                     sensitivity=sensitivity, intraday=True)
        st.caption(f"📌 **현재 보조지표 요약({timeframe}봉):** RSI({rsi_period}/{rsi_sig}) **{m_live.get('RSI', 0):.1f}** | 스토캐({stoch_k},{stoch_smooth_k},{stoch_d}) %K **{m_live.get('Stoch_K', 0):.1f}** / %D **{m_live.get('Stoch_D', 0):.1f}** | ADX **{m_live.get('ADX', 0):.1f}**")
        return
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
    regime, idx_ret60 = get_market_regime(market, index_dict)
    gemini_res = evaluate_gemini_signal(df_ind, regime=regime, index_ret60=idx_ret60)
    lv = calc_dynamic_price_levels(df_ind, vp_lookback=120)
    mkt_ok = is_market_bullish(market, index_dict)
    prefix = f"🟢 **[장중 실시간 {live_time} 기준]** " if live_time else "📅 **[종가 확정 기준]** "
    mkt_note = "" if mkt_ok else " *(주의: 현재 지수 20일선 하회 조정장)*"
    plan_txt = f"손절 {lv['stop_loss']:,}원 ({lv['stop_pct']:+.1f}%) | 목표 {lv['target_price']:,}원 ({lv['target_pct']:+.1f}%) | 손익비 1:{lv['rr_ratio']}"
    if gemini_res:
        st.warning(
            f"{prefix}🧭 **3단계 국면 신호({regime}장, 탐색적 검증)** {gemini_res['reasons']} | "
            f"1단계 {gemini_res['stage1']} | 2단계 {gemini_res['stage2']} | "
            f"다음날 지정가 상한 {gemini_res['entry_limit']:,}원, 시가 {gemini_res['cancel_price']:,}원 이상 갭이면 취소 | "
            f"손절 {gemini_res['stop_loss']:,}원 ({gemini_res['risk_pct']:+.1f}%) | 목표 {gemini_res['target_price']:,}원 (1:{gemini_res['rr_ratio']}) | "
            f"매도: {gemini_res['sell_rule']}{mkt_note}"
        )
    elif regime == "하락":
        st.info(f"{prefix}🧭 현재 {market} 하락장이라 3단계 국면 스캐너는 신규진입을 중단합니다{mkt_note}")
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
    st.header("🎯 종목 스캐너 (6종)")
    scan_mode = st.radio(
        "검색 전략 선택",
        ["⚡ 단타 스캐너 (RVOL+VWAP+돌파, 검증 안 됨)", "박무에 스캐너 (3분봉 거래대금·일봉 쌍바닥, 검증 안 됨)", "🧭 3단계 국면 스캐너 (탐색적 검증)", "🧭 추세추종 관찰 스캐너 (검증 미통과)", "반등 초입 스캐너 (지표 기반)", "📐 차트 모양 기반 스캐너"],
    )
    if scan_mode == "⚡ 단타 스캐너 (RVOL+VWAP+돌파, 검증 안 됨)":
        st.warning(DAYTRADE_WARNING)
        st.caption("조건: 거래대금 300억 이상 또는 상위 30위 · RVOL 3배 이상 · 현재가>VWAP · 시가 대비 +3~+12% · 5분봉 ORB/볼린저 상단 돌파(최근 15분). 지수가 20일선 아래면 권장 수량을 절반으로 줄입니다. KIS 키가 있으면 1분봉으로, 없으면 근사치로 계산하며 결과에 표시합니다.")
        dt_scan_count = st.slider("스캔 대상 (거래대금 상위 N개)", 10, 50, 30, step=5, key="dt_scan_cnt")
        dt_min_amt_eok = st.number_input("최소 거래대금 (억 원, 상위 30위는 예외)", min_value=0, max_value=5000, value=300, step=50, key="dt_min_amt")
        dt_min_rvol = st.number_input("최소 RVOL (배)", min_value=1.0, max_value=10.0, value=3.0, step=0.5, key="dt_min_rvol")
        dt_baseline_days = st.slider("RVOL 기준선 (과거 며칠 동시간대 평균)", 3, 10, 5, key="dt_base_days")
        dt_hide_bearish = st.checkbox("지수 20일선 아래면 신호 숨기기", value=False, key="dt_hide_bear")
        dt_force_approx = st.checkbox("분봉 대신 근사치로 계산 (호출 절약)", value=False, key="dt_approx")
        dt_account = st.number_input("계좌 금액 (원, 수량 계산용)", min_value=100000, value=10000000, step=1000000, key="dt_account")
        dt_risk_pct = st.number_input("거래당 리스크 (%)", min_value=0.1, max_value=2.0, value=0.5, step=0.1, key="dt_risk")
        run_unified_btn = st.button("단타 스캔 시작", type="primary", use_container_width=True)
    elif scan_mode == "박무에 스캐너 (3분봉 거래대금·일봉 쌍바닥, 검증 안 됨)":
        st.warning(BAKMUE_WARNING)
        st.caption(BAKMUE_CONDITION_TEXT)
        bk_scan_count = st.slider("스캔 대상 (거래대금 상위 N개)", 10, 100, 50, step=10, key="bk_scan_cnt")
        bk_min_day_amt_eok = st.number_input("최소 당일 거래대금 (억 원, 유동성 필터)", min_value=0, max_value=5000, value=50, step=10, key="bk_min_day_amt")
        bk_min_amt_3m_eok = st.number_input("최근 완성 3분봉 최소 거래대금 (억 원)", min_value=0.1, max_value=100.0, value=3.0, step=0.5, key="bk_min_amt_3m")
        bk_hide_bearish = st.checkbox("지수 20일선 아래면 신호 숨기기", value=False, key="bk_hide_bear")
        bk_account = st.number_input("계좌 금액 (원, 수량 계산용)", min_value=100000, value=10000000, step=1000000, key="bk_account")
        bk_risk_pct = st.number_input("거래당 리스크 (%)", min_value=0.1, max_value=2.0, value=0.5, step=0.1, key="bk_risk")
        run_unified_btn = st.button("박무에 스캔 시작", type="primary", use_container_width=True)
    elif scan_mode == "🧭 3단계 국면 스캐너 (탐색적 검증)":
        st.caption("상승장=스퀴즈 돌파, 횡보장=샤프60+20일선 돌파, 하락장=신규진입 중단. 펀더멘털은 현재값 참고 표시만 하고 신호를 막지 않습니다. 탐색적 검증이라 페이퍼트레이딩용입니다.")
        gm_scan_count = st.slider("스캔 대상 (거래대금 상위 N개)", 20, 300, 150, step=10, key="gm_scan_cnt")
        gm_min_amt_eok = st.number_input("최소 거래대금 (억 원)", min_value=0, max_value=5000, value=100, step=50, key="gm_min_amt")
        gm_min_marcap_eok = st.number_input("최소 시가총액 (억 원, 현재값)", min_value=0, max_value=100000, value=1000, step=500, key="gm_min_mc")
        gm_account = st.number_input("계좌 금액 (원, 수량 계산용)", min_value=100000, value=10000000, step=1000000, key="gm_account")
        gm_risk_pct = st.number_input("거래당 리스크 (%)", min_value=0.1, max_value=3.0, value=1.0, step=0.1, key="gm_risk")
        run_unified_btn = st.button("3단계 국면 스캔 시작", type="primary", use_container_width=True)
    elif scan_mode == "🧭 추세추종 관찰 스캐너 (검증 미통과)":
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

# --- 스캐너 실행 (6종) ---
if run_unified_btn:
    found = []
    st.session_state["unified_notice"] = ""
    chg_col = "ChangesRatio" if "ChangesRatio" in df_krx.columns else ("ChagesRatio" if "ChagesRatio" in df_krx.columns else None)

    if scan_mode == "⚡ 단타 스캐너 (RVOL+VWAP+돌파, 검증 안 됨)":
        st.warning(DAYTRADE_WARNING)
        _now_t = datetime.now()
        if not (9 * 60 <= _now_t.hour * 60 + _now_t.minute <= 15 * 60 + 30):
            st.info("지금은 장중(09:00~15:30)이 아닙니다. 결과는 마지막 거래일 데이터 기준이라 실시간 신호가 아닙니다.")
        base_df = df_krx[~df_krx["Name"].astype(str).str.contains("스팩|ETN|ETF|리츠", na=False)].copy()
        if "Amount" in base_df.columns:
            base_df = base_df.sort_values(by="Amount", ascending=False).reset_index(drop=True)
            base_df["AmountRank"] = range(1, len(base_df) + 1)
            candidates = base_df.head(dt_scan_count)
        else:
            base_df["AmountRank"] = range(1, len(base_df) + 1)
            candidates = base_df.head(dt_scan_count)
        use_minute = bool(KIS_APP_KEY and KIS_APP_SECRET) and not dt_force_approx
        if not use_minute:
            st.info("분봉 미연동 시 근사치로 계산합니다 (KIS 키 없음 또는 근사 모드 선택). RVOL·돌파 판정이 실제 분봉 기준과 다를 수 있습니다.")
        prog = st.progress(0, text="단타 스캔 중...")
        for idx, (_, row) in enumerate(candidates.iterrows()):
            d_code, d_name = str(row["Code"]), row["Name"]
            d_mkt = row["Market"] if "Market" in row else "KOSPI"
            d_rank = int(row["AmountRank"])
            bullish = is_market_bullish(d_mkt, market_indices)
            if dt_hide_bearish and not bullish:
                prog.progress((idx + 1) / max(1, len(candidates)), text=f"단타 스캔 ({idx+1}/{len(candidates)}): {d_name} (지수 하락, 건너뜀)")
                continue
            try:
                # 사전 필터: 상장목록 시가/현재가로 +3~+12% 밖이면 분봉 호출 생략
                lst_close = float(row["Close"]) if "Close" in row and pd.notna(row["Close"]) else 0
                lst_open = float(row["Open"]) if "Open" in row and pd.notna(row["Open"]) else 0
                if lst_close > 0 and lst_open > 0 and not (3.0 <= (lst_close / lst_open - 1) * 100 <= 12.0):
                    prog.progress((idx + 1) / max(1, len(candidates)), text=f"단타 스캔 ({idx+1}/{len(candidates)}): {d_name}")
                    continue
                daily = fdr.DataReader(d_code, (datetime.now() - timedelta(days=90)).strftime("%Y-%m-%d"))
                avg_vol20 = float(daily["Volume"].tail(21).iloc[:-1].mean()) if daily is not None and len(daily) >= 21 else 0
                dt_res = None
                if use_minute:
                    now_hm = datetime.now().strftime("%H%M%S")
                    today_str = datetime.now().strftime("%Y%m%d")
                    minute_df = fetch_kis_minute_bars_cached(d_code, today_str, now_hm)
                    if minute_df is not None and len(minute_df) >= 35:
                        last_time = minute_df.index[-1].strftime("%H%M%S")
                        baseline = []
                        if daily is not None and len(daily) > 1:
                            past_dates = [d.strftime("%Y%m%d") for d in daily.index[:-1][-dt_baseline_days:]]
                            for p_date in past_dates:
                                past_df = fetch_kis_minute_bars_cached(d_code, p_date, last_time)
                                if past_df is not None and not past_df.empty:
                                    baseline.append(float(past_df["Volume"].sum()))
                        dt_res = evaluate_daytrade_signal(
                            minute_df, baseline_cum_volumes=baseline, amount_rank=d_rank,
                            min_amount_eok=float(dt_min_amt_eok), min_rvol=float(dt_min_rvol),
                            market_bullish=bullish, account_value=float(dt_account),
                            risk_pct=float(dt_risk_pct))
                if dt_res is None and not use_minute:
                    lst_high = float(row["High"]) if "High" in row and pd.notna(row["High"]) else lst_close
                    lst_amount = float(row["Amount"]) if "Amount" in row and pd.notna(row["Amount"]) else 0
                    lst_volume = float(row["Volume"]) if "Volume" in row and pd.notna(row["Volume"]) else 0
                    if lst_amount <= 0 and daily is not None and not daily.empty:
                        last_daily = daily.iloc[-1]
                        lst_close = float(last_daily["Close"]); lst_open = float(last_daily["Open"])
                        lst_high = float(last_daily["High"]); lst_volume = float(last_daily["Volume"])
                        lst_amount = lst_close * lst_volume
                    dt_res = evaluate_daytrade_approx(
                        lst_close, lst_open, lst_high, lst_amount, lst_volume, avg_vol20,
                        amount_rank=d_rank, min_amount_eok=float(dt_min_amt_eok),
                        min_rvol=float(dt_min_rvol), market_bullish=bullish,
                        account_value=float(dt_account), risk_pct=float(dt_risk_pct))
                if dt_res:
                    found.append({
                        "종목명": d_name, "코드": d_code, "시장": d_mkt,
                        "현재가": dt_res["current"], "시가 대비(%)": dt_res["chg_from_open_pct"],
                        "거래대금(억)": dt_res["amount_eok"], "거래대금 순위": dt_res["amount_rank"],
                        "RVOL(배)": dt_res["rvol"], "RVOL 기준": dt_res["rvol_src"],
                        "VWAP": dt_res["vwap"], "VWAP 대비(%)": dt_res["vwap_diff_pct"],
                        "돌파 종류": dt_res["breakout_kind"], "돌파 시각": dt_res["breakout_time"],
                        "ORB/당일고점": dt_res["orb_high"],
                        "데이터 품질": dt_res["data_quality"],
                        "시장 국면 경고": dt_res["regime_warning"] or ("지수 20일선 위" if bullish else ""),
                        "진입 지정가 상한": dt_res["entry_limit"],
                        "손절가": dt_res["stop_loss"], "손절폭(%)": dt_res["stop_pct"],
                        "목표가(+1.5R)": dt_res["target_price"], "손익비": dt_res["rr_ratio"],
                        "권장 수량(주)": dt_res["qty"], "예상 투입금액": dt_res["position_value"],
                        "수량 계산식": dt_res["qty_formula"],
                        "매도 규칙": dt_res["sell_rule"],
                    })
            except Exception:
                pass
            prog.progress((idx + 1) / max(1, len(candidates)), text=f"단타 스캔 ({idx+1}/{len(candidates)}): {d_name}")
        prog.empty()
        st.session_state["unified_mode_label"] = "⚡ 단타 (검증 안 됨)"
        st.session_state["unified_results"] = pd.DataFrame(found).sort_values(by="RVOL(배)", ascending=False).reset_index(drop=True) if found else pd.DataFrame()
    elif scan_mode == "박무에 스캐너 (3분봉 거래대금·일봉 쌍바닥, 검증 안 됨)":
        base_df = df_krx[~df_krx["Name"].astype(str).str.contains("스팩|ETN|ETF|리츠", na=False)].copy()
        if "Amount" in base_df.columns:
            base_df = base_df[pd.to_numeric(base_df["Amount"], errors="coerce").fillna(0) >= bk_min_day_amt_eok * 1_0000_0000]
            candidates = base_df.sort_values(by="Amount", ascending=False).head(bk_scan_count)
        else:
            candidates = base_df.head(bk_scan_count)
        if not (KIS_APP_KEY and KIS_APP_SECRET):
            st.session_state["unified_notice"] = (
                "박무에 판정 불가: KIS API 키가 없어 3분봉 거래대금을 확인할 수 없습니다. "
                "근사 신호를 만들지 않았습니다."
            )
            candidates = candidates.iloc[0:0]
        _now_t = datetime.now()
        if not (9 * 60 <= _now_t.hour * 60 + _now_t.minute <= 15 * 60 + 30):
            after_hours = ("지금은 장중(09:00~15:30)이 아닙니다. 오늘 분봉이 있으면 마지막 거래 구간 "
                           "기준이며 실시간 신호가 아닙니다.")
            st.session_state["unified_notice"] = (
                (st.session_state["unified_notice"] + " " + after_hours).strip()
            )
        if len(candidates) == 0 and not st.session_state["unified_notice"]:
            st.session_state["unified_notice"] = "유동성 필터를 통과한 스캔 대상이 없습니다."
        fail_count = 0
        bk_daily_start = (datetime.now() - timedelta(days=400)).strftime("%Y-%m-%d")
        prog = st.progress(0, text="박무에 스캔 중...")
        for idx, (_, row) in enumerate(candidates.iterrows()):
            b_code, b_name = str(row["Code"]), row["Name"]
            b_mkt = row["Market"] if "Market" in row else "KOSPI"
            bullish = is_market_bullish(b_mkt, market_indices)
            if bk_hide_bearish and not bullish:
                prog.progress((idx + 1) / max(1, len(candidates)), text=f"박무에 스캔 ({idx+1}/{len(candidates)}): {b_name} (지수 하락, 건너뜀)")
                continue
            try:
                # 3분봉 거래대금만 분봉이 필요해 최근 구간만 조회하고,
                # 25일선·쌍바닥은 일봉(약 400일)으로 판정한다.
                minute_df = fetch_kis_minute_bars_cached(
                    b_code, datetime.now().strftime("%Y%m%d"),
                    datetime.now().strftime("%H%M%S"), max_calls=2)
                daily_df = fdr.DataReader(b_code, bk_daily_start)
                if minute_df is None or len(minute_df) < 3 or daily_df is None or len(daily_df) < 80:
                    fail_count += 1
                else:
                    bk_res = evaluate_bakmue_signal(
                        minute_df, daily_df,
                        min_amount_3m=float(bk_min_amt_3m_eok) * 1e8,
                        market_bullish=bullish, account_value=float(bk_account),
                        risk_pct=float(bk_risk_pct))
                    if bk_res:
                        found.append({
                            "종목명": b_name, "코드": b_code, "시장": b_mkt,
                            "현재가": bk_res["current"],
                            "등락률(%)": round(float(row[chg_col]), 2) if chg_col and pd.notna(row[chg_col]) else 0.0,
                            "조건 근거": (f"완성 3분봉({bk_res['signal_bar_time']}) 거래대금 {bk_res['amount_3m_eok']}억원 · "
                                        f"현재가가 일봉 25일선 {bk_res['ma25_daily']:,}원 위({bk_res['ma25_diff_pct']:+.2f}%, "
                                        f"일봉 기준일 {bk_res['daily_asof']})"),
                            "쌍바닥 근거": (f"일봉 저점 {bk_res['low1_date']} {bk_res['low1_price']:,}원 / "
                                          f"{bk_res['low2_date']} {bk_res['low2_price']:,}원 · "
                                          f"넥라인 {bk_res['neckline']:,}원 · 일봉 종가 돌파 {bk_res['breakout_date']} "
                                          f"({bk_res['breakout_close']:,}원)"),
                            "일봉 25일선": bk_res["ma25_daily"],
                            "넥라인": bk_res["neckline"],
                            "돌파일": bk_res["breakout_date"],
                            "측정 목표 참고": bk_res["measured_move"],
                            "데이터 품질": bk_res["data_quality"],
                            "시장 국면 경고": bk_res["regime_warning"] or ("지수 20일선 위" if bullish else ""),
                            "진입 지정가 상한": bk_res["entry_limit"],
                            "손절가": bk_res["stop_loss"], "손절폭(%)": bk_res["stop_pct"],
                            "목표가(+1.5R)": bk_res["target_price"], "손익비": bk_res["rr_ratio"],
                            "권장 수량(주)": bk_res["qty"], "예상 투입금액": bk_res["position_value"],
                            "수량 계산식": bk_res["qty_formula"],
                            "매도 규칙": bk_res["sell_rule"],
                        })
            except Exception:
                fail_count += 1
            prog.progress((idx + 1) / max(1, len(candidates)), text=f"박무에 스캔 ({idx+1}/{len(candidates)}): {b_name}")
        prog.empty()
        if fail_count:
            notice = f"분봉/일봉 조회 실패 또는 봉 부족으로 판정 못 한 종목 {fail_count}개가 있습니다."
            st.session_state["unified_notice"] = (
                (st.session_state["unified_notice"] + " " + notice).strip()
            )
        st.session_state["unified_mode_label"] = "박무에 (검증 안 됨)"
        st.session_state["unified_results"] = (
            pd.DataFrame(found).reset_index(drop=True) if found else pd.DataFrame()
        )
    elif scan_mode == "🧭 3단계 국면 스캐너 (탐색적 검증)":
        base_df = df_krx[~df_krx["Name"].astype(str).str.contains("스팩|ETN|ETF|리츠", na=False)].copy()
        if "Amount" in base_df.columns:
            base_df = base_df[base_df["Amount"] >= gm_min_amt_eok * 1_0000_0000]
            candidates = base_df.sort_values(by="Amount", ascending=False).head(gm_scan_count)
        else:
            candidates = base_df.head(gm_scan_count)
        start_gm_day = (datetime.now() - timedelta(days=500)).strftime("%Y-%m-%d")
        prog = st.progress(0, text="3단계 국면 스캔 중...")
        for idx, (_, row) in enumerate(candidates.iterrows()):
            g_code, g_name = row["Code"], row["Name"]
            g_mkt = row["Market"] if "Market" in row else "KOSPI"
            regime, idx_ret60 = get_market_regime(g_mkt, market_indices)
            try:
                g_ohlcv = fdr.DataReader(g_code, start_gm_day)
                if not g_ohlcv.empty and len(g_ohlcv) >= 210:
                    df_g = add_technical_indicators(g_ohlcv, params)
                    marcap_eok = float(row["Marcap"]) / 1e8 if "Marcap" in row and pd.notna(row["Marcap"]) else 0
                    gm_res = evaluate_gemini_signal(
                        df_g, regime=regime, index_ret60=idx_ret60,
                        account_value=float(gm_account), risk_pct=float(gm_risk_pct),
                        marcap_eok=marcap_eok, min_marcap_eok=float(gm_min_marcap_eok))
                    if gm_res:
                        p_info = fetch_kis_price_info(g_code) if (KIS_APP_KEY and KIS_APP_SECRET) else {}
                        if p_info:
                            gm_res = evaluate_gemini_signal(
                                df_g, regime=regime, index_ret60=idx_ret60,
                                account_value=float(gm_account), risk_pct=float(gm_risk_pct),
                                marcap_eok=marcap_eok, min_marcap_eok=float(gm_min_marcap_eok),
                                fundamental=p_info) or gm_res
                        found.append({
                            "종목명": g_name, "코드": g_code, "시장": g_mkt, "국면": regime,
                            "현재가": int(g_ohlcv["Close"].iloc[-1]),
                            "등락률(%)": round(float(row[chg_col]), 2) if chg_col and pd.notna(row[chg_col]) else 0.0,
                            "신호 근거": gm_res["reasons"],
                            "1단계 유니버스": gm_res["stage1"],
                            "2단계 펀더멘털(참고)": gm_res["stage2"],
                            "3단계 기술적": gm_res["stage3"],
                            "샤프60": gm_res["sharpe60"],
                            "진입 지정가 상한": gm_res["entry_limit"],
                            "취소 가격(시가 갭)": gm_res["cancel_price"],
                            "손절가": gm_res["stop_loss"], "손절폭(%)": gm_res["risk_pct"],
                            "1차목표가(+2R)": gm_res["target_price"], "손익비": gm_res["rr_ratio"],
                            "권장 수량(주)": gm_res["qty"], "예상 투입금액": gm_res["position_value"],
                            "수량 계산식": gm_res["qty_formula"],
                            "매도 규칙": gm_res["sell_rule"],
                        })
            except Exception:
                pass
            prog.progress((idx + 1) / max(1, len(candidates)), text=f"3단계 국면 스캔 ({idx+1}/{len(candidates)}): {g_name} ({regime}장)")
        prog.empty()
        st.session_state["unified_mode_label"] = "🧭 3단계 국면 (탐색적 검증)"
        st.session_state["unified_results"] = pd.DataFrame(found).reset_index(drop=True) if found else pd.DataFrame()
    elif scan_mode == "🧭 추세추종 관찰 스캐너 (검증 미통과)":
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
        top_event = st.dataframe(disp_top, use_container_width=True, hide_index=True, column_config=_mobile_table_config(disp_top), on_select="rerun", selection_mode="single-row", key="top20_amt_table")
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
        if "단타" in str(u_label):
            st.warning(DAYTRADE_WARNING)
        if "박무에" in str(u_label):
            st.warning(BAKMUE_WARNING)
            st.caption(BAKMUE_CONDITION_TEXT)
        if st.session_state.get("unified_notice"):
            st.info(st.session_state["unified_notice"])
        if not u_df.empty:
            u_event = st.dataframe(u_df, use_container_width=True, hide_index=True, column_config=_mobile_table_config(u_df), on_select="rerun", selection_mode="single-row", key="unified_table")
            if u_event.selection.rows:
                clicked_name = u_df.iloc[u_event.selection.rows[0]]["종목명"]
                if st.session_state["selected_target"] != clicked_name:
                    st.session_state["selected_target"] = clicked_name
                    st.rerun()
            st.divider()
        else:
            st.info(f"[{u_label}] 조건에 맞는 종목이 없습니다. (유동성 필터 또는 조건 미달)")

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
            tf_opts = ["1분", "3분", "5분", "15분", "60분", "일", "주", "월"]
            ctrl1, ctrl2, ctrl3 = st.columns([0.9, 1.8, 0.9])
            timeframe = ctrl1.selectbox("봉 주기", tf_opts, index=tf_opts.index(saved_s["timeframe"]) if saved_s["timeframe"] in tf_opts else tf_opts.index("일"), label_visibility="collapsed", key=f"tf_{code}")
            if timeframe in MINUTE_TIMEFRAMES:
                pl_opts = ["당일", "최근 3시간", "최근 1시간"]
                saved_minute_period = saved_s.get("minute_period_label", "당일")
                period_label = ctrl2.radio("표시 기간", pl_opts, index=pl_opts.index(saved_minute_period) if saved_minute_period in pl_opts else 0, horizontal=True, label_visibility="collapsed", key=f"mpl_{code}")
            else:
                pl_opts = ["1개월", "3개월", "6개월", "1년", "전체"]
                period_label = ctrl2.radio("표시 기간", pl_opts, index=pl_opts.index(saved_s["period_label"]) if saved_s["period_label"] in pl_opts else 1, horizontal=True, label_visibility="collapsed", key=f"pl_{code}")
            if ctrl3.button("🔄 차트 최신가 반영", use_container_width=True, key=f"ref_{code}"):
                st.rerun()
            settings_changed = timeframe != saved_s["timeframe"]
            saved_s["timeframe"] = timeframe
            if timeframe in MINUTE_TIMEFRAMES:
                if period_label != saved_s.get("minute_period_label"):
                    saved_s["minute_period_label"] = period_label
                    settings_changed = True
            elif period_label != saved_s["period_label"]:
                saved_s["period_label"] = period_label
                settings_changed = True
            if settings_changed:
                save_user_settings(saved_s, uid)

            saved_opts = [
                "이평선(5·10·20·25·60)" if o == "이평선(5·10·20·60)" else o
                for o in saved_s.get("show_opts", ALL_CHART_OPTS)
            ]
            saved_opts = [o for o in saved_opts if o in ALL_CHART_OPTS]
            show_opts = st.multiselect("표시 항목", ALL_CHART_OPTS, default=saved_opts or ALL_CHART_OPTS, label_visibility="collapsed", key=f"opts_{code}")
            if show_opts != saved_s.get("show_opts"):
                saved_s["show_opts"] = show_opts
                save_user_settings(saved_s, uid)

            if timeframe in MINUTE_TIMEFRAMES:
                _mins = MINUTE_TIMEFRAMES[timeframe]
                period_bars = {"당일": 10000, "최근 3시간": max(20, 180 // _mins),
                               "최근 1시간": max(20, 60 // _mins)}[period_label]
            else:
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
            st.divider()
            render_investor_flow_section(inv_df)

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
