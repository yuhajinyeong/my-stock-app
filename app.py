from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from datetime import datetime, timedelta
import hashlib
import json
import os
import re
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


def get_dart_key():
    k = os.getenv("DART_API_KEY")
    try:
        if not k and "DART_API_KEY" in st.secrets:
            k = st.secrets["DART_API_KEY"]
    except Exception:
        pass
    return k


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
            headers = {
                "apikey": key,
                "Authorization": f"Bearer {key}",
            }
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
            payload = {
                "user_id": user_id,
                "settings": settings,
            }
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


def resolve_dart_corp_code(code: str, name: str = "") -> str | None:
    if dart is None:
        return None
    try:
        info = dart.company(code)
        if info and info.get("corp_code"):
            return str(info["corp_code"]).strip()
    except Exception:
        pass
    try:
        corp_df = getattr(dart, "corp_codes", None)
        if corp_df is not None and not corp_df.empty:
            if "stock_code" in corp_df.columns:
                hit = corp_df[corp_df["stock_code"].astype(str).str.strip() == str(code).strip()]
                if not hit.empty:
                    return str(hit["corp_code"].iloc[0]).strip()
            if name and "corp_name" in corp_df.columns:
                hit = corp_df[corp_df["corp_name"].astype(str).str.strip() == str(name).strip()]
                if not hit.empty:
                    return str(hit["corp_code"].iloc[0]).strip()
    except Exception:
        pass
    return None


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_naver_company_summary(code: str) -> dict:
    out = {}
    headers = {"User-Agent": "Mozilla/5.0"}
    try:
        res = requests.get(f"https://finance.naver.com/item/main.naver?code={code}", headers=headers, timeout=8)
        res.encoding = "euc-kr"
        soup = BeautifulSoup(res.text, "html.parser")

        def _parse_num(txt):
            if not txt:
                return None
            m = re.search(r"-?\d[\d,]*\.?\d*", txt.strip())
            if not m:
                return None
            try:
                return float(m.group(0).replace(",", ""))
            except Exception:
                return None

        per_el = soup.select_one("#_per")
        pbr_el = soup.select_one("#_pbr")
        eps_el = soup.select_one("#_eps")
        bps_el = soup.select_one("#_bps")
        if per_el:
            out["per"] = _parse_num(per_el.text)
        if pbr_el:
            out["pbr"] = _parse_num(pbr_el.text)
        if eps_el:
            out["eps"] = _parse_num(eps_el.text)
        if bps_el:
            out["bps"] = _parse_num(bps_el.text)

        summary_ps = [p.get_text(" ", strip=True) for p in soup.select(".summary_info p") if p.get_text(strip=True)]
        if summary_ps:
            out["business_summary"] = " ".join(summary_ps)

        res_c = requests.get(f"https://finance.naver.com/item/coinfo.naver?code={code}", headers=headers, timeout=8)
        res_c.encoding = "euc-kr"
        soup_c = BeautifulSoup(res_c.text, "html.parser")
        for tr in soup_c.select("table tr"):
            ths = [th.get_text(" ", strip=True) for th in tr.select("th")]
            tds = [td.get_text(" ", strip=True) for td in tr.select("td")]
            for h, v in zip(ths, tds):
                if "대표이사" in h and v:
                    out["ceo_nm"] = v
                elif "업종" in h and v:
                    out["sector"] = v
                elif "설립" in h and v:
                    out["est_dt"] = v
                elif "결산" in h and v:
                    out["acc_mt"] = v
                elif "주소" in h and v:
                    out["adres"] = v
                elif "홈페이지" in h and v:
                    out["hm_url"] = v
    except Exception:
        pass
    return out


@st.cache_data(ttl=86400, show_spinner=False)
def fetch_dart_company_profile(code: str, name: str = "") -> dict:
    profile = {}
    if dart:
        try:
            info = dart.company(code)
            if info:
                profile = {
                    "corp_code": str(info.get("corp_code", "")).strip(),
                    "corp_name": info.get("corp_name", ""),
                    "ceo_nm": info.get("ceo_nm", ""),
                    "induty_code": info.get("induty_code", ""),
                    "hm_url": info.get("hm_url", ""),
                    "adres": info.get("adres", ""),
                    "est_dt": info.get("est_dt", ""),
                    "acc_mt": info.get("acc_mt", ""),
                }
        except Exception:
            profile = {}

    if not profile.get("corp_name") and DART_KEY:
        corp_code = resolve_dart_corp_code(code, name)
        if corp_code:
            try:
                res = requests.get(
                    "https://opendart.fss.or.kr/api/company.json",
                    params={"crtfc_key": DART_KEY, "corp_code": corp_code},
                    timeout=8,
                )
                data = res.json() if res.status_code == 200 else {}
                if data.get("status") == "000":
                    profile = {
                        "corp_code": corp_code,
                        "corp_name": data.get("corp_name", ""),
                        "ceo_nm": data.get("ceo_nm", ""),
                        "induty_code": data.get("induty_code", ""),
                        "hm_url": data.get("hm_url", ""),
                        "adres": data.get("adres", ""),
                        "est_dt": data.get("est_dt", ""),
                        "acc_mt": data.get("acc_mt", ""),
                    }
            except Exception:
                pass
    return profile


@st.cache_data(ttl=86400, show_spinner=False)
def fetch_dart_financial_history(code: str, years: int = 5) -> tuple[pd.DataFrame, str]:
    if not dart:
        return pd.DataFrame(), ""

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

    if rows:
        return pd.DataFrame(rows), "사업보고서(연간)"

    # 신규 상장사 등 연간 보고서 미집계 시 최근 분기/반기 보고서 fallback
    for y in (current_year, current_year - 1):
        for reprt_code, label in [("11014", "3분기보고서"), ("11012", "반기보고서"), ("11013", "1분기보고서")]:
            try:
                fs = dart.finstate(code, y, reprt_code=reprt_code)
                if fs is None or fs.empty:
                    continue
                if "fs_div" in fs.columns:
                    cfs = fs[fs["fs_div"] == "CFS"]
                    fs = cfs if not cfs.empty else fs

                def get_amt_q(account_names):
                    for nm in account_names:
                        row = fs[fs["account_nm"].astype(str).str.contains(nm, na=False)]
                        if not row.empty and "thstrm_amount" in row.columns:
                            raw = str(row["thstrm_amount"].iloc[0]).replace(",", "").strip()
                            try:
                                return float(raw)
                            except Exception:
                                pass
                    return None

                rev = get_amt_q(["매출액", "영업수익"])
                op = get_amt_q(["영업이익"])
                ni = get_amt_q(["당기순이익"])
                debt = get_amt_q(["부채총계"])
                equity = get_amt_q(["자본총계"])
                if any(v is not None for v in (rev, op, ni)):
                    q_row = [{
                        "사업연도": f"{y}년 ({label})",
                        "매출액(억)": round(rev / 1e8, 0) if rev is not None else None,
                        "영업이익(억)": round(op / 1e8, 0) if op is not None else None,
                        "영업이익 증가율(%)": None,
                        "당기순이익(억)": round(ni / 1e8, 0) if ni is not None else None,
                        "부채비율(%)": round(debt / equity * 100.0, 1) if (debt is not None and equity and equity > 0) else None,
                        "ROE(%)": round(ni / equity * 100.0, 1) if (ni is not None and equity and equity > 0) else None,
                    }]
                    return pd.DataFrame(q_row), label
            except Exception:
                continue

    return pd.DataFrame(), ""


def fetch_dart_disclosures_smart(code: str, name: str = "", days: int = 60) -> tuple[pd.DataFrame, str | None]:
    start_dt_dash = (datetime.now() - timedelta(days=days)).strftime("%Y-%m-%d")
    start_dt_plain = (datetime.now() - timedelta(days=days)).strftime("%Y%m%d")
    last_err = None

    if dart:
        try:
            df_dart = dart.list(code, start=start_dt_dash)
            if df_dart is not None and not df_dart.empty:
                return df_dart, None
        except Exception as e:
            last_err = str(e)

    corp_code = resolve_dart_corp_code(code, name)
    if DART_KEY and corp_code:
        try:
            res = requests.get(
                "https://opendart.fss.or.kr/api/list.json",
                params={
                    "crtfc_key": DART_KEY,
                    "corp_code": corp_code,
                    "bgn_de": start_dt_plain,
                    "page_count": 20,
                },
                timeout=8,
            )
            data = res.json() if res.status_code == 200 else {}
            if data.get("status") == "000" and data.get("list"):
                return pd.DataFrame(data["list"]), None
            if data.get("status") == "013":
                return pd.DataFrame(), None
        except Exception as e:
            last_err = str(e)

    return pd.DataFrame(), last_err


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
                    "body": {
                        "input": {
                            "tr_id": "H0STCNT0",
                            "tr_key": my_code,
                        }
                    },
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
        new_row = pd.DataFrame(
            [{"Open": p, "High": p, "Low": p, "Close": p, "Volume": v}],
            index=[today_ts],
        )
        d = pd.concat([d, new_row])
    return d, live["time"]


def render_top_price_strip(target, df_krx):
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
        return

    row = match.iloc[0]
    code = str(row["Code"])
    name = str(row["Name"])

    mgr = get_kis_manager()
    live = mgr["live_data"].get(code)
    now_ts = time.time()

    if live and (now_ts - live.get("ts", 0) < 5):
        price, diff, rate, tag = live["price"], live["diff"], live["rate"], f"실시간 {live['time']}"
    else:
        p_info = fetch_kis_price_info(code) if (KIS_APP_KEY and KIS_APP_SECRET) else {}
        if p_info and p_info.get("stck_prpr"):
            price = int(p_info["stck_prpr"])
            diff = int(p_info.get("prdy_vrss", 0))
            rate = float(p_info.get("prdy_ctrt", 0.0))
            tag = "KIS REST"
        else:
            try:
                start_d = (datetime.now() - timedelta(days=10)).strftime("%Y-%m-%d")
                hist = fdr.DataReader(code, start_d)
                if hist is not None and len(hist) >= 2:
                    price = int(hist["Close"].iloc[-1])
                    prev_p = int(hist["Close"].iloc[-2])
                    diff = price - prev_p
                    rate = (diff / prev_p * 100) if prev_p > 0 else 0.0
                elif hist is not None and len(hist) == 1:
                    price, diff, rate = int(hist["Close"].iloc[-1]), 0, 0.0
                else:
                    return
            except Exception:
                return
            tag = "종가"

    color = "#e53935" if diff > 0 else ("#1e88e5" if diff < 0 else "#475569")
    sign = "▲" if diff > 0 else ("▼" if diff < 0 else "-")

    bar_c1, bar_c2 = st.columns([0.9, 3.1])
    with bar_c1:
        if st.button("🏠 홈", key="top_strip_home_btn", use_container_width=True):
            st.session_state["current_page"] = "home"
            st.rerun()
    with bar_c2:
        st.markdown(
            f"""
            <div style="display:flex;align-items:center;gap:8px;padding:6px 10px;
                        background:#f8fafc;border:1px solid #e2e8f0;border-radius:8px;flex-wrap:wrap;min-height:38px;">
                <span style="font-weight:800;color:#0f172a;">{name}</span>
                <span style="font-size:12px;color:#64748b;">{code} · {tag}</span>
                <span style="margin-left:auto;font-weight:800;color:{color};">{price:,}원</span>
                <span style="font-size:13px;font-weight:700;color:{color};">{sign} {abs(diff):,} ({rate:+.2f}%)</span>
            </div>
            """,
            unsafe_allow_html=True,
        )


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
    @media (max-width: 768px) {
        .block-container {
            padding-top: 1.1rem !important;
            padding-left: 0.5rem !important;
            padding-right: 0.5rem !important;
        }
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
            future = ex.submit(_fetch)
            df = future.result(timeout=8)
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


def evaluate_entry_timing(
    df: pd.DataFrame,
    vp_lookback: int = 120,
    use_atr: bool = True,
    sensitivity: str = "보통",
) -> dict | None:
    if df is None or len(df) < 65:
        return None

    cfg = {
        "느슨함": {
            "max_chg": 18.0, "max_disp": 120.0, "stoch_hi": 90.0, "rsi_hi": 80.0,
            "wick_max": 0.65, "pb_trig": 1, "near_pct": 0.045, "stoch_pb": 60, "rsi_pb_lo": 35, "rsi_pb_hi": 70,
            "poc_vol": 1.1, "poc_both": False,
            "dd_lim": -6.0, "reb_vol": 0.8, "need_stop_fall": False,
        },
        "보통": {
            "max_chg": 15.0, "max_disp": 115.0, "stoch_hi": 85.0, "rsi_hi": 75.0,
            "wick_max": 0.55, "pb_trig": 1, "near_pct": 0.035, "stoch_pb": 50, "rsi_pb_lo": 38, "rsi_pb_hi": 65,
            "poc_vol": 1.3, "poc_both": False,
            "dd_lim": -8.0, "reb_vol": 1.0, "need_stop_fall": False,
        },
        "엄격": {
            "max_chg": 12.0, "max_disp": 110.0, "stoch_hi": 80.0, "rsi_hi": 70.0,
            "wick_max": 0.40, "pb_trig": 2, "near_pct": 0.030, "stoch_pb": 45, "rsi_pb_lo": 40, "rsi_pb_hi": 62,
            "poc_vol": 1.8, "poc_both": True,
            "dd_lim": -12.0, "reb_vol": 1.2, "need_stop_fall": True,
        },
    }.get(sensitivity)
    if cfg is None:
        cfg = {
            "max_chg": 15.0, "max_disp": 115.0, "stoch_hi": 85.0, "rsi_hi": 75.0,
            "wick_max": 0.55, "pb_trig": 1, "near_pct": 0.035, "stoch_pb": 50, "rsi_pb_lo": 38, "rsi_pb_hi": 65,
            "poc_vol": 1.3, "poc_both": False,
            "dd_lim": -8.0, "reb_vol": 1.0, "need_stop_fall": False,
        }

    curr = df.iloc[-1]
    prev = df.iloc[-2]
    close = float(curr["Close"])
    prev_close = float(prev["Close"])
    open_p = float(curr["Open"])
    high_p = float(curr["High"])
    low_p = float(curr["Low"])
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

    found_tags = []
    reasons = []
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


def evaluate_chart_shape(df: pd.DataFrame) -> dict | None:
    if df is None or len(df) < 40:
        return None
    d = df.copy()
    close = d["Close"].astype(float)
    open_p = d["Open"].astype(float)
    high_p = d["High"].astype(float)
    low_p = d["Low"].astype(float)
    vol = d["Volume"].astype(float)

    shapes = []
    curr_c = float(close.iloc[-1])
    curr_o = float(open_p.iloc[-1])
    curr_h = float(high_p.iloc[-1])
    curr_l = float(low_p.iloc[-1])
    rng = max(1e-9, curr_h - curr_l)

    lower_wick = min(curr_o, curr_c) - curr_l
    if (lower_wick / rng) >= 0.5 and curr_c >= curr_o * 0.995:
        shapes.append("아랫꼬리 지지")

    r_prev = (float(high_p.iloc[-25:-10].max()) - float(low_p.iloc[-25:-10].min())) / max(1.0, float(low_p.iloc[-25:-10].min()))
    r_now = (float(high_p.iloc[-10:].max()) - float(low_p.iloc[-10:].min())) / max(1.0, float(low_p.iloc[-10:].min()))
    if r_prev > 0.08 and r_now <= r_prev * 0.65 and curr_c >= float(high_p.iloc[-10:].max()) * 0.96:
        shapes.append("수렴형 축소")

    low_seg1 = float(low_p.iloc[-35:-15].min())
    low_seg2 = float(low_p.iloc[-15:].min())
    if low_seg1 > 0 and abs(low_seg2 - low_seg1) / low_seg1 <= 0.03 and curr_c > curr_o and curr_c > low_seg2 * 1.03:
        shapes.append("이중바닥 리테스트")

    prev_body = float(close.iloc[-3]) - float(open_p.iloc[-3])
    prev_open = float(open_p.iloc[-3])
    if prev_open > 0 and (prev_body / prev_open) >= 0.07 and float(vol.iloc[-1]) < float(vol.iloc[-3]) * 0.45 and curr_c >= prev_open * 1.02:
        shapes.append("기준봉 소화")

    if not shapes:
        return None

    stop_loss = round_to_krx_tick(min(float(low_p.iloc[-5:].min()), curr_l) * 0.99)
    target_price = round_to_krx_tick(max(float(high_p.iloc[-20:].max()), curr_c * 1.07))
    risk = max(1.0, curr_c - stop_loss)
    rr_ratio = round(max(0.0, target_price - curr_c) / risk, 2)
    return {
        "shapes": ", ".join(shapes),
        "stop_loss": stop_loss,
        "target_price": target_price,
        "rr_ratio": rr_ratio,
    }


def evaluate_base_candle_pullback(df: pd.DataFrame, sensitivity: str = "보통") -> dict | None:
    if df is None or len(df) < 30:
        return None

    cfg = {
        "느슨함": {"min_chg": 8.0, "vol_mult": 1.8, "dry_ratio": 0.45, "lookback": 8},
        "보통": {"min_chg": 10.0, "vol_mult": 2.0, "dry_ratio": 0.35, "lookback": 7},
        "엄격": {"min_chg": 13.0, "vol_mult": 2.5, "dry_ratio": 0.28, "lookback": 5},
    }.get(sensitivity, {"min_chg": 10.0, "vol_mult": 2.0, "dry_ratio": 0.35, "lookback": 7})

    curr = df.iloc[-1]
    close = float(curr["Close"])
    open_p = float(curr["Open"])
    curr_vol = float(curr["Volume"])
    ma5 = float(curr["MA5"]) if pd.notna(curr["MA5"]) else close
    ma10 = float(curr["MA10"]) if pd.notna(curr["MA10"]) else close

    max_lookback = min(cfg["lookback"], len(df) - 22)
    if max_lookback < 1:
        return None

    base_idx = None
    best_vol = -1.0
    for k in range(2, max_lookback + 2):
        cand = df.iloc[-k]
        prev_c = float(df["Close"].iloc[-k - 1])
        c_open = float(cand["Open"])
        c_close = float(cand["Close"])
        c_vol = float(cand["Volume"])
        if prev_c <= 0 or c_close <= c_open:
            continue
        chg_pct = ((c_close - prev_c) / prev_c) * 100.0
        vol_ma20 = float(df["Volume"].iloc[-k - 20 : -k].mean())
        if vol_ma20 > 0 and chg_pct >= cfg["min_chg"] and (c_vol / vol_ma20) >= cfg["vol_mult"]:
            if c_vol > best_vol:
                best_vol = c_vol
                base_idx = -k

    if base_idx is None:
        return None

    base = df.iloc[base_idx]
    base_open = float(base["Open"])
    base_high = float(base["High"])
    base_vol = float(base["Volume"])
    base_mid = (base_open + base_high) / 2.0
    base_upper_third = base_high - (base_high - base_open) * 0.33
    base_date_str = df.index[base_idx].strftime("%m/%d")
    days_since = abs(base_idx) - 1

    if close < base_open:
        return None

    vol_dry_ratio = (curr_vol / base_vol) if base_vol > 0 else 1.0
    if vol_dry_ratio > cfg["dry_ratio"]:
        return None

    near_1st = (close >= base_mid and close <= base_upper_third * 1.02) or (abs(close - ma5) / ma5 <= 0.025)
    near_2nd = (base_open * 1.01 <= close <= base_mid * 1.02) or (abs(close - ma10) / ma10 <= 0.025)

    day_chg = ((close - open_p) / open_p) * 100 if open_p > 0 else 0.0
    if day_chg <= -3.5:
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
    reward = max(0.0, target_price - close)
    rr_ratio = round(reward / risk, 2)
    risk_pct = round((risk / close) * 100, 1)

    return {
        "tag": "기준봉눌림",
        "zone": zone,
        "base_date": base_date_str,
        "days_since": days_since,
        "base_open": round_to_krx_tick(base_open),
        "base_mid": round_to_krx_tick(base_mid),
        "base_high": round_to_krx_tick(base_high),
        "vol_dry_pct": round(vol_dry_ratio * 100, 1),
        "stop_loss": stop_loss,
        "risk_pct": risk_pct,
        "target_price": target_price,
        "rr_ratio": rr_ratio,
        "reasons": f"기준봉({base_date_str}, +{days_since}일) {zone} 지지 · 거래량 {vol_dry_ratio * 100:.0f}%로 감소",
    }


def run_base_candle_backtest(
    df_ind: pd.DataFrame,
    market_name: str,
    index_dict: dict,
    lookback_days: int = 250,
    hold_days: int = 3,
    use_market_filter: bool = True,
    cooldown_days: int = 3,
    sensitivity: str = "보통",
):
    FEE_RATE = 0.0025
    if len(df_ind) < 40:
        return [], {"message": "백테스팅에 필요한 최소 일봉(40일 이상)이 부족합니다."}

    trades = []
    start_idx = max(30, len(df_ind) - lookback_days)
    end_idx = len(df_ind) - hold_days - 1
    last_entry_idx = -999

    for i in range(start_idx, end_idx):
        if i - last_entry_idx < cooldown_days:
            continue
        if use_market_filter and not is_market_bullish(market_name, index_dict, ref_date=df_ind.index[i]):
            continue

        sub_df = df_ind.iloc[: i + 1]
        res = evaluate_base_candle_pullback(sub_df, sensitivity=sensitivity)
        if not res:
            continue

        entry_idx = i + 1
        entry_date = df_ind.index[entry_idx].strftime("%Y-%m-%d")
        entry_price = float(df_ind["Open"].iloc[entry_idx])
        if entry_price <= 0:
            continue

        stop_loss = res["stop_loss"]
        target_price = res["target_price"]
        if entry_price <= stop_loss:
            continue
        if entry_price >= target_price:
            target_price = round_to_krx_tick(entry_price * 1.05)

        exit_price = float(df_ind["Close"].iloc[entry_idx + hold_days])
        exit_date = df_ind.index[entry_idx + hold_days].strftime("%Y-%m-%d")
        exit_reason = f"만기({hold_days}일)"

        for j in range(entry_idx, entry_idx + hold_days + 1):
            day_low = float(df_ind["Low"].iloc[j])
            day_high = float(df_ind["High"].iloc[j])

            if day_low <= stop_loss:
                exit_price = stop_loss
                exit_date = df_ind.index[j].strftime("%Y-%m-%d")
                exit_reason = "손절(기준봉시가)"
                break

            if day_high >= target_price:
                exit_price = target_price
                exit_date = df_ind.index[j].strftime("%Y-%m-%d")
                exit_reason = "익절(전고점/목표가)"
                break

        net_return = (exit_price - entry_price) / entry_price - FEE_RATE
        trades.append({
            "진입일": entry_date,
            "기준봉일자": res["base_date"],
            "타점구간": res["zone"],
            "거래량비율(%)": res["vol_dry_pct"],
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
        return [], {"message": f"최근 {lookback_days}거래일 내 조건(민감도:{sensitivity})에 포착된 기준봉 눌림목 매매가 없습니다."}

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
    sensitivity: str = "보통",
):
    FEE_RATE = 0.0025
    selected_types = selected_types or ["눌림목", "POC돌파", "낙폭반등"]
    if len(df_ind) < 90:
        return [], {"message": "백테스팅에 필요한 최소 일봉(90일 이상)이 부족합니다."}, pd.DataFrame()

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
        res = evaluate_entry_timing(sub_df, vp_lookback=120, use_atr=use_atr, sensitivity=sensitivity)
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
    gain = delta.where(delta > 0, 0).ewm(alpha=1 / 14, adjust=False).mean().iloc[-1]
    loss = (-delta.where(delta < 0, 0)).ewm(alpha=1 / 14, adjust=False).mean().iloc[-1]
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
    return signals, {"MACD": curr["MACD"], "MACD_Signal": curr["MACD_Signal"], "ADX": curr["ADX"], "Plus_DI": curr["Plus_DI"], "Minus_DI": curr["Minus_DI"], "Stoch_K": curr["Stoch_K"], "Stoch_D": curr["Stoch_D"], "RSI": curr["RSI"], "RSI_Signal": curr["RSI_Signal"], "Drawdown_20": curr["Drawdown_20"], "Low_3": curr["Low_3"], "Vol_Ratio5": curr["Vol_Ratio5"]}


def collect_entry_markers(
    df: pd.DataFrame,
    market_name: str = "KOSPI",
    index_dict: dict = None,
    use_market_filter: bool = False,
    vp_lookback: int = 120,
    cooldown_days: int = 5,
    sensitivity: str = "보통",
    include_sell: bool = True,
    hold_days: int = 5,
):
    markers = []
    if df is None or len(df) < 65:
        return markers

    color_map = {
        "기준봉": "#f59e0b",
        "눌림목": "#16a34a",
        "POC돌파": "#e53935",
        "낙폭반등": "#7c3aed",
    }

    sell_by_idx = {}
    last_idx = -999
    start_idx = 65
    for i in range(start_idx, len(df)):
        if i - last_idx < cooldown_days:
            continue
        if use_market_filter and index_dict:
            if not is_market_bullish(market_name, index_dict, ref_date=df.index[i]):
                continue
        sub_df = df.iloc[: i + 1]
        bc_res = evaluate_base_candle_pullback(sub_df, sensitivity=sensitivity)
        res = evaluate_entry_timing(sub_df, vp_lookback=vp_lookback, use_atr=True, sensitivity=sensitivity)

        tags = []
        ref_stop = None
        ref_target = None
        if bc_res:
            tags.append("기준봉")
            ref_stop = bc_res["stop_loss"]
            ref_target = bc_res["target_price"]
        if res:
            tags.extend(res["tag_list"])
            ref_stop = res["stop_loss"] if ref_stop is None else min(ref_stop, res["stop_loss"])
            ref_target = res["target_price"] if ref_target is None else max(ref_target, res["target_price"])

        if not tags:
            continue

        first_tag = tags[0]
        label = "+".join(tags) if len(tags) > 1 else ("기준봉눌림" if first_tag == "기준봉" else first_tag)
        t_str = df.index[i].strftime("%Y-%m-%d")
        markers.append({
            "time": t_str,
            "position": "belowBar",
            "color": color_map.get(first_tag, "#16a34a"),
            "shape": "arrowUp",
            "size": 1,
            "text": label,
        })
        last_idx = i

        if include_sell and (i + 1 < len(df)):
            exit_idx = min(len(df) - 1, i + hold_days)
            exit_lbl = f"매도({hold_days}일)"
            exit_color = "#2563eb"
            for j in range(i + 1, exit_idx + 1):
                if ref_stop is not None and float(df["Low"].iloc[j]) <= ref_stop:
                    exit_idx = j
                    exit_lbl = "손절청산"
                    exit_color = "#475569"
                    break
                if ref_target is not None and float(df["High"].iloc[j]) >= ref_target:
                    exit_idx = j
                    exit_lbl = "목표청산"
                    exit_color = "#0284c7"
                    break
            sell_by_idx[exit_idx] = (exit_lbl, exit_color)

    if include_sell:
        for i in range(1, len(df)):
            curr = df.iloc[i]
            prev = df.iloc[i - 1]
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

    start_idx = max(1, len(df) - 250)
    for i in range(start_idx, len(df)):
        curr = df.iloc[i]
        prev = df.iloc[i - 1]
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


def render_mts_lightweight_chart(
    df: pd.DataFrame,
    market_name: str = "KOSPI",
    index_dict: dict = None,
    visible_bars: int = 125,
    show_opts: list = None,
    inv_df: pd.DataFrame = None,
    sensitivity: str = "보통",
):
    show_opts = show_opts if show_opts is not None else ALL_CHART_OPTS
    show_ma = "이평선(5·10·20·60)" in show_opts
    show_bb = "볼린저밴드" in show_opts
    show_hma = "HMA" in show_opts
    show_vp = "반투명 매물대(POC)" in show_opts
    show_entry = "진입타점 마커" in show_opts
    show_sell = "매도타점 마커" in show_opts
    show_ind_arrows = "보조지표 화살표" in show_opts
    show_tooltip = "정보창 툴팁" in show_opts

    show_rsi = "RSI" in show_opts
    show_macd = "MACD" in show_opts
    show_stoch = "스토캐스틱" in show_opts
    show_adx = "ADX" in show_opts
    show_supply_opt = "수급(외인·기관)" in show_opts

    frgn_map, orgn_map = {}, {}
    if inv_df is not None and not inv_df.empty and "stck_bsop_date" in inv_df.columns:
        for _, ir in inv_df.iterrows():
            raw_dt = str(ir.get("stck_bsop_date", "")).strip()
            if len(raw_dt) == 8:
                t_key = f"{raw_dt[:4]}-{raw_dt[4:6]}-{raw_dt[6:8]}"
                try:
                    frgn_map[t_key] = int(pd.to_numeric(ir.get("frgn_ntby_qty", 0), errors="coerce") or 0)
                except Exception:
                    pass
                try:
                    orgn_map[t_key] = int(pd.to_numeric(ir.get("orgn_ntby_qty", 0), errors="coerce") or 0)
                except Exception:
                    pass

    has_supply = show_supply_opt and (len(frgn_map) > 0 or len(orgn_map) > 0)

    candles, buy_vols, sell_vols = [], [], []
    ma5_d, ma10_d, ma20_d, ma60_d, bb_u_d, bb_l_d, hma_d = [], [], [], [], [], [], []
    rsi_d, rsi_sig_d = [], []
    macd_d, macd_sig_d, macd_hist_d = [], [], []
    stoch_k_d, stoch_d_d = [], []
    adx_d, pdi_d, mdi_d = [], [], []
    frgn_d, orgn_d = [], []

    for ts, row in df.iterrows():
        t_str = ts.strftime("%Y-%m-%d")
        o, h, l, c, v = float(row["Open"]), float(row["High"]), float(row["Low"]), float(row["Close"]), float(row["Volume"])
        candles.append({"time": t_str, "open": round(o), "high": round(h), "low": round(l), "close": round(c)})

        rng = h - l
        buy_ratio = (c - l) / rng if rng > 0 else (1.0 if c >= o else 0.0)
        buy_ratio = max(0.0, min(1.0, buy_ratio))
        buy_v = round(v * buy_ratio)
        sell_vols.append({"time": t_str, "value": round(v), "color": "rgba(30, 136, 229, 0.55)"})
        buy_vols.append({"time": t_str, "value": buy_v, "color": "rgba(229, 57, 53, 0.72)"})

        ma5_d.append({"time": t_str, "value": round(float(row["MA5"]))} if pd.notna(row["MA5"]) else {"time": t_str})
        ma10_d.append({"time": t_str, "value": round(float(row["MA10"]))} if pd.notna(row["MA10"]) else {"time": t_str})
        ma20_d.append({"time": t_str, "value": round(float(row["MA20"]))} if pd.notna(row["MA20"]) else {"time": t_str})
        ma60_d.append({"time": t_str, "value": round(float(row["MA60"]))} if pd.notna(row["MA60"]) else {"time": t_str})
        bb_u_d.append({"time": t_str, "value": round(float(row["BB_Upper"]))} if pd.notna(row["BB_Upper"]) else {"time": t_str})
        bb_l_d.append({"time": t_str, "value": round(float(row["BB_Lower"]))} if pd.notna(row["BB_Lower"]) else {"time": t_str})
        if pd.notna(row["HMA"]):
            hma_d.append({"time": t_str, "value": round(float(row["HMA"])), "color": "#00b050" if bool(row["HMA_Up"]) else "#0066ff"})
        else:
            hma_d.append({"time": t_str})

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

    all_pos_markers = collect_entry_markers(
        df,
        market_name=market_name,
        index_dict=index_dict,
        use_market_filter=False,
        vp_lookback=120,
        cooldown_days=5,
        sensitivity=sensitivity,
        include_sell=show_sell,
        hold_days=5,
    ) if (show_entry or show_sell) else []

    markers = [
        m for m in all_pos_markers
        if (m["position"] == "belowBar" and show_entry) or (m["position"] == "aboveBar" and show_sell)
    ]

    if show_ind_arrows:
        rsi_markers, macd_markers, stoch_markers, adx_markers = collect_indicator_markers(df)
    else:
        rsi_markers, macd_markers, stoch_markers, adx_markers = [], [], [], []

    total_bars = len(candles)
    from_idx = max(0, total_bars - visible_bars)

    active_panes = []
    if show_rsi:
        active_panes.append("rsi")
    if show_macd:
        active_panes.append("macd")
    if show_stoch:
        active_panes.append("stoch")
    if show_adx:
        active_panes.append("adx")
    if has_supply:
        active_panes.extend(["frgn", "orgn"])

    last_pane = active_panes[-1] if active_panes else "main"
    total_height = 460
    for p in active_panes:
        total_height += 135 if p in ("frgn", "orgn") else 160

    bottom_style = "border-bottom: 1px solid #e5e9f0; border-radius: 0 0 8px 8px;"

    panes_html = ""
    if show_rsi:
        b = bottom_style if last_pane == "rsi" else ""
        panes_html += f'<div class="pane-title">RSI / Signal <span id="v-rsi" style="font-weight:500; margin-left:6px;"></span></div><div id="rsi-chart" class="chart-box" style="height: 135px; {b}"></div>\n'
    if show_macd:
        b = bottom_style if last_pane == "macd" else ""
        panes_html += f'<div class="pane-title">MACD <span id="v-macd" style="font-weight:500; margin-left:6px;"></span></div><div id="macd-chart" class="chart-box" style="height: 135px; {b}"></div>\n'
    if show_stoch:
        b = bottom_style if last_pane == "stoch" else ""
        panes_html += f'<div class="pane-title">스토캐스틱 Slow <span id="v-stoch" style="font-weight:500; margin-left:6px;"></span></div><div id="stoch-chart" class="chart-box" style="height: 135px; {b}"></div>\n'
    if show_adx:
        b = bottom_style if last_pane == "adx" else ""
        panes_html += f'<div class="pane-title">ADX / +DI / -DI <span id="v-adx" style="font-weight:500; margin-left:6px;"></span></div><div id="adx-chart" class="chart-box" style="height: 135px; {b}"></div>\n'
    if has_supply:
        panes_html += f'<div class="pane-title">외국인 순매수(주) <span id="v-frgn" style="font-weight:500; margin-left:6px;"></span></div><div id="frgn-chart" class="chart-box" style="height: 115px;"></div>\n'
        panes_html += f'<div class="pane-title">기관 순매수(주) <span id="v-orgn" style="font-weight:500; margin-left:6px;"></span></div><div id="orgn-chart" class="chart-box" style="height: 115px; {bottom_style}"></div>\n'

    main_wrap_bottom = "border-bottom: 1px solid #e5e9f0; border-radius: 8px;" if last_pane == "main" else "border-radius: 8px 8px 0 0;"

    html = f"""
    <!DOCTYPE html>
    <html>
    <head>
      <meta name="viewport" content="width=device-width, initial-scale=1.0, maximum-scale=1.0, user-scalable=no">
      <script src="https://unpkg.com/lightweight-charts@4.2.0/dist/lightweight-charts.standalone.production.js"></script>
      <style>
        body {{ margin: 0; padding: 0; background: #ffffff; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; }}
        .pane-title {{
          font-size: 11px; font-weight: 700; color: #475569; background: #f8fafc;
          padding: 3px 8px; border-left: 1px solid #e5e9f0; border-right: 1px solid #e5e9f0;
          border-top: 1px solid #e5e9f0;
        }}
        .up {{ color: #e53935; font-weight: 700; }}
        .dn {{ color: #1e88e5; font-weight: 700; }}
        .chart-wrap {{
          position: relative; width: 100%; border-left: 1px solid #e5e9f0; border-right: 1px solid #e5e9f0;
          border-top: 1px solid #e5e9f0; {main_wrap_bottom} overflow: hidden;
        }}
        #main-legend {{
          position: absolute; top: 6px; left: 8px; z-index: 10; font-size: 10px;
          color: #475569; pointer-events: none; background: rgba(255,255,255,0.78);
          padding: 2px 6px; border-radius: 4px;
        }}
        #mts-tooltip {{
          position: absolute; top: 28px; left: 10px; z-index: 20; display: none;
          min-width: 185px; background: rgba(20, 24, 31, 0.88); color: #f8fafc;
          border-radius: 6px; padding: 8px 10px; font-size: 11px; line-height: 1.45;
          box-shadow: 0 4px 14px rgba(0,0,0,0.28); backdrop-filter: blur(4px); pointer-events: auto;
        }}
        #mts-tooltip .tt-head {{
          display: flex; justify-content: space-between; align-items: center;
          font-weight: 700; font-size: 11px; color: #e2e8f0;
          border-bottom: 1px solid rgba(255,255,255,0.16); padding-bottom: 3px; margin-bottom: 4px;
        }}
        #mts-tooltip .tt-close {{ cursor: pointer; color: #94a3b8; font-size: 13px; padding: 0 2px; }}
        #mts-tooltip .tt-row {{ display: flex; justify-content: space-between; gap: 10px; font-variant-numeric: tabular-nums; }}
        #mts-tooltip .tt-lbl {{ color: #cbd5e1; }}
        #mts-tooltip .tt-sec {{
          color: #94a3b8; font-size: 10px; margin-top: 4px;
          border-top: 1px solid rgba(255,255,255,0.10); padding-top: 3px; font-weight: 600;
        }}
        #mts-tooltip .tt-up {{ color: #ff6b6b; font-weight: 700; }}
        #mts-tooltip .tt-dn {{ color: #60a5fa; font-weight: 700; }}
        #vp-canvas {{ position: absolute; top: 0; left: 0; width: 100%; height: 100%; pointer-events: none; z-index: 1; }}
        #main-chart {{ position: relative; z-index: 2; width: 100%; height: 440px; }}
        .chart-box {{ width: 100%; border-left: 1px solid #e5e9f0; border-right: 1px solid #e5e9f0; }}
        a#tv-attr-logo, [class*="attribution"] {{ display: none !important; visibility: hidden !important; }}
      </style>
    </head>
    <body>
      <div class="chart-wrap" style="height: 440px;">
        <div id="main-legend">
          <span style="color:#ff8f00;">■</span>5
          <span style="color:#00897b;">■</span>10
          <span style="color:#d81b60;">■</span>20
          <span style="color:#5e35b1;">■</span>60
          <span style="color:#64748b;">■</span>BB(20,2)
        </div>
        <div id="mts-tooltip">
          <div class="tt-head">
            <span id="tt-date">-</span>
            <span class="tt-close" id="tt-close">×</span>
          </div>
          <div id="tt-body"></div>
        </div>
        <canvas id="vp-canvas"></canvas>
        <div id="main-chart"></div>
      </div>
      {panes_html}

      <script>
        const candles = {json.dumps(candles)};
        const sellVols = {json.dumps(sell_vols)};
        const buyVols = {json.dumps(buy_vols)};
        const markers = {json.dumps(markers)};
        const rsiMarkers = {json.dumps(rsi_markers)};
        const macdMarkers = {json.dumps(macd_markers)};
        const stochMarkers = {json.dumps(stoch_markers)};
        const adxMarkers = {json.dumps(adx_markers)};
        const showVP = {'true' if show_vp else 'false'};
        const showTooltip = {'true' if show_tooltip else 'false'};
        const showRsi = {'true' if show_rsi else 'false'};
        const showMacd = {'true' if show_macd else 'false'};
        const showStoch = {'true' if show_stoch else 'false'};
        const showAdx = {'true' if show_adx else 'false'};
        const hasSupply = {'true' if has_supply else 'false'};
        const lastPane = {json.dumps(last_pane)};

        const ma5Data = {json.dumps(ma5_d)};
        const ma10Data = {json.dumps(ma10_d)};
        const ma20Data = {json.dumps(ma20_d)};
        const ma60Data = {json.dumps(ma60_d)};
        const bbUpperData = {json.dumps(bb_u_d)};
        const bbLowerData = {json.dumps(bb_l_d)};
        const hmaData = {json.dumps(hma_d)};
        const rsiData = {json.dumps(rsi_d)};
        const rsiSigData = {json.dumps(rsi_sig_d)};
        const macdData = {json.dumps(macd_d)};
        const macdSigData = {json.dumps(macd_sig_d)};
        const macdHistData = {json.dumps(macd_hist_d)};
        const stochKData = {json.dumps(stoch_k_d)};
        const stochDData = {json.dumps(stoch_d_d)};
        const adxData = {json.dumps(adx_d)};
        const pdiData = {json.dumps(pdi_d)};
        const mdiData = {json.dumps(mdi_d)};
        const frgnData = {json.dumps(frgn_d)};
        const orgnData = {json.dumps(orgn_d)};

        const baseOpts = (el, showTime, transparentBg = false) => ({{
          width: el.clientWidth,
          height: el.clientHeight,
          layout: {{
            background: {{ type: 'solid', color: transparentBg ? 'transparent' : '#ffffff' }},
            textColor: '#334155',
            fontSize: 10,
            attributionLogo: false,
          }},
          grid: {{ vertLines: {{ color: '#f1f5f9' }}, horzLines: {{ color: '#f1f5f9' }} }},
          crosshair: {{
            mode: LightweightCharts.CrosshairMode.Normal,
            vertLine: {{ visible: true, labelVisible: showTime }},
            horzLine: {{ visible: true, labelVisible: true }},
          }},
          rightPriceScale: {{ borderColor: '#e2e8f0', minimumWidth: 72 }},
          timeScale: {{ borderColor: '#e2e8f0', visible: showTime, timeVisible: false, rightOffset: 6 }},
          handleScroll: {{ mouseWheel: true, pressedMouseMove: true, horzTouchDrag: true, vertTouchDrag: false }},
          handleScale: {{ axisPressedMouseMove: true, mouseWheel: true, pinch: true }},
        }});

        const mainEl = document.getElementById('main-chart');
        const mainChart = LightweightCharts.createChart(mainEl, baseOpts(mainEl, lastPane === 'main', true));
        mainChart.priceScale('right').applyOptions({{ scaleMargins: {{ top: 0.08, bottom: 0.25 }} }});

        const candleSeries = mainChart.addCandlestickSeries({{
          upColor: '#e53935', downColor: '#1e88e5',
          borderUpColor: '#e53935', borderDownColor: '#1e88e5',
          wickUpColor: '#e53935', wickDownColor: '#1e88e5',
        }});
        candleSeries.setData(candles);
        if (markers.length) candleSeries.setMarkers(markers);

        const totalVolSeries = mainChart.addHistogramSeries({{ priceFormat: {{ type: 'volume' }}, priceScaleId: 'vol', lastValueVisible: false }});
        const buyVolSeries = mainChart.addHistogramSeries({{ priceFormat: {{ type: 'volume' }}, priceScaleId: 'vol', priceLineVisible: false, lastValueVisible: false }});
        mainChart.priceScale('vol').applyOptions({{ scaleMargins: {{ top: 0.80, bottom: 0.0 }} }});
        totalVolSeries.setData(sellVols);
        buyVolSeries.setData(buyVols);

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
          const w = mainEl.clientWidth;
          const h = mainEl.clientHeight;
          vpCanvas.width = w;
          vpCanvas.height = h;
          const ctx = vpCanvas.getContext('2d');
          ctx.clearRect(0, 0, w, h);

          if (!showVP || !candles.length) {{
            if (pocLine) {{ candleSeries.removePriceLine(pocLine); pocLine = null; }}
            return;
          }}

          const range = mainChart.timeScale().getVisibleLogicalRange();
          const startIdx = range ? Math.max(0, Math.floor(range.from)) : 0;
          const endIdx = range ? Math.min(candles.length - 1, Math.ceil(range.to)) : candles.length - 1;
          if (endIdx <= startIdx) return;

          let minP = Infinity, maxP = -Infinity;
          for (let i = startIdx; i <= endIdx; i++) {{
            if (candles[i].low < minP) minP = candles[i].low;
            if (candles[i].high > maxP) maxP = candles[i].high;
          }}
          if (!isFinite(minP) || !isFinite(maxP) || minP >= maxP) return;

          const bins = 20;
          const step = (maxP - minP) / bins;
          const volBins = new Array(bins).fill(0);
          for (let i = startIdx; i <= endIdx; i++) {{
            const c = candles[i];
            const v = sellVols[i] ? sellVols[i].value : 0;
            const tp = (c.high + c.low + c.close) / 3.0;
            let bIdx = Math.floor((tp - minP) / step);
            bIdx = Math.max(0, Math.min(bins - 1, bIdx));
            volBins[bIdx] += v;
          }}

          let maxV = 0, pocIdx = 0;
          for (let b = 0; b < bins; b++) {{
            if (volBins[b] > maxV) {{ maxV = volBins[b]; pocIdx = b; }}
          }}
          if (maxV <= 0) return;

          const priceAxisW = 72;
          const plotRight = w - priceAxisW;
          const maxBarW = Math.min(plotRight * 0.28, 160);

          for (let b = 0; b < bins; b++) {{
            const lowP = minP + b * step;
            const highP = lowP + step;
            const yTop = candleSeries.priceToCoordinate(highP);
            const yBot = candleSeries.priceToCoordinate(lowP);
            if (yTop === null || yBot === null) continue;
            const rectY = Math.min(yTop, yBot);
            const rectH = Math.max(1.5, Math.abs(yBot - yTop) - 1);
            const barW = (volBins[b] / maxV) * maxBarW;
            ctx.fillStyle = (b === pocIdx) ? 'rgba(99, 102, 241, 0.28)' : 'rgba(148, 163, 184, 0.18)';
            ctx.fillRect(plotRight - barW, rectY, barW, rectH);
          }}

          const pocPrice = minP + (pocIdx + 0.5) * step;
          if (pocLine) {{ candleSeries.removePriceLine(pocLine); }}
          pocLine = candleSeries.createPriceLine({{
            price: pocPrice,
            color: 'rgba(100, 116, 139, 0.55)',
            lineWidth: 1,
            lineStyle: 2,
            axisLabelVisible: true,
            title: '',
          }});
        }}

        const chartInfos = [
          {{ chart: mainChart, series: candleSeries, el: mainEl, data: candles }},
        ];

        if (showRsi) {{
          const rsiEl = document.getElementById('rsi-chart');
          const rsiChart = LightweightCharts.createChart(rsiEl, baseOpts(rsiEl, lastPane === 'rsi'));
          const rsiS = rsiChart.addLineSeries({{ color: '#7e57c2', lineWidth: 1.4, priceLineVisible: false, crosshairMarkerVisible: false }});
          rsiS.setData(rsiData);
          if (rsiMarkers.length) rsiS.setMarkers(rsiMarkers);
          rsiChart.addLineSeries({{ color: '#ff8f00', lineWidth: 1.2, priceLineVisible: false, lastValueVisible: false, crosshairMarkerVisible: false }}).setData(rsiSigData);
          rsiS.createPriceLine({{ price: 70, color: 'rgba(229,57,53,0.45)', lineWidth: 1, lineStyle: 2, axisLabelVisible: false }});
          rsiS.createPriceLine({{ price: 30, color: 'rgba(22,163,74,0.55)', lineWidth: 1, lineStyle: 2, axisLabelVisible: false }});
          chartInfos.push({{ chart: rsiChart, series: rsiS, el: rsiEl, data: rsiData }});
        }}

        if (showMacd) {{
          const macdEl = document.getElementById('macd-chart');
          const macdChart = LightweightCharts.createChart(macdEl, baseOpts(macdEl, lastPane === 'macd'));
          macdChart.addHistogramSeries({{ priceLineVisible: false, lastValueVisible: false }}).setData(macdHistData);
          const macdS = macdChart.addLineSeries({{ color: '#e53935', lineWidth: 1.3, priceLineVisible: false, crosshairMarkerVisible: false }});
          macdS.setData(macdData);
          if (macdMarkers.length) macdS.setMarkers(macdMarkers);
          macdChart.addLineSeries({{ color: '#1e88e5', lineWidth: 1.2, priceLineVisible: false, lastValueVisible: false, crosshairMarkerVisible: false }}).setData(macdSigData);
          chartInfos.push({{ chart: macdChart, series: macdS, el: macdEl, data: macdData }});
        }}

        if (showStoch) {{
          const stochEl = document.getElementById('stoch-chart');
          const stochChart = LightweightCharts.createChart(stochEl, baseOpts(stochEl, lastPane === 'stoch'));
          const stochKS = stochChart.addLineSeries({{ color: '#e53935', lineWidth: 1.3, priceLineVisible: false, crosshairMarkerVisible: false }});
          stochKS.setData(stochKData);
          if (stochMarkers.length) stochKS.setMarkers(stochMarkers);
          stochChart.addLineSeries({{ color: '#1e88e5', lineWidth: 1.2, priceLineVisible: false, lastValueVisible: false, crosshairMarkerVisible: false }}).setData(stochDData);
          stochKS.createPriceLine({{ price: 80, color: 'rgba(229,57,53,0.45)', lineWidth: 1, lineStyle: 2, axisLabelVisible: false }});
          stochKS.createPriceLine({{ price: 20, color: 'rgba(22,163,74,0.55)', lineWidth: 1, lineStyle: 2, axisLabelVisible: false }});
          chartInfos.push({{ chart: stochChart, series: stochKS, el: stochEl, data: stochKData }});
        }}

        if (showAdx) {{
          const adxEl = document.getElementById('adx-chart');
          const adxChart = LightweightCharts.createChart(adxEl, baseOpts(adxEl, lastPane === 'adx'));
          const adxS = adxChart.addLineSeries({{ color: '#ff8f00', lineWidth: 1.3, priceLineVisible: false, crosshairMarkerVisible: false }});
          adxS.setData(adxData);
          const pdiS = adxChart.addLineSeries({{ color: '#e53935', lineWidth: 1.2, priceLineVisible: false, lastValueVisible: false, crosshairMarkerVisible: false }});
          pdiS.setData(pdiData);
          if (adxMarkers.length) pdiS.setMarkers(adxMarkers);
          adxChart.addLineSeries({{ color: '#1e88e5', lineWidth: 1.2, priceLineVisible: false, lastValueVisible: false, crosshairMarkerVisible: false }}).setData(mdiData);
          chartInfos.push({{ chart: adxChart, series: adxS, el: adxEl, data: adxData }});
        }}

        if (hasSupply) {{
          const frgnEl = document.getElementById('frgn-chart');
          const frgnChart = LightweightCharts.createChart(frgnEl, baseOpts(frgnEl, false));
          const frgnS = frgnChart.addHistogramSeries({{ priceFormat: {{ type: 'volume' }}, priceLineVisible: false, lastValueVisible: true }});
          frgnS.setData(frgnData);
          chartInfos.push({{ chart: frgnChart, series: frgnS, el: frgnEl, data: frgnData }});

          const orgnEl = document.getElementById('orgn-chart');
          const orgnChart = LightweightCharts.createChart(orgnEl, baseOpts(orgnEl, true));
          const orgnS = orgnChart.addHistogramSeries({{ priceFormat: {{ type: 'volume' }}, priceLineVisible: false, lastValueVisible: true }});
          orgnS.setData(orgnData);
          chartInfos.push({{ chart: orgnChart, series: orgnS, el: orgnEl, data: orgnData }});
        }}

        let isSyncingRange = false;
        chartInfos.forEach(({{ chart }}) => {{
          chart.timeScale().subscribeVisibleLogicalRangeChange((range) => {{
            if (isSyncingRange || !range) return;
            isSyncingRange = true;
            chartInfos.forEach((other) => {{
              if (other.chart !== chart) other.chart.timeScale().setVisibleLogicalRange(range);
            }});
            isSyncingRange = false;
            requestAnimationFrame(drawVolumeProfile);
          }});
        }});

        if (candles.length > 0) {{
          mainChart.timeScale().setVisibleLogicalRange({{ from: {from_idx}, to: {total_bars - 1} + 3 }});
        }}
        setTimeout(drawVolumeProfile, 120);

        const fmt = (n) => n !== undefined && n !== null ? Number(n).toLocaleString('ko-KR') : '-';
        const byTime = (arr, t) => arr.find((x) => x.time === t);

        const ttEl = document.getElementById('mts-tooltip');
        const ttDate = document.getElementById('tt-date');
        const ttBody = document.getElementById('tt-body');
        document.getElementById('tt-close').addEventListener('click', () => {{
          ttEl.style.display = 'none';
        }});

        function pctStr(val, base) {{
          if (val === undefined || base === undefined || base === 0) return '';
          const p = ((val - base) / base) * 100;
          const cls = p > 0 ? 'tt-up' : (p < 0 ? 'tt-dn' : '');
          return `<span class="${{cls}}">${{p >= 0 ? '+' : ''}}${{p.toFixed(2)}}%</span>`;
        }}

        function updateTooltip(tStr, pointX) {{
          if (!showTooltip || !tStr) {{ ttEl.style.display = 'none'; return; }}
          const idx = candles.findIndex((x) => x.time === tStr);
          if (idx < 0) return;
          const c = candles[idx];
          const prevC = idx > 0 ? candles[idx - 1].close : c.open;
          const v = sellVols[idx];
          const prevV = idx > 0 && sellVols[idx - 1] ? sellVols[idx - 1].value : 0;

          const m5 = byTime(ma5Data, tStr), m10 = byTime(ma10Data, tStr);
          const m20 = byTime(ma20Data, tStr), m60 = byTime(ma60Data, tStr);
          const bbu = byTime(bbUpperData, tStr), bbl = byTime(bbLowerData, tStr);

          ttDate.innerText = tStr;
          let html = '';
          html += `<div class="tt-row"><span class="tt-lbl">종가</span><span>${{fmt(c.close)}} ${{pctStr(c.close, prevC)}}</span></div>`;
          html += `<div class="tt-row"><span class="tt-lbl">시가</span><span>${{fmt(c.open)}} ${{pctStr(c.open, prevC)}}</span></div>`;
          html += `<div class="tt-row"><span class="tt-lbl">고가</span><span>${{fmt(c.high)}} ${{pctStr(c.high, prevC)}}</span></div>`;
          html += `<div class="tt-row"><span class="tt-lbl">저가</span><span>${{fmt(c.low)}} ${{pctStr(c.low, prevC)}}</span></div>`;
          if (v) {{
            html += `<div class="tt-row"><span class="tt-lbl">거래량</span><span>${{fmt(v.value)}} ${{pctStr(v.value, prevV)}}</span></div>`;
          }}

          html += `<div class="tt-sec">주가이동평균</div>`;
          if (m5 && m5.value !== undefined) html += `<div class="tt-row"><span style="color:#ffb74d;">이평 5</span><span>${{fmt(m5.value)}}</span></div>`;
          if (m10 && m10.value !== undefined) html += `<div class="tt-row"><span style="color:#4db6ac;">이평 10</span><span>${{fmt(m10.value)}}</span></div>`;
          if (m20 && m20.value !== undefined) html += `<div class="tt-row"><span style="color:#f48fb1;">이평 20</span><span>${{fmt(m20.value)}}</span></div>`;
          if (m60 && m60.value !== undefined) html += `<div class="tt-row"><span style="color:#b39ddb;">이평 60</span><span>${{fmt(m60.value)}}</span></div>`;

          if ((bbu && bbu.value !== undefined) || (bbl && bbl.value !== undefined)) {{
            html += `<div class="tt-sec">Bollinger Band</div>`;
            if (bbu && bbu.value !== undefined) html += `<div class="tt-row"><span class="tt-lbl">BB_상한</span><span>${{fmt(bbu.value)}}</span></div>`;
            if (bbl && bbl.value !== undefined) html += `<div class="tt-row"><span class="tt-lbl">BB_하한</span><span>${{fmt(bbl.value)}}</span></div>`;
          }}

          ttBody.innerHTML = html;
          ttEl.style.display = 'block';

          const w = mainEl.clientWidth;
          if (pointX !== undefined && pointX < w * 0.5) {{
            ttEl.style.left = 'auto';
            ttEl.style.right = '82px';
          }} else {{
            ttEl.style.left = '10px';
            ttEl.style.right = 'auto';
          }}
        }}

        function updateAllInfo(tStr) {{
          if (!tStr && candles.length > 0) tStr = candles[candles.length - 1].time;

          if (showRsi) {{
            const r = byTime(rsiData, tStr), rs = byTime(rsiSigData, tStr);
            const el = document.getElementById('v-rsi');
            if (el && r && r.value !== undefined) el.innerHTML = `<span style="color:#7e57c2;">${{r.value}}</span>` + (rs && rs.value !== undefined ? ` / <span style="color:#ff8f00;">Sig ${{rs.value}}</span>` : '');
          }}
          if (showMacd) {{
            const mc = byTime(macdData, tStr), ms = byTime(macdSigData, tStr);
            const el = document.getElementById('v-macd');
            if (el && mc && mc.value !== undefined) el.innerHTML = `<span style="color:#e53935;">${{mc.value}}</span>` + (ms && ms.value !== undefined ? ` / <span style="color:#1e88e5;">Sig ${{ms.value}}</span>` : '');
          }}
          if (showStoch) {{
            const sk = byTime(stochKData, tStr), sd = byTime(stochDData, tStr);
            const el = document.getElementById('v-stoch');
            if (el && sk && sk.value !== undefined) el.innerHTML = `<span style="color:#e53935;">%K ${{sk.value}}</span>` + (sd && sd.value !== undefined ? ` / <span style="color:#1e88e5;">%D ${{sd.value}}</span>` : '');
          }}
          if (showAdx) {{
            const ax = byTime(adxData, tStr), pd = byTime(pdiData, tStr), md = byTime(mdiData, tStr);
            const el = document.getElementById('v-adx');
            if (el && ax && ax.value !== undefined) el.innerHTML = `<span style="color:#ff8f00;">ADX ${{ax.value}}</span>` + (pd && pd.value !== undefined ? ` / <span style="color:#e53935;">+DI ${{pd.value}}</span>` : '') + (md && md.value !== undefined ? ` / <span style="color:#1e88e5;">-DI ${{md.value}}</span>` : '');
          }}
          if (hasSupply) {{
            const fr = byTime(frgnData, tStr);
            const fEl = document.getElementById('v-frgn');
            if (fEl) fEl.innerHTML = fr && fr.value !== undefined ? `<span class="${{fr.value >= 0 ? 'up' : 'dn'}}">${{fr.value >= 0 ? '+' : ''}}${{fmt(fr.value)}}</span>` : '-';
            const og = byTime(orgnData, tStr);
            const oEl = document.getElementById('v-orgn');
            if (oEl) oEl.innerHTML = og && og.value !== undefined ? `<span class="${{og.value >= 0 ? 'up' : 'dn'}}">${{og.value >= 0 ? '+' : ''}}${{fmt(og.value)}}</span>` : '-';
          }}
        }}

        let isSyncingCrosshair = false;
        chartInfos.forEach(({{ chart }}) => {{
          chart.subscribeCrosshairMove((param) => {{
            if (isSyncingCrosshair) return;
            isSyncingCrosshair = true;
            if (!param || !param.time) {{
              chartInfos.forEach((other) => {{
                if (other.chart !== chart) other.chart.clearCrosshairPosition();
              }});
              updateAllInfo(null);
              updateTooltip(null);
            }} else {{
              const t = param.time;
              chartInfos.forEach((other) => {{
                if (other.chart !== chart) {{
                  const pt = byTime(other.data, t);
                  if (pt && pt.value !== undefined) {{
                    other.chart.setCrosshairPosition(pt.value, t, other.series);
                  }} else if (pt && pt.close !== undefined) {{
                    other.chart.setCrosshairPosition(pt.close, t, other.series);
                  }}
                }}
              }});
              updateAllInfo(t);
              updateTooltip(t, param.point ? param.point.x : undefined);
            }}
            isSyncingCrosshair = false;
          }});
        }});

        updateAllInfo(null);

        window.addEventListener('resize', () => {{
          chartInfos.forEach(({{ chart, el }}) => {{
            chart.applyOptions({{ width: el.clientWidth }});
          }});
          drawVolumeProfile();
        }});
      </script>
    </body>
    </html>
    """
    components.html(html, height=total_height + 20, scrolling=False)


def render_live_chart_section(
    code: str,
    ohlcv_df: pd.DataFrame,
    params: dict,
    market: str,
    index_dict: dict,
    timeframe: str,
    period_bars: int,
    show_opts: list,
    inv_df: pd.DataFrame,
    history_years: int,
    rsi_period: int,
    rsi_sig: int,
    stoch_k: int,
    stoch_smooth_k: int,
    stoch_d: int,
    sensitivity: str = "보통",
):
    df_live, live_time = apply_live_price_to_df(ohlcv_df, code)
    tf_ohlcv = resample_ohlcv(df_live, timeframe)
    tf_df = add_technical_indicators(tf_ohlcv, params)
    _, m_live = evaluate_rebound_signals(tf_df)
    _, bt_stats = analyze_past_rebound_patterns(tf_df, forward_days=5, target_pct=2.0)

    if live_time:
        st.caption(f"🟢 **차트 스냅샷 ({live_time} 체결 기준)** — 스크롤/확대 위치 유지를 위해 차트는 자동 새로고침되지 않습니다.")

    render_mts_lightweight_chart(
        tf_df,
        market_name=market,
        index_dict=index_dict,
        visible_bars=period_bars,
        show_opts=show_opts,
        inv_df=inv_df,
        sensitivity=sensitivity,
    )

    rsi_v = f"{m_live['RSI']:.1f}" if pd.notna(m_live.get("RSI")) else "-"
    sk_v = f"{m_live['Stoch_K']:.1f}" if pd.notna(m_live.get("Stoch_K")) else "-"
    sd_v = f"{m_live['Stoch_D']:.1f}" if pd.notna(m_live.get("Stoch_D")) else "-"
    adx_v = f"{m_live['ADX']:.1f}" if pd.notna(m_live.get("ADX")) else "-"
    hy_txt = "상장 전체" if history_years == 0 else f"{history_years}년"

    st.caption(
        f"📌 **현재 보조지표 요약:** "
        f"RSI({rsi_period}/{rsi_sig}) **{rsi_v}** | "
        f"스토캐({stoch_k},{stoch_smooth_k},{stoch_d}) %K **{sk_v}** / %D **{sd_v}** | "
        f"ADX **{adx_v}** | "
        f"타점 민감도 **{sensitivity}** | "
        f"과거 반등 승률({hy_txt}·5일) **{bt_stats['win_rate']:.1f}%**"
    )


@st.fragment(run_every=3)
def render_live_signal_banner(code: str, ohlcv_df: pd.DataFrame, params: dict, market: str, index_dict: dict, sensitivity: str = "보통"):
    df_live, live_time = apply_live_price_to_df(ohlcv_df, code)
    df_ind = add_technical_indicators(df_live, params)
    bc_live = evaluate_base_candle_pullback(df_ind, sensitivity=sensitivity)
    et_live = evaluate_entry_timing(df_ind, vp_lookback=120, use_atr=True, sensitivity=sensitivity)
    sigs, _ = evaluate_rebound_signals(df_ind)
    mkt_ok = is_market_bullish(market, index_dict)

    prefix = f"🟢 **[장중 실시간 {live_time} 기준]** " if live_time else "📅 **[종가 확정 기준]** "
    mkt_note = "" if mkt_ok else " *(주의: 현재 지수 20일선 하회 조정장)*"

    if bc_live:
        st.success(
            f"{prefix}🔥 **[2~3일 스윙] {bc_live['tag']} 포착!** {bc_live['reasons']} "
            f"| 손절가(기준봉시가) {bc_live['stop_loss']:,}원 (-{bc_live['risk_pct']}%) "
            f"| 1차목표가(전고점) {bc_live['target_price']:,}원 (손익비 1:{bc_live['rr_ratio']}){mkt_note}"
        )

    if et_live:
        st.success(
            f"{prefix}🎯 **실전 타점 포착 [{et_live['tags']} | 민감도:{sensitivity}]:** {et_live['reasons']} "
            f"| 손절가(ATR) {et_live['stop_loss']:,}원 (-{et_live['risk_pct']}%) "
            f"| 1차목표가 {et_live['target_price']:,}원 (손익비 1:{et_live['rr_ratio']}){mkt_note}"
        )
    elif (not bc_live) and sigs:
        st.info(f"{prefix}ℹ️ **보조 매수신호 ({len(sigs)}개):** " + " | ".join(sigs) + mkt_note)
    elif not bc_live:
        st.info(f"{prefix}현재 기준으로 실전 타점(기준봉눌림/눌림목/POC돌파/낙폭반등, 민감도:{sensitivity})이 포착되지 않았습니다.{mkt_note}")


@st.fragment(run_every=3)
def render_live_header(code, name, market, marcap, fallback_close, fallback_diff, fallback_pct):
    mgr = get_kis_manager()
    live = mgr["live_data"].get(code)
    now_ts = time.time()

    if live and (now_ts - live.get("ts", 0) < 5):
        price, diff, rate = live["price"], live["diff"], live["rate"]
        status_txt = f"KIS 실시간 ({live['time']})"
        badge_bg, badge_fg = "#dcfce7", "#15803d"
    else:
        p_info = fetch_kis_price_info(code) if (KIS_APP_KEY and KIS_APP_SECRET) else {}
        if p_info and p_info.get("stck_prpr"):
            price = int(p_info["stck_prpr"])
            diff = int(p_info.get("prdy_vrss", 0))
            rate = float(p_info.get("prdy_ctrt", 0.0))
            status_txt = "KIS REST 시세"
            badge_bg, badge_fg = "#e0f2fe", "#0369a1"
        else:
            price, diff, rate = fallback_close, fallback_diff, fallback_pct
            if not (KIS_APP_KEY and KIS_APP_SECRET):
                status_txt = "종가 기준"
                badge_bg, badge_fg = "#fef3c7", "#b45309"
            else:
                status_txt = "재연결 대기"
                badge_bg, badge_fg = "#f1f5f9", "#475569"

    chg_color = "#e53935" if diff > 0 else ("#1e88e5" if diff < 0 else "#424242")
    chg_sign = "▲" if diff > 0 else ("▼" if diff < 0 else "-")

    st.markdown(
        f"""
        <div style="display:flex; align-items:baseline; gap:10px; padding:6px 4px 8px 4px; border-bottom:2px solid #e8edf2; margin-bottom:10px; flex-wrap:wrap;">
            <span style="font-size:24px; font-weight:800; color:#111827;">{name}</span>
            <span style="font-size:13px; color:#6b7280;">{code} · {market} · 시총 {marcap:,}억</span>
            <span style='font-size:12px; background:{badge_bg}; color:{badge_fg}; padding:2px 8px; border-radius:999px; font-weight:700;'>● {status_txt}</span>
            <span style="font-size:22px; font-weight:800; color:{chg_color}; margin-left:auto;">{price:,}원</span>
            <span style="font-size:14px; font-weight:700; color:{chg_color};">{chg_sign} {abs(diff):,} ({rate:+.2f}%)</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


# --- 화면 구성 ---
st.title("📈 한국 주식 통합 분석기")

nav1, nav2, nav3 = st.columns(3)
with nav1:
    if st.button(
        "🏠 홈",
        type="primary" if st.session_state["current_page"] == "home" else "secondary",
        use_container_width=True,
    ):
        st.session_state["current_page"] = "home"
        st.rerun()
with nav2:
    if st.button(
        "📋 스캐너 결과",
        type="primary" if st.session_state["current_page"] == "scanner" else "secondary",
        use_container_width=True,
    ):
        st.session_state["current_page"] = "scanner"
        st.rerun()
with nav3:
    if st.button(
        f"📈 {st.session_state['selected_target']}",
        type="primary" if st.session_state["current_page"] == "detail" else "secondary",
        use_container_width=True,
    ):
        st.session_state["current_page"] = "detail"
        st.rerun()

df_krx = get_krx_list()
index_start = (datetime.now() - timedelta(days=365 * 3)).strftime("%Y-%m-%d")
market_indices = get_market_index_data(index_start)

# 스캐너 결과/종목 상세 화면 상단 현재가 요약 줄 + 홈 버튼
if st.session_state["current_page"] in ("detail", "scanner"):
    render_top_price_strip(st.session_state["selected_target"], df_krx)

with st.sidebar:
    st.header("👤 내 계정 (Supabase 영구 저장)")
    sb_url, sb_key = get_supabase_creds()
    if sb_url and sb_key:
        st.caption(f"🟢 클라우드 연결됨 · 현재: **{st.session_state['user_label']}**")
    else:
        st.caption("⚪ Supabase 키 미설정 (임시/로컬 저장)")

    with st.expander("아이디 전환 / 로그인", expanded=False):
        in_uid = st.text_input("아이디(닉네임)", placeholder="예: hajin", key="login_uid")
        in_pin = st.text_input("비밀번호(4자리 등)", type="password", placeholder="기억하기 쉬운 숫자", key="login_pin")
        lc1, lc2 = st.columns(2)
        with lc1:
            if st.button("불러오기", use_container_width=True):
                if in_uid.strip() and in_pin.strip():
                    new_id = make_user_key(in_uid, in_pin)
                    st.session_state["user_id"] = new_id
                    st.session_state["user_label"] = in_uid.strip()
                    st.session_state["user_settings"] = load_user_settings(new_id)
                    st.rerun()
        with lc2:
            if st.button("기본으로", use_container_width=True):
                st.session_state["user_id"] = "default"
                st.session_state["user_label"] = "기본(공용)"
                st.session_state["user_settings"] = load_user_settings("default")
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
        bc_scan_count = st.slider("스캔 대상 (거래대금 상위 N개)", 20, 150, 80, step=10, key="bc_scan_cnt")
        bc_min_amt_eok = st.number_input("최소 거래대금 (억 원)", min_value=0, max_value=5000, value=300, step=50, key="bc_min_amt")
        bc_use_mkt = st.checkbox("지수 20일선 상승장 필터 적용", value=True, key="bc_use_mkt")
        run_unified_btn = st.button("기준봉 눌림목 스캔 시작", type="primary", use_container_width=True)

    elif scan_mode == "🏆 최종 매수 가능 종목 (자동 검증)":
        pro_scan_count = st.slider("스캔 대상 (거래대금 상위 N개)", 20, 100, 40, step=10, key="pro_scan_cnt")
        pro_min_score = st.slider("최소 100점 스코어", 30, 80, 50, step=5, key="pro_min_sc")
        pro_min_win = st.slider("최소 백테스트 승률(%)", 30, 80, 50, step=5, key="pro_min_win")
        pro_min_pf = st.slider("최소 백테스트 손익비(PF)", 0.8, 3.0, 1.2, step=0.1, key="pro_min_pf")
        pro_use_mkt = st.checkbox("지수 20일선 상승장 필터 적용", value=True, key="pro_use_mkt")
        run_unified_btn = st.button("최종 매수 가능 종목 찾기", type="primary", use_container_width=True)

    elif scan_mode == "🎯 고승률 실전 타점 스캐너":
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
        sh_scan_count = st.slider("스캔 대상 (거래대금 상위 N개)", 20, 150, 80, step=10, key="sh_scan_cnt")
        sh_min_amt_eok = st.number_input("최소 거래대금 (억 원)", min_value=0, max_value=5000, value=200, step=50, key="sh_min_amt")
        run_unified_btn = st.button("차트 모양 스캔 시작", type="primary", use_container_width=True)

    st.divider()
    st.header("🔍 개별 종목 직접 분석")
    manual_target = st.text_input(
        "종목명 또는 6자리 코드 입력 (대소문자 무관)",
        value="",
        placeholder="예: naver, NAVER, 삼성, 005930",
        key="manual_search_input",
    )

    q = manual_target.strip()
    if q:
        q_lower = q.lower()
        name_series = df_krx["Name"].astype(str)
        code_series = df_krx["Code"].astype(str)
        matched_df = df_krx[
            name_series.str.lower().str.contains(q_lower, na=False, regex=False)
            | code_series.str.lower().str.contains(q_lower, na=False, regex=False)
        ].copy()

        if not matched_df.empty:
            matched_df["_exact"] = (name_series.loc[matched_df.index].str.lower() == q_lower) | (code_series.loc[matched_df.index] == q)
            matched_df["_prefix"] = name_series.loc[matched_df.index].str.lower().str.startswith(q_lower)
            matched_df = matched_df.sort_values(by=["_exact", "_prefix"], ascending=[False, False]).head(8)

            st.caption(f"비슷한 종목 ({len(matched_df)}개) — 클릭 시 바로 분석")
            for _, m_row in matched_df.iterrows():
                m_name = str(m_row["Name"])
                m_code = str(m_row["Code"])
                m_mkt = str(m_row["Market"]) if "Market" in m_row else ""
                if st.button(f"{m_name} ({m_code}) · {m_mkt}", key=f"pick_{m_code}", use_container_width=True):
                    st.session_state["selected_target"] = m_name
                    st.session_state["current_page"] = "detail"
                    st.rerun()
        else:
            st.caption("일치하는 종목이 없습니다.")

    if st.button("개별 종목 분석", use_container_width=True) and q:
        q_lower = q.lower()
        exact = df_krx[
            (df_krx["Name"].astype(str).str.lower() == q_lower)
            | (df_krx["Code"].astype(str).str.lower() == q_lower)
        ]
        if not exact.empty:
            st.session_state["selected_target"] = str(exact["Name"].iloc[0])
            st.session_state["current_page"] = "detail"
            st.rerun()
        else:
            partial = df_krx[
                df_krx["Name"].astype(str).str.lower().str.contains(q_lower, na=False, regex=False)
                | df_krx["Code"].astype(str).str.lower().str.contains(q_lower, na=False, regex=False)
            ]
            if not partial.empty:
                st.session_state["selected_target"] = str(partial["Name"].iloc[0])
                st.session_state["current_page"] = "detail"
                st.rerun()

    saved_s = st.session_state["user_settings"]
    uid = st.session_state["user_id"]

    st.divider()
    st.header("⚙️ 차트 및 지표 설정 (자동 저장)")
    sens_opts = ["느슨함", "보통", "엄격"]
    sens_idx = sens_opts.index(saved_s["entry_sensitivity"]) if saved_s["entry_sensitivity"] in sens_opts else 1
    entry_sensitivity = st.radio(
        "🎯 진입타점 민감도 (차트·스캐너·백테스트 공통)",
        sens_opts,
        index=sens_idx,
        horizontal=True,
        key="entry_sensitivity",
    )
    if entry_sensitivity != saved_s["entry_sensitivity"]:
        saved_s["entry_sensitivity"] = entry_sensitivity
        save_user_settings(saved_s, uid)

    hy_opts = [1, 2, 3, 5, 0]
    hy_idx = hy_opts.index(saved_s["history_years"]) if saved_s["history_years"] in hy_opts else 2
    history_years = st.selectbox(
        "차트 과거 데이터 조회 기간",
        hy_opts,
        index=hy_idx,
        format_func=lambda x: "상장 전체" if x == 0 else f"최근 {x}년",
    )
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

saved_s = st.session_state["user_settings"]
uid = st.session_state["user_id"]

kp_ok = is_market_bullish("KOSPI", market_indices)
kq_ok = is_market_bullish("KOSDAQ", market_indices)
st.caption(
    f"🧭 **현재 시장 지수(20일선):** "
    f"KOSPI {'🟢 상승장' if kp_ok else '🔴 조정장'} | "
    f"KOSDAQ {'🟢 상승장' if kq_ok else '🔴 조정장'} | "
    f"👤 계정: **{st.session_state['user_label']}**"
)

# --- 스캐너 실행 ---
if run_unified_btn:
    found = []
    chg_col = "ChangesRatio" if "ChangesRatio" in df_krx.columns else ("ChagesRatio" if "ChagesRatio" in df_krx.columns else None)

    if scan_mode == "🔥 2~3일 스윙 기준봉 눌림목":
        base_df = df_krx.copy()
        if "Amount" in base_df.columns:
            base_df = base_df[base_df["Amount"] >= bc_min_amt_eok * 1_0000_0000]
        base_df = base_df[~base_df["Name"].str.contains("스팩|ETN|ETF|리츠", na=False)]
        candidates = base_df.sort_values(by="Amount", ascending=False).head(bc_scan_count)

        start_bc_day = (datetime.now() - timedelta(days=120)).strftime("%Y-%m-%d")
        prog = st.progress(0, text="2~3일 스윙 기준봉 눌림목 스캔 중...")
        total = len(candidates)

        for idx, (_, row) in enumerate(candidates.iterrows()):
            b_code, b_name = row["Code"], row["Name"]
            b_mkt = row["Market"] if "Market" in row else "KOSPI"
            chg_val = round(float(row[chg_col]), 2) if chg_col and pd.notna(row[chg_col]) else 0.0

            if bc_use_mkt and not is_market_bullish(b_mkt, market_indices):
                prog.progress((idx + 1) / max(1, total), text=f"지수필터 제외: {b_name}")
                continue

            try:
                b_ohlcv = fdr.DataReader(b_code, start_bc_day)
                if not b_ohlcv.empty and len(b_ohlcv) >= 35:
                    df_b = add_technical_indicators(b_ohlcv, params)
                    b_res = evaluate_base_candle_pullback(df_b, sensitivity=entry_sensitivity)
                    if b_res:
                        found.append({
                            "종목명": b_name,
                            "시장": b_mkt,
                            "코드": b_code,
                            "타점구간": b_res["zone"],
                            "기준봉일자": b_res["base_date"],
                            "경과일": f"+{b_res['days_since']}일",
                            "거래량비율(%)": b_res["vol_dry_pct"],
                            "현재가": int(b_ohlcv["Close"].iloc[-1]),
                            "등락률(%)": chg_val,
                            "손절가(기준봉시가)": b_res["stop_loss"],
                            "1차목표가(전고점)": b_res["target_price"],
                            "손익비": b_res["rr_ratio"],
                        })
            except Exception:
                pass
            prog.progress((idx + 1) / max(1, total), text=f"기준봉 눌림 스캔 ({idx + 1}/{total}): {b_name}")
        prog.empty()
        st.session_state["unified_mode_label"] = f"🔥 2~3일 스윙 기준봉 눌림목 ({entry_sensitivity})"
        st.session_state["unified_results"] = (
            pd.DataFrame(found).sort_values(by=["거래량비율(%)", "손익비"], ascending=[True, False]).reset_index(drop=True)
            if found else pd.DataFrame()
        )

    elif scan_mode == "🏆 최종 매수 가능 종목 (자동 검증)":
        base_df = df_krx.copy()
        if "Amount" in base_df.columns:
            base_df = base_df[base_df["Amount"] >= 100 * 1_0000_0000]
        base_df = base_df[~base_df["Name"].str.contains("스팩|ETN|ETF|리츠", na=False)]
        candidates = base_df.sort_values(by="Amount", ascending=False).head(pro_scan_count)

        start_pro_day = (datetime.now() - timedelta(days=400)).strftime("%Y-%m-%d")
        prog = st.progress(0, text="5단계 조건(타점+수급+화살표+백테스팅) 자동 검증 중...")
        total = len(candidates)

        for idx, (_, row) in enumerate(candidates.iterrows()):
            p_code, p_name = row["Code"], row["Name"]
            p_mkt = row["Market"] if "Market" in row else "KOSPI"
            chg_val = round(float(row[chg_col]), 2) if chg_col and pd.notna(row[chg_col]) else 0.0

            if pro_use_mkt and not is_market_bullish(p_mkt, market_indices):
                prog.progress((idx + 1) / max(1, total), text=f"지수필터 제외: {p_name} ({p_mkt})")
                continue

            try:
                p_ohlcv = fdr.DataReader(p_code, start_pro_day)
                if p_ohlcv.empty or len(p_ohlcv) < 120:
                    continue

                df_p = add_technical_indicators(p_ohlcv, params)
                res_et = evaluate_entry_timing(df_p, vp_lookback=120, use_atr=True, sensitivity=entry_sensitivity)
                if not res_et:
                    continue

                sc_res = calculate_stock_score(p_ohlcv, investor_df=None, price_info={})
                if sc_res["total_score"] < pro_min_score:
                    continue

                last_r = p_ohlcv.iloc[-1]
                rng = float(last_r["High"]) - float(last_r["Low"])
                buy_ratio = ((float(last_r["Close"]) - float(last_r["Low"])) / rng) if rng > 0 else 0.5
                buy_pct = round(buy_ratio * 100, 1)
                if buy_pct < 55.0:
                    continue

                _, bt_sum, _ = run_entry_timing_backtest(
                    df_p,
                    market_name=p_mkt,
                    index_dict=market_indices,
                    lookback_days=250,
                    hold_days=10,
                    min_rr=1.0,
                    use_market_filter=False,
                    use_atr=True,
                    use_partial_tp=True,
                    sensitivity=entry_sensitivity,
                )
                if "message" in bt_sum:
                    continue
                if bt_sum["win_rate"] < pro_min_win or bt_sum["profit_factor"] < pro_min_pf:
                    continue

                found.append({
                    "종목명": p_name,
                    "시장": p_mkt,
                    "코드": p_code,
                    "타점유형": res_et["tags"],
                    "100점점수": sc_res["total_score"],
                    "백테승률(%)": bt_sum["win_rate"],
                    "손익비(PF)": bt_sum["profit_factor"],
                    "매수비율(%)": buy_pct,
                    "현재가": int(p_ohlcv["Close"].iloc[-1]),
                    "등락률(%)": chg_val,
                    "손절가(ATR)": res_et["stop_loss"],
                    "1차목표가": res_et["target_price"],
                    "포착근거": res_et["reasons"],
                })
            except Exception:
                pass
            prog.progress((idx + 1) / max(1, total), text=f"자동 검증 ({idx + 1}/{total}): {p_name}")
        prog.empty()
        st.session_state["unified_mode_label"] = f"🏆 최종 매수 가능 종목 ({entry_sensitivity})"
        st.session_state["unified_results"] = (
            pd.DataFrame(found).sort_values(by=["백테승률(%)", "손익비(PF)", "100점점수"], ascending=[False, False, False]).reset_index(drop=True)
            if found else pd.DataFrame()
        )

    elif scan_mode == "🎯 고승률 실전 타점 스캐너":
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
                    res_e = evaluate_entry_timing(df_e, vp_lookback=120, use_atr=et_use_atr, sensitivity=entry_sensitivity)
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
        st.session_state["unified_mode_label"] = f"🎯 고승률 실전 타점 ({entry_sensitivity})"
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
        base_df = df_krx.copy()
        if "Amount" in base_df.columns:
            base_df = base_df[base_df["Amount"] >= sh_min_amt_eok * 1_0000_0000]
        base_df = base_df[~base_df["Name"].str.contains("스팩|ETN|ETF|리츠", na=False)]
        candidates = base_df.sort_values(by="Amount", ascending=False).head(sh_scan_count)
        start_sh_day = (datetime.now() - timedelta(days=120)).strftime("%Y-%m-%d")
        prog = st.progress(0, text="차트 모양 기반 스캔 중...")
        total = len(candidates)
        for idx, (_, row) in enumerate(candidates.iterrows()):
            s_code, s_name = row["Code"], row["Name"]
            chg_val = round(float(row[chg_col]), 2) if chg_col and pd.notna(row[chg_col]) else 0.0
            try:
                s_ohlcv = fdr.DataReader(s_code, start_sh_day)
                s_res = evaluate_chart_shape(s_ohlcv)
                if s_res:
                    found.append({
                        "종목명": s_name,
                        "코드": s_code,
                        "차트 모양": s_res["shapes"],
                        "현재가": int(s_ohlcv["Close"].iloc[-1]),
                        "등락률(%)": chg_val,
                        "손절가": s_res["stop_loss"],
                        "1차목표가": s_res["target_price"],
                        "손익비": s_res["rr_ratio"],
                    })
            except Exception:
                pass
            prog.progress((idx + 1) / max(1, total), text=f"차트 모양 스캔 ({idx + 1}/{total}): {s_name}")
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
    else:
        st.caption("아직 등록된 즐겨찾기 종목이 없습니다. 종목 상세 화면에서 추가해 보세요.")

    st.divider()
    st.markdown("### 🔥 거래대금 상위 20종목 (행 클릭 시 종목 상세)")
    top_df = df_krx[~df_krx["Name"].astype(str).str.contains("스팩|ETN|ETF|리츠", na=False)].copy()
    chg_col_main = "ChangesRatio" if "ChangesRatio" in top_df.columns else ("ChagesRatio" if "ChagesRatio" in top_df.columns else None)

    has_amount = "Amount" in top_df.columns and pd.to_numeric(top_df["Amount"], errors="coerce").fillna(0).max() > 0
    if has_amount:
        top_df = top_df.sort_values(by="Amount", ascending=False).head(20).reset_index(drop=True)
        metric_col_name = "거래대금(억)"
        metric_values = (pd.to_numeric(top_df["Amount"], errors="coerce").fillna(0) / 1_0000_0000).round(0).astype(int)
    elif "Volume" in top_df.columns:
        top_df = top_df.sort_values(by="Volume", ascending=False).head(20).reset_index(drop=True)
        metric_col_name = "거래량(백업)"
        metric_values = pd.to_numeric(top_df["Volume"], errors="coerce").fillna(0).astype(int)
        st.caption("※ 거래대금(Amount) 데이터가 없어 거래량 기준으로 대체 표시 중입니다.")
    else:
        top_df = pd.DataFrame()
        metric_col_name = ""
        metric_values = None

    if not top_df.empty:
        disp_top = pd.DataFrame({
            "순위": range(1, len(top_df) + 1),
            "종목명": top_df["Name"].astype(str),
            "코드": top_df["Code"].astype(str),
            "시장": top_df["Market"].astype(str) if "Market" in top_df.columns else "",
            "현재가": pd.to_numeric(top_df["Close"], errors="coerce").fillna(0).astype(int) if "Close" in top_df.columns else 0,
            "등락률(%)": pd.to_numeric(top_df[chg_col_main], errors="coerce").round(2).fillna(0.0) if chg_col_main else 0.0,
            metric_col_name: metric_values,
        })
        top_event = st.dataframe(
            disp_top,
            use_container_width=True,
            hide_index=True,
            on_select="rerun",
            selection_mode="single-row",
            key="top20_amt_table",
            column_config={
                "현재가": st.column_config.NumberColumn("현재가", format="%,d"),
                "등락률(%)": st.column_config.NumberColumn("등락률(%)", format="%.2f%%"),
                metric_col_name: st.column_config.NumberColumn(metric_col_name, format="%,d"),
            },
        )
        if top_event.selection.rows:
            clicked_top = disp_top.iloc[top_event.selection.rows[0]]["종목명"]
            st.session_state["selected_target"] = clicked_top
            st.session_state["current_page"] = "detail"
            st.rerun()
    else:
        st.info("거래대금 데이터를 불러오지 못했습니다.")

# ==================== [2] 스캐너 결과 화면 (표 유지 + 하단 상세 표시) ====================
elif st.session_state["current_page"] == "scanner":
    if st.session_state["unified_results"] is None:
        st.info("왼쪽 사이드바(≫)에서 스캐너 전략을 선택하고 검색 버튼을 눌러주세요.")
    else:
        u_df = st.session_state["unified_results"]
        u_label = st.session_state["unified_mode_label"]
        st.subheader(f"📋 [{u_label}] 검색 결과 (총 {len(u_df)}개)")
        if not u_df.empty:
            st.caption("행을 클릭하면 스캔 결과를 유지한 채 바로 아래에 해당 종목 상세 분석이 표시됩니다.")
            u_event = st.dataframe(
                u_df,
                use_container_width=True,
                hide_index=True,
                on_select="rerun",
                selection_mode="single-row",
                key="unified_table",
            )
            if u_event.selection.rows:
                clicked_name = u_df.iloc[u_event.selection.rows[0]]["종목명"]
                if st.session_state["selected_target"] != clicked_name:
                    st.session_state["selected_target"] = clicked_name
                    st.rerun()
            st.divider()
        else:
            st.info(f"[{u_label}] 조건에 맞는 종목이 없습니다. 왼쪽 사이드바에서 조건을 완화해 보세요.")

# ==================== [3] 개별 종목 상세 화면 (단독 + 스캐너 하단 공용) ====================
if st.session_state["current_page"] == "detail" or (
    st.session_state["current_page"] == "scanner"
    and st.session_state["unified_results"] is not None
    and not st.session_state["unified_results"].empty
):
    target = st.session_state["selected_target"]
    if target:
        t_str = str(target).strip()
        t_lower = t_str.lower()
        if t_str.isdigit():
            match = df_krx[df_krx["Code"].astype(str) == t_str]
        else:
            match = df_krx[df_krx["Name"].astype(str).str.lower() == t_lower]
            if match.empty:
                match = df_krx[df_krx["Name"].astype(str).str.lower().str.contains(t_lower, na=False, regex=False)]
        if match.empty:
            st.error(f"'{target}' 종목을 찾을 수 없습니다. 정확한 종목명이나 6자리 코드를 입력해 주세요.")
            st.stop()

        row_meta = match.iloc[0]
        code, name, market = str(row_meta["Code"]), str(row_meta["Name"]), str(row_meta["Market"])
        marcap = int(row_meta["Marcap"]) // 100000000 if ("Marcap" in match.columns and pd.notna(row_meta["Marcap"])) else 0
        sector_meta = str(row_meta.get("Sector", "") or row_meta.get("Dept", "") or "").strip()

        start_kis_websocket(code)
        start_day_label = "상장 전체"
        try:
            if history_years == 0:
                ohlcv = fdr.DataReader(code)
            else:
                start_day = (datetime.now() - timedelta(days=365 * history_years)).strftime("%Y-%m-%d")
                start_day_label = start_day
                ohlcv = fdr.DataReader(code, start_day)
        except Exception as e:
            st.error(f"시세 데이터 조회 오류 ({name} / {code}): {e}")
            st.stop()

        if ohlcv is None or ohlcv.empty:
            st.warning(f"'{name} ({code})'의 시세 데이터가 0건으로 반환되었습니다. (조회 시작일: {start_day_label})")
            st.stop()

        df_daily_ind = add_technical_indicators(ohlcv, params)
        _, m = evaluate_rebound_signals(df_daily_ind)

        last_close = int(df_daily_ind["Close"].iloc[-1])
        prev_close = int(df_daily_ind["Close"].iloc[-2]) if len(df_daily_ind) >= 2 else last_close
        chg_val = last_close - prev_close
        chg_pct = (chg_val / prev_close) * 100 if prev_close > 0 else 0.0

        lv = calc_dynamic_price_levels(df_daily_ind, vp_lookback=120)

        render_live_header(code, name, market, marcap, last_close, chg_val, chg_pct)

        fav_list = saved_s.get("favorites", [])
        is_fav = name in fav_list
        if st.button("💔 즐겨찾기 해제" if is_fav else "⭐ 즐겨찾기에 추가", key=f"toggle_fav_{code}"):
            if is_fav:
                fav_list.remove(name)
            else:
                fav_list.append(name)
            saved_s["favorites"] = fav_list
            save_user_settings(saved_s, uid)
            st.rerun()

        positions = saved_s.setdefault("positions", {})
        my_pos = positions.get(code, {"avg_price": 0, "qty": 0})

        with st.expander(f"💰 내 매수 정보 입력 ({name})", expanded=(my_pos.get("avg_price", 0) > 0)):
            p_c1, p_c2, p_c3 = st.columns([1.2, 1.0, 0.8])
            with p_c1:
                in_avg = st.number_input("내 매수단가 (원)", min_value=0, step=100, value=int(my_pos.get("avg_price", 0)), key=f"avg_{code}")
            with p_c2:
                in_qty = st.number_input("보유 수량 (주)", min_value=0, step=1, value=int(my_pos.get("qty", 0)), key=f"qty_{code}")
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

        dd_txt = f"{m['Drawdown_20']:.1f}%" if pd.notna(m.get("Drawdown_20")) else "-"
        vr_txt = f"{m['Vol_Ratio5']:.2f}배" if pd.notna(m.get("Vol_Ratio5")) else "-"

        my_avg = int(positions.get(code, {}).get("avg_price", 0))
        my_qty = int(positions.get(code, {}).get("qty", 0))
        my_buy_total = my_avg * my_qty
        my_eval_total = last_close * my_qty
        my_pnl = my_eval_total - my_buy_total
        my_pnl_pct = ((last_close - my_avg) / my_avg * 100) if my_avg > 0 else 0.0

        if my_buy_total > 0:
            col1, col2, col3, col4, col5 = st.columns(5)
            col1.metric("내 매수금액", f"{my_buy_total:,}원", f"{my_avg:,}원 × {my_qty:,}주")
            col2.metric("평가손익 / 수익률", f"{my_pnl:+,}원", f"{my_pnl_pct:+.2f}%")
            col3.metric("20일 낙폭", dd_txt)
            col4.metric(f"손절가({lv['stop_label']})", f"{lv['stop_loss']:,}원", f"{lv['stop_pct']:+.1f}%")
            col5.metric(f"1차 목표가({lv['target_label']})", f"{lv['target_price']:,}원", f"{lv['target_pct']:+.1f}% · 손익비 1:{lv['rr_ratio']}")
        else:
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("20일 낙폭", dd_txt)
            col2.metric(f"손절가({lv['stop_label']})", f"{lv['stop_loss']:,}원", f"{lv['stop_pct']:+.1f}%")
            col3.metric(f"1차 목표가({lv['target_label']})", f"{lv['target_price']:,}원", f"{lv['target_pct']:+.1f}% · 손익비 1:{lv['rr_ratio']}")
            col4.metric("수급배수(5일)", vr_txt)

        render_live_signal_banner(code, ohlcv, params, market, market_indices, sensitivity=entry_sensitivity)

        tab1, tab3, tab4, tab5, tab6, tab7 = st.tabs([
            "📉 1. MTS 통합 차트",
            "📊 2. 기본적 분석 (DART)",
            "🧠 3. 심리적 분석 (뉴스)",
            "🧪 4. 100점 백테스팅",
            "🎯 5. 3대 타점 백테스팅",
            "🔥 6. 기준봉 눌림 백테스팅",
        ])

        with tab1:
            tf_opts = ["일", "주", "월"]
            tf_idx = tf_opts.index(saved_s["timeframe"]) if saved_s["timeframe"] in tf_opts else 0
            pl_opts = ["1개월", "3개월", "6개월", "1년", "전체"]
            pl_idx = pl_opts.index(saved_s["period_label"]) if saved_s["period_label"] in pl_opts else 1

            ctrl1, ctrl2, ctrl3 = st.columns([0.9, 1.8, 0.9])
            with ctrl1:
                timeframe = st.radio("봉 주기", tf_opts, index=tf_idx, horizontal=True, label_visibility="collapsed", key=f"tf_{code}")
                if timeframe != saved_s["timeframe"]:
                    saved_s["timeframe"] = timeframe
                    save_user_settings(saved_s, uid)
            with ctrl2:
                period_label = st.radio("표시 기간", pl_opts, index=pl_idx, horizontal=True, label_visibility="collapsed", key=f"pl_{code}")
                if period_label != saved_s["period_label"]:
                    saved_s["period_label"] = period_label
                    save_user_settings(saved_s, uid)
            with ctrl3:
                if st.button("🔄 차트 최신가 반영", use_container_width=True, key=f"ref_{code}"):
                    st.rerun()

            saved_opts = [o for o in saved_s.get("show_opts", ALL_CHART_OPTS) if o in ALL_CHART_OPTS]
            show_opts = st.multiselect(
                "표시 항목 및 보조지표 ON/OFF",
                ALL_CHART_OPTS,
                default=saved_opts if saved_opts else ALL_CHART_OPTS,
                label_visibility="collapsed",
                key=f"opts_{code}",
            )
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

            render_live_chart_section(
                code=code,
                ohlcv_df=ohlcv,
                params=params,
                market=market,
                index_dict=market_indices,
                timeframe=timeframe,
                period_bars=period_bars,
                show_opts=show_opts,
                inv_df=inv_df,
                history_years=history_years,
                rsi_period=rsi_period,
                rsi_sig=rsi_sig,
                stoch_k=stoch_k,
                stoch_smooth_k=stoch_smooth_k,
                stoch_d=stoch_d,
                sensitivity=entry_sensitivity,
            )

            st.markdown("#### 🏦 외국인 · 기관 · 개인 순매수 동향 (KIS REST API)")
            if inv_df is not None and not inv_df.empty and "frgn_ntby_qty" in inv_df.columns:
                show_inv = inv_df.copy().head(15)
                for col in ["prsn_ntby_qty", "frgn_ntby_qty", "orgn_ntby_qty"]:
                    if col in show_inv.columns:
                        show_inv[col] = pd.to_numeric(show_inv[col], errors="coerce").fillna(0).astype(int)

                f5 = int(show_inv["frgn_ntby_qty"].head(5).sum()) if "frgn_ntby_qty" in show_inv.columns else 0
                o5 = int(show_inv["orgn_ntby_qty"].head(5).sum()) if "orgn_ntby_qty" in show_inv.columns else 0
                p5 = int(show_inv["prsn_ntby_qty"].head(5).sum()) if "prsn_ntby_qty" in show_inv.columns else 0

                ic1, ic2, ic3 = st.columns(3)
                ic1.metric("최근 5일 외국인", f"{f5:+,}주")
                ic2.metric("최근 5일 기관", f"{o5:+,}주")
                ic3.metric("최근 5일 개인", f"{p5:+,}주")

                st.markdown("##### 📐 기간별 외인·기관 추정 평균단가 (순매수 가중평균)")
                avg_info = calc_investor_avg_prices(inv_df)
                avg_df = pd.DataFrame(avg_info["rows"])
                st.dataframe(
                    avg_df,
                    use_container_width=True,
                    hide_index=True,
                    column_config={
                        "외인 순매수(주)": st.column_config.NumberColumn("외인 순매수(주)", format="%+,d"),
                        "외인 추정 평균단가": st.column_config.NumberColumn("외인 추정 평균단가", format="%,d"),
                        "기관 순매수(주)": st.column_config.NumberColumn("기관 순매수(주)", format="%+,d"),
                        "기관 추정 평균단가": st.column_config.NumberColumn("기관 추정 평균단가", format="%,d"),
                    },
                )
                if avg_info["available_days"] < 65:
                    st.caption(f"※ KIS 일별 응답이 최근 {avg_info['available_days']}거래일치만 제공되어 3개월 구간은 보유 중인 데이터 범위로 집계되었습니다.")

                cols_map = {
                    "stck_bsop_date": "일자",
                    "stck_clpr": "종가",
                    "frgn_ntby_qty": "외국인 순매수(주)",
                    "orgn_ntby_qty": "기관 순매수(주)",
                    "prsn_ntby_qty": "개인 순매수(주)",
                }
                valid_cols = [c for c in cols_map if c in show_inv.columns]
                st.dataframe(
                    show_inv[valid_cols].rename(columns=cols_map),
                    use_container_width=True,
                    hide_index=True,
                )
            else:
                st.info("KIS REST API 키가 연결되어 있지 않거나 장외 시간/조회 제한으로 수급 데이터를 불러오지 못했습니다.")

        with tab3:
            st.subheader(f"📊 {name} ({code}) 기본적 분석 & 재무상태")

            profile = fetch_dart_company_profile(code, name)
            naver_info = fetch_naver_company_summary(code)
            sector_txt = sector_meta or naver_info.get("sector") or (f"업종코드 {profile.get('induty_code')}" if profile.get("induty_code") else market)
            ceo_txt = profile.get("ceo_nm") or naver_info.get("ceo_nm") or "-"
            est_dt = profile.get("est_dt") or ""
            est_txt = f"{est_dt[:4]}-{est_dt[4:6]}-{est_dt[6:8]}" if len(est_dt) == 8 else (naver_info.get("est_dt") or "-")
            acc_mt = profile.get("acc_mt") or naver_info.get("acc_mt") or "-"
            adres_txt = profile.get("adres") or naver_info.get("adres") or ""
            home_url = profile.get("hm_url") or naver_info.get("hm_url") or ""
            if home_url and not home_url.startswith("http"):
                home_url = f"https://{home_url}"

            st.markdown("#### 🏢 회사 개요 및 영위사업")
            c_info1, c_info2, c_info3 = st.columns(3)
            c_info1.metric("사업분야 / 시장", f"{sector_txt} · {market}")
            c_info2.metric("대표이사", ceo_txt)
            c_info3.metric("설립일 / 결산월", f"{est_txt} / {acc_mt}월")
            if adres_txt:
                st.caption(f"📍 본사 주소: {adres_txt}")
            if home_url:
                st.caption(f"🌐 홈페이지: [{home_url}]({home_url})")
            if naver_info.get("business_summary"):
                st.caption(f"📝 **영위사업 요약:** {naver_info['business_summary']}")
            else:
                st.caption(
                    f"📝 **영위사업 요약:** {name}({code})은 {sector_txt} 영역에 속한 기업으로, "
                    f"하단 DART 보고서 및 공시 원문에서 세부 사업 내용을 확인할 수 있습니다."
                )

            p_info_tab = fetch_kis_price_info(code) if (KIS_APP_KEY and KIS_APP_SECRET) else {}
            per = float(p_info_tab.get("per", 0) or 0) or float(naver_info.get("per") or 0)
            pbr = float(p_info_tab.get("pbr", 0) or 0) or float(naver_info.get("pbr") or 0)
            eps = float(p_info_tab.get("eps", 0) or 0) or float(naver_info.get("eps") or 0)
            bps = float(p_info_tab.get("bps", 0) or 0) or float(naver_info.get("bps") or 0)

            fc1, fc2, fc3, fc4 = st.columns(4)
            fc1.metric("PER (주가수익비율)", f"{per:.2f}배" if per > 0 else "-", help="주가를 1주당 순이익(EPS)으로 나눈 값.")
            fc2.metric("PBR (주가순자산비율)", f"{pbr:.2f}배" if pbr > 0 else "-", help="주가를 1주당 순자산(BPS)으로 나눈 값.")
            fc3.metric("EPS (주당순이익)", f"{eps:,.0f}원" if eps != 0 else "-", help="기업이 1년 동안 주식 1주당 벌어들인 순이익.")
            fc4.metric("BPS (주당순자산)", f"{bps:,.0f}원" if bps > 0 else "-", help="회사가 가진 순자산을 주식 수로 나눈 값.")

            fair_per10 = round_to_krx_tick(eps * 10) if eps > 0 else 0
            fair_graham = round_to_krx_tick((22.5 * eps * bps) ** 0.5) if (eps > 0 and bps > 0) else 0
            st.markdown("#### 💡 간이 적정주가 (참고용)")
            gc1, gc2, gc3 = st.columns(3)
            gc1.metric("현재가", f"{last_close:,}원")
            gc2.metric("수익가치 (EPS × 10배)", f"{fair_per10:,}원" if fair_per10 > 0 else "-")
            gc3.metric("그레이엄 적정가", f"{fair_graham:,}원" if fair_graham > 0 else "-", help="보수적 가치투자 공식: √(22.5 × EPS × BPS)")

            with st.expander("📖 PER · PBR · EPS · BPS · ROE · 부채비율 쉬운 설명 보기", expanded=False):
                st.markdown("""
                * **PER (주가수익비율 = 주가 ÷ EPS):** 지금 주가가 1년 벌어들인 이익의 몇 배인가를 나타냅니다.
                * **PBR (주가순자산비율 = 주가 ÷ BPS):** 회사가 가진 순자산 대비 주가가 몇 배인가입니다.
                * **EPS (주당순이익):** 주식 1주가 1년 동안 번 순이익입니다.
                * **BPS (주당순자산):** 청산 시 주식 1주에 돌아가는 자산입니다.
                * **ROE (자기자본이익률):** 자본 대비 이익률입니다.
                * **부채비율:** 자기자본 대비 빚의 비율입니다.
                """)

            st.markdown("#### 🧾 재무제표 요약 (DART 보고서)")
            if dart:
                with st.spinner("재무제표를 불러오는 중..."):
                    fs_hist, fs_source = fetch_dart_financial_history(code, years=5)
                if not fs_hist.empty:
                    st.caption(f"출처: DART {fs_source}")
                    st.dataframe(
                        fs_hist,
                        use_container_width=True,
                        hide_index=True,
                        column_config={
                            "매출액(억)": st.column_config.NumberColumn("매출액(억)", format="%,d"),
                            "영업이익(억)": st.column_config.NumberColumn("영업이익(억)", format="%,d"),
                            "영업이익 증가율(%)": st.column_config.NumberColumn("영업이익 증가율(%)", format="%.1f%%"),
                            "당기순이익(억)": st.column_config.NumberColumn("당기순이익(억)", format="%,d"),
                            "부채비율(%)": st.column_config.NumberColumn("부채비율(%)", format="%.1f%%"),
                            "ROE(%)": st.column_config.NumberColumn("ROE(%)", format="%.1f%%"),
                        },
                    )
                else:
                    st.info("신규 상장사 등으로 DART에 집계된 사업/분기 재무제표가 아직 없습니다.")
            else:
                st.warning("DART API 연결이 지연되었거나 키(`DART_API_KEY`)가 Secrets에 설정되어 있지 않습니다.")

            st.markdown("#### 📄 최근 DART 공시 (60일)")
            if dart or DART_KEY:
                df_dart, dart_err = fetch_dart_disclosures_smart(code, name, days=60)
                if df_dart is not None and not df_dart.empty:
                    disp_df = df_dart[["rcept_dt", "report_nm", "flr_nm", "rcept_no"]].head(15).copy()
                    disp_df["원문 링크"] = disp_df["rcept_no"].apply(lambda x: f"https://dart.fss.or.kr/dsaf001/main.do?rcpNo={x}")
                    st.dataframe(
                        disp_df[["rcept_dt", "report_nm", "flr_nm", "원문 링크"]],
                        column_config={"rcept_dt": "접수일", "report_nm": "공시명", "flr_nm": "제출인", "원문 링크": st.column_config.LinkColumn("공시 원문", display_text="내용 보기")},
                        use_container_width=True,
                        hide_index=True,
                    )
                elif dart_err:
                    st.caption(f"※ 신규 상장 코드({code}) 직접 조회 기준 공시 없음/지연: {dart_err}")
                else:
                    st.info("최근 60일 내 주요 DART 공시가 없습니다.")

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
                bt_thresh = st.slider("진입 기준 점수", 35, 80, 50, step=5, key=f"bt_thresh_{code}")
            with bt_c2:
                bt_hold = st.selectbox("최대 보유 기간(거래일)", [5, 10, 20], index=1, format_func=lambda x: f"{x}거래일", key=f"bt_hold_{code}")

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
            st.subheader(f"🎯 {name} ({code}) — 고승률 3대 타점 백테스팅 (민감도: {entry_sensitivity})")
            st.caption("※ 지수 20일선 필터, ATR 변동성 손절/익절, +5% 분할 익절 후 본전 보호를 켜고 끄며 비교해 보세요.")

            opt1, opt2, opt3 = st.columns(3)
            with opt1:
                eb_use_mkt = st.checkbox("① 지수 20일선 상승장 필터", value=True, key=f"eb_use_mkt_{code}")
            with opt2:
                eb_use_atr = st.checkbox("② ATR 변동성 손절/목표가", value=True, key=f"eb_use_atr_{code}")
            with opt3:
                eb_use_ptp = st.checkbox("③ +5% 절반익절 + 본전보호", value=True, key=f"eb_use_ptp_{code}")

            eb1, eb2, eb3, eb4 = st.columns([1.4, 1.0, 1.0, 1.0])
            with eb1:
                eb_types = st.multiselect("테스트할 타점", ["눌림목", "POC돌파", "낙폭반등"], default=["눌림목", "POC돌파", "낙폭반등"], key=f"eb_types_{code}")
            with eb2:
                eb_lookback = st.selectbox("테스트 기간", [125, 250, 500], index=1, format_func=lambda x: f"최근 {x}거래일", key=f"eb_lookback_{code}")
            with eb3:
                eb_hold = st.selectbox("최대 보유일", [5, 10, 20], index=1, format_func=lambda x: f"{x}거래일", key=f"eb_hold_{code}")
            with eb4:
                eb_min_rr = st.slider("최소 손익비", 0.5, 3.0, 1.0, step=0.1, key=f"eb_min_rr_{code}")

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
                sensitivity=entry_sensitivity,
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

        with tab7:
            st.subheader(f"🔥 {name} ({code}) — 2~3일 스윙 기준봉 눌림목 백테스팅 (민감도: {entry_sensitivity})")
            st.caption("※ 기준봉 이후 거래량이 줄어든 1차/2차 눌림 타점에 t+1일 시가 진입, 기준봉 시가 이탈 시 손절, 전고점(또는 +6%) 도달 시 익절하는 테스트입니다.")

            bc_c1, bc_c2, bc_c3 = st.columns(3)
            with bc_c1:
                bc_bt_lookback = st.selectbox("테스트 기간", [125, 250, 500], index=1, format_func=lambda x: f"최근 {x}거래일", key=f"bc_bt_lb_{code}")
            with bc_c2:
                bc_bt_hold = st.selectbox("최대 보유일", [2, 3, 5], index=1, format_func=lambda x: f"{x}거래일", key=f"bc_bt_hold_{code}")
            with bc_c3:
                bc_bt_mkt = st.checkbox("지수 20일선 상승장 필터", value=True, key=f"bc_bt_mkt_{code}")

            bc_trades, bc_sum = run_base_candle_backtest(
                df_daily_ind,
                market_name=market,
                index_dict=market_indices,
                lookback_days=bc_bt_lookback,
                hold_days=bc_bt_hold,
                use_market_filter=bc_bt_mkt,
                sensitivity=entry_sensitivity,
            )
            if "message" in bc_sum:
                st.info(bc_sum["message"])
            else:
                bk1, bk2, bk3, bk4, bk5 = st.columns(5)
                bk1.metric("총 매매 횟수", f"{bc_sum['total_trades']}회")
                bk2.metric("승률", f"{bc_sum['win_rate']}%")
                bk3.metric("평균 수익률", f"{bc_sum['avg_ret']:+.2f}%")
                bk4.metric("손익비(PF)", f"{bc_sum['profit_factor']}")
                bk5.metric("누적 MDD", f"{bc_sum['mdd']}%")
                st.dataframe(pd.DataFrame(bc_trades), use_container_width=True, hide_index=True)
