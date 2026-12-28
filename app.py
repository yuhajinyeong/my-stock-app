# --- [2~3일 스윙 전용] 기준봉 눌림목 평가 함수 (논리 개선판) ---
def evaluate_base_candle_pullback(
    df: pd.DataFrame,
    sensitivity: str = "보통",
) -> dict | None:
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

    # 1) 최근 N거래일 이내 기준봉 후보 중 거래량이 가장 큰 대장 기준봉 선택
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

    # 2) 손절선(기준봉 시가) 훼손 여부 체크
    if close < base_open:
        return None

    # 3) 거래량 마름 확인 (하락·횡보 중 거래량이 터지면 가짜 눌림목으로 제외)
    vol_dry_ratio = (curr_vol / base_vol) if base_vol > 0 else 1.0
    if vol_dry_ratio > cfg["dry_ratio"]:
        return None

    # 4) 1차(상단·5일선) / 2차(중심값·10일선) 타점 판정
    near_1st = (close >= base_mid and close <= base_upper_third * 1.02) or (abs(close - ma5) / ma5 <= 0.025)
    near_2nd = (base_open * 1.01 <= close <= base_mid * 1.02) or (abs(close - ma10) / ma10 <= 0.025)

    # 당일 장대음봉으로 밀리는 중이면 관망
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
