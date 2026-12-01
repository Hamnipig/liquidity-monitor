#!/usr/bin/env python3
"""
유동성·신용 모니터 (일간)
- 12개 지표를 원천(한국은행 ECOS, FRED, Yahoo Finance, KRX)에서 직접 받아
  4x3 차트(PNG) + 텍스트 요약(TXT) + 지표 테이블(CSV)을 생성한다.
- 회색 점선 = 최근 1년 중앙값, 빨간 점선 = 절대수준 경보선
- 경보 규칙: 지표별 1년 백분위(상위/하위) 또는 절대수준 (INDICATORS 에서 수정)

사용법
    python liquidity_credit_monitor.py            # 실데이터
    python liquidity_credit_monitor.py --demo     # 가상데이터로 레이아웃 확인
    python liquidity_credit_monitor.py --telegram # 생성 후 텔레그램 전송
"""
from __future__ import annotations

import argparse
import datetime as dt
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

BASE = Path(__file__).resolve().parent
DATA_DIR = BASE / "data"
OUT_DIR = BASE / "output"
LOOKBACK_DAYS = 365      # 차트·중앙값·백분위 창 (1년)
FETCH_DAYS = 420         # 1주/1개월 변화 계산 여유분 포함
STALE_DAYS = 7           # 최신값이 이보다 오래되면 '지연 데이터'로 보고 경보에서 제외

RED, INK, GREY, MUTED = "#d0393b", "#1f2430", "#8a8f98", "#6b7280"

# ---------------------------------------------------------------------------
# 지표 정의 (경보 규칙 수정은 여기서)
#   rule: ("pct_high", 90)  -> 1년 백분위 >= 90 이면 경보 (확대=위험)
#         ("pct_low", 10)   -> 1년 백분위 <= 10 이면 경보 (축소=위험)
#         ("abs_high", x)   -> 값 >= x 이면 경보, 빨간 점선 표시
#   여러 규칙은 OR 로 결합
# ---------------------------------------------------------------------------
INDICATORS = [
    dict(key="kr_aa", title="회사채 AA- - 국고채 (3년)", sub="한국 우량 신용 스프레드",
         unit="bp", rules=[("pct_high", 90)]),
    dict(key="kr_bbb", title="회사채 BBB- - 국고채 (3년)", sub="한국 비우량 신용 스프레드",
         unit="bp", rules=[("pct_high", 90)]),
    dict(key="kr_cpcd", title="CP 91일 - CD 91일", sub="한국 단기자금 경색",
         unit="bp", rules=[("pct_high", 90)]),
    dict(key="kr_10_3", title="국고채 10년 - 3년", sub="한국 장단기 금리차",
         unit="bp", rules=[("pct_low", 10)]),
    dict(key="us_hy", title="미국 하이일드 스프레드", sub="ICE BofA HY OAS",
         unit="bp", rules=[("pct_high", 90)]),
    dict(key="us_ig", title="미국 투자등급 스프레드", sub="ICE BofA IG OAS",
         unit="bp", rules=[("pct_high", 90)]),
    dict(key="us_netliq", title="미국 순유동성", sub="연준자산 - TGA - 역레포",
         unit="$B", rules=[("pct_low", 10)]),
    dict(key="us_10_2", title="미국 10년 - 2년", sub="미국 장단기 금리차",
         unit="bp", rules=[("pct_low", 10)]),
    dict(key="vix", title="VIX", sub="S&P500 30일 내재변동성",
         unit="pt", rules=[("abs_high", 25)]),
    dict(key="vix_ratio", title="VIX / VIX3M", sub="1 초과 = 단기 공포 > 장기 (역전)",
         unit="x", rules=[("abs_high", 1.0)]),
    dict(key="move", title="MOVE", sub="미국 국채 내재변동성",
         unit="pt", rules=[("pct_high", 90), ("abs_high", 130)]),
    dict(key="vkospi", title="VKOSPI", sub="코스피200 30일 내재변동성",
         unit="pt", rules=[("abs_high", 30)]),
    # --- 국내 수급·환율 (추가)
    dict(key="usdkrw", title="원/달러 환율", sub="매매기준율 · 1,400원 / 1M +50원",
         unit="원", rules=[("abs_high", 1400), ("chg1m_high", 50)]),
    dict(key="kr_credit", title="신용거래융자 잔고", sub="코스피+코스닥 · 조원",
         unit="조", rules=[("pct_high", 90)]),
    dict(key="kr_credit_dep", title="신용잔고 / 투자자예탁금", sub="빚투 대비 대기자금 · 높을수록 취약",
         unit="%", rules=[("pct_high", 90)]),
    dict(key="kr_forced", title="반대매매 금액", sub="위탁매매 미수금 반대매매 · 억원 · 20일평균 3배",
         unit="억", rules=[("spike", 3.0)]),
]


# ---------------------------------------------------------------------------
# 유틸
# ---------------------------------------------------------------------------
def load_env(path: Path = BASE / ".env") -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def set_korean_font() -> None:
    cands = ["Malgun Gothic", "AppleGothic", "Apple SD Gothic Neo", "NanumGothic",
             "Noto Sans CJK KR", "Noto Sans KR", "Pretendard", "NanumBarunGothic"]
    avail = {f.name for f in font_manager.fontManager.ttflist}
    for c in cands:
        if c in avail:
            plt.rcParams["font.family"] = c
            break
    else:
        print("[경고] 한글 폰트를 찾지 못했습니다. 맑은 고딕/나눔고딕 설치를 권장합니다.")
    plt.rcParams["axes.unicode_minus"] = False


# ---------------------------------------------------------------------------
# 데이터 수집
# ---------------------------------------------------------------------------
ECOS_ITEMS = {  # 817Y002: 시장금리(일별)
    "kr3": "010200000",   # 국고채(3년)
    "kr10": "010210000",  # 국고채(10년)
    "aa": "010300000",    # 회사채(3년, AA-)
    "bbb": "010320000",   # 회사채(3년, BBB-)
    "cd": "010502000",    # CD(91일)
    "cp": "010503000",    # CP(91일)
}


def fetch_ecos(item: str, start: dt.date, end: dt.date, key: str,
               table: str = "817Y002") -> pd.Series:
    url = (f"https://ecos.bok.or.kr/api/StatisticSearch/{key}/json/kr/1/10000/"
           f"{table}/D/{start:%Y%m%d}/{end:%Y%m%d}/{item}")
    r = requests.get(url, timeout=20)
    r.raise_for_status()
    js = r.json()
    if "StatisticSearch" not in js:
        raise RuntimeError(f"ECOS 오류({item}): {js.get('RESULT', js)}")
    rows = js["StatisticSearch"]["row"]
    s = pd.Series({pd.Timestamp(x["TIME"]): float(x["DATA_VALUE"]) for x in rows})
    return s.sort_index()


# --- 금융투자협회 FreeSIS (인증키 불필요, 세션 쿠키 필요) --------------------
#  STATSCU0100000070BO 신용공여 잔고추이 : TMPV2 신용거래융자 합계 (백만원)
#  STATSCU0100000060BO 증시자금추이     : TMPV2 투자자예탁금, TMPV6 위탁매매 미수금
#                                         대비 실제 반대매매금액 (백만원)
#  T일 값은 T+1 영업일에 게시됨
KOFIA_URL = "https://freesis.kofia.or.kr/meta/getMetaDataList.do"
KOFIA_WARMUP = ("https://freesis.kofia.or.kr/stat/FreeSIS.do?"
                "parentDivId=MSIS10000000000000&serviceId=STATSCU0100000060")
KOFIA_FIELDS = {
    "STATSCU0100000070BO": {"TMPV2": "credit"},
    "STATSCU0100000060BO": {"TMPV2": "deposit", "TMPV6": "forced_sale"},
}


def fetch_kofia(start: dt.date, end: dt.date) -> pd.DataFrame:
    """월 단위로 나눠 조회하고 data/kofia_cache.csv 에 누적 (단위: 백만원)."""
    DATA_DIR.mkdir(exist_ok=True)
    cache = DATA_DIR / "kofia_cache.csv"
    old = (pd.read_csv(cache, parse_dates=["date"]).set_index("date")
           if cache.exists() else pd.DataFrame())
    # 캐시가 있으면 최근 10일만 다시 받음 (T+1 게시·정정 반영)
    fetch_from = (max(start, pd.Timestamp(old.index.max()).date() - dt.timedelta(days=10))
                  if len(old) else start)

    try:                                        # 1순위: 공공데이터포털 (해외 서버에서도 접속됨)
        new = fetch_kofia_public(fetch_from, end)
    except Exception as e:  # noqa: BLE001
        print(f"[금투협] 공공데이터 API 실패 → 금투협 사이트 시도: {str(e)[:100]}")
        new = _fetch_kofia_site(fetch_from, end)
    new = new[[c for c in ("credit", "deposit", "forced_sale") if c in new.columns]]
    df = pd.concat([old, new]) if len(old) else new
    df = df[~df.index.duplicated(keep="last")].sort_index()
    df.rename_axis("date").to_csv(cache)
    return df


# 금투협 통계를 공공데이터포털 API로 받기 (금투협 사이트가 해외 서버 접속을 막은 뒤 대체 경로)
#  금융위원회_금융투자협회종합통계정보: 신용공여 잔고추이(crdTrFingWhl), 증시자금추이(invrDpsgAmt,
#  brkTrdUcolMnyVsOppsTrdAmt = 위탁매매 미수금 대비 실제 반대매매금액). 단위 원 → 백만원 변환. 이력 약 5년.
KOFIA_PUB = "https://apis.data.go.kr/1160100/service/GetKofiaStatisticsInfoService"
KOFIA_PUB_FIELDS = {"getGrantingOfCreditBalanceInfo": {"crdTrFingWhl": "credit"},
                    "getSecuritiesMarketTotalCapitalInfo": {"invrDpsgAmt": "deposit",
                                                            "brkTrdUcolMnyVsOppsTrdAmt": "forced_sale"}}


def fetch_kofia_public(start, end) -> pd.DataFrame:
    key = (os.getenv("DATA_GO_KR_KEY") or "").strip()
    if not key:
        raise RuntimeError("DATA_GO_KR_KEY 미설정")
    rows: dict = {}
    for op, fmap in KOFIA_PUB_FIELDS.items():
        page = 1
        while True:
            p = dict(serviceKey=key, resultType="json", numOfRows=1000, pageNo=page,
                     beginBasDt=f"{start:%Y%m%d}", endBasDt=f"{end:%Y%m%d}")
            r = requests.get(f"{KOFIA_PUB}/{op}", params=p, timeout=60)
            try:
                js = r.json()["response"]
            except Exception:  # noqa: BLE001
                raise RuntimeError(f"공공데이터 {op} 응답 오류 HTTP {r.status_code}: "
                                   f"{r.text.replace(key, '***')[:150]}")
            if js.get("header", {}).get("resultCode") != "00":
                raise RuntimeError(f"공공데이터 {op}: {js.get('header')}")
            body = js.get("body", {})
            items = body.get("items", {}).get("item", []) or []
            items = items if isinstance(items, list) else [items]
            for it in items:
                d = pd.Timestamp(str(it["basDt"]))
                for f, name in fmap.items():
                    v = it.get(f)
                    if v not in (None, ""):
                        rows.setdefault(d, {})[name] = float(v) / 1e6
            if page * 1000 >= int(body.get("totalCount") or 0):
                break
            page += 1
    if not rows:
        raise RuntimeError("공공데이터 금투협 응답 없음")
    return pd.DataFrame.from_dict(rows, orient="index").sort_index()


def _fetch_kofia_site(fetch_from, end) -> pd.DataFrame:
    sess = requests.Session()
    sess.headers.update({"User-Agent": "Mozilla/5.0", "Referer": KOFIA_WARMUP})
    sess.get(KOFIA_WARMUP, timeout=30)          # 세션 쿠키 확보

    rows = {}
    for a in pd.date_range(fetch_from, end, freq="MS").union([pd.Timestamp(fetch_from)]):
        b = min((a + pd.offsets.MonthEnd(0)).date(), end)
        for obj, fmap in KOFIA_FIELDS.items():
            body = {"dmSearch": {"tmpV40": "1000000", "tmpV41": "1", "tmpV1": "D",
                                 "tmpV45": f"{a:%Y%m%d}", "tmpV46": f"{b:%Y%m%d}",
                                 "OBJ_NM": obj}}
            r = sess.post(KOFIA_URL, json=body, timeout=40)
            r.raise_for_status()
            try:
                js = r.json()
            except ValueError:
                raise RuntimeError(f"KOFIA 응답이 JSON 아님: {r.text[:120]}")
            if "ds1" not in js:
                raise RuntimeError(f"KOFIA 응답 형식 변경: {str(js)[:120]}")
            for row in js["ds1"]:
                d = pd.Timestamp(str(row.get("TMPV1", "")).replace("/", "").replace("-", "")[:8])
                for col, name in fmap.items():
                    v = row.get(col)
                    if v not in (None, ""):
                        rows.setdefault(d, {})[name] = float(str(v).replace(",", ""))
    return pd.DataFrame.from_dict(rows, orient="index")


def fetch_fred(series_id: str, start: dt.date) -> pd.Series:
    key = os.getenv("FRED_API_KEY")
    if key:  # API 키가 있으면 공식 API
        r = requests.get("https://api.stlouisfed.org/fred/series/observations",
                         params=dict(series_id=series_id, api_key=key, file_type="json",
                                     observation_start=f"{start:%Y-%m-%d}"), timeout=20)
        r.raise_for_status()
        obs = r.json()["observations"]
        s = pd.Series({pd.Timestamp(o["date"]): o["value"] for o in obs})
    else:    # 키 없으면 공개 CSV
        url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}&cosd={start:%Y-%m-%d}"
        df = pd.read_csv(url)
        df.columns = ["date", "value"]
        s = pd.Series(df["value"].values, index=pd.to_datetime(df["date"]))
    return pd.to_numeric(s, errors="coerce").dropna().sort_index()


def fetch_yahoo(tickers: list[str], start: dt.date) -> pd.DataFrame:
    """티커별로 따로 받아 합친다 (일괄 download 시 일부 티커 이력이 잘리는 문제 회피)."""
    import yfinance as yf
    cols = {}
    for tk in tickers:
        h = yf.Ticker(tk).history(start=f"{start:%Y-%m-%d}", auto_adjust=False)
        if h.empty:
            raise RuntimeError(f"Yahoo {tk} 데이터 없음")
        idx = pd.DatetimeIndex(h.index).tz_localize(None).normalize()
        cols[tk] = pd.Series(h["Close"].values, index=idx)
    return pd.DataFrame(cols).sort_index()


def fetch_vkospi(start: dt.date, end: dt.date) -> pd.Series:
    """KRX Open API '파생상품지수 시세정보'(일자별 조회)를 로컬 캐시로 누적.
    키가 없으면 data/vkospi_manual.csv (date,value) 를 읽는다."""
    DATA_DIR.mkdir(exist_ok=True)
    cache = DATA_DIR / "vkospi_cache.csv"
    cached = (pd.read_csv(cache, parse_dates=["date"]).set_index("date")["value"]
              if cache.exists() else pd.Series(dtype=float))
    key = os.getenv("KRX_API_KEY")
    if key:
        today = pd.Timestamp(dt.date.today())
        new, fails, last_err = {}, 0, None
        for d in pd.bdate_range(start, end):
            if d in cached.index:
                continue
            js = None
            for attempt in range(3):          # 타임아웃 시 최대 3회 재시도
                try:
                    r = requests.get("https://data-dbg.krx.co.kr/svc/apis/idx/drvprod_dd_trd",
                                     params={"basDd": f"{d:%Y%m%d}"},
                                     headers={"AUTH_KEY": key}, timeout=40)
                    r.raise_for_status()
                    js = r.json()
                    break
                except requests.RequestException as e:
                    last_err = e
            if js is None:                    # 그날만 건너뛰고(캐시 안 함) 다음 실행 때 재시도
                print(f"[KRX] {d:%Y-%m-%d} 조회 실패: {last_err}")
                fails += 1
                if fails >= 5 and not new:    # 연속 실패면 접속 자체 문제로 판단
                    raise RuntimeError(f"KRX 접속 실패 반복: {last_err}")
                continue
            val = np.nan
            for row in js.get("OutBlock_1", []):
                nm = row.get("IDX_NM", "")
                if "변동성" in nm and "200" in nm and "코스닥" not in nm:
                    try:
                        val = float(str(row.get("CLSPRC_IDX", "")).replace(",", ""))
                    except ValueError:
                        pass
                    break
            if np.isnan(val) and d >= today:   # 당일 미발표분은 캐시하지 않음
                continue
            new[d] = val                        # 휴장일은 NaN 으로 캐시해 재조회 방지
        if new:
            cached = pd.concat([cached, pd.Series(new)]).sort_index()
            cached[~cached.index.duplicated(keep="last")].rename_axis("date") \
                .rename("value").to_csv(cache)
        return cached.dropna()
    manual = DATA_DIR / "vkospi_manual.csv"
    if manual.exists():
        df = pd.read_csv(manual, parse_dates=["date"])
        return df.set_index("date")["value"].astype(float).sort_index()
    raise RuntimeError("KRX_API_KEY 미설정 & data/vkospi_manual.csv 없음")


def build_series_live() -> tuple[dict[str, pd.Series], list[str]]:
    end = dt.date.today()
    start = end - dt.timedelta(days=FETCH_DAYS)
    out, errs = {}, []

    # --- 한국 금리 (ECOS)
    key = os.getenv("ECOS_API_KEY")
    try:
        if not key:
            raise RuntimeError("ECOS_API_KEY 미설정")
        k = pd.DataFrame({n: fetch_ecos(c, start, end, key) for n, c in ECOS_ITEMS.items()})
        out["kr_aa"] = ((k["aa"] - k["kr3"]) * 100).dropna()
        out["kr_bbb"] = ((k["bbb"] - k["kr3"]) * 100).dropna()
        out["kr_cpcd"] = ((k["cp"] - k["cd"]) * 100).dropna()
        out["kr_10_3"] = ((k["kr10"] - k["kr3"]) * 100).dropna()
    except Exception as e:  # noqa: BLE001
        errs.append(f"ECOS: {e}")

    # --- 원/달러 환율 (ECOS 731Y001 주요국 통화의 대원화환율, 매매기준율)
    try:
        if not key:
            raise RuntimeError("ECOS_API_KEY 미설정")
        out["usdkrw"] = fetch_ecos("0000001", start, end, key, table="731Y001")
    except Exception as e:  # noqa: BLE001
        errs.append(f"ECOS 환율: {e}")

    # --- 국내 레버리지 (금융투자협회 FreeSIS)
    try:
        kf = fetch_kofia(start, end)
        out["kr_credit"] = (kf["credit"] / 1e6).dropna()                   # 조원
        out["kr_credit_dep"] = (kf["credit"] / kf["deposit"] * 100).dropna()  # %
        out["kr_forced"] = (kf["forced_sale"] / 100).dropna()              # 억원
    except Exception as e:  # noqa: BLE001
        errs.append(f"KOFIA: {e}")

    # --- 미국 (FRED)
    try:
        out["us_hy"] = fetch_fred("BAMLH0A0HYM2", start) * 100
        out["us_ig"] = fetch_fred("BAMLC0A0CM", start) * 100
        out["us_10_2"] = fetch_fred("T10Y2Y", start) * 100
        walcl = fetch_fred("WALCL", start) / 1000      # 백만$ -> 십억$ (주간)
        tga = fetch_fred("WTREGEN", start) / 1000      # 백만$ -> 십억$ (주간)
        rrp = fetch_fred("RRPONTSYD", start)           # 십억$ (일간)
        idx = rrp.index.union(walcl.index).union(tga.index)
        nl = (walcl.reindex(idx).ffill() - tga.reindex(idx).ffill()
              - rrp.reindex(idx).ffill()).dropna()
        out["us_netliq"] = nl[nl.index.isin(rrp.index)]
    except Exception as e:  # noqa: BLE001
        errs.append(f"FRED: {e}")

    # --- 변동성 (Yahoo, VIX·VIX3M 은 실패/지연 시 FRED 로 대체)
    def fresh(s, name):
        s = s.dropna()
        if len(s) < 100:
            raise RuntimeError(f"{name} 이력 부족({len(s)}개)")
        lag = (pd.Timestamp(end) - pd.Timestamp(s.index[-1])).days
        if lag > STALE_DAYS:
            raise RuntimeError(f"{name} 최신값이 {s.index[-1]:%Y-%m-%d} (지연 {lag}일)")
        return s

    vix = vix3m = None
    try:
        y = fetch_yahoo(["^VIX", "^VIX3M", "^MOVE"], start)
    except Exception as e:  # noqa: BLE001
        y = pd.DataFrame()
        errs.append(f"Yahoo: {e}")
    for col, fred_id, slot in [("^VIX", "VIXCLS", "vix"), ("^VIX3M", "VXVCLS", "vix3m")]:
        try:
            s = fresh(y[col], f"Yahoo {col}")
        except Exception as e:  # noqa: BLE001
            try:
                s = fresh(fetch_fred(fred_id, start), f"FRED {fred_id}")
                print(f"[대체] {col}: {e} → FRED {fred_id} 사용")
            except Exception as e2:  # noqa: BLE001
                errs.append(f"{col}: {e} / {e2}")
                continue
        if slot == "vix":
            vix = s
        else:
            vix3m = s
    if vix is not None:
        out["vix"] = vix
    if vix is not None and vix3m is not None:
        out["vix_ratio"] = (vix / vix3m.reindex(vix.index)).dropna()
    try:
        out["move"] = fresh(y["^MOVE"], "Yahoo ^MOVE")
    except Exception as e:  # noqa: BLE001
        errs.append(f"MOVE: {e}")

    # --- VKOSPI (KRX)
    try:
        out["vkospi"] = fetch_vkospi(start, end)
    except Exception as e:  # noqa: BLE001
        errs.append(f"KRX(VKOSPI): {e}")
    return out, errs


def build_series_demo() -> tuple[dict[str, pd.Series], list[str]]:
    rng = np.random.default_rng(7)
    idx = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=290)
    base = dict(kr_aa=(55, .8), kr_bbb=(640, 1.2), kr_cpcd=(25, 1.5), kr_10_3=(40, 1.2),
                us_hy=(290, 3), us_ig=(80, .8), us_netliq=(5800, 15), us_10_2=(50, 1.5),
                vix=(17, .6), vix_ratio=(.87, .015), move=(80, 2), vkospi=(50, 2),
                usdkrw=(1380, 5), kr_credit=(30, .3), kr_credit_dep=(28, .4),
                kr_forced=(80, 8))
    out = {}
    for k, (m, sd) in base.items():
        x = np.cumsum(rng.normal(0, sd, len(idx)))
        x = x - x.mean() + m
        x[-15:] += np.linspace(0, 6 * sd, 15)   # 최근 상승 → 경보 확인용
        out[k] = pd.Series(x, index=idx)
    return out, []


# ---------------------------------------------------------------------------
# 통계·경보
# ---------------------------------------------------------------------------
def stats(s: pd.Series, rules) -> dict:
    s = s.dropna()
    s.index = pd.DatetimeIndex(pd.to_datetime(s.index)).tz_localize(None).astype("datetime64[ns]")
    s = s[~s.index.duplicated(keep="last")].sort_index()
    t = s.index.values                                   # numpy datetime64[ns]
    last_d, last = pd.Timestamp(t[-1]), float(s.iloc[-1])

    def cut(days):
        # 순수 파이썬 datetime 으로 계산 (일부 numpy/pandas 조합의 timedelta 경고 회피)
        return np.datetime64(last_d.to_pydatetime() - dt.timedelta(days=days), "ns")

    def back(days):
        p = s[t <= cut(days)]
        return float(last - p.iloc[-1]) if len(p) else np.nan

    win = s[t > cut(LOOKBACK_DAYS)]
    pct = float((win <= last).mean() * 100)
    alert = False
    for kind, th in rules:
        if kind == "pct_high" and pct >= th:
            alert = True
        elif kind == "pct_low" and pct <= th:
            alert = True
        elif kind == "abs_high" and last >= th:
            alert = True
        elif kind == "chg1m_high" and not np.isnan(back(30)) and back(30) >= th:
            alert = True
        elif kind == "spike":                 # 직전 20개 평균 대비 배수
            prev = s.iloc[-21:-1]
            if len(prev) >= 10 and prev.mean() > 0 and last >= th * prev.mean():
                alert = True
    return dict(date=last_d, value=last, chg_1w=back(7), chg_1m=back(30), pct=pct,
                median=float(win.median()), alert=alert, window=win)


def fmt_val(v, unit):
    return {"bp": f"{v:,.0f}bp", "$B": f"{v:,.0f}", "x": f"{v:.2f}x",
            "원": f"{v:,.1f}원", "조": f"{v:.2f}조", "%": f"{v:.1f}%",
            "억": f"{v:,.0f}억"}.get(unit, f"{v:.1f}")


def fmt_chg(d, unit):
    if d is None or np.isnan(d):
        return "n/a"
    dec = {"bp": 0, "$B": 0, "x": 2, "조": 2, "억": 0}.get(unit, 1)
    r = round(d, dec)
    sign = "+" if r >= 0 else "-"
    body = f"{abs(r):,.{dec}f}"
    suffix = {"bp": "bp", "원": "원", "조": "조", "%": "%p", "억": "억"}.get(unit, "")
    return f"{sign}{body}{suffix}"


# ---------------------------------------------------------------------------
# 출력
# ---------------------------------------------------------------------------
def render(results: dict, run_date: dt.date, path: Path) -> None:
    set_korean_font()
    nrow = -(-len(INDICATORS) // 4)
    H = 4 * nrow + 1.0                                     # 행당 4인치 + 머리/꼬리
    fig, axes = plt.subplots(nrow, 4, figsize=(16, H), dpi=110)
    fig.subplots_adjust(left=.04, right=.985, top=1 - 2.4 / H, bottom=1.05 / H,
                        hspace=.75, wspace=.2)

    alerts = [i["title"] for i in INDICATORS if results.get(i["key"], {}).get("alert")]
    fig.text(.04, 1 - .45 / H, f"유동성·신용 모니터  {run_date:%Y-%m-%d}", fontsize=20,
             weight="bold", color=INK, va="top")
    hdr = f"● 경보 {len(alerts)}개" + (" · " + ", ".join(alerts) if alerts else "")
    # 경보 목록이 길면 줄바꿈
    import textwrap
    hdr = "\n".join(textwrap.wrap(hdr, 95))
    fig.text(.04, 1 - 1.0 / H, hdr, fontsize=11.5, color=RED if alerts else MUTED,
             weight="bold", va="top", linespacing=1.4)
    fig.text(.985, 1 - .55 / H, "경보: 1년 백분위 상·하위 10% · 절대수준/급변 기준 초과",
             fontsize=8.5, color=GREY, ha="right", va="top")

    for ax, ind in zip(axes.flat, INDICATORS):
        r = results.get(ind["key"])
        color = RED if (r and r["alert"]) else INK
        ax.text(0, 1.30, ind["title"], transform=ax.transAxes, fontsize=11.5,
                weight="bold", color=INK)
        ax.text(0, 1.21, ind["sub"], transform=ax.transAxes, fontsize=8, color=GREY)
        for sp in ax.spines.values():
            sp.set_color("#e3e5e8")
        ax.tick_params(labelsize=7.5, colors=MUTED, length=0)
        ax.grid(False)
        if not r:
            ax.text(.5, .5, "데이터 없음", ha="center", va="center", color=GREY,
                    transform=ax.transAxes)
            ax.set_xticks([]), ax.set_yticks([])
            continue
        w = r["window"]
        ax.plot(w.index, w.values, color=color, lw=1.3)
        ax.scatter([w.index[-1]], [w.iloc[-1]], color=color, s=16, zorder=3)
        ax.axhline(r["median"], color=GREY, lw=.8, ls=(0, (3, 2)))
        for kind, th in ind["rules"]:
            if kind == "abs_high":
                ax.axhline(th, color=RED, lw=1.0, ls=(0, (1, 1.5)))
                lo, hi = ax.get_ylim()
                ax.set_ylim(min(lo, th), max(hi, th + (hi - lo) * .03))
        ax.text(0, 1.04, fmt_val(r["value"], ind["unit"]), transform=ax.transAxes,
                fontsize=13, weight="bold", color=color)
        ax.text(1, 1.05, f"1주 {fmt_chg(r['chg_1w'], ind['unit'])} · 1개월 "
                f"{fmt_chg(r['chg_1m'], ind['unit'])} · 백분위 {r['pct']:.0f}%",
                transform=ax.transAxes, fontsize=7.5, color=MUTED, ha="right")
        ax.text(1, -.16, f"기준일 {r['date']:%m/%d}", transform=ax.transAxes,
                fontsize=7.5, color=MUTED, ha="right")
        ax.xaxis.set_major_locator(mdates.MonthLocator(bymonth=[2, 5, 8, 11]))
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%y.%m"))

    fig.text(.04, .25 / H, "출처: 한국은행 ECOS, FRED, Yahoo Finance(CBOE·ICE), KRX, 금융투자협회 FreeSIS · "
             "회색 점선 = 1년 중앙값 · 빨간 점선 = 경보 수준 · 순유동성 단위 $B",
             fontsize=8, color=MUTED)
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def summary_text(results: dict, run_date: dt.date, errs: list[str]) -> str:
    alerts = [i["title"] for i in INDICATORS if results.get(i["key"], {}).get("alert")]
    lines = [f"유동성·신용 모니터 {run_date:%m/%d}",
             f"🔴 경보 {len(alerts)}개" + (" · " + ", ".join(alerts) if alerts else "")]
    for ind in INDICATORS:
        r = results.get(ind["key"])
        if not r:
            lines.append(f"⚠️ {ind['title']}: 데이터 없음")
            continue
        mark = "🔴" if r["alert"] else "▫️"
        lines.append(f"{mark} {ind['title']}: {fmt_val(r['value'], ind['unit'])} "
                     f"(1M {fmt_chg(r['chg_1m'], ind['unit'])})")
    if errs:
        lines.append("")
        lines += [f"⚠️ 수집오류 {e}" for e in errs]
    return "\n".join(lines)


def send_telegram(png: Path, text: str) -> bool:
    """성공 시 True. 실패 원인을 텔레그램 API 응답(description)까지 출력."""
    tok = (os.getenv("TELEGRAM_BOT_TOKEN") or "").strip()
    chat = (os.getenv("TELEGRAM_CHAT_ID") or "").strip()
    if not (tok and chat):
        print("[텔레그램] 전송 실패: TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID 미설정 "
              f"(토큰 {'있음' if tok else '없음'}, chat_id {'있음' if chat else '없음'})")
        return False
    # 사내망 등에서 프록시가 필요하면 .env 에 TELEGRAM_PROXY=http://주소:포트
    px = os.getenv("TELEGRAM_PROXY")
    proxies = {"https": px, "http": px} if px else None
    base = f"https://api.telegram.org/bot{tok}"

    def check(r, step):
        try:
            js = r.json()
        except ValueError:
            js = {}
        if not js.get("ok"):
            raise RuntimeError(f"{step} 실패 (HTTP {r.status_code}): "
                               f"{js.get('description', r.text[:200])}")

    # 여러 방: 쉼표(,)·세미콜론·공백·줄바꿈으로 구분. 예) 123456789,-1001234567890,@my_channel
    import re
    chats = [c for c in re.split(r"[,;\s]+", chat) if c]
    ok_all = True
    for c in chats:
        try:
            with open(png, "rb") as f:
                check(requests.post(f"{base}/sendPhoto", data={"chat_id": c},
                                    files={"photo": f}, timeout=60, proxies=proxies), "sendPhoto")
            # 텔레그램 메시지 최대 4096자
            check(requests.post(f"{base}/sendMessage", data={"chat_id": c, "text": text[:4000]},
                                timeout=30, proxies=proxies), "sendMessage")
            print(f"[텔레그램] 전송 완료 (chat_id 끝자리 ...{c[-3:]})")
        except Exception as e:  # noqa: BLE001
            ok_all = False
            # 오류 메시지에 봇 토큰이 노출되지 않도록 가림
            msg = str(e).replace(tok, "***TOKEN***")
            print(f"[텔레그램] 전송 실패 (chat_id 끝자리 ...{c[-3:]}): "
                  f"{type(e).__name__}: {msg[:300]}")
    print(f"[텔레그램] {len(chats)}곳 중 "
          f"{len(chats) if ok_all else '일부'} 전송 {'성공' if ok_all else '실패 - 위 줄 확인'}")
    return ok_all


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--demo", action="store_true", help="가상 데이터로 레이아웃 확인")
    ap.add_argument("--telegram", action="store_true", help="결과를 텔레그램으로 전송")
    a = ap.parse_args()
    load_env()
    OUT_DIR.mkdir(exist_ok=True)
    run_date = dt.date.today()

    series, errs = build_series_demo() if a.demo else build_series_live()
    results = {}
    for ind in INDICATORS:
        s = series.get(ind["key"])
        if s is not None and len(s.dropna()) > 20:
            try:                       # 한 지표 계산 오류가 전체 발송을 막지 않도록
                results[ind["key"]] = stats(s, ind["rules"])
            except Exception as e:  # noqa: BLE001
                errs.append(f"{ind['title']} 계산 오류: {type(e).__name__}: {e}")

    tag = f"{run_date:%Y%m%d}" + ("_demo" if a.demo else "")
    png, txt, csv = (OUT_DIR / f"monitor_{tag}.png", OUT_DIR / f"monitor_{tag}.txt",
                     OUT_DIR / f"monitor_{tag}.csv")
    render(results, run_date, png)
    text = summary_text(results, run_date, errs)
    txt.write_text(text, encoding="utf-8")
    pd.DataFrame([{"지표": i["title"], "기준일": results[i["key"]]["date"].date(),
                   "값": results[i["key"]]["value"], "1주변화": results[i["key"]]["chg_1w"],
                   "1개월변화": results[i["key"]]["chg_1m"], "1년백분위": results[i["key"]]["pct"],
                   "1년중앙값": results[i["key"]]["median"], "경보": results[i["key"]]["alert"]}
                  for i in INDICATORS if i["key"] in results]).to_csv(csv, index=False,
                                                                      encoding="utf-8-sig")
    print(text)
    print(f"\n저장: {png}\n      {txt}\n      {csv}")
    if a.telegram:
        if not send_telegram(png, text):
            return 2      # 텔레그램 실패 → GitHub Actions 빨간 X
        # 실제로 보낸 날만 기록 (예비 실행 중복 방지용)
        DATA_DIR.mkdir(exist_ok=True)
        (DATA_DIR / "last_sent.txt").write_text(f"{run_date:%Y-%m-%d}\n", encoding="utf-8")
    return 0 if not errs else 3   # 3 = 일부 지표 수집 실패(경고만)


def notify_crash(err: str) -> None:
    """스크립트가 중간에 멈추면 텔레그램으로 짧은 오류 알림이라도 보냄."""
    tok = (os.getenv("TELEGRAM_BOT_TOKEN") or "").strip()
    chat = (os.getenv("TELEGRAM_CHAT_ID") or "").strip()
    if not (tok and chat) or "--telegram" not in sys.argv:
        return
    import re
    for c in [c for c in re.split(r"[,;\s]+", chat) if c]:
        try:
            requests.post(f"https://api.telegram.org/bot{tok}/sendMessage",
                          data={"chat_id": c, "text": f"⚠️ 유동성·신용 모니터 실행 오류 "
                                f"{dt.date.today():%m/%d}\n{err[:3500]}"}, timeout=30)
        except Exception:  # noqa: BLE001
            pass


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit:
        raise
    except Exception as e:  # noqa: BLE001
        import traceback
        traceback.print_exc()
        tok = os.getenv("TELEGRAM_BOT_TOKEN") or "\0"
        notify_crash(f"{type(e).__name__}: {e}".replace(tok, "***TOKEN***"))
        sys.exit(4)       # 4 = 스크립트 중단 → GitHub Actions 빨간 X
