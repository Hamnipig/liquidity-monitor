#!/usr/bin/env python3
"""
국면 판단 모델 1단계 — 월간 데이터 패널 구축
목적: 한국 주식(코스피+코스닥 전 종목) 비중 30~100% / 나머지 현금, 월 1회 조정

출력 (regime_data/ 폴더)
  panel_monthly.csv     월말 기준 패널 (발표 시차 반영, '그 시점에 알 수 있던 값'만)
  coverage_report.csv   지표별 시작일·마지막일·결측률 → 학습 가능 기간 판단용
  raw/                  원천 시계열 캐시 (재실행 시 재사용)

사용법
  python regime_data_panel.py              # 전체 수집 (첫 실행 10~30분)
  python regime_data_panel.py --refresh    # 캐시 무시하고 다시 받기
  python regime_data_panel.py --find 수출   # ECOS 통계표 코드 검색 도우미

필요 키 (.env, 기존 모니터와 같은 파일 사용 가능)
  ECOS_API_KEY            한국은행 ECOS
  FRED_API_KEY            (선택) 없으면 공개 CSV 로 받음
  KRX_ID / KRX_PW         KRX Data Marketplace 계정 (pykrx 1.2 이상, 지수·밸류에이션)
"""
from __future__ import annotations

import argparse
import datetime as dt
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

BASE = Path(__file__).resolve().parent
OUT = BASE / "regime_data"
RAW = OUT / "raw"
# pandas 2.2 이상은 월말 별칭이 "ME", 이전 버전은 "M"
try:
    pd.date_range("2020-01-31", periods=1, freq="ME")
    ME = "ME"
except ValueError:
    ME = "M"
START = dt.date(2000, 1, 1)          # 패널 시작 (지표별 실제 시작은 coverage_report 로 확인)

# ---------------------------------------------------------------------------
# 지표 정의
#   lag = 발표 시차(개월). 월말 t 시점 패널에는 t-lag 월의 값이 들어감.
#         일간 시장 데이터는 0 (그날 바로 알 수 있음).
#   axis: growth(경기) / risk(위험선호·금융여건) / liq(국내 유동성·수급)
#         / val(밸류에이션) / mkt(시장 자체) / cash(현금수익)
# ---------------------------------------------------------------------------
FRED_SERIES = [
    # id,                 컬럼명,           axis,     lag, 집계
    ("CFNAIMA3",          "us_cfnai_ma3",   "growth", 1, "last"),   # 시카고연은 활동지수 3MA (월말 다음달 하순 발표)
    ("ICSA",              "us_claims",      "growth", 0, "mean"),   # 신규 실업수당 (주간, 목요일 발표)
    ("KORLOLITOAASTSAM",  "kr_oecd_cli",    "growth", 2, "last"),   # OECD 한국 선행지수 (1990~)
    ("BAA10Y",            "us_baa10y",      "risk",   0, "last"),   # Moody's Baa - 미10년 (1986~)
    ("NFCI",              "us_nfci",        "risk",   0, "last"),   # 시카고연은 금융여건 (주간)
    ("VIXCLS",            "vix",            "risk",   0, "last"),
    ("DTWEXBGS",          "usd_broad",      "risk",   0, "last"),   # 무역가중 달러 (2006~)
    ("T10YIE",            "us_bei10",       "risk",   0, "last"),   # 10년 기대인플레 (2003~)
    ("DGS10",             "us_10y",         "risk",   0, "last"),
    ("CPILFESL",          "us_core_cpi",    "risk",   1, "last"),   # 미국 근원 CPI (익월 중순 발표)
    ("USREC",             "us_recession",   "label",  0, "last"),   # NBER 침체 구간 (검증용, 사후 확정값)
]

# ECOS 일간 시장금리 (817Y002) — 기존 모니터에서 검증된 코드
ECOS_DAILY = [
    ("817Y002", "010200000", "kr_ktb3",  "liq"),
    ("817Y002", "010210000", "kr_ktb10", "liq"),
    ("817Y002", "010502000", "kr_cd91",  "cash"),
    ("817Y002", "010300000", "kr_aa3",   "risk"),
    ("817Y002", "010320000", "kr_bbb3",  "risk"),
    ("731Y001", "0000001",   "usdkrw",   "risk"),
]
# ECOS 월간
ECOS_MONTHLY = [
    # table,     item,       컬럼,          axis,  lag
    ("722Y001", "0101000",  "kr_base_rate", "liq", 0),   # 한국은행 기준금리
    ("901Y009", "0",        "kr_cpi",       "risk", 1),  # 소비자물가지수 총지수
]

KRX_INDEX = {"1001": "kospi", "2001": "kosdaq"}   # pykrx 지수 코드

# ECOS 자동 탐색 지표: 통계표 이름·항목 이름으로 코드를 찾아 regime_data/ecos_auto_codes.json 에 저장.
#   tables: 통계표 이름에 들어갈 단어 (앞쪽일수록 우선)
#   item:   1번 항목 이름 정규식,  sub: 2·3번 항목(통화기준·세부항목 등) 우선 정규식
#   lag:    발표 시차(개월)
ECOS_AUTO = [
    # item: 통계 대상(어떤 항목인지), sub: 함께 골라야 할 속성(기준·지표종류).
    # 모든 그룹에서 하나씩 고른 항목 이름을 합쳐 item·sub 가 모두 맞아야 채택.
    # table_exclude: 지역별·중단(~yyyy) 통계표 제외. 종료 시점이 2년 이상 지난 항목도 제외.
    dict(col="kr_exports", axis="growth", lag=1, tables=["수출입총괄", "수출입 총괄", "통관기준"],
         item=r"^수출(\(|$|액|금액|총액)", sub=r".",
         fred_fallback="XTEXVA01KRM667S", desc="수출금액 (통관)"),
    dict(col="kr_semi_export_value", axis="growth", lag=1, tables=["수출금액지수"],
         item=r"^반도체$|반도체$", sub=r"달러|.", desc="반도체 수출금액지수"),
    dict(col="kr_semi_export_price", axis="growth", lag=1, tables=["수출물가지수"],
         item=r"^반도체$|반도체$", sub=r"달러|계약통화", desc="반도체 수출물가지수 (달러 기준)"),
    dict(col="kr_bsi_mfg", axis="growth", lag=0, tables=["기업경기조사", "기업경기실사"],
         item=r"^제조업$|^제조업\(", sub=r"업황", prefer_table=r"실적",
         table_exclude=r"지역|업종|규모|형태|\(~|~\d{4}", desc="제조업 업황 BSI (전국)"),
    dict(col="kr_esi", axis="growth", lag=0, tables=["경제심리지수"],
         item=r"경제심리지수", sub=r"순환변동치", desc="경제심리지수 ESI (순환변동치)"),
    dict(col="kr_lei_cycle", axis="growth", lag=1, tables=["경기종합지수"],
         item=r"선행.*순환변동치", sub=r".", desc="선행지수 순환변동치 (통계청)"),
    dict(col="kr_cei_cycle", axis="growth", lag=1, tables=["경기종합지수"],
         item=r"동행.*순환변동치", sub=r".", desc="동행지수 순환변동치 (통계청)"),
]
# 통계청 KOSIS: 광업제조업동향조사 「산업별 광공업생산·출하·재고지수」 (orgId 101, tblId DT_1F02001)
# 재고순환지표 = 출하 전년비 - 재고 전년비 (통계청 정의, 제조업). 원지수 기준 전년비라 계절성 제거됨.
KOSIS_TABLE = dict(org="101", tbl="DT_1F02001")
KOSIS_SPECS = [
    dict(col="kr_mfg_shipment", ind=r"^(?:C\s*)?제조업$|^제조업", itm=r"출하", desc="제조업 출하지수"),
    dict(col="kr_mfg_inventory", ind=r"^(?:C\s*)?제조업$|^제조업", itm=r"재고", desc="제조업 재고지수"),
    dict(col="kr_semi_shipment", ind=r"반도체", itm=r"출하", desc="반도체 출하지수"),
    dict(col="kr_semi_inventory", ind=r"반도체", itm=r"재고", desc="반도체 재고지수"),
]
KOSIS_CODES = OUT / "kosis_codes.json"
AUTO_CODES = OUT / "ecos_auto_codes.json"


# ---------------------------------------------------------------------------
# 공통
# ---------------------------------------------------------------------------
def load_env(path: Path = BASE / ".env") -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


STALE: list[str] = []      # 새로 받기 실패 → 이전 캐시로 대신한 항목


def cached(name: str, fn, refresh: bool) -> pd.Series | pd.DataFrame:
    """raw/{name}.csv 캐시. refresh 때 받기 실패하면 이전 캐시로 대신하고 STALE 에 기록.
    캐시도 없으면 예외를 그대로 올려 상위에서 기록."""
    RAW.mkdir(parents=True, exist_ok=True)
    p = RAW / f"{name}.csv"

    def load():
        df = pd.read_csv(p, index_col=0, parse_dates=True)
        return df.iloc[:, 0] if df.shape[1] == 1 else df

    if p.exists() and not refresh:
        return load()
    try:
        obj = fn()
    except Exception as e:  # noqa: BLE001
        if p.exists():
            STALE.append(f"{name}: {type(e).__name__}: {str(e)[:120]}")
            return load()
        raise
    obj.to_csv(p)
    return obj


# ---------------------------------------------------------------------------
# 수집기
# ---------------------------------------------------------------------------
def fetch_fred(series_id: str) -> pd.Series:
    key = os.getenv("FRED_API_KEY")
    if key:
        r = requests.get("https://api.stlouisfed.org/fred/series/observations",
                         params=dict(series_id=series_id, api_key=key, file_type="json",
                                     observation_start="1980-01-01"), timeout=40)
        r.raise_for_status()
        obs = r.json()["observations"]
        s = pd.Series({pd.Timestamp(o["date"]): o["value"] for o in obs})
    else:
        df = pd.read_csv(f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}")
        s = pd.Series(df.iloc[:, 1].values, index=pd.to_datetime(df.iloc[:, 0]))
    return pd.to_numeric(s, errors="coerce").dropna().sort_index().rename(series_id)


def fetch_ecos(table: str, item: str, period: str, start: dt.date, end: dt.date) -> pd.Series:
    key = os.environ["ECOS_API_KEY"]
    fmt = {"D": "%Y%m%d", "M": "%Y%m"}[period]
    url = (f"https://ecos.bok.or.kr/api/StatisticSearch/{key}/json/kr/1/100000/"
           f"{table}/{period}/{start.strftime(fmt)}/{end.strftime(fmt)}/{item}")
    js = requests.get(url, timeout=60).json()
    if "StatisticSearch" not in js:
        raise RuntimeError(f"ECOS {table}/{item}: {js.get('RESULT', js)}")
    rows = js["StatisticSearch"]["row"]
    idx = [pd.Timestamp(x["TIME"]) if period == "D"
           else pd.Timestamp(x["TIME"][:4] + "-" + x["TIME"][4:6] + "-01") for x in rows]
    return pd.Series([float(x["DATA_VALUE"]) for x in rows], index=idx).sort_index()


def ecos_find(keyword: str) -> None:
    """ECOS 통계표/항목 코드 검색 (코드를 모를 때)."""
    key = os.environ["ECOS_API_KEY"]
    js = requests.get(f"https://ecos.bok.or.kr/api/StatisticTableList/{key}/json/kr/1/10000",
                      timeout=60).json()
    tabs = pd.DataFrame(js["StatisticTableList"]["row"])
    hit = tabs[tabs["STAT_NAME"].str.contains(keyword, na=False)]
    print(hit[["STAT_CODE", "STAT_NAME", "CYCLE"]].to_string(index=False))
    for code in hit["STAT_CODE"].dropna().head(5):
        it = requests.get(f"https://ecos.bok.or.kr/api/StatisticItemList/{key}/json/kr/1/200/{code}",
                          timeout=60).json()
        rows = it.get("StatisticItemList", {}).get("row", [])
        print(f"\n[{code}] 항목 (상위 15개)")
        for r in rows[:15]:
            print(f"  {r.get('ITEM_CODE')}  {r.get('ITEM_NAME')}  {r.get('CYCLE')}  "
                  f"{r.get('START_TIME')}~{r.get('END_TIME')}")


def _ecos_json(path: str) -> dict:
    key = os.environ["ECOS_API_KEY"]
    return requests.get(f"https://ecos.bok.or.kr/api/{path.format(key=key)}", timeout=60).json()


def ecos_resolve(spec: dict, tables: pd.DataFrame) -> dict | None:
    """통계표·항목 이름으로 코드 조합을 찾음. 반환: {table, items[], names[], start, end, unit}."""
    import re
    recent = f"{dt.date.today().year - 2}{dt.date.today().month:02d}"
    cand = []
    for rank, kw in enumerate(spec["tables"]):
        hit = tables[tables["STAT_NAME"].str.contains(kw, na=False, regex=False)]
        for _, t in hit.iterrows():
            if spec.get("table_exclude") and re.search(spec["table_exclude"], t["STAT_NAME"]):
                continue
            bonus = -0.5 if spec.get("prefer_table") and re.search(spec["prefer_table"], t["STAT_NAME"]) else 0
            cand.append((rank + bonus, t["STAT_CODE"], t["STAT_NAME"]))
    want = [spec["item"], spec.get("sub", ".")]
    seen, found = set(), []
    for rank, code, tname in sorted(cand):
        if code in seen:
            continue
        seen.add(code)
        rows = _ecos_json(f"StatisticItemList/{{key}}/json/kr/1/2000/{code}").get(
            "StatisticItemList", {}).get("row", [])
        rows = [r for r in rows if r.get("CYCLE") == "M"
                and (r.get("END_TIME") or "999999") >= recent]          # 중단된 항목 제외
        if not rows:
            continue
        groups = sorted({r.get("GRP_CODE") or "Group1" for r in rows})
        pick, names, used = [], [], set()
        for g in groups:
            gr = [r for r in rows if (r.get("GRP_CODE") or "Group1") == g]
            gr.sort(key=lambda r: (r.get("START_TIME") or "999999", len(r.get("ITEM_NAME", ""))))
            chosen = None
            subs = [x for x in want[1].split("|")]               # 'A|B|.' → A 우선, '.'은 아무거나
            hit = lambda rx, rs: rs if rx == "." else [r for r in rs if re.search(rx, r.get("ITEM_NAME", ""))]
            if 0 not in used:
                m = hit(want[0], gr)
                if m:
                    used.add(0)
                    chosen = m[0]
                    if 1 not in used:                            # 같은 그룹 안에서 sub 까지 맞는 항목 우선
                        for alt in subs:
                            if alt == ".":
                                break
                            mm = hit(alt, m)
                            if mm:
                                chosen = mm[0]; used.add(1)
                                break
            if chosen is None and 1 not in used:
                for alt in subs:
                    mm = hit(alt, gr)
                    if mm:
                        chosen = mm[0]; used.add(1)
                        break
            if chosen is None:
                chosen = gr[0]                            # 담당 없음 → 첫 항목(보통 총계)
            pick.append(chosen["ITEM_CODE"]); names.append(chosen["ITEM_NAME"])
        sub_required = "." not in want[1].split("|")
        if 0 not in used or (sub_required and 1 not in used):
            continue
        g1 = [r for r in rows if r["ITEM_CODE"] in pick]
        start = max((r.get("START_TIME") or "0") for r in g1)
        end = min((r.get("END_TIME") or "999999") for r in g1)
        found.append(dict(table=code, table_name=tname, items=pick, names=names,
                          start=start, end=end, unit=g1[0].get("UNIT_NAME"), _rank=rank))
        if len(found) >= 6:
            break
    if not found:
        return None
    # 우선순위 표 순서가 같으면 더 긴 이력
    found.sort(key=lambda r: (r["_rank"], r["start"]))
    best = found[0]
    best.pop("_rank")
    return best


def _kosis_json(params: dict):
    import json, re
    key = os.environ["KOSIS_API_KEY"]
    base = "https://kosis.kr/openapi/Param/statisticsParameterData.do"
    q = dict(method="getList", apiKey=key, format="json", jsonVD="Y", prdSe="M",
             orgId=KOSIS_TABLE["org"], tblId=KOSIS_TABLE["tbl"], **params)
    txt = requests.get(base, params=q, timeout=90).text
    try:
        js = json.loads(txt)
    except ValueError:                                   # 구형 응답: 키에 따옴표 없음
        js = json.loads(re.sub(r'([{,])\s*([A-Za-z_][A-Za-z0-9_]*)\s*:', r'\1"\2":', txt))
    if isinstance(js, dict) and ("err" in js or "errMsg" in js):
        raise RuntimeError(f"KOSIS {KOSIS_TABLE['tbl']}: {js.get('err')} {js.get('errMsg')}")
    return js


def kosis_resolve(refresh: bool) -> dict:
    """KOSIS 통계표의 최신 1개월 전체 항목을 받아 이름으로 산업·항목 코드를 고름."""
    import json, re
    saved = json.loads(KOSIS_CODES.read_text(encoding="utf-8")) if KOSIS_CODES.exists() else {}
    if saved and not refresh and all(s["col"] in saved for s in KOSIS_SPECS):
        return saved
    rows, last_err = None, None
    for depth in (1, 2, 3):                              # 분류 단계 수를 모르므로 1→3 단계 시도
        objs = {f"objL{i}": "ALL" for i in range(1, depth + 1)}
        try:
            rows = _kosis_json(dict(itmId="ALL", newEstPrdCnt="1", **objs))
            if isinstance(rows, list) and rows:
                break
        except Exception as e:  # noqa: BLE001
            last_err = e
            rows = None
    if not rows:
        raise RuntimeError(f"KOSIS 항목 목록 조회 실패: {last_err}")
    df = pd.DataFrame(rows)
    cl = [c for c in ("C1", "C2", "C3", "C4") if c in df.columns]
    namecols = ["ITM_NM"] + [f"{c}_NM" for c in cl]
    for c in namecols:
        df[c] = df[c].astype(str).str.strip()
    # 진단용: 분류별 고유 이름 저장 (찾지 못할 때 이 파일로 원인 확인)
    OUT.mkdir(exist_ok=True)
    pd.concat([pd.DataFrame({"column": c, "name": df[c].unique()}) for c in namecols]) \
        .to_csv(OUT / "kosis_catalog.csv", index=False, encoding="utf-8-sig")
    total_rx = r"^계$|합계|^전국$|^총지수$|^전체$"

    def col_for(rx, cols):
        """정규식이 맞는 값이 있는 분류 열 (분류 순서가 표마다 달라 이름으로 찾음)."""
        for c in cols:
            if df[c].str.contains(rx, na=False, regex=True).any():
                return c
        return None

    for s in KOSIS_SPECS:
        icol = col_for(s["itm"], namecols)                     # 출하/재고가 항목이든 분류든
        ncol = col_for(s["ind"], [c for c in namecols if c != icol])   # 산업 분류 열
        if not icol or not ncol:
            saved[s["col"]] = None
            continue
        d = df[df[icol].str.contains(s["itm"], na=False) & df[ncol].str.contains(s["ind"], na=False)]
        raw = d[~d[namecols].apply(lambda r: r.str.contains("계절|추세")).any(axis=1)]
        d = raw if len(raw) else d                              # 원지수 우선 (전년비로 계절성 제거)
        for c in namecols:                                      # 나머지 분류(시도 등)는 합계·전국
            if c in (icol, ncol):
                continue
            tot = d[d[c].str.contains(total_rx, na=False)]
            d = tot if len(tot) else d
        if not len(d):
            saved[s["col"]] = None
            continue
        d = d.assign(_len=d[ncol].str.len() + d[icol].str.len()).sort_values("_len")
        r = d.iloc[0]
        saved[s["col"]] = dict(itmId=r["ITM_ID"], itm_nm=r["ITM_NM"],
                               **{f"obj{c}": r[c] for c in cl},
                               names=" / ".join(str(r[f"{c}_NM"]) for c in cl),
                               unit=r.get("UNIT_NM"))
    OUT.mkdir(exist_ok=True)
    KOSIS_CODES.write_text(json.dumps(saved, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    return saved


def fetch_kosis(info: dict, start: dt.date, end: dt.date) -> pd.Series:
    params = dict(itmId=info["itmId"], startPrdDe=f"{start:%Y%m}", endPrdDe=f"{end:%Y%m}")
    for i, c in enumerate(("C1", "C2", "C3"), 1):
        if f"obj{c}" in info:
            params[f"objL{i}"] = info[f"obj{c}"]
    rows = _kosis_json(params)
    s = pd.Series({pd.Timestamp(r["PRD_DE"][:4] + "-" + r["PRD_DE"][4:6] + "-01"):
                   pd.to_numeric(r.get("DT"), errors="coerce") for r in rows})
    s = s.dropna().sort_index()
    if s.empty:
        raise RuntimeError("KOSIS 응답 비어 있음")
    return s


def ecos_auto_codes(refresh: bool) -> dict:
    """자동 탐색 결과를 파일로 저장·재사용. 사용자가 파일을 직접 고쳐도 됨."""
    import json
    saved = json.loads(AUTO_CODES.read_text(encoding="utf-8")) if AUTO_CODES.exists() else {}
    if saved.get("_v") != 2:                              # 탐색 규칙이 바뀌면 자동 재탐색
        saved = {k: v for k, v in saved.items() if isinstance(v, dict) and v.get("manual")}
    todo = [s for s in ECOS_AUTO
            if not (saved.get(s["col"]) or {}).get("manual")       # "manual": true 는 그대로 둠
            and (refresh or s["col"] not in saved)]
    if todo:
        tabs = pd.DataFrame(_ecos_json("StatisticTableList/{key}/json/kr/1/10000")
                            ["StatisticTableList"]["row"])
        for s in todo:
            try:
                saved[s["col"]] = ecos_resolve(s, tabs)
            except Exception as e:  # noqa: BLE001
                saved[s["col"]] = None
                print(f"  ✗ {s['col']} 탐색 오류: {e}")
    saved["_v"] = 2
    OUT.mkdir(exist_ok=True)
    AUTO_CODES.write_text(json.dumps(saved, ensure_ascii=False, indent=1), encoding="utf-8")
    return saved


def fetch_ecos_multi(table: str, items: list[str], start: dt.date, end: dt.date) -> pd.Series:
    key = os.environ["ECOS_API_KEY"]
    url = (f"https://ecos.bok.or.kr/api/StatisticSearch/{key}/json/kr/1/100000/"
           f"{table}/M/{start:%Y%m}/{end:%Y%m}/" + "/".join(items))
    js = requests.get(url, timeout=60).json()
    if "StatisticSearch" not in js:
        raise RuntimeError(f"ECOS {table}/{'/'.join(items)}: {js.get('RESULT', js)}")
    rows = js["StatisticSearch"]["row"]
    s = pd.Series({pd.Timestamp(x["TIME"][:4] + "-" + x["TIME"][4:6] + "-01"):
                   pd.to_numeric(x["DATA_VALUE"], errors="coerce") for x in rows})
    return s.dropna().sort_index()


def fetch_foreign_flow(stock, start: dt.date, end: dt.date) -> pd.DataFrame:
    """코스피·코스닥 외국인 순매수 금액(원, 일간). 연 단위 조회."""
    out = {}
    for mkt in ("KOSPI", "KOSDAQ"):
        parts = []
        for y in range(start.year, end.year + 1):
            a = max(start, dt.date(y, 1, 1)); b = min(end, dt.date(y, 12, 31))
            try:
                df = stock.get_market_trading_value_by_date(f"{a:%Y%m%d}", f"{b:%Y%m%d}", mkt)
            except Exception:  # noqa: BLE001
                df = None
            if df is not None and len(df) and "외국인합계" in df.columns:
                parts.append(df["외국인합계"])
            time.sleep(0.5)
        if parts:
            s = pd.concat(parts)
            s.index = pd.to_datetime(s.index)
            out[mkt.lower()] = s[~s.index.duplicated()].sort_index()
    if not out:
        raise RuntimeError("외국인 순매수 응답 없음")
    return pd.DataFrame(out)


def import_pykrx():
    """pykrx 1.2+ 는 import 시 KRX 로그인. 실패 원인을 알기 쉽게 표시."""
    if not (os.getenv("KRX_ID") and os.getenv("KRX_PW")):
        raise RuntimeError("KRX_ID / KRX_PW 미설정 (KRX Data Marketplace 계정 필요)")
    try:
        from pykrx import stock
        import pykrx
    except Exception as e:  # noqa: BLE001
        raise RuntimeError(f"pykrx import/로그인 실패: {type(e).__name__}: {e}")
    ver = tuple(int(x) for x in pykrx.__version__.split(".")[:2])
    if ver < (1, 2):
        raise RuntimeError(f"pykrx {pykrx.__version__} 는 KRX 로그인 미지원 → "
                           "pip install -U 'pykrx>=1.2' 필요")
    # 로그인 실패 시 pykrx 는 예외 없이 빈 응답만 주고 호출마다 재로그인을 시도함
    # → 비밀번호 오류 누적으로 계정이 잠길 수 있으므로, 시험 조회 1번으로 판정하고 즉시 중단
    try:
        end = dt.date.today(); start = end - dt.timedelta(days=14)
        test = stock.get_index_ohlcv(f"{start:%Y%m%d}", f"{end:%Y%m%d}", "1001",
                                     name_display=False)
        ok = test is not None and len(test) > 0
    except Exception:  # noqa: BLE001
        ok = False
    if not ok:
        raise RuntimeError("KRX 로그인 실패로 판단 → KRX 조회를 모두 건너뜀 "
                           "(계정 잠금 방지). data.krx.co.kr 에서 같은 아이디/비밀번호로 "
                           "직접 로그인되는지 확인 후 .env 를 고치세요")
    return stock


def fetch_krx_index(stock, code: str, start: dt.date, end: dt.date) -> pd.DataFrame:
    """지수 OHLCV + 상장시가총액, 연 단위로 나눠 조회 (요청 1회 실패 시 1번 재시도)."""
    parts = []
    for y in range(start.year, end.year + 1):
        a = max(start, dt.date(y, 1, 1)); b = min(end, dt.date(y, 12, 31))
        for attempt in range(2):
            try:
                df = stock.get_index_ohlcv(f"{a:%Y%m%d}", f"{b:%Y%m%d}", code,
                                           name_display=False)
                break
            except Exception:  # noqa: BLE001
                if attempt:
                    raise
                time.sleep(3)
        if df is not None and len(df):
            parts.append(df)
        time.sleep(0.5)                       # KRX 부하·계정 잠금 방지
    if not parts:
        raise RuntimeError(f"KRX 지수 {code} 응답 없음 (로그인 상태 확인)")
    df = pd.concat(parts)
    keep = [c for c in ["종가", "상장시가총액"] if c in df.columns]
    out = df[keep].rename(columns={"종가": "close", "상장시가총액": "mcap"})
    out.index = pd.to_datetime(out.index)
    return out[~out.index.duplicated()].sort_index()


def fetch_krx_fundamental(stock, code: str, start: dt.date, end: dt.date) -> pd.DataFrame:
    parts = []
    for y in range(start.year, end.year + 1):
        a = max(start, dt.date(y, 1, 1)); b = min(end, dt.date(y, 12, 31))
        try:
            df = stock.get_index_fundamental(f"{a:%Y%m%d}", f"{b:%Y%m%d}", code)
        except Exception:  # noqa: BLE001
            df = None
        if df is not None and len(df):
            parts.append(df)
        time.sleep(0.5)
    if not parts:
        raise RuntimeError(f"KRX 지수 {code} 밸류에이션 응답 없음")
    df = pd.concat(parts)
    cols = {"PER": "per", "PBR": "pbr", "배당수익률": "dy"}
    out = df[[c for c in cols if c in df.columns]].rename(columns=cols)
    out = out.replace(0, np.nan)              # 0 = 미산출 (KRX 관행)
    out.index = pd.to_datetime(out.index)
    return out[~out.index.duplicated()].sort_index()


KOFIA_URL = "https://freesis.kofia.or.kr/meta/getMetaDataList.do"
KOFIA_WARMUP = ("https://freesis.kofia.or.kr/stat/FreeSIS.do?"
                "parentDivId=MSIS10000000000000&serviceId=STATSCU0100000060")
KOFIA_FIELDS = {"STATSCU0100000070BO": {"TMPV2": "credit"},
                "STATSCU0100000060BO": {"TMPV2": "deposit", "TMPV6": "forced_sale"}}


def fetch_kofia(start: dt.date, end: dt.date) -> pd.DataFrame:
    """금투협 신용융자·예탁금·반대매매 (백만원). 월 단위 조회."""
    sess = requests.Session()
    sess.headers.update({"User-Agent": "Mozilla/5.0", "Referer": KOFIA_WARMUP})
    try:
        sess.get(KOFIA_WARMUP, timeout=60)     # 세션 쿠키 (실패해도 조회는 시도)
    except Exception:  # noqa: BLE001
        pass
    rows: dict = {}
    for a in pd.date_range(start, end, freq="MS"):
        b = min((a + pd.offsets.MonthEnd(0)).date(), end)
        for obj, fmap in KOFIA_FIELDS.items():
            body = {"dmSearch": {"tmpV40": "1000000", "tmpV41": "1", "tmpV1": "D",
                                 "tmpV45": f"{a:%Y%m%d}", "tmpV46": f"{b:%Y%m%d}", "OBJ_NM": obj}}
            for k in range(3):
                try:
                    js = sess.post(KOFIA_URL, json=body, timeout=60).json()
                    break
                except Exception:  # noqa: BLE001
                    if k == 2:
                        raise
                    time.sleep(5 * (k + 1))
            for row in js.get("ds1", []):
                d = pd.Timestamp(str(row.get("TMPV1", "")).replace("/", "").replace("-", "")[:8])
                for col, name in fmap.items():
                    v = row.get(col)
                    if v not in (None, ""):
                        rows.setdefault(d, {})[name] = float(str(v).replace(",", ""))
        time.sleep(0.2)
    if not rows:
        raise RuntimeError("KOFIA 응답 없음")
    return pd.DataFrame.from_dict(rows, orient="index").sort_index()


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


# ---------------------------------------------------------------------------
# 월간 정렬
# ---------------------------------------------------------------------------
def to_month_end(s: pd.Series, how: str = "last", lag: int = 0) -> pd.Series:
    """일/주/월 시계열 → 월말 인덱스. lag 개월만큼 뒤로 밀어 '그때 알 수 있던 값'으로."""
    s = s.dropna()
    m = s.resample(ME).last() if how == "last" else s.resample(ME).mean()
    if lag:
        m = m.shift(lag, freq=ME)
    return m


def build_market(kospi: pd.DataFrame, kosdaq: pd.DataFrame | None,
                 fund: dict[str, pd.DataFrame], cd91: pd.Series) -> tuple[pd.DataFrame, pd.Series]:
    """
    시장 합성지수(코스피+코스닥 시가총액 가중) 일간 수익률 → 월간 목표변수.
    반환: (월간 시장 패널, 일간 합성 지수 레벨)
    """
    px = pd.DataFrame({"kospi": kospi["close"]})
    cap = pd.DataFrame({"kospi": kospi.get("mcap")})
    if kosdaq is not None and len(kosdaq):
        px["kosdaq"] = kosdaq["close"]
        cap["kosdaq"] = kosdaq.get("mcap")
    px = px.sort_index()
    cap = cap.replace(0, np.nan)                          # KRX 초기 구간 시가총액 0 = 미제공
    ret = px.pct_change()
    w = cap.reindex(px.index).ffill().shift(1)            # 전일 시총 비중
    # 두 시장 시총이 모두 있을 때만 가중. 한쪽만 있으면(예: KRX 가 2001-05 까지 코스피
    # 시총 미제공) 그 시장 100% 가 되어 왜곡되므로 코스피 단독으로 대체
    both = w.notna().all(axis=1) & ret.notna().all(axis=1) if w.shape[1] == 2 else w.notna().all(axis=1)
    w = w.div(w.sum(axis=1), axis=0)
    comp_ret = (ret * w).sum(axis=1, min_count=1).where(both)
    comp_ret = comp_ret.fillna(ret["kospi"])               # 시총 미제공 구간 = 코스피
    level = (1 + comp_ret.fillna(0)).cumprod()

    # 배당수익률: 시총가중 (없으면 코스피 값)
    dy = pd.DataFrame({k: v["dy"] for k, v in fund.items() if "dy" in v}).reindex(px.index).ffill()
    if dy.shape[1] == 2:
        dyw = cap.reindex(px.index).ffill()
        den = dyw.where(dy.notna()).sum(axis=1, min_count=1)
        dy_comp = (dy * dyw).sum(axis=1, min_count=1) / den
        dy_comp = dy_comp.fillna(dy.get("kospi"))         # 시총 미제공 구간은 코스피 값
    elif dy.shape[1] == 1:
        dy_comp = dy.iloc[:, 0]
    else:
        dy_comp = pd.Series(np.nan, index=px.index)

    m = pd.DataFrame(index=level.resample(ME).last().index)
    m["mkt_level"] = level.resample(ME).last()
    m["mkt_ret_px"] = m["mkt_level"].pct_change()
    m["mkt_dy"] = dy_comp.resample(ME).last()
    # 근사 총수익률 = 가격수익률 + 전월말 배당수익률/12
    m["mkt_ret_tr"] = m["mkt_ret_px"] + m["mkt_dy"].shift(1) / 100 / 12
    m["cash_ret"] = to_month_end(cd91).shift(1) / 100 / 12   # 전월말 CD91 ÷ 12
    m["excess_ret"] = m["mkt_ret_tr"] - m["cash_ret"]
    # 실현변동성 (VKOSPI 장기 이력 대용, 연율 %)
    m["mkt_rvol_1m"] = comp_ret.rolling(21).std().resample(ME).last() * np.sqrt(252) * 100
    # 추세: 10개월 이동평균 대비
    m["mkt_vs_ma10"] = m["mkt_level"] / m["mkt_level"].rolling(10).mean() - 1

    # ---- 목표변수 (미래값: 학습 라벨 전용, 피처로 쓰면 안 됨) ----
    tr = 1 + m["mkt_ret_tr"]                              # 결측은 결측 그대로 (0% 로 채우지 않음)
    cash = 1 + m["cash_ret"]
    for h in (1, 3):
        fwd_tr = tr[::-1].rolling(h).apply(np.prod, raw=True)[::-1].shift(-1)
        fwd_cash = cash[::-1].rolling(h).apply(np.prod, raw=True)[::-1].shift(-1)
        m[f"y_excess_{h}m"] = fwd_tr - fwd_cash
        # 향후 h개월 최대낙폭 (일간 합성 지수 기준)
        mdd = {}
        for t in m.index:
            seg = level[(level.index > t) & (level.index <= t + pd.offsets.MonthEnd(h))]
            if len(seg) < 5 or t not in m.index:
                continue
            base = level[level.index <= t]
            if not len(base):
                continue
            path = pd.concat([base.iloc[-1:], seg])
            mdd[t] = (path / path.cummax() - 1).min()
        m[f"y_mdd_{h}m"] = pd.Series(mdd)
        # 아직 끝나지 않은 달이 미래 구간에 걸리면 라벨 제외 (불완전 수익률 방지)
        today = pd.Timestamp(dt.date.today())
        last_done = today + pd.offsets.MonthEnd(0)
        if today != last_done:
            last_done = today - pd.offsets.MonthEnd(1)
        bad = m.index + pd.offsets.MonthEnd(h) > last_done
        m.loc[bad, [f"y_excess_{h}m", f"y_mdd_{h}m"]] = np.nan
    return m, level


# ---------------------------------------------------------------------------
# 메인
# ---------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true", help="캐시 무시하고 다시 받기")
    ap.add_argument("--kofia-full", action="store_true", help="금투협을 2000년부터 다시 받기 (--refresh 와 함께)")
    ap.add_argument("--find", metavar="키워드", help="ECOS 통계표 코드 검색")
    ap.add_argument("--resolve", action="store_true",
                    help="ECOS 자동 탐색 코드를 다시 찾고 결과만 출력 (데이터 수집 안 함)")
    a = ap.parse_args()
    load_env()
    if a.find:
        ecos_find(a.find)
        return 0
    if a.resolve:
        codes = ecos_auto_codes(True)
        print("\n=== ECOS 자동 탐색 결과 (regime_data/ecos_auto_codes.json) ===")
        for s in ECOS_AUTO:
            i = codes.get(s["col"])
            print(f"{s['desc']:<26s} " + (f"{i['table']} {i['table_name']} | {' / '.join(i['names'])} "
                                          f"| {i['items']} | {i['start']}~{i.get('end')} | {i['unit']}"
                                          if i else "찾지 못함"))
        print("\n=== KOSIS 자동 탐색 결과 (regime_data/kosis_codes.json) ===")
        if not os.getenv("KOSIS_API_KEY"):
            print("KOSIS_API_KEY 미설정 → .env 에 추가 필요 (재고순환지표·반도체 출하/재고)")
        else:
            try:
                kc = kosis_resolve(True)
                for s in KOSIS_SPECS:
                    i = kc.get(s["col"])
                    print(f"{s['desc']:<26s} " + (f"{i['itm_nm']} | {i['names']} | itmId={i['itmId']} "
                                                  f"| {i.get('unit')}" if i else "찾지 못함"))
                if not all(kc.get(s["col"]) for s in KOSIS_SPECS):
                    cat = pd.read_csv(OUT / "kosis_catalog.csv")
                    print("\n[진단] KOSIS 통계표 분류별 이름 (일부) → regime_data/kosis_catalog.csv")
                    for c, g in cat.groupby("column", sort=False):
                        print(f"  {c} ({len(g)}개): {', '.join(g['name'].astype(str).head(12))}")
            except Exception as e:  # noqa: BLE001
                print(f"KOSIS 탐색 실패: {e}")
        return 0

    OUT.mkdir(exist_ok=True)
    end = dt.date.today()
    cols: dict[str, pd.Series] = {}
    meta: dict[str, dict] = {}
    errs: list[str] = []

    def add(name, s, axis, lag, src, how="last"):
        raw_first = s.dropna().index.min() if len(s.dropna()) else pd.NaT
        cols[name] = to_month_end(s, how, lag)
        meta[name] = dict(axis=axis, lag_m=lag, source=src, raw_first=raw_first)

    # FRED
    for sid, name, axis, lag, how in FRED_SERIES:
        try:
            s = cached(f"fred_{sid}", lambda sid=sid: fetch_fred(sid), a.refresh)
            add(name, s, axis, lag, f"FRED {sid}", how)
            print(f"  ✓ FRED {sid:18s} {s.index.min():%Y-%m} ~ {s.index.max():%Y-%m}")
        except Exception as e:  # noqa: BLE001
            errs.append(f"FRED {sid}: {e}")

    # ECOS
    daily_cache: dict[str, pd.Series] = {}
    for table, item, name, axis in ECOS_DAILY:
        try:
            s = cached(f"ecos_{table}_{item}",
                       lambda t=table, i=item: fetch_ecos(t, i, "D", START, end), a.refresh)
            daily_cache[name] = s
            add(name, s, axis, 0, f"ECOS {table}/{item}")
            print(f"  ✓ ECOS {table}/{item:10s} {s.index.min():%Y-%m} ~ {s.index.max():%Y-%m}")
        except Exception as e:  # noqa: BLE001
            errs.append(f"ECOS {table}/{item} ({name}): {e}")
    for table, item, name, axis, lag in ECOS_MONTHLY:
        try:
            s = cached(f"ecos_{table}_{item}",
                       lambda t=table, i=item: fetch_ecos(t, i, "M", START, end), a.refresh)
            add(name, s, axis, lag, f"ECOS {table}/{item}")
            print(f"  ✓ ECOS {table}/{item:10s} {s.index.min():%Y-%m} ~ {s.index.max():%Y-%m}")
        except Exception as e:  # noqa: BLE001
            errs.append(f"ECOS {table}/{item} ({name}): {e}")

    # 금투협: 기존 캐시 + 최근분만 추가로 받음 (전체 재조회는 요청 650회라 피함)
    try:
        kp = RAW / "kofia_daily.csv"
        kf = pd.read_csv(kp, index_col=0, parse_dates=True) if kp.exists() else None
        daily_mon = BASE.parent / "data" / "kofia_cache.csv"     # 일간 모니터가 쌓는 캐시(같은 저장소)
        if daily_mon.exists():
            dm = pd.read_csv(daily_mon, index_col=0, parse_dates=True)[["credit", "deposit", "forced_sale"]]
            kf = dm if kf is None else dm.combine_first(kf)
        since = START if kf is None or (a.refresh and a.kofia_full) else \
            (kf.index.max() - pd.Timedelta(days=15)).date()
        try:
            try:
                new = fetch_kofia_public(since, end)              # 1순위: 공공데이터포털
                src = "공공데이터포털"
            except Exception as e1:  # noqa: BLE001
                print(f"  (금투협 공공데이터 API 실패 → 금투협 사이트 시도: {str(e1)[:100]})")
                new = fetch_kofia(since, end)
                src = "금투협 사이트"
            if kf is not None:                                     # 겹치는 날짜로 값 일치 확인
                ov = new.index.intersection(kf.index)
                if len(ov):
                    rel = ((new.loc[ov] - kf.loc[ov, new.columns]).abs() / kf.loc[ov, new.columns].abs()).max()
                    print(f"  KOFIA({src}) 기존 캐시와 겹치는 {len(ov)}일 최대 상대오차: "
                          + ", ".join(f"{c} {v:.2e}" for c, v in rel.items()))
            kf = new if kf is None else new.combine_first(kf)
        except Exception as e:  # noqa: BLE001
            if kf is None:
                raise
            STALE.append(f"kofia_daily: {type(e).__name__}: {str(e)[:120]} (마지막 {kf.index.max():%Y-%m-%d})")
        kf = kf.sort_index()
        RAW.mkdir(parents=True, exist_ok=True)
        kf.to_csv(kp)
        add("kr_credit", kf["credit"] / 1e6, "liq", 0, "KOFIA 신용융자(조원)")
        add("kr_credit_dep", kf["credit"] / kf["deposit"] * 100, "liq", 0, "KOFIA 신용/예탁금(%)")
        add("kr_forced_sale", kf["forced_sale"] / 100, "liq", 0, "KOFIA 반대매매(억원)", how="mean")
        print(f"  ✓ KOFIA              {kf.index.min():%Y-%m} ~ {kf.index.max():%Y-%m-%d}")
    except Exception as e:  # noqa: BLE001
        errs.append(f"KOFIA: {e}")

    # KRX 지수·밸류에이션 → 시장 패널·목표변수
    try:
        stock = import_pykrx()
        idx, fund = {}, {}
        for code, nm in KRX_INDEX.items():
            idx[nm] = cached(f"krx_{nm}_ohlcv",
                             lambda c=code: fetch_krx_index(stock, c, START, end), a.refresh)
            try:
                fund[nm] = cached(f"krx_{nm}_fund",
                                  lambda c=code: fetch_krx_fundamental(stock, c, START, end),
                                  a.refresh)
            except Exception as e:  # noqa: BLE001
                errs.append(f"KRX {nm} 밸류에이션: {e}")
            print(f"  ✓ KRX {nm:7s}           {idx[nm].index.min():%Y-%m} ~ {idx[nm].index.max():%Y-%m}")
        if "kr_cd91" not in daily_cache:
            raise RuntimeError("CD91 없음 → 현금수익률 계산 불가")
        mkt, _ = build_market(idx["kospi"], idx.get("kosdaq"), fund, daily_cache["kr_cd91"])
        for c in mkt.columns:
            cols[c] = mkt[c]
            meta[c] = dict(axis="target" if c.startswith("y_") else "mkt", lag_m=0,
                           source="KRX(pykrx)+ECOS", raw_first=mkt[c].dropna().index.min())
        for nm, f in fund.items():
            for c in f.columns:
                add(f"{nm}_{c}", f[c], "val", 0, f"KRX {nm} {c}")
        # 외국인 순매수: 월 합계(조원) + 월말 시가총액 대비(%)
        try:
            ff = cached("krx_foreign_flow", lambda: fetch_foreign_flow(stock, START, end), a.refresh)
            tot = ff.sum(axis=1, min_count=1)
            mon = tot.resample(ME).sum(min_count=1)
            cap = sum(idx[k]["mcap"].replace(0, np.nan) for k in idx if "mcap" in idx[k])
            cap_m = cap.resample(ME).last() if isinstance(cap, pd.Series) else None
            cols["kr_foreign_net"] = mon / 1e12
            meta["kr_foreign_net"] = dict(axis="liq", lag_m=0, source="KRX 외국인 순매수(조원)",
                                          raw_first=mon.dropna().index.min())
            if cap_m is not None:
                cols["kr_foreign_net_pct"] = mon / cap_m * 100
                meta["kr_foreign_net_pct"] = dict(axis="liq", lag_m=0, source="KRX 외국인 순매수/시총(%)",
                                                  raw_first=mon.dropna().index.min())
            print(f"  ✓ KRX 외국인 순매수   {tot.dropna().index.min():%Y-%m} ~ {tot.dropna().index.max():%Y-%m}")
        except Exception as e:  # noqa: BLE001
            errs.append(f"KRX 외국인 순매수: {e}")
    except Exception as e:  # noqa: BLE001
        errs.append(f"KRX: {e}")

    # ECOS 자동 탐색 지표 (수출, 반도체 수출금액·물가, BSI, ESI, 경기종합지수, 재고순환, 반도체 출하·재고)
    if os.getenv("ECOS_API_KEY"):
        try:
            codes = ecos_auto_codes(a.resolve)
        except Exception as e:  # noqa: BLE001
            codes = {}
            errs.append(f"ECOS 자동 탐색: {e}")
        for spec in ECOS_AUTO:
            c, info = spec["col"], codes.get(spec["col"])
            try:
                if info:
                    s = cached(f"ecos_auto_{c}_{info['table']}_{'_'.join(info['items'])}", lambda i=info: fetch_ecos_multi(
                        i["table"], i["items"], START, end), a.refresh)
                    src = f"ECOS {info['table']} {'/'.join(info['names'])}"
                elif spec.get("fred_fallback"):
                    s = cached(f"fred_{spec['fred_fallback']}",
                               lambda f=spec["fred_fallback"]: fetch_fred(f), a.refresh)
                    src = f"FRED {spec['fred_fallback']} (ECOS 탐색 실패 대체)"
                else:
                    raise RuntimeError("ECOS 에서 해당 통계를 찾지 못함 → ecos_auto_codes.json 확인")
                add(c, s, spec["axis"], spec["lag"], src)
                print(f"  ✓ {spec['desc']:<22s} {s.index.min():%Y-%m} ~ {s.index.max():%Y-%m}  ← {src}")
            except Exception as e:  # noqa: BLE001
                errs.append(f"{spec['desc']}: {e}")

    # KOSIS: 제조업·반도체 출하/재고지수 → 재고순환지표
    if os.getenv("KOSIS_API_KEY"):
        try:
            kc = kosis_resolve(a.resolve)
            got = {}
            for spec in KOSIS_SPECS:
                info = kc.get(spec["col"])
                try:
                    if not info:
                        raise RuntimeError("KOSIS 에서 항목을 찾지 못함 → kosis_codes.json 확인")
                    s = cached(f"kosis_{spec['col']}", lambda i=info: fetch_kosis(i, START, end), a.refresh)
                    got[spec["col"]] = s
                    add(spec["col"], s, "growth", 1, f"KOSIS {KOSIS_TABLE['tbl']} {info['names']} {info['itm_nm']}")
                    print(f"  ✓ {spec['desc']:<22s} {s.index.min():%Y-%m} ~ {s.index.max():%Y-%m}")
                except Exception as e:  # noqa: BLE001
                    errs.append(f"{spec['desc']}: {e}")
            if "kr_mfg_shipment" in got and "kr_mfg_inventory" in got:
                yoy = lambda x: (x / x.shift(12) - 1) * 100
                sh, iv = got["kr_mfg_shipment"], got["kr_mfg_inventory"]
                sh.index = pd.DatetimeIndex(sh.index); iv.index = pd.DatetimeIndex(iv.index)
                cyc = (yoy(sh.asfreq("MS")) - yoy(iv.asfreq("MS"))).dropna()
                add("kr_inv_cycle", cyc, "growth", 1, "KOSIS 제조업 출하 전년비 - 재고 전년비 (%p)")
                print(f"  ✓ 재고순환지표(계산)          {cyc.index.min():%Y-%m} ~ {cyc.index.max():%Y-%m}")
        except Exception as e:  # noqa: BLE001
            errs.append(f"KOSIS: {e}")
    else:
        errs.append("KOSIS_API_KEY 미설정 → 재고순환지표·반도체 출하/재고 생략")

    # 선택: 수출입 모니터 프로젝트 결과 연결 (date, value 형식의 월간 CSV)
    ext = OUT / "external_exports_monthly.csv"
    if ext.exists():
        s = pd.read_csv(ext, parse_dates=["date"]).set_index("date").iloc[:, 0]
        add("kr_exports_yoy", s, "growth", 1, "수출입 모니터 프로젝트")

    # ---- 패널 저장 ----
    panel = pd.DataFrame(cols).sort_index()
    this_me = pd.Timestamp(end) + pd.offsets.MonthEnd(0)     # 발표 시차 shift 로 생긴 미래 행 제거
    panel = panel[(panel.index >= pd.Timestamp(START) + pd.offsets.MonthEnd(0))
                  & (panel.index <= this_me)]
    panel["is_partial_month"] = panel.index == this_me if pd.Timestamp(end) != this_me else False
    panel.index.name = "month_end"
    panel.to_csv(OUT / "panel_monthly.csv", encoding="utf-8-sig")

    rep = []
    for c in panel.columns:
        s = panel[c]
        nz = s.dropna()
        first, last = (nz.index.min(), nz.index.max()) if len(nz) else (pd.NaT, pd.NaT)
        span = panel.loc[first:last, c] if len(nz) else s
        rep.append(dict(column=c, **{k: meta.get(c, {}).get(k) for k in ("axis", "source", "lag_m")},
                        first=first.date() if pd.notna(first) else None,
                        last=last.date() if pd.notna(last) else None,
                        n_months=len(nz),
                        missing_pct=round(span.isna().mean() * 100, 1) if len(span) else 100.0))
    rep = pd.DataFrame(rep).sort_values(["axis", "first"])
    rep.to_csv(OUT / "coverage_report.csv", index=False, encoding="utf-8-sig")

    print("\n=== 지표별 이력 (coverage_report.csv) ===")
    print(rep[["axis", "column", "first", "last", "n_months", "missing_pct"]].to_string(index=False))
    core = rep[rep["axis"].isin(["growth", "risk", "liq", "val"]) & rep["first"].notna()]
    if len(core):
        print(f"\n가장 늦게 시작하는 피처: {core.sort_values('first').iloc[-1]['column']} "
              f"({core['first'].max()}) → 전체 피처 사용 시 학습 시작 가능 시점")
    if STALE:
        print("\n=== 새로 받기 실패 → 이전 캐시 사용 ===")
        for e in STALE:
            print(" !", e)
        errs.extend(f"(이전 캐시) {e}" for e in STALE)
    if errs:
        print("\n=== 수집 실패 ===")
        for e in errs:
            print(" ✗", e)
    print(f"\n저장: {OUT / 'panel_monthly.csv'}\n      {OUT / 'coverage_report.csv'}")
    return 0 if not errs else 3


if __name__ == "__main__":
    sys.exit(main())
