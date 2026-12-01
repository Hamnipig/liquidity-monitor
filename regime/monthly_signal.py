"""월간 한국주식 비중 신호: 패널 → 대시보드 엔진(D 모델) → 혼합 HMM → 텔레그램.

사용 (regime/ 폴더에서):
    python regime_data_panel.py --refresh      # 데이터 수집 (먼저)
    python monthly_signal.py --telegram        # 신호 계산 + 전송
종료코드: 0 정상, 2 텔레그램 실패, 4 계산 중단
"""
from __future__ import annotations

import argparse, datetime as dt, json, os, subprocess, sys, traceback
from pathlib import Path

import numpy as np
import pandas as pd
import requests

BASE = Path(__file__).resolve().parent
DATA = BASE / "regime_data"
DASH_URL = "https://claude.ai/artifact/NQFR5VcDsTErqGQbwsT2Fw"
D_NAMES = {
    "g_kr_cli_mom3": "OECD 한국 선행 3개월 변화", "l_kr_curve": "국고 10년-3년",
    "l_leverage": "신용융자/예탁금", "l_rate_chg6": "기준금리 6개월 변화(역)",
    "r_kr_credit_chg3": "BBB- 스프레드 변화(역)", "r_nfci": "미국 금융여건 NFCI(역)",
    "v_dy": "배당수익률", "v_pbr": "PBR(역)",
}
AXES = {"경기": ["g_kr_cli_mom3"], "유동성": ["l_kr_curve", "l_leverage", "l_rate_chg6"],
        "위험": ["r_kr_credit_chg3", "r_nfci"], "밸류": ["v_dy", "v_pbr"]}
HMM_COLS = ["ex", "lvol", "d_score"]


def run(cmd):
    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=BASE, check=True)


def latest(s: pd.Series):
    s = s.dropna()
    return (s.iloc[-1], s.index[-1]) if len(s) else (np.nan, None)


def cycle_lines(pm: pd.DataFrame) -> list[str]:
    """국내 경기 지표 원값 (참고용, 모델에는 미포함)."""
    yoy = lambda x: (x / x.shift(12) - 1) * 100
    out = []
    def add(label, s, fmt, note=""):
        v, d = latest(s)
        if d is not None:
            out.append(f"• {label}: {fmt.format(v)} ({d:%Y-%m}){note}")
    if "kr_exports" in pm:
        add("수출 전년비 3개월 평균", yoy(pm["kr_exports"]).rolling(3).mean(), "{:+.1f}%", "  ※높을수록 이후 부진 경향")
    if "kr_esi" in pm:
        e = pm["kr_esi"].dropna()
        if len(e) > 3:
            out.append(f"• ESI: {e.iloc[-1]:.1f} (3개월 {e.iloc[-1]-e.iloc[-4]:+.1f}, {e.index[-1]:%Y-%m})")
    if "kr_bsi_mfg" in pm:
        add("제조업 업황 BSI", pm["kr_bsi_mfg"], "{:.0f}")
    if "kr_inv_cycle" in pm:
        add("재고순환(출하-재고 전년비)", pm["kr_inv_cycle"], "{:+.1f}%p")
    if {"kr_semi_shipment", "kr_semi_inventory"} <= set(pm):
        add("반도체 출하-재고 전년비", yoy(pm["kr_semi_shipment"]) - yoy(pm["kr_semi_inventory"]), "{:+.1f}%p")
    if "kr_foreign_net" in pm:
        add("외국인 3개월 순매수", pm["kr_foreign_net"].rolling(3).sum(), "{:+.1f}조원")
    return out


def chart(p: pd.DataFrame, dw: pd.Series, hw: pd.Series, cw: pd.Series, path: Path, title: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    for f in ("NanumGothic", "Malgun Gothic", "AppleGothic"):
        if any(f in x.name for x in font_manager.fontManager.ttflist):
            plt.rcParams["font.family"] = f
            break
    plt.rcParams["axes.unicode_minus"] = False
    idx = p.index[-61:]
    x = pd.to_datetime(idx)
    lvl = (1 + p["mkt_ret_tr"].fillna(0)).cumprod().loc[idx]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(9, 6.2), sharex=True,
                                 gridspec_kw=dict(height_ratios=[1.2, 1]))
    a1.plot(x, lvl / lvl.iloc[0] * 100, color="#334155", lw=1.8)
    a1.set_ylabel("코스피+코스닥 총수익 (5년 전=100)")
    a1.grid(alpha=.25)
    a1.set_title(title, fontsize=12, loc="left")
    # 비중은 결정 월 다음 달에 적용 → 한 칸 뒤로 그림
    # 적용 월 = 결정 월 다음 달. 마지막 결정(다음 달 적용분)까지 보이도록 한 칸 덧붙임
    xa = list(pd.to_datetime(idx) + pd.offsets.MonthBegin(1))
    xa.append(xa[-1] + pd.offsets.MonthBegin(1))
    for s, c, lab, lw in ((dw, "#2563eb", "D 모델", 2), (hw, "#d97706", "혼합 HMM", 1.4),
                          (cw, "#16a34a", "평균 결합", 1.4)):
        v = list(s.loc[idx] * 100); v.append(v[-1])
        a2.step(xa, v, where="post", color=c, lw=lw, label=lab)
    a2.set_ylim(25, 105); a2.set_yticks([30, 55, 80, 100]); a2.set_ylabel("주식 비중 (%)")
    a2.grid(alpha=.25); a2.legend(loc="upper left", ncol=3, fontsize=9, frameon=False)
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def send_telegram(text: str, photo: Path | None) -> bool:
    tok = (os.getenv("TELEGRAM_BOT_TOKEN") or "").strip()
    chats = [c.strip() for c in (os.getenv("TELEGRAM_CHAT_ID") or "").split(",") if c.strip()]
    if not tok or not chats:
        print("[텔레그램] TELEGRAM_BOT_TOKEN / TELEGRAM_CHAT_ID 미설정")
        return False
    base = f"https://api.telegram.org/bot{tok}"
    ok = True
    mask = lambda c: f"...{c[-3:]}"               # 공개 로그에 채팅방 ID 전체가 남지 않도록
    for chat in chats:
        try:
            if photo and photo.exists():
                with open(photo, "rb") as f:
                    r = requests.post(f"{base}/sendPhoto", data=dict(chat_id=chat, caption="한국주식 비중 신호"),
                                      files=dict(photo=f), timeout=60)
                if not r.ok:
                    print(f"[텔레그램] 사진 전송 실패 chat={mask(chat)}: {r.json().get('description')}")
            r = requests.post(f"{base}/sendMessage", data=dict(chat_id=chat, text=text,
                                                              disable_web_page_preview="true"), timeout=60)
            if r.ok:
                print(f"[텔레그램] 전송 완료 chat={mask(chat)}")
            else:
                ok = False
                print(f"[텔레그램] 전송 실패 chat={mask(chat)}: {r.json().get('description')}")
        except Exception as e:  # noqa: BLE001
            ok = False
            print(f"[텔레그램] 전송 실패 chat={mask(chat)}: {type(e).__name__}: {str(e).replace(tok, '***')}")
    return ok


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--telegram", action="store_true")
    ap.add_argument("--warn", default="", help="수집 단계 경고 문구 (워크플로가 전달)")
    a = ap.parse_args()

    pm = pd.read_csv(DATA / "panel_monthly.csv", index_col=0, parse_dates=True)
    run([sys.executable, "make_panel_json.py", str(DATA / "panel_monthly.csv"), "panel.json",
         dt.date.today().isoformat()])
    run(["node", "export.js"])

    sys.path.insert(0, str(BASE))
    import regime_hmm as H
    p = H.load(str(DATA / "panel_d.csv"))
    full = p[(p["is_partial_month"] != 1) & p["d_score"].notna()]
    dec = full.index[-1]                                   # 결정 기준 월 (마지막 완결 월)
    p = p.loc[:dec]                                        # 진행 중인 달은 HMM 에서도 제외
    prob, _ = H.walk_forward(p, HMM_COLS, 3)
    hw = H.to_w(prob)
    dw = p["d_w"]
    cw = (dw + hw) / 2
    nxt = (pd.Period(dec, "M") + 1).strftime("%Y-%m")

    def pct(x):
        return "-" if pd.isna(x) else f"{x*100:.0f}%"
    prev = p.index[-2]
    # 직전 달 성과 (결정 월에 실현)
    eq, cash = p.loc[dec, "mkt_ret_tr"], p.loc[dec, "cash_ret"]
    w_prev = dw.loc[prev]
    strat = w_prev * eq + (1 - w_prev) * cash
    yr = dec[:4]
    ytd = p.loc[f"{yr}-01":dec]
    wy = dw.shift(1).loc[ytd.index]
    ytd_m = (1 + ytd["mkt_ret_tr"]).prod() - 1
    ytd_s = (1 + wy * ytd["mkt_ret_tr"] + (1 - wy) * ytd["cash_ret"]).prod() - 1

    z = p.loc[dec]
    axis = {k: np.nanmean([z[c] for c in v]) for k, v in AXES.items()}
    drivers = sorted(((D_NAMES[c], z[c]) for c in D_NAMES if pd.notna(z[c])), key=lambda t: t[1])

    lines = [
        f"📊 한국주식 비중 신호 — {dec} 말 기준, {nxt} 적용",
        "",
        f"■ D 모델(핵심): {pct(dw.loc[dec])}  (점수 {z['d_score']:+.2f}, 전월 {pct(dw.loc[prev])})",
        f"■ 혼합 HMM: {pct(hw.loc[dec])}  (좋은 국면 확률 {prob.loc[dec]:.2f}, 전월 {pct(hw.loc[prev])})",
        f"■ 평균 결합: {cw.loc[dec]*100:.1f}%",
        "  구간: 점수 >0.5 100% / >0 80% / >-0.5 55% / 그 외 30%",
        "",
        "4축 z: " + " · ".join(f"{k} {v:+.2f}" for k, v in axis.items()),
        "약한 지표: " + ", ".join(f"{n} {v:+.2f}" for n, v in drivers[:3]),
        "강한 지표: " + ", ".join(f"{n} {v:+.2f}" for n, v in drivers[::-1][:3]),
        "",
        f"{dec} 성과: 시장 {eq*100:+.1f}% / D 모델 {strat*100:+.1f}% (비중 {pct(w_prev)})",
        f"{yr}년 누적: 시장 {ytd_m*100:+.1f}% / D 모델 {ytd_s*100:+.1f}%",
    ]
    cyc = cycle_lines(pm.loc[:dec])
    if cyc:
        lines += ["", "국내 경기 (참고·모델 미포함, 괄호는 공표 반영 월)"] + cyc
    if a.warn:
        lines += ["", f"⚠️ {a.warn}"]
    lines += ["", "모델 신호이며 투자 권유가 아닙니다.", f"대시보드: {DASH_URL}"]
    text = "\n".join(lines)
    print("\n" + text + "\n")

    out = BASE / "output"; out.mkdir(exist_ok=True)
    img = out / f"regime_signal_{dec}.png"
    try:
        chart(p, dw, hw, cw, img, f"한국주식 비중 신호 ({dec} 말 기준)")
    except Exception as e:  # noqa: BLE001
        print("차트 생성 실패:", e); img = None

    hist = DATA / "signal_history.csv"
    row = pd.DataFrame([dict(decision=dec, apply=nxt, d_score=round(z["d_score"], 4), d_w=dw.loc[dec],
                             hmm_prob=round(prob.loc[dec], 4), hmm_w=hw.loc[dec], combo_w=cw.loc[dec],
                             run_at=dt.datetime.now().strftime("%Y-%m-%d %H:%M"))])
    h = pd.read_csv(hist) if hist.exists() else pd.DataFrame()
    h = pd.concat([h[h.get("decision", pd.Series(dtype=str)) != dec] if len(h) else h, row])
    h.to_csv(hist, index=False)

    if a.telegram:
        if not send_telegram(text, img):
            return 2
        (DATA / "last_signal.txt").write_text(dec)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception:  # noqa: BLE001
        traceback.print_exc()
        sys.exit(4)
