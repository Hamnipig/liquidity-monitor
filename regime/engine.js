/* 국면 전략 백테스트 엔진 — regime_backtest.py 와 같은 계산
   - 피처 부호: 클수록 주식에 우호적 (sign 으로 뒤집기 가능)
   - 표준화: 확장 윈도우 z (그 시점까지의 데이터만, 최소 36개월, ±3 절단)
   - 비중: 점수 → 사전 구간, t월말 결정 → t+1월 적용, 나머지는 CD91 현금 */
(function (root) {
  const MIN_OBS = 36;
  const nan = NaN, isNum = v => typeof v === "number" && isFinite(v);

  function panel(json) {
    const P = { dates: json.dates, n: json.dates.length, asof: json.asof };
    json.cols.forEach((c, j) => { P[c] = json.rows.map(r => (r[j] == null ? nan : r[j])); });
    // 패널에 없는 컬럼은 전부 결측으로 취급 (데이터가 추가되면 자동으로 살아남)
    return new Proxy(P, { get: (t, k) => (k in t || typeof k !== "string" ? t[k] : new Array(t.n).fill(nan)) });
  }
  const diff = (a, k) => a.map((v, i) => (i >= k && isNum(v) && isNum(a[i - k]) ? v - a[i - k] : nan));
  const map = (a, f) => a.map(v => (isNum(v) ? f(v) : nan));
  const zip = (a, b, f) => a.map((v, i) => (isNum(v) && isNum(b[i]) ? f(v, b[i]) : nan));
  const ffill = a => { let last = nan; return a.map(v => (isNum(v) ? (last = v) : last)); };
  const roll = (a, k, minp, f) => a.map((_, i) => {
    const w = a.slice(Math.max(0, i - k + 1), i + 1).filter(isNum);
    return w.length >= minp ? f(w) : nan;
  });
  const mean = w => w.reduce((s, x) => s + x, 0) / w.length;
  const ln = v => (v > 0 ? Math.log(v) : nan);

  // 피처 라이브러리: id, 이름, 축, 기본 부호(+1 = 값이 클수록 주식 우호), 계산
  const FEATURES = [
    ["g_kr_cli_mom3", "한국 OECD 선행지수 3개월 변화", "경기", +1, P => diff(P.kr_oecd_cli, 3)],
    ["g_us_cfnai", "미국 CFNAI 3개월 평균", "경기", +1, P => P.us_cfnai_ma3],
    ["g_exports_yoy3", "수출 전년비 (3개월 평균)", "경기", +1, P => roll(diff(map(P.kr_exports, ln), 12), 3, 3, mean)],
    ["g_exports_accel", "수출 전년비 3개월 가속", "경기", +1, P => diff(roll(diff(map(P.kr_exports, ln), 12), 3, 3, mean), 3)],
    ["g_semi_val_yoy", "반도체 수출금액지수 전년비", "경기", +1, P => diff(map(P.kr_semi_export_value, ln), 12)],
    ["g_semi_price_yoy", "반도체 수출물가 전년비", "경기", +1, P => diff(map(P.kr_semi_export_price, ln), 12)],
    ["g_semi_price_mom3", "반도체 수출물가 3개월 변화", "경기", +1, P => diff(map(P.kr_semi_export_price, ln), 3)],
    ["g_bsi_mfg", "제조업 업황 BSI", "경기", +1, P => P.kr_bsi_mfg],
    ["g_bsi_chg3", "제조업 업황 BSI 3개월 변화", "경기", +1, P => diff(P.kr_bsi_mfg, 3)],
    ["g_esi", "경제심리지수 ESI", "경기", +1, P => P.kr_esi],
    ["g_esi_chg3", "ESI 3개월 변화", "경기", +1, P => diff(P.kr_esi, 3)],
    ["g_lei_chg3", "선행지수 순환변동치 3개월 변화", "경기", +1, P => diff(P.kr_lei_cycle, 3)],
    ["g_lei_cei_gap", "선행 - 동행 순환변동치", "경기", +1, P => zip(P.kr_lei_cycle, P.kr_cei_cycle, (a, b) => a - b)],
    ["g_inv_cycle", "재고순환지표", "경기", +1, P => P.kr_inv_cycle],
    ["g_semi_ship_inv", "반도체 출하-재고 증가율 갭", "경기", +1, P => zip(diff(map(P.kr_semi_shipment, ln), 12), diff(map(P.kr_semi_inventory, ln), 12), (a, b) => a - b)],
    ["g_us_claims_chg6", "미국 실업수당 6개월 변화율", "경기", -1, P => diff(map(P.us_claims, ln), 6)],
    ["r_baa_chg3", "Baa-미10년 스프레드 3개월 변화", "위험", -1, P => diff(P.us_baa10y, 3)],
    ["r_baa_lvl", "Baa-미10년 스프레드 수준", "위험", -1, P => P.us_baa10y],
    ["r_nfci", "미국 금융여건지수 NFCI", "위험", -1, P => P.us_nfci],
    ["r_vix", "VIX (로그)", "위험", -1, P => map(P.vix, ln)],
    ["r_krw_chg3", "원/달러 3개월 변화율", "위험", -1, P => diff(map(P.usdkrw, ln), 3)],
    ["r_kr_credit_chg3", "BBB- 스프레드 3개월 변화", "위험", -1, P => diff(zip(P.kr_bbb3, P.kr_ktb3, (a, b) => a - b), 3)],
    ["r_kr_aa_lvl", "AA- 스프레드 수준", "위험", -1, P => zip(P.kr_aa3, P.kr_ktb3, (a, b) => a - b)],
    ["r_us10y_chg3", "미국 10년 금리 3개월 변화", "위험", -1, P => diff(P.us_10y, 3)],
    ["l_kr_curve", "국고채 10년-3년 금리차", "유동성", +1, P => zip(P.kr_ktb10, P.kr_ktb3, (a, b) => a - b)],
    ["l_rate_chg6", "기준금리 6개월 변화", "유동성", -1, P => diff(ffill(P.kr_base_rate), 6)],
    ["l_leverage", "신용융자/예탁금 비율", "유동성", -1, P => P.kr_credit_dep],
    ["l_foreign_3m", "외국인 순매수 3개월 (시총 대비)", "유동성", +1, P => roll(P.kr_foreign_net_pct, 3, 3, w => w.reduce((s, x) => s + x, 0))],
    ["l_credit_chg3", "신용융자 잔고 3개월 변화율", "유동성", -1, P => diff(map(P.kr_credit, ln), 3)],
    ["l_forced_spike", "반대매매 (12개월 평균 대비)", "유동성", -1, P => {
      const fs = P.kr_forced_sale.map(v => (v > 0 ? v : nan));
      const avg = roll(fs, 12, 6, mean);
      return zip(fs, avg, (a, b) => Math.log(a / b));
    }],
    ["v_dy", "코스피 배당수익률", "밸류", +1, P => P.kospi_dy],
    ["v_pbr", "코스피 PBR", "밸류", -1, P => P.kospi_pbr],
    ["v_ey_gap", "코스피 이익수익률 - 국고10년", "밸류", +1, P => zip(P.kospi_per, P.kr_ktb10, (a, b) => 100 / a - b)],
    ["i_kr_cpi_yoy", "한국 CPI 전년비", "물가", -1, P => diff(map(P.kr_cpi, ln), 12)],
    ["i_us_core_yoy", "미국 근원 CPI 전년비", "물가", -1, P => diff(map(P.us_core_cpi, ln), 12)],
    ["t_ma10", "시장 10개월 이평 대비", "추세", +1, P => P.mkt_vs_ma10],
    ["t_mom12", "시장 12개월 수익률", "추세", +1, P => P.mkt_level.map((v, i) => (i >= 12 && isNum(v) && isNum(P.mkt_level[i - 12]) ? v / P.mkt_level[i - 12] - 1 : nan))],
    ["t_rvol", "시장 실현변동성", "추세", -1, P => P.mkt_rvol_1m],
  ].map(([id, name, axis, sign, f]) => ({ id, name, axis, sign, f }));

  function expandingZ(a) {
    let n = 0, s = 0, s2 = 0;
    return a.map(v => {
      if (!isNum(v)) return nan;
      n++; s += v; s2 += v * v;
      if (n < MIN_OBS) return nan;
      const m = s / n, sd = Math.sqrt(Math.max(0, (s2 - n * m * m) / (n - 1)));
      return sd > 0 ? Math.max(-3, Math.min(3, (v - m) / sd)) : nan;
    });
  }

  // 원값 × 기본부호 → 확장 z  (사용자 부호 반전은 score 단계에서 곱함)
  function featureZ(P) {
    const Z = {};
    FEATURES.forEach(F => { Z[F.id] = expandingZ(F.f(P).map(v => (isNum(v) ? v * F.sign : nan))); });
    return Z;
  }

  function score(Z, picks, n) {   // picks: [{id, w, flip}]
    const out = new Array(n).fill(nan);
    for (let i = 0; i < n; i++) {
      let s = 0, ws = 0;
      picks.forEach(p => { const z = Z[p.id][i]; if (isNum(z)) { s += z * p.w * (p.flip ? -1 : 1); ws += p.w; } });
      if (ws > 0) out[i] = s / ws;
    }
    return out;
  }

  function tiers(sc, T) {   // T: {th:[a,b,c], w:[w1,w2,w3,w4]}
    return sc.map(s => !isNum(s) ? nan : s > T.th[0] ? T.w[0] : s > T.th[1] ? T.w[1] : s > T.th[2] ? T.w[2] : T.w[3]);
  }

  function backtest(P, w, opt) {   // opt: {start, cost, wmin, wmax}
    const n = P.n, rows = [];
    let prev = nan;
    for (let i = 0; i < n - 1; i++) {
      const wi = isNum(w[i]) ? Math.min(opt.wmax, Math.max(opt.wmin, w[i])) : nan;
      const turn = isNum(wi) && isNum(prev) ? Math.abs(wi - prev) : 0;
      if (isNum(wi)) prev = wi;
      const eq = P.mkt_ret_tr[i + 1], cash = P.cash_ret[i + 1];
      if (P.is_partial_month[i + 1] === 1) continue;
      if (!isNum(wi) || !isNum(eq) || !isNum(cash) || P.dates[i] < opt.start) continue;
      rows.push({ d: P.dates[i + 1], t: P.dates[i], w: wi, r: wi * eq + (1 - wi) * cash - opt.cost * turn, cash, turn });
    }
    return rows;
  }

  function stats(rows) {
    if (!rows.length) return null;
    let nav = 1, peak = -Infinity, mdd = 0;
    const navs = [], dds = [];
    rows.forEach(x => { nav *= 1 + x.r; peak = Math.max(peak, nav); const dd = nav / peak - 1; mdd = Math.min(mdd, dd); navs.push(nav); dds.push(dd); });
    const n = rows.length, yrs = n / 12, r = rows.map(x => x.r), ex = rows.map(x => x.r - x.cash);
    const sd = a => { const m = mean(a); return Math.sqrt(a.reduce((s, x) => s + (x - m) ** 2, 0) / (a.length - 1)); };
    return {
      cagr: nav ** (1 / yrs) - 1, vol: sd(r) * Math.sqrt(12), sharpe: mean(ex) / sd(ex) * Math.sqrt(12),
      mdd, avgw: mean(rows.map(x => x.w)), turnover: rows.reduce((s, x) => s + x.turn, 0) / yrs,
      n, navs, dds, dates: rows.map(x => x.d), w: rows.map(x => x.w), r,
    };
  }

  function rank(a) {
    const idx = a.map((v, i) => [v, i]).sort((x, y) => x[0] - y[0]), rk = new Array(a.length);
    for (let i = 0; i < idx.length;) {
      let j = i; while (j + 1 < idx.length && idx[j + 1][0] === idx[i][0]) j++;
      for (let k = i; k <= j; k++) rk[idx[k][1]] = (i + j) / 2 + 1;
      i = j + 1;
    }
    return rk;
  }
  function corr(a, b) {
    const ma = mean(a), mb = mean(b); let sab = 0, sa = 0, sb = 0;
    a.forEach((x, i) => { sab += (x - ma) * (b[i] - mb); sa += (x - ma) ** 2; sb += (b[i] - mb) ** 2; });
    return sab / Math.sqrt(sa * sb);
  }
  const addMonths = (ym, k) => { let [y, m] = ym.split("-").map(Number); m += k; while (m < 1) { m += 12; y--; } while (m > 12) { m -= 12; y++; } return `${y}-${String(m).padStart(2, "0")}`; };

  // 스피어만 IC: 학습기 [2001-06, trainEnd - h개월], 검증기 [testStart, 끝]
  function ic(P, z, h, from, to) {
    const y = P[`y_excess_${h}m`], a = [], b = [];
    P.dates.forEach((d, i) => { if (d >= from && (!to || d <= to) && isNum(z[i]) && isNum(y[i])) { a.push(z[i]); b.push(y[i]); } });
    return a.length > 24 ? corr(rank(a), rank(b)) : nan;
  }
  function icTable(P, Z, trainEnd, testStart) {
    return FEATURES.map(F => ({
      id: F.id,
      tr1: ic(P, Z[F.id], 1, "2001-06", addMonths(trainEnd, -1)), tr3: ic(P, Z[F.id], 3, "2001-06", addMonths(trainEnd, -3)),
      te1: ic(P, Z[F.id], 1, testStart, null), te3: ic(P, Z[F.id], 3, testStart, null),
    }));
  }

  // 데이터가 하나라도 있는 피처만 (새 지표는 패널에 들어오면 자동 표시)
  const available = Z => FEATURES.filter(F => Z[F.id].some(isNum));
  const api = { panel, available, FEATURES, featureZ, score, tiers, backtest, stats, icTable, addMonths, isNum };
  if (typeof module !== "undefined") module.exports = api; else root.Engine = api;
})(this);
