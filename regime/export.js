// 대시보드 엔진(engine.js)으로 피처 z·D 모델 점수·비중을 계산해 CSV 로 내보냄 (월간 신호용)
const path = require("path"), fs = require("fs");
const E = require(path.join(__dirname, "engine.js"));
const P = E.panel(JSON.parse(fs.readFileSync(path.join(__dirname, "panel.json"), "utf8")));
const Z = E.featureZ(P);
const D = ["g_kr_cli_mom3","l_kr_curve","l_leverage","l_rate_chg6","r_kr_credit_chg3","r_nfci","v_dy","v_pbr"];
const EXTRA = ["g_esi_chg3","g_exports_yoy3","g_inv_cycle","g_semi_ship_inv","g_bsi_chg3","l_foreign_3m"];
const T = { th: [0.5, 0, -0.5], w: [1, 0.8, 0.55, 0.3] };
const sc = E.score(Z, D.map(id => ({ id, w: 1 })), P.n), w = E.tiers(sc, T);
const ids = [...D, ...EXTRA].filter(id => Z[id]);
const cols = ["date","mkt_ret_tr","cash_ret","mkt_rvol_1m","is_partial_month","d_score","d_w", ...ids];
const out = [cols.join(",")];
const v = x => (x === undefined || x === null || Number.isNaN(x) ? "" : x);
for (let i = 0; i < P.n; i++)
  out.push([P.dates[i], P.mkt_ret_tr[i], P.cash_ret[i], P.mkt_rvol_1m[i], P.is_partial_month[i], sc[i], w[i], ...ids.map(id => Z[id][i])].map(v).join(","));
fs.writeFileSync(path.join(__dirname, "regime_data", "panel_d.csv"), out.join("\n"));
console.log("panel_d.csv", P.n, "months,", ids.length, "features");
