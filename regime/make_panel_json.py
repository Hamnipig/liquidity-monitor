"""panel_monthly.csv → 대시보드용 panel.json (사용: python3 make_panel_json.py 입력.csv 출력.json 수집일)"""
import sys, json, numpy as np, pandas as pd
src, dst, asof = sys.argv[1], sys.argv[2], sys.argv[3]
p = pd.read_csv(src, index_col=0, parse_dates=True)
mk = [c for c in p.columns if c.startswith(("mkt_", "y_"))] + ["excess_ret"]
p.loc[p.index < "2001-06-30", [c for c in mk if c in p.columns]] = np.nan   # 합성지수 오류 구간
if "kosdaq_per" in p: p.loc[p.kosdaq_per > 500, "kosdaq_per"] = np.nan
base = ["us_cfnai_ma3","us_claims","kr_oecd_cli","us_baa10y","us_nfci","vix","usd_broad","us_bei10","us_10y","us_core_cpi","us_recession",
 "kr_ktb3","kr_ktb10","kr_cd91","kr_aa3","kr_bbb3","usdkrw","kr_base_rate","kr_cpi","kr_credit","kr_credit_dep","kr_forced_sale",
 "mkt_level","mkt_ret_tr","cash_ret","mkt_rvol_1m","mkt_vs_ma10","y_excess_1m","y_excess_3m","kospi_per","kospi_pbr","kospi_dy","kosdaq_per","kosdaq_pbr","kosdaq_dy",
 "kr_exports","kr_semi_export_value","kr_semi_export_price","kr_bsi_mfg","kr_esi","kr_lei_cycle","kr_cei_cycle","kr_inv_cycle",
 "kr_semi_shipment","kr_semi_inventory","kr_mfg_shipment","kr_mfg_inventory","kr_foreign_net","kr_foreign_net_pct","is_partial_month"]
cols = [c for c in base if c in p.columns]
d = p[cols].copy()
d["is_partial_month"] = d["is_partial_month"].astype(str).eq("True").astype(int)
r = lambda v: None if pd.isna(v) else float(f"{v:.6g}")
out = {"asof": asof, "cols": cols, "dates": [x.strftime("%Y-%m") for x in d.index],
       "rows": [[r(v) for v in row] for row in d.itertuples(index=False)]}
open(dst, "w").write(json.dumps(out, separators=(",", ":"), ensure_ascii=False))
print(dst, len(cols), "cols", d.shape[0], "months")
