"""3단계: 가우시안 HMM 국면 모델 (필터링 확률, 확장 윈도우 연 1회 재추정).

입력: panel_d.csv (대시보드 엔진에서 내보낸 월간 패널 + D 모델 점수·피처 z)
- 관측치 t 는 t월 말까지 알려진 값만 사용.
- 매년 12월 말(및 시작 시점)에 t 까지의 데이터로 HMM 재추정 → 다음 해 12개월 동안 고정 파라미터로
  필터링 확률 α_t = P(S_t | x_1..x_t) 갱신. 스무딩(전후방) 확률은 사용하지 않음.
- 다음 달 국면 확률 = α_t · A. '좋은 국면' 은 학습 구간에서 국면별 다음 달 초과수익 평균으로 정함
  (라벨도 t 까지 실현된 수익만 사용).
"""
from __future__ import annotations
import numpy as np, pandas as pd

rng0 = np.random.default_rng(7)


# ---------------------------------------------------------------------------
# 대각 공분산 가우시안 HMM (EM, 스케일링 전후방)
# ---------------------------------------------------------------------------
class GaussHMM:
    def __init__(self, k: int, n_iter=200, tol=1e-5, seed=0):
        self.k, self.n_iter, self.tol, self.seed = k, n_iter, tol, seed

    def _emis(self, X):
        var = self.var[None, :, :]
        lp = -0.5 * (np.log(2 * np.pi * var) + (X[:, None, :] - self.mu[None]) ** 2 / var).sum(-1)
        m = lp.max(1, keepdims=True)
        return np.exp(lp - m), m[:, 0]

    def _forward(self, B):
        T, k = B.shape
        a = np.zeros((T, k)); c = np.zeros(T)
        a[0] = self.pi * B[0]; c[0] = a[0].sum(); a[0] /= c[0]
        for t in range(1, T):
            a[t] = (a[t - 1] @ self.A) * B[t]; c[t] = a[t].sum(); a[t] /= c[t]
        return a, c

    def fit(self, X, init=None):
        T, d = X.shape
        rng = np.random.default_rng(self.seed)
        if init is not None:
            self.pi, self.A, self.mu, self.var = (x.copy() for x in init)
        else:
            idx = rng.choice(T, self.k, replace=False)
            self.mu = X[idx] + rng.normal(0, 0.1, (self.k, d))
            self.var = np.tile(X.var(0) + 1e-3, (self.k, 1))
            self.A = np.full((self.k, self.k), 0.1 / max(self.k - 1, 1)); np.fill_diagonal(self.A, 0.9)
            self.pi = np.full(self.k, 1 / self.k)
        prev = -np.inf
        for _ in range(self.n_iter):
            B, m = self._emis(X)
            a, c = self._forward(B)
            ll = np.log(c).sum() + m.sum()
            b = np.ones((T, self.k))
            for t in range(T - 2, -1, -1):
                b[t] = (self.A @ (B[t + 1] * b[t + 1])) / c[t + 1]
            g = a * b; g /= g.sum(1, keepdims=True)
            xi = np.zeros((self.k, self.k))
            for t in range(T - 1):
                x = a[t][:, None] * self.A * (B[t + 1] * b[t + 1])[None] / c[t + 1]
                xi += x / x.sum()
            self.pi = g[0] + 1e-6; self.pi /= self.pi.sum()
            self.A = xi + 1e-3; self.A /= self.A.sum(1, keepdims=True)
            w = g.sum(0)[:, None]
            self.mu = (g.T @ X) / w
            self.var = (g.T @ X ** 2) / w - self.mu ** 2
            self.var = np.maximum(self.var, 0.05 * X.var(0) + 1e-6)     # 붕괴 방지
            if ll - prev < self.tol:
                break
            prev = ll
        self.ll, self.gamma = ll, g
        return self

    def filtered(self, X):
        B, _ = self._emis(X)
        return self._forward(B)[0]

    def params(self):
        return self.pi, self.A, self.mu, self.var


def fit_best(X, k, restarts=12, init=None):
    best = None
    seeds = range(restarts)
    for s in seeds:
        m = GaussHMM(k, seed=s).fit(X, init=init if s == 0 else None)
        if best is None or m.ll > best.ll:
            best = m
    return best


# ---------------------------------------------------------------------------
# 데이터
# ---------------------------------------------------------------------------
def load(path="regime_data/panel_d.csv"):
    p = pd.read_csv(path, index_col=0)
    p["ex"] = p["mkt_ret_tr"] - p["cash_ret"]
    p["lvol"] = np.log(p["mkt_rvol_1m"])
    ax = dict(g=["g_kr_cli_mom3"], l=["l_kr_curve", "l_leverage", "l_rate_chg6"],
              r=["r_kr_credit_chg3", "r_nfci"], v=["v_dy", "v_pbr"])
    for a, cs in ax.items():
        p[f"ax_{a}"] = p[cs].mean(1, skipna=False)
    return p


OBS = {
    "H-시장 (초과수익·변동성)": ["ex", "lvol"],
    "H-매크로 (D 4축)": ["ax_g", "ax_l", "ax_r", "ax_v"],
    "H-혼합 (초과수익·변동성·D점수)": ["ex", "lvol", "d_score"],
}


def walk_forward(p, cols, k, first_fit="2010-12", refit_month=12):
    """반환: 다음 달 '좋은 국면' 확률 (t 시점까지 정보), 국면 정보 기록."""
    dates = list(p.index)
    X_all = p[cols]
    ok = X_all.notna().all(1)
    start = X_all[ok].index[0]
    prob = pd.Series(np.nan, index=p.index)
    model, good, init, log = None, None, None, []
    for i, d in enumerate(dates):
        if d < first_fit or not ok.loc[d]:
            continue
        if model is None or int(d[5:7]) == refit_month:
            if True:
                tr = X_all.loc[start:d][ok.loc[start:d]]
                mu_, sd_ = tr.mean(), tr.std()
                Xs = ((tr - mu_) / sd_).values
                model = fit_best(Xs, k, init=init)
                init = model.params()
                # 국면 라벨: 학습 구간에서 국면 사후확률(필터링) 가중 '다음 달' 초과수익
                af = model.filtered(Xs)
                fwd = p["ex"].shift(-1).loc[tr.index].values
                m = ~np.isnan(fwd)                      # 마지막 달은 아직 미실현 → 제외
                er = (af[m] * fwd[m, None]).sum(0) / af[m].sum(0)
                order = np.argsort(er)
                good = order[-1]
                log.append(dict(fit=d, n=len(tr), ll=round(model.ll, 1),
                                er=" / ".join(f"{er[j]*100:+.2f}%" for j in order),
                                stay=" / ".join(f"{model.A[j, j]:.2f}" for j in order)))
                scale = (mu_, sd_)
        # 필터링: 학습 시작부터 t 까지 (현재 파라미터)
        seg = X_all.loc[start:d][ok.loc[start:d]]
        Xs = ((seg - scale[0]) / scale[1]).values
        a = model.filtered(Xs)[-1]
        prob.loc[d] = (a @ model.A)[good]
    return prob, pd.DataFrame(log)


def smoothed_full(p, cols, k):
    """비교용(미래 정보 사용): 전체 기간 1회 추정 + 스무딩 확률."""
    X_all = p[cols]; ok = X_all.notna().all(1)
    tr = X_all[ok]
    Xs = ((tr - tr.mean()) / tr.std()).values
    m = fit_best(Xs, k)
    fwd = p["ex"].shift(-1).loc[tr.index].values; mm = ~np.isnan(fwd)
    er = (m.gamma[mm] * fwd[mm, None]).sum(0) / m.gamma[mm].sum(0)
    good = np.argmax(er)
    return pd.Series(m.gamma[:, good], index=tr.index).reindex(p.index)


# ---------------------------------------------------------------------------
# 백테스트 (engine.js 와 같은 규칙)
# ---------------------------------------------------------------------------
def backtest(p, w, start="2011-01", cost=0.003, wmin=0.3, wmax=1.0):
    rows, prev = [], np.nan
    d = list(p.index)
    for i in range(len(d) - 1):
        wi = w.iloc[i]
        wi = np.nan if pd.isna(wi) else min(wmax, max(wmin, wi))
        turn = abs(wi - prev) if not (np.isnan(wi) or np.isnan(prev)) else 0
        if not np.isnan(wi):
            prev = wi
        eq, cash = p["mkt_ret_tr"].iloc[i + 1], p["cash_ret"].iloc[i + 1]
        if p["is_partial_month"].iloc[i + 1] == 1 or np.isnan(wi) or pd.isna(eq) or pd.isna(cash) or d[i] < start:
            continue
        rows.append(dict(d=d[i + 1], w=wi, r=wi * eq + (1 - wi) * cash - cost * turn, cash=cash, turn=turn))
    return pd.DataFrame(rows).set_index("d")


def stats(b):
    nav = (1 + b.r).cumprod(); yrs = len(b) / 12
    ex = b.r - b.cash
    return dict(cagr=nav.iloc[-1] ** (1 / yrs) - 1, vol=b.r.std() * np.sqrt(12),
                sharpe=ex.mean() / ex.std() * np.sqrt(12), mdd=(nav / nav.cummax() - 1).min(),
                avgw=b.w.mean(), turnover=b.turn.sum() / yrs, n=len(b))


def to_w(prob, th=(0.75, 0.5, 0.25), w=(1, 0.8, 0.55, 0.3)):
    return prob.map(lambda x: np.nan if pd.isna(x) else w[0] if x > th[0] else w[1] if x > th[1]
                    else w[2] if x > th[2] else w[3])


def to_w_cont(prob):
    return 0.3 + 0.7 * prob


if __name__ == "__main__":
    p = load()
    res, probs, logs = [], {}, {}
    add = lambda name, w: res.append(dict(model=name, **stats(backtest(p, w))))
    add("D (기존 규칙)", p["d_w"])
    add("100% 보유", pd.Series(1.0, index=p.index))
    for name, cols in OBS.items():
        for k in (2, 3):
            pr, lg = walk_forward(p, cols, k)
            probs[(name, k)], logs[(name, k)] = pr, lg
            add(f"{name} k={k} 구간", to_w(pr))
            add(f"{name} k={k} 연속", to_w_cont(pr))
    # D + HMM 결합: 비중 평균
    for name in OBS:
        pr = probs[(name, 2)]
        add(f"D·{name} k=2 비중 평균", (p["d_w"] + to_w_cont(pr)) / 2)
    # 미래 정보 사용 비교
    for name, cols in OBS.items():
        add(f"[미래정보] {name} k=2 스무딩", to_w_cont(smoothed_full(p, cols, 2)))
    out = pd.DataFrame(res).set_index("model")
    pd.set_option("display.width", 200)
    print(out.round(3).to_string())
    for kk, lg in logs.items():
        print("\n", kk); print(lg.to_string(index=False))
    last = {f"{a} k={k}": round(v.dropna().iloc[-1], 3) for (a, k), v in probs.items()}
    print("\n최근 다음 달 '좋은 국면' 확률:", p.index[-1], last)
    pd.DataFrame({f"{a}|k={k}": v for (a, k), v in probs.items()}).assign(d_w=p["d_w"], d_score=p["d_score"]) \
        .to_csv("hmm_probs.csv", encoding="utf-8-sig")
    out.to_csv("hmm_results.csv", encoding="utf-8-sig")
