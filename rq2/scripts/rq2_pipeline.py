"""RQ2 pipeline: build weekly series from the Colab export, sample strata, run
V1-V5 with XGBoost and logistic regression, and write per-stratum results.

Agreed specification (authors, 2026-11-07):
  unit       each stratum = a municipality's test year; training pool = municipalities
             of the same state; years 2010-2024 (third era 2020-2024)
  origins    every week of the test year; V2-V5 trained once on all rows whose
             target week precedes the test year; V1 = random 5-fold over the pool's
             rows with target weeks up to the end of the test year
  features   log1p counts of the previous 8 onset weeks + week-of-year (sin, cos);
             V3/V5 use only onset weeks up to t - L, L = ceil(p75 lag / 7) for the stratum
  outcome    count at t+h > municipality's 90th percentile of weekly counts in the years
             before the test year (minimum 1 case); h = 1..4
  eligibility >= 52 consecutive weeks with cases in the test year (registered), at least
             one prior year, and both outbreak and non-outbreak weeks in the test year
  tiers      population < 20k small, 20k-100k medium, > 100k large
  sample     100 strata per era, split as evenly as possible across tiers; seed 20261107
  models     XGBoost and LogisticRegression with library defaults
Usage:  python rq2_pipeline.py EXPORT_DIR OUT_DIR [--n 300] [--strata-only]
"""
import argparse, glob, json, math, os, sys, time, warnings
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, f1_score
from sklearn.model_selection import KFold
from xgboost import XGBClassifier

SEED = 20261107; NLAG = 8; HORIZONS = (1, 2, 3, 4)
ERAS = {1: (2010, 2013), 2: (2014, 2019), 3: (2020, 2024)}
SCHEMES = ('V1', 'V2', 'V3', 'V4', 'V5')
warnings.filterwarnings('ignore')

# ---------------------------------------------------------------- data
def load(export):
    tri = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(os.path.join(export, 'lag_triangle_*.parquet')))])
    weekly = tri.groupby(['mun', 'onset_week'])['n'].sum().rename('n').reset_index()
    lag = pd.read_parquet(os.path.join(export, 'stratum_lag.parquet'))
    mun = pd.read_csv(os.path.join(export, 'municipalities.csv'))
    return weekly, lag, mun

def week_index(weekly):
    weeks = pd.date_range('2010-01-03', '2024-12-29', freq='7D')          # Sundays
    wk_year = (weeks + pd.Timedelta(days=3)).year                          # year of the week's Wednesday
    m = sorted(weekly['mun'].unique())
    w = weekly[(weekly['onset_week'] >= weeks[0]) & (weekly['onset_week'] <= weeks[-1])]
    A = np.zeros((len(m), len(weeks)), dtype=np.int32)
    np.add.at(A, (pd.Index(m).get_indexer(w['mun']), weeks.get_indexer(w['onset_week'])), w['n'].values)
    return pd.DataFrame(A, index=m, columns=weeks), np.asarray(wk_year)

def max_run(x):
    best = cur = 0
    for v in x:
        cur = cur + 1 if v > 0 else 0; best = max(best, cur)
    return best

def tier(pop):
    return 'small' if pop < 20000 else ('medium' if pop <= 100000 else 'large')

def eligible_strata(W, wk_year, lag, mun):
    info = mun.set_index('mun'); rows = []; excl = []
    for m in W.index:
        x = W.loc[m].values
        if m not in info.index or pd.isna(info.at[m, 'population']) or pd.isna(info.at[m, 'microregion']):
            excl.append(dict(mun=m, year=None, reason='no IBGE match')); continue
        for y in range(2011, 2025):
            sel = wk_year == y
            if x[sel].sum() == 0: continue                                  # not a municipality-year with cases
            base = dict(mun=m, year=y, uf=info.at[m, 'uf'], tier=tier(info.at[m, 'population']))
            if max_run(x[sel]) < 52: excl.append({**base, 'reason': 'depth < 52 weeks'}); continue
            prior = x[wk_year < y]
            thr = max(1.0, float(np.quantile(prior, 0.9))) if prior.size else None
            lab = x[sel] > thr
            if not (lab.any() and (~lab).any()): excl.append({**base, 'reason': 'single class'}); continue
            rows.append({**base, 'thr': thr, 'microregion': int(info.at[m, 'microregion'])})
    E = pd.DataFrame(rows); X = pd.DataFrame(excl)
    l = lag.groupby(['mun', 'year'])['lag_p75'].max().reset_index()
    E = E.merge(l, on=['mun', 'year'], how='left'); E['L'] = np.ceil(E['lag_p75'].fillna(0) / 7).astype(int)
    E['era'] = E['year'].map(lambda y: next(k for k, (a, b) in ERAS.items() if a <= y <= b))
    return E, X

def sample(E, n_total, seed=SEED):
    rng = np.random.default_rng(seed); per_era = n_total // 3; out = []
    for era in (1, 2, 3):
        e = E[E['era'] == era]; tiers = ['small', 'medium', 'large']; avail = {t: e[e['tier'] == t] for t in tiers}
        quota = {t: per_era // 3 + (1 if i < per_era % 3 else 0) for i, t in enumerate(tiers)}
        # redistribute quota that a tier cannot fill
        short = sum(max(0, quota[t] - len(avail[t])) for t in tiers)
        for t in tiers: quota[t] = min(quota[t], len(avail[t]))
        while short > 0 and any(len(avail[t]) > quota[t] for t in tiers):
            for t in tiers:
                if short and len(avail[t]) > quota[t]: quota[t] += 1; short -= 1
        for t in tiers:
            if quota[t]: out.append(avail[t].iloc[rng.choice(len(avail[t]), quota[t], replace=False)])
    return pd.concat(out).reset_index(drop=True)

# ---------------------------------------------------------------- design matrices
def design(W, wk_year, muns, y, h, shift, thr_of):
    """Rows (municipality, origin t) with target week t+h in years <= y."""
    X, Y, M, TY = [], [], [], []
    weeks = W.columns; woy = np.asarray(weeks.isocalendar().week, dtype=float)
    for m in muns:
        x = np.log1p(W.loc[m].values.astype(float)); c = W.loc[m].values; thr = thr_of[m]
        t0 = NLAG - 1 + shift; t1 = len(c) - h
        ts = np.arange(t0, t1); ts = ts[wk_year[ts + h] <= y]
        if ts.size == 0: continue
        lagm = np.stack([x[ts - shift - k] for k in range(NLAG)], axis=1)
        X.append(np.column_stack([lagm, np.sin(2 * np.pi * woy[ts] / 52.18), np.cos(2 * np.pi * woy[ts] / 52.18)]))
        Y.append((c[ts + h] > thr).astype(int)); M.append(np.full(ts.size, m)); TY.append(wk_year[ts + h])
    return np.vstack(X), np.concatenate(Y), np.concatenate(M), np.concatenate(TY)

def models():
    return {'xgb': lambda: XGBClassifier(n_jobs=2, random_state=SEED, verbosity=0),
            'lr': lambda: LogisticRegression()}

def fit_predict(make, Xtr, ytr, Xte):
    if len(ytr) == 0: return np.full(len(Xte), np.nan)      # no training rows (e.g. V4 in a one-microregion state)
    if len(np.unique(ytr)) < 2: return np.full(len(Xte), float(ytr.mean()))
    mdl = make(); mdl.fit(Xtr, ytr); return mdl.predict_proba(Xte)[:, 1]

def score(y, p):
    if len(np.unique(y)) < 2 or np.isnan(p).any(): return np.nan, np.nan
    return roc_auc_score(y, p), f1_score(y, (p >= 0.5).astype(int), zero_division=0)

# ---------------------------------------------------------------- one state-year group
def run_group(W, wk_year, mun_info, S, uf, y):
    pool = sorted(mun_info.index[(mun_info['uf'] == uf)].intersection(W.index))
    thr_of = {m: max(1.0, float(np.quantile(W.loc[m].values[wk_year < y], 0.9))) for m in pool}
    out = []
    for h in HORIZONS:
        for shift_name, shifts in (('none', [0]), ('lag', sorted(S['L'].unique()))):
            for L in shifts:
                Xa, ya, ma, tya = design(W, wk_year, pool, y, h, L, thr_of)
                pre = tya < y
                for mname, make in models().items():
                    preds = {}
                    if shift_name == 'none':
                        # V1: random 5-fold over all rows with target week <= y
                        p1 = np.zeros(len(ya)); kf = KFold(5, shuffle=True, random_state=SEED)
                        for tr, te in kf.split(Xa):
                            p1[te] = fit_predict(make, Xa[tr], ya[tr], Xa[te])
                        preds['V1'] = p1
                        p2 = np.full(len(ya), np.nan); te = ~pre
                        p2[te] = fit_predict(make, Xa[pre], ya[pre], Xa[te]); preds['V2'] = p2
                    else:
                        p3 = np.full(len(ya), np.nan); te = ~pre
                        p3[te] = fit_predict(make, Xa[pre], ya[pre], Xa[te]); preds['V3'] = p3
                    for _, s in S.iterrows():
                        if shift_name == 'lag' and s['L'] != L: continue
                        mask = (ma == s['mun']) & (tya == y)
                        for v, p in preds.items():
                            auc, f1 = score(ya[mask], p[mask])
                            out.append(dict(mun=s['mun'], year=y, h=h, model=mname, scheme=v, auc=auc, f1=f1,
                                            n_train=int(pre.sum()) if v != 'V1' else int(len(ya) * 0.8), n_test=int(mask.sum())))
                        # V4 / V5: same as V2 / V3 but the test microregion is excluded from training
                        mr = set(mun_info.index[mun_info['microregion'] == s['microregion']])
                        keep = pre & ~np.isin(ma, list(mr))
                        p = fit_predict(make, Xa[keep], ya[keep], Xa[mask])
                        auc, f1 = score(ya[mask], p)
                        out.append(dict(mun=s['mun'], year=y, h=h, model=mname, scheme='V4' if shift_name == 'none' else 'V5',
                                        auc=auc, f1=f1, n_train=int(keep.sum()), n_test=int(mask.sum())))
    return out

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('export'); ap.add_argument('out')
    ap.add_argument('--n', type=int, default=300); ap.add_argument('--strata-only', action='store_true')
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    weekly, lag, mun = load(a.export); W, wk_year = week_index(weekly)
    E, X = eligible_strata(W, wk_year, lag, mun)
    E.to_csv(os.path.join(a.out, 'eligible_strata.csv'), index=False); X.to_csv(os.path.join(a.out, 'excluded_strata.csv'), index=False)
    S = sample(E, a.n); S.to_csv(os.path.join(a.out, 'sampled_strata.csv'), index=False)
    print('eligible', len(E), 'excluded', len(X), 'sampled', len(S), S.groupby(['era', 'tier']).size().to_dict(), flush=True)
    if a.strata_only: return
    mun_info = mun.dropna(subset=['microregion']).set_index('mun')
    done_f = os.path.join(a.out, 'results.csv'); done = set()
    if os.path.exists(done_f):
        d = pd.read_csv(done_f); done = set(zip(d['uf'], d['year']))
    for (uf, y), g in S.groupby(['uf', 'year']):
        if (uf, y) in done: continue
        t = time.time(); res = pd.DataFrame(run_group(W, wk_year, mun_info, g, uf, y)); res['uf'] = uf
        res.to_csv(done_f, mode='a', header=not os.path.exists(done_f), index=False)      # checkpoint per group
        print(f'{uf} {y}: {len(g)} strata, {time.time() - t:.0f}s', flush=True)

if __name__ == '__main__':
    main()
