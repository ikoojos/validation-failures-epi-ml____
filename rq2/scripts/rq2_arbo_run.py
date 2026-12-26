"""Run the registered RQ2 pipeline (rq2_pipeline.py, unchanged) on chikungunya or Zika.
Only change: the weekly series starts in the disease's first year of SINAN data, so
years before surveillance are not read as weeks without cases (which would lower the
outbreak threshold), and test years start one year later (a prior year is required).
Usage: python rq2_arbo_run.py DISEASE EXPORT_DIR OUT_DIR"""
import sys
import numpy as np, pandas as pd
import rq2_pipeline as P
START = {'chikungunya': 2015, 'zika': 2016}

def main(dis, export, out):
    s = START[dis]
    def week_index(weekly):
        weeks = pd.date_range('2010-01-03', '2024-12-29', freq='7D')
        wy = np.asarray((weeks + pd.Timedelta(days=3)).year); weeks = weeks[wy >= s]
        m = sorted(weekly['mun'].unique())
        w = weekly[(weekly['onset_week'] >= weeks[0]) & (weekly['onset_week'] <= weeks[-1])]
        A = np.zeros((len(m), len(weeks)), dtype=np.int32)
        np.add.at(A, (pd.Index(m).get_indexer(w['mun']), weeks.get_indexer(w['onset_week'])), w['n'].values)
        return pd.DataFrame(A, index=m, columns=weeks), np.asarray((weeks + pd.Timedelta(days=3)).year)
    def eligible_strata(W, wk_year, lag, mun):
        # the registered loop runs 2011-2024; years without a prior year of data are skipped
        info = mun.set_index('mun'); rows, excl = [], []
        for m in W.index:
            x = W.loc[m].values
            if m not in info.index or pd.isna(info.at[m, 'population']) or pd.isna(info.at[m, 'microregion']):
                excl.append(dict(mun=m, year=None, reason='no IBGE match')); continue
            for y in range(s + 1, 2025):
                sel = wk_year == y
                if x[sel].sum() == 0: continue
                base = dict(mun=m, year=y, uf=info.at[m, 'uf'], tier=P.tier(info.at[m, 'population']))
                if P.max_run(x[sel]) < 52: excl.append({**base, 'reason': 'depth < 52 weeks'}); continue
                thr = max(1.0, float(np.quantile(x[wk_year < y], 0.9)))
                lab = x[sel] > thr
                if not (lab.any() and (~lab).any()): excl.append({**base, 'reason': 'single class'}); continue
                rows.append({**base, 'thr': thr, 'microregion': int(info.at[m, 'microregion'])})
        E = pd.DataFrame(rows); X = pd.DataFrame(excl)
        if E.empty: return E, X
        l = lag.groupby(['mun', 'year'])['lag_p75'].max().reset_index()
        E = E.merge(l, on=['mun', 'year'], how='left'); E['L'] = np.ceil(E['lag_p75'].fillna(0) / 7).astype(int)
        E['era'] = E['year'].map(lambda y: next(k for k, (a, b) in P.ERAS.items() if a <= y <= b))
        return E, X
    orig_sample = P.sample
    def sample(E, n_total, seed=P.SEED):           # no eligible strata (Zika): nothing to sample
        if E.empty: return pd.DataFrame(columns=['mun', 'year', 'uf', 'tier', 'era', 'L'])
        return orig_sample(E, n_total, seed)
    P.week_index = week_index; P.eligible_strata = eligible_strata; P.sample = sample
    sys.argv = ['rq2_pipeline.py', export, out] + sys.argv[4:]
    P.main()

if __name__ == '__main__':
    main(*sys.argv[1:4])
