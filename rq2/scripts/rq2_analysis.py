"""RQ2 analysis (registered Phase 4, with the agreed deviations).
Input: OUT_DIR from rq2_pipeline.py. Output: OUT_DIR/rq2_analysis.json and CSV tables.
Per stratum the primary value is the mean over horizons h = 1..4 (per-horizon values
are reported for variation). Delta = less-correct scheme minus more-correct scheme.
Statistics are descriptive: median, IQR, Cliff's delta, Wilcoxon signed-rank p,
sign-flip permutation p (B = 5000, labels permuted within strata).
"""
import json, os, sys
import numpy as np, pandas as pd
from scipy.stats import wilcoxon

SEED = 20261107
DELTAS = [('D13', 'V1', 'V3', 'FM1 + FM2', 'headline'), ('D12', 'V1', 'V2', 'FM1', 'primary'),
          ('D23', 'V2', 'V3', 'FM2', 'primary'), ('D24', 'V2', 'V4', 'FM3', 'added'),
          ('D14', 'V1', 'V4', 'FM1 + FM3', 'registered'), ('D15', 'V1', 'V5', 'FM1 + FM2 + FM3', 'registered')]
PERM = {'D12', 'D13', 'D14', 'D24'}
THRESH = {'auc': 0.05, 'f1': 0.10}

def cliffs(a, b):
    a = np.asarray(a); b = np.asarray(b)
    gt = (a[:, None] > b[None, :]).sum(); lt = (a[:, None] < b[None, :]).sum()
    return (gt - lt) / (len(a) * len(b))

def perm_p(d, B=5000, seed=SEED):
    rng = np.random.default_rng(seed); obs = abs(np.median(d))
    flips = rng.choice([-1, 1], size=(B, len(d)))
    return float((np.abs(np.median(flips * d, axis=1)) >= obs).mean())

def summarise(wide, metric, model):
    out = []
    for name, a, b, modes, role in DELTAS:
        sub = wide[[a, b]].dropna(); d = (sub[a] - sub[b]).values
        if len(d) < 5: out.append(dict(delta=name, n=len(d))); continue
        try: pw = float(wilcoxon(d).pvalue)
        except ValueError: pw = float('nan')
        out.append(dict(delta=name, schemes=f'{a}-{b}', modes=modes, role=role, metric=metric, model=model, n=len(d),
                        median=float(np.median(d)), q1=float(np.quantile(d, .25)), q3=float(np.quantile(d, .75)),
                        cliffs=float(cliffs(sub[a], sub[b])), p_wilcoxon=pw,
                        p_perm=perm_p(d) if name in PERM else None,
                        nontrivial=bool(np.median(d) >= THRESH[metric]), share_nontrivial=float((d >= THRESH[metric]).mean())))
    return out

def main(out_dir):
    r = pd.read_csv(os.path.join(out_dir, 'results.csv'))
    S = pd.read_csv(os.path.join(out_dir, 'sampled_strata.csv'))
    E = pd.read_csv(os.path.join(out_dir, 'eligible_strata.csv'))
    X = pd.read_csv(os.path.join(out_dir, 'excluded_strata.csv'))
    r = r.merge(S[['mun', 'year', 'era', 'tier', 'L']], on=['mun', 'year'], how='left')
    res = {'n_sampled': len(S), 'n_eligible': len(E), 'n_excluded': len(X),
           'excluded_by_reason': X['reason'].value_counts().to_dict()}
    xs = X.dropna(subset=['year'])
    for col in ('uf', 'tier'):
        share = xs[col].value_counts(normalize=True)
        res[f'excluded_top_{col}'] = {'value': str(share.index[0]), 'share': float(share.iloc[0]), 'over_40pct': bool(share.iloc[0] > .40)} if len(share) else None
    res['sample_by_era_tier'] = {f'{k[0]}-{k[1]}': int(v) for k, v in S.groupby(['era', 'tier']).size().items()}
    res['median_L_weeks'] = float(S['L'].median()); res['median_train_test'] = r.groupby('scheme')[['n_train', 'n_test']].median().to_dict()
    res['tables'] = []; strat = {}
    for model in ('xgb', 'lr'):
        for metric in ('auc', 'f1'):
            w = (r[r.model == model].groupby(['mun', 'year', 'scheme'])[metric].mean().unstack('scheme'))
            strat[(model, metric)] = w
            res['tables'] += summarise(w, metric, model)
    # model dependence (AUC, Cliff's delta)
    dep = {}
    for name, *_ in DELTAS:
        cx = next((t['cliffs'] for t in res['tables'] if t.get('delta') == name and t.get('model') == 'xgb' and t.get('metric') == 'auc'), None)
        cl = next((t['cliffs'] for t in res['tables'] if t.get('delta') == name and t.get('model') == 'lr' and t.get('metric') == 'auc'), None)
        if cx is None or cl is None: continue
        dep[name] = {'xgb': cx, 'lr': cl, 'verdict': 'model-independent' if (np.sign(cx) == np.sign(cl) and abs(cx - cl) < 0.147) else 'model-dependent'}
    res['model_dependence'] = dep
    # additivity (XGBoost AUC, per stratum)
    w = strat[('xgb', 'auc')]
    d = lambda a, b: (w[a] - w[b])
    res['additivity'] = {'D12+D23_vs_D13_median_gap': float(np.nanmedian(d('V1', 'V2') + d('V2', 'V3') - d('V1', 'V3'))),
                         'D13+D24_vs_D15_median_gap': float(np.nanmedian(d('V1', 'V3') + d('V2', 'V4') - d('V1', 'V5')))}
    # variation of D13 and D23 (XGBoost AUC) by era, tier and horizon
    var = {}
    rx = r[r.model == 'xgb']
    for by in ('era', 'tier'):
        g = rx.groupby(['mun', 'year', by, 'scheme'])['auc'].mean().unstack('scheme').reset_index()
        var[by] = {str(k): {'D13': float((x['V1'] - x['V3']).median()), 'D23': float((x['V2'] - x['V3']).median()), 'n': int(len(x))} for k, x in g.groupby(by)}
    gh = rx.groupby(['mun', 'year', 'h', 'scheme'])['auc'].first().unstack('scheme').reset_index()
    var['h'] = {str(k): {'D13': float((x['V1'] - x['V3']).median()), 'D23': float((x['V2'] - x['V3']).median())} for k, x in gh.groupby('h')}
    gl = w.reset_index().merge(S[['mun', 'year', 'lag_p75']], on=['mun', 'year'])
    res['D23_vs_lag_spearman'] = float(pd.Series(gl['V2'] - gl['V3']).corr(gl['lag_p75'], method='spearman'))
    res['variation'] = var
    # stability of D13 (XGBoost AUC) across subsample sizes
    rng = np.random.default_rng(SEED); d13 = (w['V1'] - w['V3']).dropna().values; stab = {}
    for n in (50, 100, 200, 300):
        if n > len(d13): continue
        meds, iqrs = [], []
        for _ in range(1000):
            s = rng.choice(d13, n, replace=True); meds.append(np.median(s)); iqrs.append(np.quantile(s, .75) - np.quantile(s, .25))
        stab[n] = {'median_of_medians': float(np.median(meds)), 'median_ci': [float(np.quantile(meds, .025)), float(np.quantile(meds, .975))], 'median_iqr': float(np.median(iqrs))}
    res['stability_D13'] = stab
    pd.DataFrame(res['tables']).to_csv(os.path.join(out_dir, 'rq2_delta_table.csv'), index=False)
    json.dump(res, open(os.path.join(out_dir, 'rq2_analysis.json'), 'w'), indent=1, default=str)
    print(json.dumps({k: v for k, v in res.items() if k != 'tables'}, indent=1, default=str)[:3000])

if __name__ == '__main__':
    main(sys.argv[1])
