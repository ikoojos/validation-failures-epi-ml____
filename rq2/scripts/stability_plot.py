"""RQ2 stability check: median of Delta_13 (V1 - V3, XGBoost AUC) when the 276 strata are
resampled at n = 50, 100, 200. Uses the same seed and draws as rq2_analysis.py, so the
numbers equal 'stability_D13' in rq2_analysis.json.
Usage: python stability_plot.py RUN_DIR [OUT_PREFIX]   (RUN_DIR holds results.csv)
"""
import os, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

SEED, REPS, SIZES = 20261107, 1000, (50, 100, 200)

def main(run_dir, out='fig_stability'):
    r = pd.read_csv(os.path.join(run_dir, 'results.csv'))
    w = r[r.model == 'xgb'].groupby(['mun', 'year', 'scheme'])['auc'].mean().unstack('scheme')
    d13 = (w['V1'] - w['V3']).dropna().values                    # one value per stratum (mean of 4 horizons)
    rng = np.random.default_rng(SEED); rows = []
    for n in SIZES + (300,):                                       # same draw sequence as rq2_analysis.py
        if n > len(d13): continue
        meds = [np.median(rng.choice(d13, n, replace=True)) for _ in range(REPS)]
        rows.append((n, np.median(meds), np.quantile(meds, .025), np.quantile(meds, .975)))
    T = pd.DataFrame(rows, columns=['n', 'median', 'lo', 'hi']); print(T.round(3).to_string(index=False))
    full = np.median(d13)
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    ax.axhline(full, ls='--', lw=.8, color='0.5', label=f'All {len(d13)} strata ({full:.3f})')
    ax.errorbar(T.n, T['median'], yerr=[T['median'] - T.lo, T.hi - T['median']], fmt='o', color='black',
                ms=4, capsize=3, lw=1, label='Resampled median, 95% range')
    ax.set_xticks(T.n); ax.set_xlim(25, 225); ax.set_ylim(0, None)
    ax.set_xlabel('Strata resampled ($n$)'); ax.set_ylabel(r'Median $\Delta_{13}$ (AUC)')
    ax.spines[['top', 'right']].set_visible(False); ax.legend(frameon=False, fontsize=7, loc='upper right')
    fig.tight_layout(); fig.savefig(out + '.pdf'); fig.savefig(out + '.png', dpi=300)

if __name__ == '__main__':
    main(*sys.argv[1:3])
