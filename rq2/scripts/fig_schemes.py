"""RQ2 figure: (a) per-stratum AUC by validation scheme, (b) per-stratum distortion Delta.
XGBoost; one value per stratum = mean over the four horizons (as in rq2_analysis.py).
Usage: python fig_schemes.py RUN_DIR [OUT_PREFIX]   (RUN_DIR holds results.csv)
"""
import os, sys
import numpy as np, pandas as pd
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt

def main(run_dir, out='fig_schemes'):
    r = pd.read_csv(os.path.join(run_dir, 'results.csv'))
    w = r[r.model == 'xgb'].groupby(['mun', 'year', 'scheme'])['auc'].mean().unstack('scheme')
    schemes = ['V1', 'V2', 'V3', 'V4', 'V5']
    deltas = [(r'$\Delta_{12}$' + '\nFM1', 'V1', 'V2'), (r'$\Delta_{23}$' + '\nFM2', 'V2', 'V3'),
              (r'$\Delta_{24}$' + '\nFM3', 'V2', 'V4'), (r'$\Delta_{13}$' + '\nFM1+FM2', 'V1', 'V3'),
              (r'$\Delta_{15}$' + '\nall three', 'V1', 'V5')]
    box = dict(widths=.55, showfliers=False, patch_artist=True, medianprops=dict(color='black', lw=1.5),
               boxprops=dict(facecolor='0.85', edgecolor='0.3'), whiskerprops=dict(color='0.3'), capprops=dict(color='0.3'))
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.0, 3.1), gridspec_kw=dict(width_ratios=[1, 1.15]))
    # (a) AUC by scheme
    data = [w[s].dropna().values for s in schemes]
    a.boxplot(data, **box); a.set_xticks(range(1, 6), schemes)
    for i, x in enumerate(data, 1):
        a.text(i, 1.015, f'{np.median(x):.3f}', ha='center', fontsize=7)
    a.set_ylabel('AUC per stratum (XGBoost)'); a.set_xlabel('Validation scheme (more correct →)')
    a.set_ylim(.6, 1.04); a.set_title('(a) Measured performance', fontsize=9, loc='left')
    # (b) distortion
    dd = [(w[x] - w[y]).dropna().values for _, x, y in deltas]
    b.boxplot(dd, **box); b.set_xticks(range(1, 6), [f'{l}\n{np.median(x):.3f}\n{(x >= .05).mean():.0%}' for (l, *_), x in zip(deltas, dd)])
    b.axhline(.05, ls='--', lw=.8, color='tab:red', label='Threshold (0.05)')
    b.axhline(0, lw=.6, color='0.5')
    b.set_ylim(-0.1, .2); b.set_ylabel(r'$\Delta$AUC per stratum'); b.tick_params(axis='x', labelsize=7.5)
    b.set_title('(b) Distortion', fontsize=9, loc='left')
    b.legend(frameon=False, fontsize=7, loc='upper left')
    for ax in (a, b): ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout(); fig.savefig(out + '.pdf'); fig.savefig(out + '.png', dpi=300)
    print({l.split(chr(10))[0]: (round(float(np.median(x)), 3), round(float((x >= .05).mean()), 2)) for (l, *_), x in zip(deltas, dd)})

if __name__ == '__main__':
    main(*sys.argv[1:3])
