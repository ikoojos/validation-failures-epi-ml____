"""Bootstrap confidence intervals for the RQ2 distortion distributions.

Reproduces the 95% CIs in Tables 4, 5 and 7: strata are resampled with
replacement and the percentile interval is taken of (a) the median delta and
(b) Cliff's delta. Cliff's delta uses the same two-sample dominance statistic
as rq2_analysis.py. Per stratum the value is the mean over horizons h = 1..4.

    python rq2_ci.py ../outputs
    python rq2_ci.py ../outputs_chikungunya

Writes OUT_DIR/rq2_ci.csv.
"""
import os, sys
import numpy as np, pandas as pd

SEED = 20261106
B_MEDIAN = 10_000
B_CLIFFS = 2_000
DELTAS = [('D13', 'V1', 'V3', 'FM1 + FM2', 'headline'),
          ('D12', 'V1', 'V2', 'FM1', 'primary'),
          ('D23', 'V2', 'V3', 'FM2', 'primary'),
          ('D24', 'V2', 'V4', 'FM3', 'added'),
          ('D14', 'V1', 'V4', 'FM1 + FM3', 'registered'),
          ('D15', 'V1', 'V5', 'FM1 + FM2 + FM3', 'registered')]


def cliffs(a, b):
    a = np.asarray(a); b = np.asarray(b)
    gt = (a[:, None] > b[None, :]).sum(); lt = (a[:, None] < b[None, :]).sum()
    return (gt - lt) / (len(a) * len(b))


def main(out_dir):
    r = pd.read_csv(os.path.join(out_dir, 'results.csv'))
    s = r.groupby(['model', 'scheme', 'mun', 'year'])[['auc', 'f1']].mean().reset_index()
    rows = []
    for model in sorted(s.model.unique()):
        for metric in ('auc', 'f1'):
            w = s[s.model == model].pivot_table(index=['mun', 'year'],
                                                columns='scheme', values=metric)
            for name, a, b, modes, role in DELTAS:
                sub = w[[a, b]].dropna()
                if len(sub) < 5:
                    continue
                x, y = sub[a].values, sub[b].values
                d = x - y

                rng = np.random.default_rng(SEED)
                idx = rng.integers(0, len(d), size=(B_MEDIAN, len(d)))
                meds = np.median(d[idx], axis=1)

                rng = np.random.default_rng(SEED)
                idx = rng.integers(0, len(x), size=(B_CLIFFS, len(x)))
                cls = np.array([cliffs(x[i], y[i]) for i in idx])

                rows.append(dict(
                    delta=name, schemes=f'{a}-{b}', modes=modes, role=role,
                    metric=metric, model=model, n=len(d),
                    median=float(np.median(d)),
                    median_lo=float(np.quantile(meds, .025)),
                    median_hi=float(np.quantile(meds, .975)),
                    cliffs=float(cliffs(x, y)),
                    cliffs_lo=float(np.quantile(cls, .025)),
                    cliffs_hi=float(np.quantile(cls, .975))))
    out = pd.DataFrame(rows)
    path = os.path.join(out_dir, 'rq2_ci.csv')
    out.to_csv(path, index=False)
    print(f'wrote {path}: {len(out)} rows, seed {SEED}, '
          f'B={B_MEDIAN} (median) / {B_CLIFFS} (Cliff\'s delta)')
    return out


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else '../outputs')
