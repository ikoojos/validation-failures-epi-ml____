"""Convert the chikungunya / Zika Colab exports into the input format of rq2_pipeline.py.
Confirmation filter (from the CLASSI_FIN values in each export log):
  chikungunya  13 in all years; 1 (old coding) in 2015-2016
  zika         1 in all years (2 = discarded, 8 = inconclusive)
Usage: python rq2_arbo_prepare.py DISEASE SRC_DIR DENGUE_EXPORT_DIR OUT_DIR"""
import os, shutil, sys
import numpy as np, pandas as pd
CONF = {'chikungunya': lambda c, y: (c == '13') | ((c == '1') & (y <= 2016)),
        'zika': lambda c, y: c == '1'}

def main(dis, src, dengue_export, out):
    os.makedirs(out, exist_ok=True)
    tri = pd.read_parquet(os.path.join(src, 'lag_triangle_by_classi.parquet'))
    tri['onset_week'] = pd.to_datetime(tri['onset_week'])
    # file year is not stored in the triangle; the old chikungunya code 1 only occurs in 2015-2016 files,
    # so the onset year (+1 for notifications early in the next year) is a safe proxy for the rule
    tri = tri[CONF[dis](tri['classi'].astype(str).str.strip(), tri['onset_week'].dt.year)]
    tri = tri.groupby(['mun', 'onset_week', 'lag_w'])['n'].sum().reset_index()
    tri['mun'] = tri['mun'].astype('int32'); tri.to_parquet(os.path.join(out, 'lag_triangle_all.parquet'), index=False)
    h = pd.read_parquet(os.path.join(src, 'lag_hist_by_classi.parquet'))
    h = h[CONF[dis](h['classi'].astype(str).str.strip(), h['year'])]
    rows = []
    for (m, y), g in h.groupby(['mun', 'year']):
        g = g.groupby('lag_d')['n'].sum().sort_index(); c = g.cumsum() / g.sum()
        q = lambda p: float(g.index[np.searchsorted(c.values, p)])
        rows.append(dict(mun=int(m), n=int(g.sum()), lag_p50=q(.5), lag_p75=q(.75),
                         lag_mean=float((g.index * g).sum() / g.sum()), year=int(y)))
    pd.DataFrame(rows).to_parquet(os.path.join(out, 'stratum_lag.parquet'), index=False)
    shutil.copy(os.path.join(dengue_export, 'municipalities.csv'), out)
    print(dis, 'confirmed cases', int(tri['n'].sum()), 'first onset week', tri['onset_week'].min().date(),
          'municipality-years with lag', len(rows))

if __name__ == '__main__':
    main(*sys.argv[1:5])
