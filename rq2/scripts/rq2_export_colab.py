# =============================================================================
# RQ2 data export (run in Google Colab, where the SINAN raw files and IBGE are
# reachable). Produces a small folder that Claude can read from Drive:
#   ArboviBase/data/rq2_export/
#     lag_triangle_<year>[_<k>].parquet  weekly confirmed cases per municipality,
#                                         by onset week and notification lag (weeks)
#     stratum_lag.parquet                 per municipality-year: n, lag p50/p75 (days)
#     municipalities.csv                  6-digit code, name, UF, microregion, population
#     export_log.json                     counts, dropped records, checks
# Reads only four columns of the raw files: ID_MUNICIP, DT_SIN_PRI, DT_NOTIFIC,
# CLASSI_FIN. Nothing leaves Drive; no personal data is exported (counts only).
# Runtime: roughly 10-30 minutes on a standard Colab instance.
# =============================================================================
from google.colab import drive
drive.mount('/content/drive')

import glob, json, os, io
import numpy as np, pandas as pd, pyarrow.parquet as pq, requests

BASE = '/content/drive/MyDrive/ArboviBase/data'
RAW = f'{BASE}/raw/dengue'               # folders DENGBR10.parquet ... DENGBR24.parquet
OUT = f'{BASE}/rq2_export'
os.makedirs(OUT, exist_ok=True)
COLS = ['ID_MUNICIP', 'DT_SIN_PRI', 'DT_NOTIFIC', 'CLASSI_FIN']
MAX_LAG_W = 12                           # lags >= 12 weeks are pooled into 12
ROWS_PER_FILE = 150_000                  # keeps each output file around 1 MB, small enough to read

def confirmed(classi, year):
    c = classi.astype(str).str.strip()
    return c.isin(['1', '2', '3', '4']) if year <= 2013 else c.isin(['10', '11', '12'])

def to_date(s):
    s = s.astype(str).str.strip()
    d = pd.to_datetime(s, format='%Y%m%d', errors='coerce')
    miss = d.isna()
    if miss.any():
        d[miss] = pd.to_datetime(s[miss], errors='coerce')
    return d

def epiweek_start(d):                     # SINAN epidemiological weeks start on Sunday
    return (d - pd.to_timedelta((d.dt.weekday + 1) % 7, unit='D')).dt.normalize()

log = {'years': {}}
lag_rows = []
for folder in sorted(glob.glob(f'{RAW}/DENGBR*.parquet')):
    year = 2000 + int(os.path.basename(folder)[6:8])
    parts = sorted(glob.glob(f'{folder}/*.parquet')) or [folder]
    frames = []
    for p in parts:
        cols = [c for c in COLS if c in pq.ParquetFile(p).schema.names]
        frames.append(pd.read_parquet(p, columns=cols))
    df = pd.concat(frames, ignore_index=True)
    L = {'records': len(df), 'columns_found': list(df.columns)}
    df = df[confirmed(df['CLASSI_FIN'], year)]
    L['confirmed'] = len(df)
    df['mun'] = pd.to_numeric(df['ID_MUNICIP'].astype(str).str[:6], errors='coerce')
    df['onset'] = to_date(df['DT_SIN_PRI']); df['notif'] = to_date(df['DT_NOTIFIC'])
    ok = df['mun'].notna() & df['onset'].notna() & df['notif'].notna()
    L['dropped_missing'] = int((~ok).sum()); df = df[ok]
    lag_d = (df['notif'] - df['onset']).dt.days
    bad = (lag_d < 0) | (lag_d > 365)
    L['dropped_lag_out_of_range'] = int(bad.sum()); df = df[~bad]; lag_d = lag_d[~bad]
    df['onset_week'] = epiweek_start(df['onset'])
    df['lag_w'] = ((epiweek_start(df['notif']) - df['onset_week']).dt.days // 7).clip(0, MAX_LAG_W)
    tri = (df.groupby(['mun', 'onset_week', 'lag_w']).size().rename('n').reset_index())
    tri['mun'] = tri['mun'].astype('int32'); tri['lag_w'] = tri['lag_w'].astype('int8'); tri['n'] = tri['n'].astype('int32')
    # write in chunks of at most ROWS_PER_FILE rows so each file stays small
    tri = tri.sort_values(['mun', 'onset_week', 'lag_w']).reset_index(drop=True)
    groups = [tri.iloc[i:i + ROWS_PER_FILE] for i in range(0, len(tri), ROWS_PER_FILE)]
    for i, g in enumerate(groups):
        name = f'lag_triangle_{year}' + (f'_{i}' if len(groups) > 1 else '') + '.parquet'
        g.to_parquet(f'{OUT}/{name}', index=False, compression='zstd')
    L['triangle_files'] = len(groups)
    df['lag_d'] = lag_d.values
    s = df.groupby('mun')['lag_d'].agg(n='size', lag_p50=lambda x: x.quantile(.5), lag_p75=lambda x: x.quantile(.75), lag_mean='mean').reset_index()
    s['year'] = year; lag_rows.append(s)
    L['lag_days_median_all'] = float(lag_d.median()); L['lag_days_iqr'] = [float(lag_d.quantile(.25)), float(lag_d.quantile(.75))]
    log['years'][year] = L
    print(year, L)

pd.concat(lag_rows).to_parquet(f'{OUT}/stratum_lag.parquet', index=False)

# --- IBGE lookup: microregion and population (Census 2022) ---------------------
loc = requests.get('https://servicodados.ibge.gov.br/api/v1/localidades/municipios', timeout=120).json()
mun = pd.DataFrame([{
    'code7': m['id'], 'mun': m['id'] // 10, 'name': m['nome'],
    'uf': m['microrregiao']['mesorregiao']['UF']['sigla'] if m.get('microrregiao') else None,
    'microregion': m['microrregiao']['id'] if m.get('microrregiao') else None,
    'microregion_name': m['microrregiao']['nome'] if m.get('microrregiao') else None,
} for m in loc])
pop = None
for url in ('https://apisidra.ibge.gov.br/values/t/4714/n6/all/v/93/p/2022',
            'https://apisidra.ibge.gov.br/values/t/4709/n6/all/v/93/p/2022'):
    try:
        j = requests.get(url, timeout=180).json()
        p = pd.DataFrame(j[1:]); p = p[['D1C', 'V']].rename(columns={'D1C': 'code7', 'V': 'population'})
        p['code7'] = p['code7'].astype(int); p['population'] = pd.to_numeric(p['population'], errors='coerce')
        if len(p) > 5000: pop = p; log['population_source'] = url; break
    except Exception as e:
        log.setdefault('population_errors', []).append(f'{url}: {e}')
if pop is not None:
    mun = mun.merge(pop, on='code7', how='left')
mun.to_csv(f'{OUT}/municipalities.csv', index=False)
log['municipalities'] = len(mun); log['with_microregion'] = int(mun['microregion'].notna().sum())
log['with_population'] = int(mun['population'].notna().sum()) if 'population' in mun else 0
json.dump(log, open(f'{OUT}/export_log.json', 'w'), indent=1, default=str)
print('done:', OUT); print(json.dumps({k: v for k, v in log.items() if k != 'years'}, indent=1))
for f in sorted(os.listdir(OUT)): print(f, os.path.getsize(f'{OUT}/{f}'))
