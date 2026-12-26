# =============================================================================
# RQ2 export for chikungunya and Zika (run in Google Colab). Same construction as
# the dengue export, with two differences:
#   1. The confirmation filter is applied by Claude afterwards: records are kept with
#      their CLASSI_FIN code, so the code list can be checked against the data.
#   2. Notification lags are exported as a histogram in days, so lag percentiles can
#      be computed exactly after filtering. No IBGE lookup (reused from dengue).
# Output: one zip per disease, downloaded to your computer. Attach the zips to the chat.
# Counts only; no personal data leave Drive.
# =============================================================================
from google.colab import drive, files
drive.mount('/content/drive')
import glob, json, os, shutil
import numpy as np, pandas as pd, pyarrow.parquet as pq

RAW = '/content/drive/MyDrive/ArboviBase/data/raw'
print('Contents of raw/:', sorted(os.listdir(RAW)))
# disease: (folder under raw/, file prefix). Edit if your names differ.
DISEASES = {'chikungunya': ('chikungunya', 'CHIKBR'), 'zika': ('zika', 'ZIKABR')}
COLS = ['ID_MUNICIP', 'DT_SIN_PRI', 'DT_NOTIFIC', 'CLASSI_FIN']
MAX_LAG_W = 12

def to_date(s):
    s = s.astype(str).str.strip()
    d = pd.to_datetime(s, format='%Y%m%d', errors='coerce'); miss = d.isna()
    if miss.any(): d[miss] = pd.to_datetime(s[miss], errors='coerce')
    return d

def epiweek_start(d):
    return (d - pd.to_timedelta((d.dt.weekday + 1) % 7, unit='D')).dt.normalize()

for dis, (folder, prefix) in DISEASES.items():
    paths = sorted(glob.glob(f'{RAW}/{folder}/{prefix}*'))
    print(f'\n=== {dis}: {len(paths)} files ===')
    if not paths: continue
    OUT = f'/content/rq2_export_{dis}'; os.makedirs(OUT, exist_ok=True)
    log = {}; tris = []; hists = []
    for path in paths:
        year = 2000 + int(os.path.basename(path)[len(prefix):len(prefix) + 2])
        parts = sorted(glob.glob(f'{path}/*.parquet')) or [path]
        df = pd.concat([pd.read_parquet(p, columns=[c for c in COLS if c in pq.ParquetFile(p).schema.names]) for p in parts],
                       ignore_index=True)
        L = {'records': len(df), 'classi_fin': df['CLASSI_FIN'].astype(str).value_counts().to_dict()}
        df['classi'] = df['CLASSI_FIN'].astype(str).str.strip().str.replace(r'\.0$', '', regex=True)
        df['mun'] = pd.to_numeric(df['ID_MUNICIP'].astype(str).str[:6], errors='coerce')
        df['onset'] = to_date(df['DT_SIN_PRI']); df['notif'] = to_date(df['DT_NOTIFIC'])
        ok = df['mun'].notna() & df['onset'].notna() & df['notif'].notna()
        L['dropped_missing'] = int((~ok).sum()); df = df[ok]
        lag_d = (df['notif'] - df['onset']).dt.days
        bad = (lag_d < 0) | (lag_d > 365); L['dropped_lag_out_of_range'] = int(bad.sum())
        df = df[~bad].copy(); df['lag_d'] = lag_d[~bad].astype(int)
        df['onset_week'] = epiweek_start(df['onset'])
        df['lag_w'] = ((epiweek_start(df['notif']) - df['onset_week']).dt.days // 7).clip(0, MAX_LAG_W)
        tris.append(df.groupby(['mun', 'onset_week', 'lag_w', 'classi']).size().rename('n').reset_index())
        h = df.groupby(['mun', 'classi', 'lag_d']).size().rename('n').reset_index(); h['year'] = year; hists.append(h)
        log[year] = L; print(year, {k: v for k, v in L.items() if k != 'classi_fin'}, '| CLASSI_FIN', dict(list(L['classi_fin'].items())[:6]))
    pd.concat(tris).to_parquet(f'{OUT}/lag_triangle_by_classi.parquet', index=False, compression='zstd')
    pd.concat(hists).to_parquet(f'{OUT}/lag_hist_by_classi.parquet', index=False, compression='zstd')
    json.dump(log, open(f'{OUT}/export_log.json', 'w'), indent=1, default=str)
    z = shutil.make_archive(f'/content/rq2_export_{dis}', 'zip', OUT)
    print(dis, 'zip size (MB):', round(os.path.getsize(z) / 1e6, 2)); files.download(z)
