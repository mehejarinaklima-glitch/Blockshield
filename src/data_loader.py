"""
BlockShield — data_loader.py
Multi-Dataset Fusion Pipeline

Datasets supported:
  CIC-IDS-2017  →  data/cic_ids_2017/*.csv
  CTU-13        →  data/ctu13/*.binetflow  or  *.csv
  UNSW-NB15     →  data/unsw_nb15/*.csv
  IoT-23        →  data/iot23/*.csv  or  *.labeled  (optional)

Run: python src/data_loader.py
"""

import os
import sys
import glob

import numpy as np
import pandas as pd
from tqdm import tqdm

# ─── Unified output schema ────────────────────────────────────────────────────
# Every dataset is mapped to these columns.
# Missing columns are filled with 0.
UNIFIED_COLS = [
    # Flow basics
    'duration', 'protocol', 'src_port', 'dst_port',
    # Packet counts & byte volumes
    'fwd_packets', 'bwd_packets', 'fwd_bytes', 'bwd_bytes', 'total_bytes',
    # Timing (Inter-Arrival Time)
    'flow_iat_mean', 'flow_iat_std', 'flow_iat_max',
    'fwd_iat_mean', 'bwd_iat_mean',
    # Packet size
    'pkt_len_mean', 'pkt_len_std',
    # TCP flags
    'fin_flag', 'syn_flag', 'rst_flag', 'psh_flag', 'ack_flag',
    # TLS Behavioral Fingerprint (CIC-IDS-2017 only; 0 elsewhere)
    'init_win_fwd', 'init_win_bwd',
    'avg_fwd_seg_size', 'avg_bwd_seg_size',
    'fwd_header_len', 'bwd_header_len',
    'min_seg_fwd',
    # Metadata (not used as model features)
    'label', 'dataset_source',
]


def _normalise_and_fill(df, source_name):
    """
    Given a dataframe that has already been renamed to unified column names,
    add any missing columns as 0 and return only UNIFIED_COLS in order.
    """
    for col in UNIFIED_COLS:
        if col not in df.columns:
            df[col] = 0
    df['dataset_source'] = source_name
    # Ensure label is integer 0/1
    df['label'] = pd.to_numeric(df['label'], errors='coerce').fillna(0).astype(int)
    return df[UNIFIED_COLS].copy()


# ─── Dataset 1: CIC-IDS-2017 ─────────────────────────────────────────────────
_CIC_RENAME = {
    'flow duration':                'duration',
    'protocol':                     'protocol',
    'source port':                  'src_port',
    'destination port':             'dst_port',
    'total fwd packets':            'fwd_packets',
    'total backward packets':       'bwd_packets',
    'total length of fwd packets':  'fwd_bytes',
    'total length of bwd packets':  'bwd_bytes',
    'flow iat mean':                'flow_iat_mean',
    'flow iat std':                 'flow_iat_std',
    'flow iat max':                 'flow_iat_max',
    'fwd iat mean':                 'fwd_iat_mean',
    'bwd iat mean':                 'bwd_iat_mean',
    'packet length mean':           'pkt_len_mean',
    'packet length std':            'pkt_len_std',
    'fin flag count':               'fin_flag',
    'syn flag count':               'syn_flag',
    'rst flag count':               'rst_flag',
    'psh flag count':               'psh_flag',
    'ack flag count':               'ack_flag',
    'init_win_bytes_forward':       'init_win_fwd',
    'init_win_bytes_backward':      'init_win_bwd',
    'avg fwd segment size':         'avg_fwd_seg_size',
    'avg bwd segment size':         'avg_bwd_seg_size',
    'fwd header length':            'fwd_header_len',
    'bwd header length':            'bwd_header_len',
    'min_seg_size_forward':         'min_seg_fwd',
    'label':                        'label',
}


def load_cic_ids_2017(data_dir='data/cic_ids_2017', max_per_file=150_000):
    """Load CIC-IDS-2017 CSV files."""
    print('\n[1/4] Loading CIC-IDS-2017...')
    files = glob.glob(os.path.join(data_dir, '*.csv'))
    if not files:
        print(f'  ⚠  No CSV files found in {data_dir}')
        print('     → Kaggle: https://www.kaggle.com/datasets/cicdataset/cicids2017')
        return None

    frames = []
    for f in tqdm(files, desc='  CIC'):
        try:
            raw = pd.read_csv(f, nrows=max_per_file, low_memory=False,
                              encoding='utf-8', on_bad_lines='skip')
            # Normalise column names: strip whitespace, lowercase
            raw.columns = [c.strip().lower() for c in raw.columns]
            raw.rename(columns=_CIC_RENAME, inplace=True)
            # Binary label
            raw['label'] = raw['label'].apply(
                lambda x: 0 if str(x).strip().upper() in ('BENIGN', '0') else 1
            )
            # Compute total_bytes from fwd + bwd
            raw['total_bytes'] = (
                pd.to_numeric(raw.get('fwd_bytes', 0), errors='coerce').fillna(0) +
                pd.to_numeric(raw.get('bwd_bytes', 0), errors='coerce').fillna(0)
            )
            frames.append(_normalise_and_fill(raw, 'CIC-IDS-2017'))
        except Exception as e:
            print(f'  ⚠  Skipping {os.path.basename(f)}: {e}')

    if not frames:
        return None
    out = pd.concat(frames, ignore_index=True)
    print(f'  ✅ {len(out):,} flows loaded')
    return out


# ─── Dataset 2: CTU-13 ───────────────────────────────────────────────────────
_CTU_RENAME = {
    'dur':      'duration',
    'proto':    'protocol',
    'sport':    'src_port',
    'dport':    'dst_port',
    'totpkts':  'fwd_packets',
    'totbytes': 'total_bytes',
    'srcbytes': 'fwd_bytes',
    'label':    'label',
}


def load_ctu13(data_dir='data/ctu13', max_rows=200_000):
    """Load CTU-13 .binetflow files (comma-separated)."""
    print('\n[2/4] Loading CTU-13 (C2 specialist)...')
    files = (glob.glob(os.path.join(data_dir, '*.binetflow')) +
             glob.glob(os.path.join(data_dir, '*.csv')))
    if not files:
        print(f'  ⚠  No files found in {data_dir}')
        print('     → https://www.stratosphereips.org/datasets-ctu13')
        print('     → Download capture20110818.binetflow (Scenario 1)')
        return None

    frames = []
    for f in tqdm(files, desc='  CTU'):
        try:
            raw = pd.read_csv(f, nrows=max_rows, low_memory=False,
                              on_bad_lines='skip')
            raw.columns = [c.strip().lower() for c in raw.columns]
            raw.rename(columns=_CTU_RENAME, inplace=True)
            # CTU label contains 'Botnet' or 'CC' for malicious
            raw['label'] = raw['label'].apply(
                lambda x: 1 if any(k in str(x) for k in ('Botnet', 'CC', 'C&C')) else 0
            )
            # Derive bwd_bytes and bwd_packets
            raw['fwd_bytes'] = pd.to_numeric(raw.get('fwd_bytes', 0), errors='coerce').fillna(0)
            raw['total_bytes'] = pd.to_numeric(raw.get('total_bytes', 0), errors='coerce').fillna(0)
            raw['bwd_bytes'] = (raw['total_bytes'] - raw['fwd_bytes']).clip(lower=0)
            raw['bwd_packets'] = raw.get('fwd_packets', pd.Series(0, index=raw.index))
            frames.append(_normalise_and_fill(raw, 'CTU-13'))
        except Exception as e:
            print(f'  ⚠  Skipping {os.path.basename(f)}: {e}')

    if not frames:
        return None
    out = pd.concat(frames, ignore_index=True)
    print(f'  ✅ {len(out):,} flows loaded')
    return out


# ─── Dataset 3: UNSW-NB15 ────────────────────────────────────────────────────
_UNSW_RENAME = {
    'dur':    'duration',
    'proto':  'protocol',
    'sport':  'src_port',
    'dport':  'dst_port',
    'spkts':  'fwd_packets',
    'dpkts':  'bwd_packets',
    'sbytes': 'fwd_bytes',
    'dbytes': 'bwd_bytes',
    'smean':  'pkt_len_mean',
    'label':  'label',
}


def load_unsw_nb15(data_dir='data/unsw_nb15', max_rows=300_000):
    """Load UNSW-NB15 CSV files."""
    print('\n[3/4] Loading UNSW-NB15...')
    files = glob.glob(os.path.join(data_dir, '*.csv'))
    if not files:
        print(f'  ⚠  No CSV files found in {data_dir}')
        print('     → https://research.unsw.edu.au/projects/unsw-nb15-dataset')
        return None

    frames = []
    for f in tqdm(files, desc='  UNSW'):
        try:
            raw = pd.read_csv(f, nrows=max_rows, low_memory=False,
                              on_bad_lines='skip')
            raw.columns = [c.strip().lower() for c in raw.columns]
            raw.rename(columns=_UNSW_RENAME, inplace=True)
            raw['total_bytes'] = (
                pd.to_numeric(raw.get('fwd_bytes', 0), errors='coerce').fillna(0) +
                pd.to_numeric(raw.get('bwd_bytes', 0), errors='coerce').fillna(0)
            )
            frames.append(_normalise_and_fill(raw, 'UNSW-NB15'))
        except Exception as e:
            print(f'  ⚠  Skipping {os.path.basename(f)}: {e}')

    if not frames:
        return None
    out = pd.concat(frames, ignore_index=True)
    print(f'  ✅ {len(out):,} flows loaded')
    return out


# ─── Dataset 4: IoT-23 (optional) ────────────────────────────────────────────
def load_iot23(data_dir='data/iot23', max_rows=100_000):
    """Load IoT-23 labeled CSV/binetflow files (optional dataset)."""
    print('\n[4/4] Loading IoT-23 (optional)...')
    files = (glob.glob(os.path.join(data_dir, '*.csv')) +
             glob.glob(os.path.join(data_dir, '*.labeled')))
    if not files:
        print(f'  ⚠  No files in {data_dir} — skipping (optional)')
        return None

    frames = []
    for f in tqdm(files, desc='  IoT-23'):
        loaded = False
        for sep in [',', '\t', ' ']:       # try common separators
            try:
                raw = pd.read_csv(f, sep=sep, nrows=max_rows, low_memory=False,
                                  on_bad_lines='skip')
                if len(raw.columns) < 5:   # too few columns → wrong separator
                    continue
                raw.columns = [c.strip().lower() for c in raw.columns]
                raw['label'] = raw.get('label', pd.Series(0, index=raw.index)).apply(
                    lambda x: 1 if any(k in str(x)
                                      for k in ('Malicious', 'C&C', 'DDoS', 'Attack')) else 0
                )
                # Best-effort byte columns
                for col in ['fwd_bytes', 'bwd_bytes', 'total_bytes',
                            'fwd_packets', 'bwd_packets']:
                    if col not in raw.columns:
                        raw[col] = 0
                raw['total_bytes'] = raw['fwd_bytes'] + raw['bwd_bytes']
                frames.append(_normalise_and_fill(raw, 'IoT-23'))
                loaded = True
                break
            except Exception:
                continue
        if not loaded:
            print(f'  ⚠  Could not parse {os.path.basename(f)} — skipping')

    if not frames:
        return None
    out = pd.concat(frames, ignore_index=True)
    print(f'  ✅ {len(out):,} flows loaded')
    return out


# ─── Fusion + Cleaning ────────────────────────────────────────────────────────
def fuse_and_clean(dataframes):
    """
    Merge all loaded datasets, clean data quality issues,
    and return a unified DataFrame.
    """
    valid = [df for df in dataframes if df is not None]
    if not valid:
        raise RuntimeError(
            '\n❌ No datasets loaded. '
            'Please download at least CIC-IDS-2017 into data/cic_ids_2017/'
        )

    print(f'\n🔀  Fusing {len(valid)} dataset(s)...')
    fused = pd.concat(valid, ignore_index=True)
    print(f'    Raw rows: {len(fused):,}')

    # Replace inf with NaN then fill NaN with 0
    fused.replace([np.inf, -np.inf], np.nan, inplace=True)
    fused.fillna(0, inplace=True)

    # Drop physically impossible rows
    fused = fused[(fused['duration'] >= 0) & (fused['fwd_packets'] >= 0)].copy()

    # Clip extreme outliers at 99.9th percentile (per numeric column)
    num_cols = [c for c in fused.select_dtypes(include=np.number).columns
                if c != 'label']
    for col in num_cols:
        cap = fused[col].quantile(0.999)
        if cap > 0:
            fused[col] = fused[col].clip(upper=cap)

    # Encode protocol: string → integer
    proto_str_to_int = {'tcp': 6, 'udp': 17, 'icmp': 1}
    def _encode_proto(x):
        s = str(x).strip().lower()
        if s in proto_str_to_int:
            return proto_str_to_int[s]
        try:
            return int(float(s))
        except (ValueError, TypeError):
            return 0
    fused['protocol'] = fused['protocol'].apply(_encode_proto)

    # Re-derive total_bytes to ensure consistency
    fused['total_bytes'] = fused['fwd_bytes'] + fused['bwd_bytes']

    # Summary
    benign    = (fused['label'] == 0).sum()
    malicious = (fused['label'] == 1).sum()
    sources   = fused['dataset_source'].value_counts().to_dict()
    print(f'    Clean rows: {len(fused):,}')
    print(f'    Benign: {benign:,}  |  Malicious: {malicious:,}')
    print(f'    Sources: {sources}')
    return fused


# ─── Entry point ──────────────────────────────────────────────────────────────
if __name__ == '__main__':
    print('=' * 55)
    print(' BlockShield — Data Fusion Pipeline')
    print('=' * 55)

    results = [
        load_cic_ids_2017(),
        load_ctu13(),
        load_unsw_nb15(),
        load_iot23(),
    ]

    fused = fuse_and_clean(results)

    os.makedirs('outputs', exist_ok=True)
    out_path = 'outputs/fused_dataset.csv'
    fused.to_csv(out_path, index=False)

    print(f'\n✅  Saved → {out_path}')
    print(f'   Rows: {len(fused):,}  |  Columns: {fused.shape[1]}')
    print('\n▶  Next: python src/feature_engineer.py')
