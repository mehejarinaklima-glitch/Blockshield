"""
BlockShield — feature_engineer.py  (v2)
Behavioural Feature Engineering — 53 features across 7 groups

Group breakdown
───────────────
1. baseline          (15)  Core flow statistics
2. iat_features      ( 8)  IAT / beaconing
3. tls_behavioral    ( 5)  TLS Behavioral Fingerprint (JA3-inspired)
4. cloud_features    ( 4)  Cloud platform / port context
5. payload_features  ( 5)  Payload asymmetry & efficiency
6. advanced_behavioral(6)  NEW: flow symmetry, session intensity,
                            packet entropy, protocol purity,
                            short-flow flag, IAT autocorrelation proxy
7. interaction       (10)  Cross-feature interaction terms

Novel note — advanced_behavioral group
────────────────────────────────────────
flow_symmetry_score: C2 polling is bidirectionally balanced
  (small cmd fwd + small ack bwd).  Data exfil is heavily forward-biased.
session_intensity: bytes / duration² — C2 keepalives have near-zero intensity
  over long-lived connections.
pkt_entropy_proxy: low CoV of packet sizes → uniform-size C2 messages,
  high CoV → variable human-driven traffic.
iat_autocorr_proxy: combines regularity with proximity of mean to max IAT —
  a proxy for first-order autocorrelation of the IAT sequence.

Run: python src/feature_engineer.py
"""

import os
import sys
import warnings
warnings.filterwarnings('ignore')

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE

# ─── Feature groups ──────────────────────────────────────────────────────────
FEATURE_GROUPS = {
    'baseline': [
        'duration', 'protocol', 'src_port', 'dst_port',
        'fwd_packets', 'bwd_packets', 'fwd_bytes', 'bwd_bytes',
        'pkt_len_mean', 'pkt_len_std',
        'fin_flag', 'syn_flag', 'rst_flag', 'psh_flag', 'ack_flag',
    ],
    'iat_features': [
        'flow_iat_mean', 'flow_iat_std', 'flow_iat_max',
        'fwd_iat_mean', 'bwd_iat_mean',
        'iat_variance_ratio', 'beaconing_score', 'iat_regularity',
    ],
    'tls_behavioral': [
        'tls_handshake_size_ratio', 'tls_window_ratio',
        'tls_header_ratio', 'tls_segment_ratio', 'tls_behavioral_score',
    ],
    'cloud_features': [
        'is_cloud_port', 'is_encrypted_port',
        'is_dns_port', 'is_irc_port',
    ],
    'payload_features': [
        'payload_asymmetry', 'fwd_bytes_per_pkt', 'bwd_bytes_per_pkt',
        'pkt_size_uniformity', 'bytes_per_second',
    ],
    'advanced_behavioral': [            # ← NEW GROUP
        'flow_symmetry_score',
        'session_intensity',
        'pkt_entropy_proxy',
        'protocol_purity',
        'short_flow_flag',
        'iat_autocorr_proxy',
    ],
    'interaction': [
        'beacon_cloud_interaction', 'asymmetry_encrypted',
        'c2_risk_score', 'idle_connection', 'flow_entropy',
        'syn_ratio', 'fin_ratio', 'rst_ratio', 'psh_ratio', 'ack_ratio',
    ],
}

# Flat deduplicated feature list (order preserved)
FINAL_FEATURES = list(dict.fromkeys(
    f for grp in FEATURE_GROUPS.values() for f in grp
))

_CLOUD_PORTS     = {80, 443, 8080, 8443, 587, 993}
_ENCRYPTED_PORTS = {443, 8443, 993}
_DNS_PORTS       = {53}
_IRC_PORTS       = {6667, 6697}
_EPS             = 1e-8


# ─── Individual feature functions ─────────────────────────────────────────────

def _add_cloud_features(df):
    dst = df['dst_port'].fillna(0).astype(int)
    df['is_cloud_port']     = dst.isin(_CLOUD_PORTS).astype(int)
    df['is_encrypted_port'] = dst.isin(_ENCRYPTED_PORTS).astype(int)
    df['is_dns_port']       = dst.isin(_DNS_PORTS).astype(int)
    df['is_irc_port']       = dst.isin(_IRC_PORTS).astype(int)
    return df


def _add_iat_features(df):
    df['iat_variance_ratio'] = df['flow_iat_std'] / (df['flow_iat_mean'] + _EPS)
    df['beaconing_score']    = 1.0 / (1.0 + df['iat_variance_ratio'])
    df['iat_regularity']     = df['flow_iat_mean'] / (df['flow_iat_max'] + _EPS)
    return df


def _add_tls_features(df):
    avg_seg  = df.get('avg_fwd_seg_size', pd.Series(0, index=df.index))
    init_win = df.get('init_win_fwd',     pd.Series(0, index=df.index))
    fwd_hdr  = df.get('fwd_header_len',   pd.Series(0, index=df.index))
    min_seg  = df.get('min_seg_fwd',      pd.Series(0, index=df.index))

    df['tls_handshake_size_ratio'] = avg_seg / (df['pkt_len_mean'] + _EPS)
    df['tls_window_ratio']         = init_win / 65535.0
    df['tls_header_ratio']         = fwd_hdr  / (df['pkt_len_mean'] + _EPS)
    df['tls_segment_ratio']        = min_seg  / (avg_seg + _EPS)
    df['tls_behavioral_score'] = (
        df['is_encrypted_port'].fillna(0) * 0.50 +
        df['tls_handshake_size_ratio'].clip(0, 1) * 0.30 +
        df['tls_window_ratio'].clip(0, 1) * 0.20
    )
    return df


def _add_payload_features(df):
    df['payload_asymmetry']   = df['fwd_bytes'] / (df['bwd_bytes']   + _EPS)
    df['fwd_bytes_per_pkt']   = df['fwd_bytes'] / (df['fwd_packets'] + _EPS)
    df['bwd_bytes_per_pkt']   = df['bwd_bytes'] / (df['bwd_packets'] + _EPS)
    df['pkt_size_uniformity'] = 1.0 / (1.0 + df['pkt_len_std'])
    df['bytes_per_second']    = df['total_bytes'] / (df['duration'] + _EPS)
    return df


def _add_advanced_behavioral(df):
    """
    Six novel behavioral features not present in prior C2 detection literature.

    flow_symmetry_score
        C2 polling sessions are bidirectionally balanced: the victim sends a
        small polling request (fwd) and receives a small command or 204/empty
        response (bwd).  Data exfiltration or normal web browsing is heavily
        skewed in one direction.  Score → 1 = perfectly symmetric.

    session_intensity
        Total bytes transferred per unit of duration-squared.  Idle C2
        connections (long-lived, few bytes) yield near-zero intensity.
        Burst downloads yield high intensity.

    pkt_entropy_proxy
        Coefficient of Variation of packet sizes.  C2 beacons typically use
        fixed-size TLS records → low CoV.  Human-driven browsing is highly
        variable → high CoV.

    protocol_purity
        Binary: 1 if TCP (cloud C2 is exclusively TCP/TLS).  UDP-heavy flows
        are less likely to be covert cloud C2.

    short_flow_flag
        Binary: 1 if the flow contains fewer than 5 packets in each direction
        AND fewer than 500 bytes total.  Captures C2 keepalive micro-flows.

    iat_autocorr_proxy
        Approximates first-order IAT autocorrelation: high when the mean IAT
        is close to the max IAT (few outliers → no burst/lull pattern) AND
        the beaconing score is high.  Combines two independent regularity
        signals multiplicatively.
    """
    # flow_symmetry_score ∈ [0, 1]
    tot_pkts = df['fwd_packets'] + df['bwd_packets'] + _EPS
    df['flow_symmetry_score'] = (
        1.0 - abs(df['fwd_packets'] - df['bwd_packets']) / tot_pkts
    )

    # session_intensity (bytes / s²) — very small for idle C2 sessions
    df['session_intensity'] = df['total_bytes'] / (df['duration'] ** 2 + _EPS)

    # pkt_entropy_proxy — coefficient of variation of packet sizes
    df['pkt_entropy_proxy'] = df['pkt_len_std'] / (df['pkt_len_mean'] + _EPS)

    # protocol_purity — is the flow exclusively TCP?
    df['protocol_purity'] = (df['protocol'] == 6).astype(int)

    # short_flow_flag — C2 keepalive micro-flow indicator
    df['short_flow_flag'] = (
        (df['fwd_packets'] < 5) &
        (df['bwd_packets'] < 5) &
        (df['total_bytes'] < 500)
    ).astype(int)

    # iat_autocorr_proxy — combined regularity score
    df['iat_autocorr_proxy'] = (
        df['flow_iat_mean'] / (df['flow_iat_max'] + _EPS) *
        df['beaconing_score']
    )
    return df


def _add_interaction_features(df):
    df['beacon_cloud_interaction'] = df['beaconing_score'] * df['is_cloud_port']
    df['asymmetry_encrypted']      = df['payload_asymmetry'] * df['is_encrypted_port']

    # Composite C2 risk score (now includes advanced_behavioral signals)
    df['c2_risk_score'] = (
        df['beaconing_score']            * 0.28 +
        df['is_cloud_port']              * 0.20 +
        df['payload_asymmetry'].clip(0,1)* 0.15 +
        df['is_encrypted_port']          * 0.10 +
        df['tls_behavioral_score']       * 0.10 +
        df['flow_symmetry_score']        * 0.08 +
        df['short_flow_flag']            * 0.05 +
        df['iat_autocorr_proxy'].clip(0,1)*0.04
    )

    df['idle_connection'] = (
        (df['duration'] > 60) & (df['total_bytes'] < 1000)
    ).astype(int)

    tot = df['fwd_packets'] + df['bwd_packets'] + _EPS
    p_f = df['fwd_packets'] / tot
    p_b = df['bwd_packets'] / tot
    df['flow_entropy'] = -(
        p_f * np.log2(p_f + _EPS) +
        p_b * np.log2(p_b + _EPS)
    )

    total_flags = (df['fin_flag'] + df['syn_flag'] + df['rst_flag'] +
                   df['psh_flag'] + df['ack_flag'] + _EPS)
    df['syn_ratio'] = df['syn_flag'] / total_flags
    df['fin_ratio'] = df['fin_flag'] / total_flags
    df['rst_ratio'] = df['rst_flag'] / total_flags
    df['psh_ratio'] = df['psh_flag'] / total_flags
    df['ack_ratio'] = df['ack_flag'] / total_flags
    return df


# ─── Main pipeline ────────────────────────────────────────────────────────────

def engineer_features(
    input_path:  str  = 'outputs/fused_dataset.csv',
    output_path: str  = 'outputs/feature_matrix.csv',
    apply_smote: bool = True,
):
    print('=' * 58)
    print(' BlockShield v2 — Feature Engineering (53 features)')
    print('=' * 58)

    print(f'\n📂  Loading {input_path}...')
    df = pd.read_csv(input_path, low_memory=False)
    print(f'    Shape: {df.shape}')

    # Preserve dataset_source for generalization experiments
    sources = df['dataset_source'].copy() if 'dataset_source' in df.columns else None

    # Feature engineering — order matters (tls needs is_encrypted_port)
    print('\n🔧  Engineering all 53 features...')
    df = _add_cloud_features(df)
    df = _add_iat_features(df)
    df = _add_tls_features(df)
    df = _add_payload_features(df)
    df = _add_advanced_behavioral(df)   # ← NEW
    df = _add_interaction_features(df)

    for col in FINAL_FEATURES:
        if col not in df.columns:
            df[col] = 0

    X = df[FINAL_FEATURES].copy()
    y = df['label'].astype(int).copy()

    X.replace([np.inf, -np.inf], 0, inplace=True)
    X.fillna(0, inplace=True)

    groups = {g: len(v) for g, v in FEATURE_GROUPS.items()}
    print(f'    Feature groups: {groups}')
    print(f'    Total features: {len(FINAL_FEATURES)}')
    print(f'    Benign: {(y==0).sum():,}  |  Malicious: {(y==1).sum():,}')

    # SMOTE
    if apply_smote:
        ratio = (y == 1).sum() / max((y == 0).sum(), 1)
        if ratio < 0.3:
            print(f'\n⚖   Applying SMOTE (imbalance ratio {ratio:.2f})...')
            if len(X) > 400_000:
                idx = X.sample(400_000, random_state=42).index
                X   = X.loc[idx].reset_index(drop=True)
                y   = y.loc[idx].reset_index(drop=True)
                if sources is not None:
                    sources = sources.loc[idx].reset_index(drop=True)
            smote = SMOTE(random_state=42, n_jobs=-1)
            X_arr, y_arr = smote.fit_resample(X, y)
            X = pd.DataFrame(X_arr, columns=FINAL_FEATURES)
            y = pd.Series(y_arr, name='label')
            print(f'    After SMOTE: {len(X):,} rows')
        else:
            print(f'\n    Balanced (ratio {ratio:.2f}) — SMOTE skipped')

    # Scale
    print('\n📏  Scaling (StandardScaler)...')
    scaler = StandardScaler()
    X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=FINAL_FEATURES)

    os.makedirs('outputs/models', exist_ok=True)
    joblib.dump(scaler, 'outputs/models/scaler.pkl')
    print('    ✅  Scaler → outputs/models/scaler.pkl')

    # Save with dataset_source if available (needed for generalization eval)
    out = X_scaled.copy()
    out['label'] = y.values
    if sources is not None and len(sources) == len(out):
        out['dataset_source'] = sources.values

    os.makedirs('outputs', exist_ok=True)
    out.to_csv(output_path, index=False)
    print(f'    ✅  Feature matrix → {output_path}  shape={out.shape}')
    print('\n▶  Next: python src/model_trainer_v2.py')
    return X_scaled, y


if __name__ == '__main__':
    engineer_features()
