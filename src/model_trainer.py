"""
BlockShield — model_trainer.py
Ensemble Stacking Model + IEEE-Grade Evaluation

Architecture
────────────
  Layer 1 (base learners): XGBoost + Random Forest
  Layer 2 (meta-learner) : Logistic Regression

Outputs
───────
  outputs/models/blockshield_model.pkl   ← trained ensemble
  outputs/models/scaler.pkl              ← StandardScaler (from feature_engineer)
  outputs/results.json                   ← all numbers needed for paper tables

Run: python src/model_trainer.py
"""

import os
import sys
import json
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import joblib

from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (StratifiedKFold, cross_validate,
                                     train_test_split)
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score,
                             average_precision_score, confusion_matrix,
                             classification_report)
import xgboost as xgb

# ─── Feature groups (must match feature_engineer.py exactly) ─────────────────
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
    'interaction': [
        'beacon_cloud_interaction', 'asymmetry_encrypted',
        'c2_risk_score', 'idle_connection', 'flow_entropy',
        'syn_ratio', 'fin_ratio', 'rst_ratio', 'psh_ratio', 'ack_ratio',
    ],
}

# Flat ordered, deduplicated feature list
ALL_FEATURES = list(dict.fromkeys(
    f for grp in FEATURE_GROUPS.values() for f in grp
))


# ─── Model definitions (Mac M2 optimised) ────────────────────────────────────

def _make_xgboost():
    return xgb.XGBClassifier(
        n_estimators=300,
        max_depth=8,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        tree_method='hist',   # fastest on CPU / Apple Silicon
        device='cpu',         # stable on M2
        n_jobs=-1,
        random_state=42,
        eval_metric='logloss',
        verbosity=0,
    )


def _make_random_forest():
    return RandomForestClassifier(
        n_estimators=200,
        max_depth=15,
        min_samples_split=5,
        min_samples_leaf=2,
        max_features='sqrt',
        class_weight='balanced',
        n_jobs=-1,
        random_state=42,
    )


def _make_ensemble():
    """
    Two-layer stacking ensemble.
    Base learners: XGBoost + Random Forest.
    Meta-learner:  Logistic Regression.
    """
    return StackingClassifier(
        estimators=[
            ('xgboost',       _make_xgboost()),
            ('random_forest', _make_random_forest()),
        ],
        final_estimator=LogisticRegression(
            max_iter=1000, C=1.0, random_state=42, n_jobs=-1
        ),
        cv=3,          # internal CV during fit
        n_jobs=-1,
        passthrough=False,
    )


# ─── Evaluation helper ───────────────────────────────────────────────────────

def _evaluate(model, X_test, y_test, name='Model'):
    y_pred  = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    return {
        'model':            name,
        'accuracy':         float(accuracy_score(y_test, y_pred)),
        'precision':        float(precision_score(y_test, y_pred,  zero_division=0)),
        'recall':           float(recall_score(y_test, y_pred,     zero_division=0)),
        'f1':               float(f1_score(y_test, y_pred,         zero_division=0)),
        'roc_auc':          float(roc_auc_score(y_test, y_proba)),
        'pr_auc':           float(average_precision_score(y_test, y_proba)),
        'confusion_matrix': confusion_matrix(y_test, y_pred).tolist(),
    }


# ─── Ablation study ──────────────────────────────────────────────────────────

def run_ablation_study(X_train, X_test, y_train, y_test):
    """
    Add one feature group at a time and record performance.
    Proves in the paper that each group makes a measurable contribution.

    BUG NOTE: cumulative_features must be deduplicated before indexing into
    a DataFrame, otherwise sklearn raises 'duplicate feature names'.
    Fixed with dict.fromkeys() below.
    """
    print('\n' + '=' * 58)
    print('  ABLATION STUDY')
    print('=' * 58)

    results = []
    cumulative: list = []

    for group_name, group_feats in FEATURE_GROUPS.items():
        cumulative.extend(group_feats)
        # ── FIX: deduplicate while preserving order ────────────────────────
        unique_feats = list(dict.fromkeys(cumulative))
        available   = [f for f in unique_feats if f in X_train.columns]
        # ──────────────────────────────────────────────────────────────────

        # Use fast RF for ablation (not full stacking — saves time)
        rf = RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=42)
        rf.fit(X_train[available], y_train)
        m = _evaluate(rf, X_test[available], y_test, name=f'RF+{group_name}')

        row = {
            'feature_group': group_name,
            'n_features':    len(available),
            'accuracy':      round(m['accuracy']  * 100, 2),
            'f1':            round(m['f1']        * 100, 2),
            'roc_auc':       round(m['roc_auc']   * 100, 2),
            'pr_auc':        round(m['pr_auc']    * 100, 2),
        }
        results.append(row)
        print(f'\n  + {group_name:<20} '
              f'({len(available):>2} features)  '
              f'Acc={row["accuracy"]:5.2f}%  '
              f'F1={row["f1"]:5.2f}%  '
              f'AUC={row["roc_auc"]:5.2f}%')

    print('\n  Full table (paste into paper):')
    print(f'  {"Group":<22} {"N":>3}  {"Acc%":>7}  {"F1%":>7}  {"AUC%":>7}')
    print('  ' + '─' * 52)
    for r in results:
        print(f'  {r["feature_group"]:<22} {r["n_features"]:>3}'
              f'  {r["accuracy"]:>7}  {r["f1"]:>7}  {r["roc_auc"]:>7}')
    return results


# ─── Cross-validation ────────────────────────────────────────────────────────

def run_cross_validation(X_train, y_train, n_splits=5):
    """5-Fold Stratified CV on the full stacking ensemble."""
    print(f'\n🔄  {n_splits}-Fold Stratified Cross-Validation (IEEE rigor)...')

    # Subsample to ≤300 k for speed on M2
    if len(X_train) > 300_000:
        idx = np.random.default_rng(42).choice(len(X_train), 300_000, replace=False)
        Xcv = X_train.iloc[idx]
        ycv = y_train.iloc[idx]
        print('    Sub-sampled to 300 k rows for CV speed')
    else:
        Xcv, ycv = X_train, y_train

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    scores = cross_validate(
        _make_ensemble(), Xcv, ycv,
        cv=cv,
        scoring=['accuracy', 'precision', 'recall', 'f1', 'roc_auc'],
        n_jobs=-1,
    )

    print(f'\n  {"Metric":<12}  {"Mean":>9}  {"±Std":>9}')
    print('  ' + '─' * 35)
    out = {}
    for metric in ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']:
        vals = scores[f'test_{metric}']
        out[metric] = {'mean': float(vals.mean()), 'std': float(vals.std())}
        print(f'  {metric:<12}  {vals.mean()*100:>8.3f}%  ±{vals.std()*100:>7.3f}%')

    return out


# ─── Model comparison ────────────────────────────────────────────────────────

def run_model_comparison(X_train, X_test, y_train, y_test):
    """Train and compare all three models (Table IV in paper)."""
    print('\n' + '=' * 58)
    print('  MODEL COMPARISON')
    print('=' * 58)

    models = {
        'XGBoost':             _make_xgboost(),
        'Random Forest':       _make_random_forest(),
        'BlockShield Ensemble': _make_ensemble(),
    }
    metrics_list = []
    fitted = {}
    for name, mdl in models.items():
        print(f'\n  Training {name}...')
        mdl.fit(X_train, y_train)
        m = _evaluate(mdl, X_test, y_test, name=name)
        metrics_list.append(m)
        fitted[name] = mdl
        print(f'  Acc={m["accuracy"]*100:.3f}%  '
              f'F1={m["f1"]*100:.3f}%  '
              f'AUC={m["roc_auc"]*100:.3f}%')

    return fitted, metrics_list


# ─── Main ────────────────────────────────────────────────────────────────────

def train(input_path='outputs/feature_matrix.csv'):
    print('=' * 58)
    print(' BlockShield — Model Training Pipeline')
    print('=' * 58)

    # Load feature matrix
    print(f'\n📂  Loading {input_path}...')
    df = pd.read_csv(input_path, low_memory=False)

    available = [f for f in ALL_FEATURES if f in df.columns]
    missing   = [f for f in ALL_FEATURES if f not in df.columns]
    if missing:
        print(f'  ⚠  Features not in matrix (will be skipped): {missing}')

    X = df[available].copy()
    y = df['label'].astype(int).copy()
    print(f'   Shape: {X.shape}  |  Malicious: {(y==1).sum():,}  |  Benign: {(y==0).sum():,}')

    # 80 / 10 / 10 split
    X_tmp, X_test, y_tmp, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_tmp, y_tmp, test_size=0.5, stratify=y_tmp, random_state=42
    )
    print(f'   Train: {len(X_train):,}  |  Val: {len(X_val):,}  |  Test: {len(X_test):,}')

    # Ablation study
    ablation_results = run_ablation_study(X_train, X_test, y_train, y_test)

    # Full model comparison
    fitted_models, comparison = run_model_comparison(X_train, X_test, y_train, y_test)

    # Cross-validation on ensemble
    cv_results = run_cross_validation(X_train, y_train)

    # Final model = BlockShield Ensemble
    final_model = fitted_models['BlockShield Ensemble']

    # Save
    os.makedirs('outputs/models', exist_ok=True)
    joblib.dump(final_model, 'outputs/models/blockshield_model.pkl')
    print('\n  ✅  Model saved → outputs/models/blockshield_model.pkl')

    # Classification report
    print('\n📋  Final Classification Report (BlockShield Ensemble on test set):')
    print(classification_report(
        y_test, final_model.predict(X_test),
        target_names=['Benign', 'Malicious']
    ))

    # Save results JSON (all numbers for paper)
    results = {
        'ablation_study':    ablation_results,
        'model_comparison': [
            {k: v for k, v in m.items() if k != 'confusion_matrix'}
            for m in comparison
        ],
        'cross_validation': cv_results,
        'feature_list':     available,
    }
    os.makedirs('outputs', exist_ok=True)
    with open('outputs/results.json', 'w') as fh:
        json.dump(results, fh, indent=2)
    print('  ✅  Results saved → outputs/results.json')
    print('\n▶  Next: python src/blockchain.py')
    return final_model, available


if __name__ == '__main__':
    train()
