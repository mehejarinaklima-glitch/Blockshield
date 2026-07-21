"""
BlockShield — model_trainer_v2.py
Expanded Model Suite + All Novel Evaluations

Models compared
───────────────
  XGBoost            base learner 1
  Random Forest      base learner 2
  LightGBM           base learner 3 (NEW)
  CatBoost           independent comparison (NEW)
  Neural Network     sklearn MLP — deep learning baseline (NEW)
  BlockShield v2     3-base stacking ensemble (XGB+RF+LGB → LR) (UPGRADED)

Novel evaluations
─────────────────
  5-fold stratified cross-validation
  Ablation study (7 cumulative feature groups)
  Confidence calibration (reliability diagram data)
  Full model comparison table (6 models)

Outputs
───────
  outputs/models/blockshield_model.pkl   ← BlockShield v2 ensemble
  outputs/models/xgboost.pkl
  outputs/models/random_forest.pkl
  outputs/models/lightgbm.pkl            (if available)
  outputs/models/catboost.pkl            (if available)
  outputs/models/neural_network_mlp.pkl
  outputs/models/scaler.pkl              ← from feature_engineer
  outputs/results.json                   ← all paper numbers

Run: python src/model_trainer_v2.py
"""

import os
import sys
import json
import warnings
warnings.filterwarnings('ignore')

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import joblib

from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import (StratifiedKFold, cross_validate,
                                     train_test_split)
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score,
                             average_precision_score, confusion_matrix,
                             classification_report, brier_score_loss)
from sklearn.calibration import calibration_curve
import xgboost as xgb

from src.feature_engineer import FEATURE_GROUPS

# ─── Feature list ─────────────────────────────────────────────────────────────
ALL_FEATURES = list(dict.fromkeys(
    f for grp in FEATURE_GROUPS.values() for f in grp
))


# ─── Model factories ──────────────────────────────────────────────────────────

def _make_xgboost():
    return xgb.XGBClassifier(
        n_estimators=300, max_depth=8, learning_rate=0.1,
        subsample=0.8, colsample_bytree=0.8,
        tree_method='hist', device='cpu',
        n_jobs=-1, random_state=42,
        eval_metric='logloss', verbosity=0,
    )


def _make_random_forest():
    return RandomForestClassifier(
        n_estimators=200, max_depth=15,
        min_samples_split=5, min_samples_leaf=2,
        max_features='sqrt', class_weight='balanced',
        n_jobs=-1, random_state=42,
    )


def _make_lightgbm():
    try:
        import lightgbm as lgb
        return lgb.LGBMClassifier(
            n_estimators=300, num_leaves=64, max_depth=8,
            learning_rate=0.1, subsample=0.8, colsample_bytree=0.8,
            class_weight='balanced', n_jobs=-1, random_state=42,
            verbosity=-1, force_col_wise=True,
        )
    except ImportError:
        print('  ⚠  LightGBM not installed — run: pip install lightgbm')
        print('  → Using XGBoost as substitute')
        return _make_xgboost()


def _make_catboost():
    try:
        from catboost import CatBoostClassifier
        return CatBoostClassifier(
            iterations=300, depth=8, learning_rate=0.1,
            auto_class_weights='Balanced',
            verbose=0, random_seed=42, thread_count=-1,
        )
    except ImportError:
        print('  ⚠  CatBoost not installed — run: pip install catboost')
        print('  → Using XGBoost as substitute')
        return _make_xgboost()


def _make_mlp():
    """
    3-layer neural network (sklearn MLP).
    Provides a deep-learning baseline without requiring PyTorch/TensorFlow,
    keeping the M2 Mac dependency-free from heavy frameworks.
    Architecture: 256 → 128 → 64 → 1 (sigmoid via LR output layer).
    """
    return MLPClassifier(
        hidden_layer_sizes=(256, 128, 64),
        activation='relu',
        solver='adam',
        alpha=1e-4,
        max_iter=200,
        random_state=42,
        early_stopping=True,
        validation_fraction=0.1,
        n_iter_no_change=15,
    )


def _make_ensemble_v2():
    """
    BlockShield v2 ensemble: 3 diverse base learners → Logistic Regression.
    Adding LightGBM as a third base learner increases diversity:
      XGBoost    — exact greedy tree construction
      RF         — bagging + random subspaces, OOB robustness
      LightGBM   — leaf-wise growth, faster, different inductive bias
    Three trees with different construction strategies reduce correlated errors.
    """
    return StackingClassifier(
        estimators=[
            ('xgboost',      _make_xgboost()),
            ('random_forest', _make_random_forest()),
            ('lightgbm',     _make_lightgbm()),
        ],
        final_estimator=LogisticRegression(
            max_iter=1000, C=1.0, random_state=42, n_jobs=-1
        ),
        cv=3, n_jobs=-1, passthrough=False,
    )


# ─── Evaluation ───────────────────────────────────────────────────────────────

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
        'pr_auc':           float(average_precision_score(y_test,  y_proba)),
        'brier_score':      float(brier_score_loss(y_test, y_proba)),
        'confusion_matrix': confusion_matrix(y_test, y_pred).tolist(),
    }


# ─── Confidence calibration ───────────────────────────────────────────────────

def compute_calibration(model, X_test, y_test, n_bins=10):
    """
    Returns reliability diagram data (fraction_of_positives, mean_predicted).
    Well-calibrated model: predicted probability ≈ true fraction of positives.
    Brier score < 0.05 = excellent calibration.
    """
    y_proba = model.predict_proba(X_test)[:, 1]
    frac_pos, mean_pred = calibration_curve(y_test, y_proba, n_bins=n_bins,
                                            strategy='uniform')
    brier = brier_score_loss(y_test, y_proba)
    return {
        'fraction_of_positives': frac_pos.tolist(),
        'mean_predicted_value':  mean_pred.tolist(),
        'brier_score':           float(brier),
    }


# ─── Ablation study ───────────────────────────────────────────────────────────

def run_ablation_study(X_train, X_test, y_train, y_test):
    print('\n' + '=' * 58)
    print('  ABLATION STUDY (7 cumulative feature groups)')
    print('=' * 58)

    results = []
    cumulative: list = []

    for group_name, group_feats in FEATURE_GROUPS.items():
        cumulative.extend(group_feats)
        # CRITICAL: deduplicate before indexing — avoids ValueError
        unique_feats = list(dict.fromkeys(cumulative))
        available    = [f for f in unique_feats if f in X_train.columns]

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
        print(f'\n  + {group_name:<22} ({len(available):>2} feats)  '
              f'Acc={row["accuracy"]:5.2f}%  '
              f'F1={row["f1"]:5.2f}%  '
              f'AUC={row["roc_auc"]:5.2f}%')

    print('\n  Full ablation table (paste into paper):')
    print(f'  {"Group":<22} {"N":>3}  {"Acc%":>7}  {"F1%":>7}  {"AUC%":>7}')
    print('  ' + '─' * 52)
    for r in results:
        print(f'  {r["feature_group"]:<22} {r["n_features"]:>3}'
              f'  {r["accuracy"]:>7}  {r["f1"]:>7}  {r["roc_auc"]:>7}')
    return results


# ─── Cross-validation ─────────────────────────────────────────────────────────

def run_cross_validation(X_train, y_train, n_splits=5):
    print(f'\n🔄  {n_splits}-Fold Stratified Cross-Validation (IEEE standard)...')

    if len(X_train) > 300_000:
        idx = np.random.default_rng(42).choice(len(X_train), 300_000, replace=False)
        Xcv, ycv = X_train.iloc[idx], y_train.iloc[idx]
        print('    Sub-sampled 300 k rows for CV speed')
    else:
        Xcv, ycv = X_train, y_train

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    scores = cross_validate(
        _make_ensemble_v2(), Xcv, ycv,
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


# ─── Model comparison ─────────────────────────────────────────────────────────

def run_model_comparison(X_train, X_test, y_train, y_test):
    print('\n' + '=' * 58)
    print('  FULL MODEL COMPARISON (6 models)')
    print('=' * 58)

    model_defs = {
        'XGBoost':              _make_xgboost(),
        'Random Forest':        _make_random_forest(),
        'LightGBM':             _make_lightgbm(),
        'CatBoost':             _make_catboost(),
        'Neural Network (MLP)': _make_mlp(),
        'BlockShield v2':       _make_ensemble_v2(),
    }

    fitted   = {}
    metrics  = []
    calib    = {}

    for name, mdl in model_defs.items():
        print(f'\n  Training {name}...')
        mdl.fit(X_train, y_train)
        m = _evaluate(mdl, X_test, y_test, name=name)
        c = compute_calibration(mdl, X_test, y_test)
        fitted[name]  = mdl
        metrics.append(m)
        calib[name]   = c
        print(f'  Acc={m["accuracy"]*100:.3f}%  '
              f'F1={m["f1"]*100:.3f}%  '
              f'AUC={m["roc_auc"]*100:.3f}%  '
              f'Brier={m["brier_score"]:.4f}')

    return fitted, metrics, calib


# ─── Main ─────────────────────────────────────────────────────────────────────

def train(input_path='outputs/feature_matrix.csv'):
    print('=' * 58)
    print(' BlockShield v2 — Model Training Pipeline')
    print('=' * 58)

    print(f'\n📂  Loading {input_path}...')
    df = pd.read_csv(input_path, low_memory=False)

    # Separate dataset_source before using as features
    source_col = None
    if 'dataset_source' in df.columns:
        source_col = df['dataset_source'].copy()
        df = df.drop(columns=['dataset_source'])

    available = [f for f in ALL_FEATURES if f in df.columns]
    missing   = [f for f in ALL_FEATURES if f not in df.columns]
    if missing:
        print(f'  ⚠  Missing features (will default to 0): {missing}')

    X = df[available].copy()
    y = df['label'].astype(int).copy()
    print(f'   Features: {len(available)}  |  '
          f'Malicious: {(y==1).sum():,}  |  Benign: {(y==0).sum():,}')

    # 80 / 10 / 10 stratified split
    X_tmp, X_test, y_tmp, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_tmp, y_tmp, test_size=0.5, stratify=y_tmp, random_state=42
    )
    print(f'   Train: {len(X_train):,}  |  Val: {len(X_val):,}  |  Test: {len(X_test):,}')

    # 1. Ablation
    ablation = run_ablation_study(X_train, X_test, y_train, y_test)

    # 2. Model comparison
    fitted, comparison, calib = run_model_comparison(X_train, X_test, y_train, y_test)

    # 3. Cross-validation on ensemble
    cv_results = run_cross_validation(X_train, y_train)

    # 4. Save all models
    os.makedirs('outputs/models', exist_ok=True)
    for name, mdl in fitted.items():
        safe = name.lower().replace(' ', '_').replace('(', '').replace(')', '')
        joblib.dump(mdl, f'outputs/models/{safe}.pkl')

    # Primary model alias expected by dashboard + evaluator
    joblib.dump(fitted['BlockShield v2'], 'outputs/models/blockshield_model.pkl')
    print('\n  ✅  All models saved → outputs/models/')

    # 5. Classification report
    print('\n📋  Final report — BlockShield v2 on test set:')
    best = fitted['BlockShield v2']
    print(classification_report(y_test, best.predict(X_test),
                                target_names=['Benign', 'Malicious']))

    # 6. Save results.json
    results = {
        'ablation_study':    ablation,
        'model_comparison':  [
            {k: v for k, v in m.items() if k != 'confusion_matrix'}
            for m in comparison
        ],
        'cross_validation':  cv_results,
        'calibration':       calib,
        'feature_list':      available,
        'n_features':        len(available),
    }
    os.makedirs('outputs', exist_ok=True)
    with open('outputs/results.json', 'w') as fh:
        json.dump(results, fh, indent=2)
    print('  ✅  Results → outputs/results.json')
    print('\n▶  Next: python src/blockchain.py')
    return best, available


if __name__ == '__main__':
    train()
