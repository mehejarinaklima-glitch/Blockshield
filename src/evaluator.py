"""
BlockShield — evaluator.py
Paper Figure Generator + SHAP Explainability

Generates all 7 figures required for the IEEE Access paper:
  Fig 1  ROC curves (model comparison)
  Fig 2  Precision-Recall curves
  Fig 3  Confusion matrix (BlockShield Ensemble)
  Fig 4  SHAP summary plot (beeswarm)
  Fig 5  SHAP dependence — beaconing_score
  Fig 6  Ablation study bar chart
  Fig 7  Blockchain overhead analysis

All figures saved as 300 DPI PNG in outputs/plots/

Run: python src/evaluator.py
"""

import os
import sys
import json
import time
import warnings
warnings.filterwarnings('ignore')

# ── Path fix: allow "python src/evaluator.py" from project root ────────────
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import joblib

import matplotlib
matplotlib.use('Agg')          # non-interactive; MUST be before pyplot import
import matplotlib.pyplot as plt
import seaborn as sns
import shap

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (roc_curve, auc, precision_recall_curve,
                             confusion_matrix, average_precision_score)
from sklearn.model_selection import train_test_split
import xgboost as xgb

os.makedirs('outputs/plots', exist_ok=True)

# Paper figure style
plt.rcParams.update({
    'font.family':    'DejaVu Sans',
    'font.size':      11,
    'axes.titlesize': 13,
    'axes.labelsize': 12,
    'figure.dpi':     150,
    'savefig.dpi':    300,
    'savefig.bbox':   'tight',
})

_COLORS = ['#2196F3', '#4CAF50', '#F44336', '#FF9800']


# ─── Figure 1: ROC Curves ────────────────────────────────────────────────────

def plot_roc_curves(models: dict, X_test: pd.DataFrame, y_test: pd.Series):
    print('  📈  ROC curves...')
    fig, ax = plt.subplots(figsize=(8, 6))
    for (name, mdl), color in zip(models.items(), _COLORS):
        fpr, tpr, _ = roc_curve(y_test, mdl.predict_proba(X_test)[:, 1])
        roc_auc = auc(fpr, tpr)
        lw = 2.5 if 'BlockShield' in name else 1.5
        ls = '-'  if 'BlockShield' in name else '--'
        ax.plot(fpr, tpr, color=color, lw=lw, ls=ls,
                label=f'{name} (AUC={roc_auc:.4f})')
    ax.plot([0, 1], [0, 1], 'k--', lw=1, alpha=0.4)
    ax.set(xlabel='False Positive Rate', ylabel='True Positive Rate',
           title='ROC Curves — BlockShield vs. Baseline Models',
           xlim=[0, 1], ylim=[0, 1.02])
    ax.legend(loc='lower right', fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    p = 'outputs/plots/fig1_roc_curves.png'
    plt.savefig(p); plt.close()
    print(f'     ✅  {p}')


# ─── Figure 2: Precision-Recall Curves ───────────────────────────────────────

def plot_pr_curves(models: dict, X_test: pd.DataFrame, y_test: pd.Series):
    print('  📈  PR curves...')
    fig, ax = plt.subplots(figsize=(8, 6))
    for (name, mdl), color in zip(models.items(), _COLORS):
        prec, rec, _ = precision_recall_curve(y_test,
                                              mdl.predict_proba(X_test)[:, 1])
        ap = average_precision_score(y_test, mdl.predict_proba(X_test)[:, 1])
        lw = 2.5 if 'BlockShield' in name else 1.5
        ax.plot(rec, prec, color=color, lw=lw, label=f'{name} (AP={ap:.4f})')
    ax.set(xlabel='Recall', ylabel='Precision',
           title='Precision-Recall Curves — C2 Detection')
    ax.legend(loc='upper right', fontsize=10)
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    p = 'outputs/plots/fig2_pr_curves.png'
    plt.savefig(p); plt.close()
    print(f'     ✅  {p}')


# ─── Figure 3: Confusion Matrix ──────────────────────────────────────────────

def plot_confusion_matrix(model, X_test: pd.DataFrame, y_test: pd.Series):
    print('  📊  Confusion matrix...')
    y_pred = model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Benign', 'Malicious'],
                yticklabels=['Benign', 'Malicious'],
                ax=ax, linewidths=0.5)
    total = cm.sum()
    for i in range(2):
        for j in range(2):
            ax.text(j + 0.5, i + 0.72,
                    f'({cm[i, j]/total*100:.1f}%)',
                    ha='center', va='center', fontsize=9, color='gray')
    ax.set(xlabel='Predicted', ylabel='True',
           title='Confusion Matrix — BlockShield Ensemble')
    plt.tight_layout()
    p = 'outputs/plots/fig3_confusion_matrix.png'
    plt.savefig(p); plt.close()
    print(f'     ✅  {p}')


# ─── Figure 4: SHAP Summary ───────────────────────────────────────────────────

def plot_shap_summary(ensemble_model, X_test: pd.DataFrame,
                      feature_names: list):
    """
    BUG NOTE — StackingClassifier.estimators_ is a list of fitted estimator
    OBJECTS, not (name, estimator) tuples.
    Use named_estimators_['xgboost'] for correct access.
    """
    print('  🔍  SHAP summary (2-5 min)...')

    # Extract XGBoost base learner for TreeExplainer
    try:
        xgb_model = ensemble_model.named_estimators_['xgboost']
    except (AttributeError, KeyError):
        # Fallback: model itself is a tree model
        xgb_model = ensemble_model

    explainer = shap.TreeExplainer(xgb_model)

    # 500 rows is sufficient for a publication-quality SHAP plot
    n = min(500, len(X_test))
    X_shap = X_test.sample(n, random_state=42)
    shap_values = explainer.shap_values(X_shap)

    # Binary classification: shap_values may be list [class0, class1] or ndarray
    if isinstance(shap_values, list):
        sv = shap_values[1]       # class 1 = malicious
    else:
        sv = shap_values

    # ── FIX: do NOT create a fig/ax before shap.summary_plot. ─────────────
    # shap.summary_plot creates its own figure internally. Creating one first
    # produces an orphan blank figure that can overwrite the SHAP plot.
    shap.summary_plot(sv, X_shap, feature_names=feature_names,
                      show=False, max_display=20)
    plt.title('SHAP Feature Importance — BlockShield C2 Detection', pad=18)
    plt.tight_layout()
    p = 'outputs/plots/fig4_shap_summary.png'
    plt.savefig(p, bbox_inches='tight')
    plt.close('all')             # close ALL figures (shap may leave extras)
    print(f'     ✅  {p}')
    return sv, X_shap


# ─── Figure 5: SHAP Dependence ───────────────────────────────────────────────

def plot_shap_dependence(shap_vals: np.ndarray, X_shap: pd.DataFrame,
                         feature_names: list, feature: str = 'beaconing_score'):
    if feature not in feature_names:
        print(f'  ⚠  {feature} not in feature list — skipping dependence plot')
        return
    print(f'  🔍  SHAP dependence — {feature}...')
    idx = list(feature_names).index(feature)
    shap.dependence_plot(idx, shap_vals, X_shap,
                         feature_names=feature_names, show=False)
    plt.title(f'SHAP Dependence: {feature}', fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    p = f'outputs/plots/fig5_shap_dep_{feature}.png'
    plt.savefig(p); plt.close('all')
    print(f'     ✅  {p}')


# ─── Figure 6: Ablation Study ────────────────────────────────────────────────

def plot_ablation(results_path: str = 'outputs/results.json'):
    print('  📊  Ablation study chart...')
    if not os.path.exists(results_path):
        print('     ⚠  results.json not found — skipping'); return

    with open(results_path) as fh:
        data = json.load(fh)
    rows = data.get('ablation_study', [])
    if not rows:
        print('     ⚠  No ablation data'); return

    labels = [r['feature_group'] for r in rows]
    f1s    = [r['f1']    for r in rows]
    aucs   = [r['roc_auc'] for r in rows]
    x = np.arange(len(labels))
    w = 0.35

    fig, ax = plt.subplots(figsize=(11, 6))
    b1 = ax.bar(x - w/2, f1s,  w, label='F1 (%)',      color='#2196F3', alpha=0.85)
    b2 = ax.bar(x + w/2, aucs, w, label='ROC-AUC (%)', color='#4CAF50', alpha=0.85)
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, h + 0.25,
                f'{h:.1f}', ha='center', va='bottom', fontsize=9)
    ax.set(xlabel='Feature Group (cumulative)', ylabel='Score (%)',
           title='Ablation Study: Cumulative Feature Group Contribution',
           ylim=[max(min(f1s) - 6, 0), 103])
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=15, ha='right')
    ax.legend(); ax.grid(True, axis='y', alpha=0.3)
    plt.tight_layout()
    p = 'outputs/plots/fig6_ablation.png'
    plt.savefig(p); plt.close()
    print(f'     ✅  {p}')


# ─── Figure 7: Blockchain Overhead ───────────────────────────────────────────

def plot_blockchain_overhead():
    print('  ⏱   Blockchain overhead...')
    from src.blockchain import ThreatLedger

    tmp_path = 'outputs/ledger/_overhead_test.json'
    ledger = ThreatLedger(tmp_path)
    times = []
    for i in range(100):
        feat = {
            'beaconing_score':   float(np.random.random()),
            'is_cloud_port':     int(np.random.randint(0, 2)),
            'payload_asymmetry': float(np.random.random()),
            'dst_port':          443,
        }
        t0 = time.perf_counter()
        ledger.log_detection(feat, float(np.random.random()))
        times.append((time.perf_counter() - t0) * 1000)

    try:
        os.remove(tmp_path)
    except FileNotFoundError:
        pass

    mean_ms = float(np.mean(times))
    std_ms  = float(np.std(times))
    print(f'     Mean: {mean_ms:.3f} ms  ±{std_ms:.3f} ms  '
          f'(negligible for real-time deployment)')

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
    ax1.plot(times, color='#2196F3', lw=1, alpha=0.7)
    ax1.axhline(mean_ms, color='red', ls='--', lw=1.5,
                label=f'Mean={mean_ms:.3f} ms')
    ax1.fill_between(range(100), mean_ms - std_ms, mean_ms + std_ms,
                     alpha=0.2, color='red')
    ax1.set(xlabel='Detection event #', ylabel='Logging time (ms)',
            title='Blockchain Overhead per Detection Event')
    ax1.legend(); ax1.grid(True, alpha=0.3)

    ax2.hist(times, bins=20, color='#4CAF50', alpha=0.8, edgecolor='white')
    ax2.axvline(mean_ms, color='red', ls='--', lw=2,
                label=f'Mean={mean_ms:.3f} ms')
    ax2.set(xlabel='Logging time (ms)', ylabel='Frequency',
            title='Overhead Distribution')
    ax2.legend(); ax2.grid(True, alpha=0.3)

    plt.suptitle('Blockchain Audit Layer — Computational Overhead',
                 fontsize=13, fontweight='bold')
    plt.tight_layout()
    p = 'outputs/plots/fig7_blockchain_overhead.png'
    plt.savefig(p); plt.close()
    print(f'     ✅  {p}')
    return mean_ms, std_ms


# ─── Main ────────────────────────────────────────────────────────────────────

def generate_all_figures():
    print('=' * 55)
    print(' BlockShield — Paper Figure Generator')
    print('=' * 55)

    # Load model + data
    try:
        ensemble = joblib.load('outputs/models/blockshield_model.pkl')
    except FileNotFoundError:
        print('\n❌  Model not found. Run python src/model_trainer.py first.')
        return

    df = pd.read_csv('outputs/feature_matrix.csv', low_memory=False)
    feature_cols = [c for c in df.columns
    if c != 'label' and pd.api.types.is_numeric_dtype(df[c])]
    X = df[feature_cols]; y = df['label'].astype(int)

    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    # Comparison models (quick)
    print('\n  Training comparison models for figures...')
    X_train = X.iloc[:int(0.8 * len(X))]
    y_train = y.iloc[:int(0.8 * len(y))]

    rf  = RandomForestClassifier(n_estimators=100, n_jobs=-1, random_state=42)
    xgb_clf = xgb.XGBClassifier(n_estimators=100, tree_method='hist',
                                  device='cpu', verbosity=0, random_state=42)
    rf.fit(X_train, y_train)
    xgb_clf.fit(X_train, y_train)

    models = {
        'XGBoost':             xgb_clf,
        'Random Forest':       rf,
        'BlockShield Ensemble': ensemble,
    }

    print('\n🎨  Generating all 7 paper figures...')
    plot_roc_curves(models, X_test, y_test)
    plot_pr_curves(models, X_test, y_test)
    plot_confusion_matrix(ensemble, X_test, y_test)

    shap_vals, X_shap = plot_shap_summary(ensemble, X_test, feature_cols)
    plot_shap_dependence(shap_vals, X_shap, feature_cols, 'beaconing_score')
    if 'tls_behavioral_score' in feature_cols:
        plot_shap_dependence(shap_vals, X_shap, feature_cols, 'tls_behavioral_score')

    plot_ablation()
    plot_blockchain_overhead()

    print('\n✅  All figures saved in outputs/plots/')
    print('\n▶  Next: streamlit run src/dashboard.py')


if __name__ == '__main__':
    generate_all_figures()
