"""
Complete training pipeline for the logistic regression model predicting oyster sexual status 
based on the Dmrt1/Foxl2 expression ratio. Outputs 8 publication-quality PDF figures.
"""

import os
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, learning_curve
from sklearn.metrics import accuracy_score, confusion_matrix, roc_curve, auc
from matplotlib.patches import Patch

# ========== Global font settings for publication ==========
plt.rcParams['font.family'] = 'Arial'
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['pdf.fonttype'] = 42
# =========================================================

# ========== Fixed parameters and paths ==========
EPS = 1e-10
RANDOM_STATE = 42
N_SPLITS = 5
OUT_DIR = 'results_logratio'

# Ensure output directory exists
os.makedirs(OUT_DIR, exist_ok=True)

print("="*60)
print("Step 1: Load data and calculate features")
print("="*60)

# Ensure input.csv is in the same directory as this script
df = pd.read_csv('input.csv')
df['log_ratio'] = np.log10((df['Dmrt1_expression'] + EPS) / (df['Foxl2_expression'] + EPS))

X = df[['log_ratio']].values
y = df['sex'].map({'male': 0, 'female': 1}).values

print(f"Total samples: {len(df)} | Males: {sum(y==0)} | Females: {sum(y==1)}")

# ========== 2. 5-fold cross-validation ==========
print("\n" + "="*60)
print("Step 2: 5-fold cross-validation & threshold optimization")
print("="*60)

skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
cv_true = np.array([])
cv_probs = np.array([])
cv_fold_scores = []

for train_idx, val_idx in skf.split(X, y):
    X_train, X_val = X[train_idx], X[val_idx]
    y_train, y_val = y[train_idx], y[val_idx]

    model_fold = LogisticRegression(random_state=RANDOM_STATE)
    model_fold.fit(X_train, y_train)

    prob_val = model_fold.predict_proba(X_val)[:, 1]
    pred_val = model_fold.predict(X_val)

    cv_true = np.concatenate([cv_true, y_val])
    cv_probs = np.concatenate([cv_probs, prob_val])
    cv_fold_scores.append(accuracy_score(y_val, pred_val))

# Grid search for optimal thresholds
best_score = -1
best_low, best_high = 0.5, 0.5
best_uncertain_rate = 0.0
best_error_rate = 1.0

for low in np.arange(0.05, 0.50, 0.02):
    for high in np.arange(0.52, 0.95, 0.02):
        if low >= high: continue
        preds = np.where(cv_probs < low, 0, np.where(cv_probs > high, 1, -1))
        uncertain_mask = (preds == -1)
        uncertain_rate = uncertain_mask.mean()
        valid_mask = ~uncertain_mask
        if valid_mask.sum() == 0:
            error_rate = 1.0
        else:
            error_rate = 1 - accuracy_score(cv_true[valid_mask], preds[valid_mask])
        if error_rate < 0.05:
            score = 1 - uncertain_rate
            if score > best_score:
                best_score = score
                best_low, best_high = low, high
                best_uncertain_rate = uncertain_rate
                best_error_rate = error_rate

print(f"Optimal thresholds: Low={best_low:.2f}, High={best_high:.2f}")
print(f"Uncertain rate: {best_uncertain_rate*100:.1f}% | Certain-zone error rate: {best_error_rate*100:.1f}%")

# ========== 3. Train final model on entire dataset ==========
final_model = LogisticRegression(random_state=RANDOM_STATE)
final_model.fit(X, y)

with open(os.path.join(OUT_DIR, 'model.pkl'), 'wb') as f: pickle.dump(final_model, f)
with open(os.path.join(OUT_DIR, 'thresholds.pkl'), 'wb') as f: pickle.dump({'low_prob': best_low, 'high_prob': best_high}, f)

print("\nModel and thresholds saved to results_logratio/")

# ==================== 4. Generate 8 visualizations ====================
print("\n" + "="*60)
print("Step 3: Generate 8 analysis plots (PDF vector format)")
print("="*60)

w = final_model.coef_[0][0]
b = final_model.intercept_[0]

# ---------- Plot 1: ROC Curve ----------
fpr, tpr, _ = roc_curve(cv_true, cv_probs)
roc_auc = auc(fpr, tpr)
plt.figure(figsize=(6,5))
plt.plot(fpr, tpr, lw=2, label=f'ROC (AUC = {roc_auc:.3f})')
plt.plot([0,1],[0,1], 'k--', lw=1, label='Random')
plt.xlim([0,1]); plt.ylim([0,1])
plt.xlabel('False Positive Rate'); plt.ylabel('True Positive Rate')
plt.title(f'ROC Curve (CV, n={len(df)})')
plt.legend(loc='lower right')
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, 'roc_curve.pdf'))
plt.close()
print("  [OK] ROC curve saved")

# ---------- Plot 2: Sigmoid Curve ----------
x_grid = np.linspace(X.min()-0.5, X.max()+0.5, 200)
p_grid = 1 / (1 + np.exp(-(w*x_grid + b)))

plt.figure(figsize=(8,5))
jitter = 0.02
for sex, color, label in zip([0,1], ['blue','red'], ['Male','Female']):
    idx = (y == sex)
    plt.scatter(X[idx], y[idx] + np.random.uniform(-jitter, jitter, sum(idx)),
                c=color, alpha=0.3, s=30, label=label)
plt.plot(x_grid, p_grid, 'k-', lw=2, label='Logistic fit')
x_low = (np.log(best_low/(1-best_low)) - b) / w
x_high = (np.log(best_high/(1-best_high)) - b) / w
plt.axvspan(min(x_low, x_high), max(x_low, x_high), alpha=0.2, color='gray',
            label=f'Uncertain zone ({best_low:.2f}~{best_high:.2f})')
plt.xlabel('log10(Dmrt1/Foxl2)'); plt.ylabel('Probability of Female')
plt.title(f'Sigmoid Curve & Uncertainty Zone (n={len(df)})')
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, 'sigmoid_curve.pdf'))
plt.close()
print("  [OK] Sigmoid curve saved")

# ---------- Plot 3: CV Boxplot ----------
plt.figure(figsize=(6,5))
bp = plt.boxplot(cv_fold_scores, patch_artist=True,
                 boxprops=dict(facecolor='lightblue', color='blue'),
                 medianprops=dict(color='red', lw=2))
plt.ylim(0.5, 1.05)
plt.ylabel('Accuracy')
plt.title(f'5-Fold CV Accuracy (n={len(df)}, Mean={np.mean(cv_fold_scores):.3f}±{np.std(cv_fold_scores):.3f})')
plt.xticks([1], ['Accuracy'])
plt.grid(axis='y', linestyle='--', alpha=0.7)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, 'cv_stability.pdf'))
plt.close()
print("  [OK] CV stability boxplot saved")

# ---------- Plot 4: Training Probability Distribution ----------
train_probs = final_model.predict_proba(X)[:, 1]
plt.figure(figsize=(7.7,5))
plt.hist(train_probs[y==0], bins=15, alpha=0.5, color='blue', label='Male', density=True)
plt.hist(train_probs[y==1], bins=15, alpha=0.5, color='red', label='Female', density=True)
plt.axvspan(best_low, best_high, alpha=0.2, color='gray', label=f'Uncertain zone ({best_low:.2f}-{best_high:.2f})')
plt.axvline(best_low, color='gray', linestyle='--', alpha=0.5)
plt.axvline(best_high, color='gray', linestyle='--', alpha=0.5)
plt.xlabel('Probability of Female'); plt.ylabel('Density')
plt.title(f'Training Set Probability Distribution (n={len(df)})')
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, 'prob_distribution.pdf'))
plt.close()
print("  [OK] Probability distribution saved")

# ---------- Plot 5: Confusion Matrix ----------
cv_preds = np.where(cv_probs < best_low, 0, np.where(cv_probs > best_high, 1, -1))
valid_mask = (cv_preds != -1)
if valid_mask.sum() > 0:
    cm = confusion_matrix(cv_true[valid_mask], cv_preds[valid_mask])
    plt.figure(figsize=(5,4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Male', 'Female'], yticklabels=['Male', 'Female'])
    plt.xlabel('Predicted'); plt.ylabel('Actual')
    plt.title(f'Confusion Matrix (Certain zone, n={len(df)}) Error: {best_error_rate*100:.1f}%')
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, 'confusion_matrix.pdf'))
    plt.close()
    print("  [OK] Confusion matrix saved")

# ---------- Plot 6: Feature Distribution Density Plot ----------
plt.figure(figsize=(8,5))
sns.kdeplot(df[df['sex']=='male']['log_ratio'], fill=True, color='blue', label='Male', alpha=0.5)
sns.kdeplot(df[df['sex']=='female']['log_ratio'], fill=True, color='red', label='Female', alpha=0.5)
x_low = (np.log(best_low/(1-best_low)) - b) / w
x_high = (np.log(best_high/(1-best_high)) - b) / w
plt.axvspan(min(x_low, x_high), max(x_low, x_high), alpha=0.2, color='gray',
            label=f'Uncertain zone ({best_low:.2f}~{best_high:.2f})')
plt.xlabel('log10(Dmrt1/Foxl2)'); plt.ylabel('Density')
plt.title(f'Feature Distribution with Uncertainty Zone (n={len(df)})')
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, 'training_distribution.pdf'))
plt.close()
print("  [OK] Feature distribution density plot saved")

# ---------- Plot 7: Learning Curve ----------
print("  Generating learning curve...")
train_sizes, train_scores, test_scores = learning_curve(
    LogisticRegression(random_state=RANDOM_STATE),
    X, y,
    cv=5,
    train_sizes=np.linspace(0.5, 1.0, 6),
    scoring='accuracy',
    shuffle=True,
    random_state=RANDOM_STATE,
    n_jobs=1
)

train_mean = np.nanmean(train_scores, axis=1)
train_std = np.nanstd(train_scores, axis=1)
test_mean = np.nanmean(test_scores, axis=1)
test_std = np.nanstd(test_scores, axis=1)

if np.isnan(train_mean).all():
    train_mean = np.zeros_like(train_mean)
    train_std = np.zeros_like(train_std)
if np.isnan(test_mean).all():
    test_mean = np.zeros_like(test_mean)
    test_std = np.zeros_like(test_std)

plt.figure(figsize=(8,5))
plt.fill_between(train_sizes, train_mean - train_std, train_mean + train_std, alpha=0.1, color='blue')
plt.fill_between(train_sizes, test_mean - test_std, test_mean + test_std, alpha=0.1, color='orange')
plt.plot(train_sizes, train_mean, 'o-', color='blue', label='Training score')
plt.plot(train_sizes, test_mean, 'o-', color='orange', label='Cross-validation score')
plt.xlabel('Training examples')
plt.ylabel('Accuracy')
plt.title(f'Learning Curve (n={len(df)})')
plt.legend(loc='best')
plt.grid(True, linestyle='--', alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, 'learning_curve.pdf'))
plt.close()
print("  [OK] Learning curve saved")

# ---------- Plot 8: Raw Gene Expression Scatter ----------
plt.figure(figsize=(7,6))
colors = ['blue' if s == 'male' else 'red' for s in df['sex']]
plt.scatter(df['Dmrt1_expression'], df['Foxl2_expression'],
            c=colors, alpha=0.6, s=50, edgecolors='k')
plt.xlabel('Dmrt1 Relative Expression (2^-ddCt)') 
plt.ylabel('Foxl2 Relative Expression (2^-ddCt)')
plt.title(f'Raw Gene Expression Scatter (n={len(df)})')

legend_elements = [Patch(facecolor='blue', alpha=0.6, label='Male'),
                   Patch(facecolor='red', alpha=0.6, label='Female')]
plt.legend(handles=legend_elements)
plt.tight_layout()
plt.savefig(os.path.join(OUT_DIR, 'expression_scatter.pdf'))
plt.close()
print("  [OK] Raw expression scatter plot saved")

print("\n" + "="*60)
print(f"Done! Model based on {len(df)} samples + 8 analysis plots saved to {OUT_DIR}/")
print("="*60)