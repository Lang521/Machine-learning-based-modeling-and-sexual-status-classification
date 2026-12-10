"""
Independent visualization utility. 
This script re-plots the figures containing the uncertainty zone (Sigmoid curve, 
probability distribution, and feature density) using predefined threshold values, 
without the need to retrain the model. 

Note:
The thresholds (low = 0.17, high = 0.825) are empirically refined based on the 
probability distribution of the training set, following the initial grid search optimization. 
They are hardcoded here to ensure exact reproducibility of the final publication figures 
without retraining the model.
"""
import os
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# ========== Global font settings for publication ==========
plt.rcParams['font.family'] = 'Arial'
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['pdf.fonttype'] = 42
# =========================================================

# ========== Predefined parameters ==========
# Thresholds determined based on the training set probability distribution
PREDEFINED_LOW = 0.17      
PREDEFINED_HIGH = 0.825    
OUTPUT_DIR = 'results_logratio'

# ========== Load model and data ==========
print("Loading model and training data...")
with open(os.path.join(OUTPUT_DIR, 'model.pkl'), 'rb') as f:
    model = pickle.load(f)

df = pd.read_csv('input.csv')
EPS = 1e-10
df['log_ratio'] = np.log10((df['Dmrt1_expression'] + EPS) / (df['Foxl2_expression'] + EPS))
X = df[['log_ratio']].values
y = df['sex'].map({'male': 0, 'female': 1}).values

# Get model parameters
w = model.coef_[0][0]
b = model.intercept_[0]

# Convert probability thresholds to log-ratio values for plotting
def prob_to_logratio(p):
    return (np.log(p/(1-p)) - b) / w

x_low = prob_to_logratio(PREDEFINED_LOW)
x_high = prob_to_logratio(PREDEFINED_HIGH)
left, right = min(x_low, x_high), max(x_low, x_high)

print(f"Using predefined thresholds: {PREDEFINED_LOW} ~ {PREDEFINED_HIGH}")
print(f"Corresponding feature range: {left:.4f} ~ {right:.4f}")

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ========== Plot 1: Sigmoid Curve ==========
print("Plotting Sigmoid curve...")
x_grid = np.linspace(X.min()-0.5, X.max()+0.5, 200)
p_grid = 1 / (1 + np.exp(-(w*x_grid + b)))

plt.figure(figsize=(8,5))
jitter = 0.02
for sex, color, label in zip([0,1], ['blue','red'], ['Male','Female']):
    idx = (y == sex)
    plt.scatter(X[idx], y[idx] + np.random.uniform(-jitter, jitter, sum(idx)),
                c=color, alpha=0.3, s=30, label=label)
plt.plot(x_grid, p_grid, 'k-', lw=2, label='Logistic fit')
plt.axvspan(left, right, alpha=0.2, color='gray',
            label=f'Uncertain zone ({PREDEFINED_LOW:.2f}~{PREDEFINED_HIGH:.3f})')
plt.axvline(left, color='gray', linestyle='--', alpha=0.5)
plt.axvline(right, color='gray', linestyle='--', alpha=0.5)
plt.xlabel('log10(Dmrt1/Foxl2)'); plt.ylabel('Probability of Female')
plt.title(f'Sigmoid Curve & Uncertainty Zone')
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'sigmoid_curve.pdf'))
plt.close()
print("  [OK] sigmoid_curve.pdf updated")

# ========== Plot 2: Training Probability Distribution ==========
print("Plotting probability distribution...")
train_probs = model.predict_proba(X)[:, 1]
plt.figure(figsize=(7.7,5))
plt.hist(train_probs[y==0], bins=15, alpha=0.5, color='blue', label='Male', density=True)
plt.hist(train_probs[y==1], bins=15, alpha=0.5, color='red', label='Female', density=True)
plt.axvspan(PREDEFINED_LOW, PREDEFINED_HIGH, alpha=0.2, color='gray',
            label=f'Uncertain zone ({PREDEFINED_LOW:.2f}-{PREDEFINED_HIGH:.3f})')
plt.axvline(PREDEFINED_LOW, color='gray', linestyle='--', alpha=0.5)
plt.axvline(PREDEFINED_HIGH, color='gray', linestyle='--', alpha=0.5)
plt.xlabel('Probability of Female'); plt.ylabel('Density')
plt.title(f'Training Set Probability Distribution')
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'prob_distribution.pdf'))
plt.close()
print("  [OK] prob_distribution.pdf updated")

# ========== Plot 3: Feature Distribution ==========
print("Plotting feature distribution...")
plt.figure(figsize=(8,5))
sns.kdeplot(df[df['sex']=='male']['log_ratio'], fill=True, color='blue', label='Male', alpha=0.5)
sns.kdeplot(df[df['sex']=='female']['log_ratio'], fill=True, color='red', label='Female', alpha=0.5)
plt.axvspan(left, right, alpha=0.2, color='gray',
            label=f'Uncertain zone ({PREDEFINED_LOW:.2f}~{PREDEFINED_HIGH:.3f})')
plt.axvline(left, color='gray', linestyle='--', alpha=0.5)
plt.axvline(right, color='gray', linestyle='--', alpha=0.5)
plt.xlabel('log10(Dmrt1/Foxl2)'); plt.ylabel('Density')
plt.title(f'Feature Distribution with Uncertainty Zone')
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, 'training_distribution.pdf'))
plt.close()
print("  [OK] training_distribution.pdf updated")

print("\n[OK] All plots with predefined thresholds generated successfully!")
print(f"Output directory: {OUTPUT_DIR}")