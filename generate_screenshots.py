"""
generate_screenshots.py
────────────────────────
Runs the full Mental Health Prediction pipeline and saves all
visualization charts to the screenshots/ directory.

Usage:
    python generate_screenshots.py

Requires: Combined Data.csv in data/ folder.
"""

import os
import re
import sys
import pickle
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')   # non-interactive backend for saving files
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

# NLP
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from textblob import TextBlob
from wordcloud import WordCloud

# ML
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split, learning_curve
from sklearn.preprocessing import LabelEncoder, label_binarize
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    f1_score, precision_score, recall_score, roc_curve, auc
)
from scipy.sparse import hstack, csr_matrix

# Optional XGBoost
try:
    from xgboost import XGBClassifier
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

# ── Setup ──────────────────────────────────────────────────────────────────────
SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
SHOT_DIR    = os.path.join(SCRIPT_DIR, 'screenshots')
MODEL_DIR   = os.path.join(SCRIPT_DIR, 'models')
DATA_PATH   = os.path.join(SCRIPT_DIR, 'data', 'Combined Data.csv')

os.makedirs(SHOT_DIR,  exist_ok=True)
os.makedirs(MODEL_DIR, exist_ok=True)

def save(name):
    path = os.path.join(SHOT_DIR, name)
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print("  [OK] Saved  screenshots/" + name)

# Unified color palette
PALETTE = ['#6C63FF','#FF6584','#43B89C','#FF9671','#845EC2','#FFC75F','#F9F871']

# ── NLTK ───────────────────────────────────────────────────────────────────────
print("\n[1/9] Downloading NLTK data...")
for r in ['stopwords','wordnet','omw-1.4','punkt']:
    nltk.download(r, quiet=True)
print("  [OK] NLTK ready")

# ── Load data ──────────────────────────────────────────────────────────────────
print("\n[2/9] Loading dataset...")
if not os.path.exists(DATA_PATH):
    sys.exit("ERROR: Dataset not found at " + DATA_PATH)

df = pd.read_csv(DATA_PATH)
df = df.rename(columns={'statement': 'text'})
if 'Unnamed: 0' in df.columns:
    df = df.drop(columns=['Unnamed: 0'])

print("  Loaded " + str(len(df)) + " rows  |  Columns: " + str(df.columns.tolist()))

# ── SCREENSHOT 1: Class Distribution ──────────────────────────────────────────
print("\n[3/9] Generating class distribution chart...")
counts = df['status'].value_counts()
fig, ax = plt.subplots(figsize=(12, 6))
bars = ax.bar(counts.index, counts.values, color=PALETTE[:len(counts)],
              edgecolor='white', linewidth=0.8)
ax.set_title('Mental Health Class Distribution', fontsize=17, fontweight='bold', pad=15)
ax.set_xlabel('Mental Health Status', fontsize=13)
ax.set_ylabel('Number of Samples', fontsize=13)
ax.tick_params(axis='x', rotation=30)
for bar, val in zip(bars, counts.values):
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 120,
            str(val), ha='center', va='bottom', fontsize=10, fontweight='bold')
plt.tight_layout()
save('class_distribution.png')

# ── Clean data ─────────────────────────────────────────────────────────────────
print("\n[4/9] Preprocessing text...")
df = df.dropna(subset=['text','status'])
df = df[df['text'].str.strip().str.len() > 0]
df = df.drop_duplicates(subset=['text'], keep='first').reset_index(drop=True)
print("  " + str(len(df)) + " rows after cleaning")

lemmatizer = WordNetLemmatizer()
STOP_WORDS  = set(stopwords.words('english')) - {
    'not','no','never','nothing','nobody','nowhere',
    'neither','nor',"n't","don't","won't","can't",'against','without'
}

def preprocess_text(text):
    text = str(text).lower()
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    text = re.sub(r'&[a-z]+;', ' ', text)
    text = re.sub(r'[@#]\w+', '', text)
    text = re.sub(r'[^a-z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return ' '.join(
        lemmatizer.lemmatize(w)
        for w in text.split()
        if w not in STOP_WORDS and len(w) >= 2
    )

df['clean_text'] = df['text'].apply(preprocess_text)
df = df[df['clean_text'].str.strip().str.len() > 0].reset_index(drop=True)
print("  " + str(len(df)) + " rows after preprocessing")

# ── Sentiment ──────────────────────────────────────────────────────────────────
print("  Computing sentiment scores (may take ~1 min)...")
df['sentiment'] = df['clean_text'].apply(lambda t: TextBlob(t).sentiment.polarity)

# ── SCREENSHOT 2: Sentiment by Class ──────────────────────────────────────────
print("\n  Generating sentiment chart...")
sent_by_cls = df.groupby('status')['sentiment'].mean().sort_values()
colors_s = ['#FF6B6B' if v < 0 else '#51CF66' for v in sent_by_cls.values]
fig, ax = plt.subplots(figsize=(12, 5))
bars = ax.bar(sent_by_cls.index, sent_by_cls.values, color=colors_s,
              edgecolor='white', linewidth=0.8)
ax.axhline(0, color='gray', linestyle='--', alpha=0.6)
ax.set_title('Average Sentiment Polarity by Mental Health Class',
             fontsize=15, fontweight='bold', pad=12)
ax.set_xlabel('Mental Health Status', fontsize=12)
ax.set_ylabel('Avg Sentiment Polarity', fontsize=12)
ax.tick_params(axis='x', rotation=30)
for bar, val in zip(bars, sent_by_cls.values):
    offset = 0.003 if val >= 0 else -0.008
    ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + offset,
            '{:.3f}'.format(val), ha='center', va='bottom', fontsize=9)
plt.tight_layout()
save('sentiment_by_class.png')

# ── SCREENSHOT 3: Word Clouds ──────────────────────────────────────────────────
print("\n  Generating word clouds...")
CLASS_NAMES_ALL = df['status'].unique().tolist()
WC_CMAPS        = ['Blues','Reds','Greens','Purples','Oranges','YlOrBr','PuBuGn']
fig, axes = plt.subplots(2, 4, figsize=(20, 10))
axes = axes.flatten()
for i, (cls, cmap) in enumerate(zip(CLASS_NAMES_ALL, WC_CMAPS)):
    corpus = ' '.join(df[df['status'] == cls]['clean_text'].values)
    wc = WordCloud(width=400, height=300, background_color='white',
                   colormap=cmap, max_words=80).generate(corpus)
    axes[i].imshow(wc, interpolation='bilinear')
    axes[i].set_title(cls, fontsize=13, fontweight='bold', pad=8)
    axes[i].axis('off')
axes[7].axis('off')
plt.suptitle('Word Clouds by Mental Health Class', fontsize=17, fontweight='bold', y=1.01)
plt.tight_layout()
save('wordclouds.png')

# ── Features ───────────────────────────────────────────────────────────────────
print("\n[5/9] Building features...")
tfidf = TfidfVectorizer(max_features=10000, ngram_range=(1,2),
                         min_df=2, max_df=0.95, sublinear_tf=True)
X_tfidf = tfidf.fit_transform(df['clean_text'])
sent_sp  = csr_matrix(df[['sentiment']].values)
X        = hstack([X_tfidf, sent_sp])

encoder  = LabelEncoder()
y        = encoder.fit_transform(df['status'])
CLASS_NAMES = encoder.classes_.tolist()
print("  Feature matrix: " + str(X.shape) + "  |  Classes: " + str(CLASS_NAMES))

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)
X_tr_tfidf, X_te_tfidf, _, _ = train_test_split(
    X_tfidf, y, test_size=0.2, random_state=42, stratify=y)

# ── Train models ───────────────────────────────────────────────────────────────
print("\n[6/9] Training models...")

results = {}

def train(name, model, Xtr, Xte):
    model.fit(Xtr, y_train)
    pred = model.predict(Xte)
    results[name] = {
        'model': model, 'predictions': pred,
        'accuracy': accuracy_score(y_test, pred),
        'f1': f1_score(y_test, pred, average='weighted')
    }
    print("  {:22s}  acc={:.4f}  f1={:.4f}".format(
        name, results[name]['accuracy'], results[name]['f1']))

train('Logistic Regression',
      LogisticRegression(C=5, solver='lbfgs', max_iter=1000,
                         class_weight='balanced', random_state=42),
      X_train, X_test)

train('LinearSVC',
      LinearSVC(C=1.0, class_weight='balanced', max_iter=2000, random_state=42),
      X_train, X_test)

train('Random Forest',
      RandomForestClassifier(n_estimators=100, class_weight='balanced',
                             random_state=42, n_jobs=-1),
      X_train, X_test)

train('Naive Bayes',
      MultinomialNB(alpha=0.1),
      X_tr_tfidf, X_te_tfidf)

if XGBOOST_AVAILABLE:
    train('XGBoost',
          XGBClassifier(n_estimators=100, learning_rate=0.1, max_depth=6,
                        random_state=42, eval_metric='mlogloss'),
          X_train, X_test)

# Best model
best_name  = max(results, key=lambda m: results[m]['f1'])
best_model = results[best_name]['model']
best_pred  = results[best_name]['predictions']
print("\n  [BEST] Best model: " + best_name + "  acc={:.4f}".format(results[best_name]['accuracy']))

# ── SCREENSHOT 4: Model Comparison ────────────────────────────────────────────
print("\n[7/9] Generating model comparison chart...")
names = list(results.keys())
accs  = [results[m]['accuracy'] for m in names]
f1s   = [results[m]['f1']       for m in names]
x     = np.arange(len(names))
w     = 0.35

fig, ax = plt.subplots(figsize=(12, 6))
b1 = ax.bar(x - w/2, accs, w, label='Accuracy',    color='#6C63FF', alpha=0.85)
b2 = ax.bar(x + w/2, f1s,  w, label='Weighted F1', color='#FF6584', alpha=0.85)
ax.set_xlabel('Model', fontsize=12)
ax.set_ylabel('Score', fontsize=12)
ax.set_title('Model Comparison - Accuracy vs Weighted F1',
             fontsize=15, fontweight='bold', pad=12)
ax.set_xticks(x); ax.set_xticklabels(names, rotation=20, ha='right')
ax.set_ylim(0, 1.08)
ax.axhline(0.75, color='gray', linestyle='--', alpha=0.5, label='75% baseline')
ax.legend(fontsize=11)
for bar in b1:
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.01,
            '{:.3f}'.format(bar.get_height()), ha='center', va='bottom', fontsize=9)
for bar in b2:
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.01,
            '{:.3f}'.format(bar.get_height()), ha='center', va='bottom', fontsize=9)
plt.tight_layout()
save('model_comparison.png')

# ── SCREENSHOT 5: Confusion Matrix ────────────────────────────────────────────
print("  Generating confusion matrix...")
cm = confusion_matrix(y_test, best_pred)
fig, ax = plt.subplots(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
            linewidths=0.5, linecolor='gray', ax=ax)
ax.set_title('Confusion Matrix - ' + best_name, fontsize=15, fontweight='bold', pad=12)
ax.set_xlabel('Predicted Label', fontsize=12)
ax.set_ylabel('True Label', fontsize=12)
ax.tick_params(axis='x', rotation=30)
ax.tick_params(axis='y', rotation=0)
plt.tight_layout()
save('confusion_matrix.png')

# ── SCREENSHOT 6: ROC Curves ───────────────────────────────────────────────────
print("  Generating ROC curves...")
if hasattr(best_model, 'predict_proba'):
    roc_model = best_model
    roc_title = 'ROC Curves (One-vs-Rest) - ' + best_name
    roc_X     = X_test
else:
    roc_model = results['Logistic Regression']['model']
    roc_title = 'ROC Curves (One-vs-Rest) - Logistic Regression'
    roc_X     = X_test

y_bin   = label_binarize(y_test, classes=list(range(len(CLASS_NAMES))))
y_score = roc_model.predict_proba(roc_X)
fig, ax = plt.subplots(figsize=(12, 8))
for i, (cls, color) in enumerate(zip(CLASS_NAMES, PALETTE)):
    fpr, tpr, _ = roc_curve(y_bin[:, i], y_score[:, i])
    roc_auc = auc(fpr, tpr)
    ax.plot(fpr, tpr, color=color, lw=2, label=cls + ' (AUC={:.3f})'.format(roc_auc))
ax.plot([0,1],[0,1],'k--',lw=1.5,alpha=0.6)
ax.set_xlabel('False Positive Rate', fontsize=12)
ax.set_ylabel('True Positive Rate',  fontsize=12)
ax.set_title(roc_title, fontsize=15, fontweight='bold', pad=12)
ax.legend(loc='lower right', fontsize=10)
plt.tight_layout()
save('roc_curves.png')

# ── SCREENSHOT 7: Learning Curve ──────────────────────────────────────────────
print("\n[8/9] Generating learning curve (this takes ~2 min)...")
lc_model = LinearSVC(C=1.0, class_weight='balanced', max_iter=2000, random_state=42)
train_sizes, train_scores, test_scores = learning_curve(
    lc_model, X, y, cv=3,
    train_sizes=np.linspace(0.1, 1.0, 7),
    scoring='accuracy', n_jobs=-1
)
tr_m, tr_s = train_scores.mean(1), train_scores.std(1)
te_m, te_s = test_scores.mean(1),  test_scores.std(1)

fig, ax = plt.subplots(figsize=(10, 6))
ax.plot(train_sizes, tr_m, 'o-', color='#6C63FF', lw=2, label='Training Accuracy')
ax.fill_between(train_sizes, tr_m-tr_s, tr_m+tr_s, alpha=0.1, color='#6C63FF')
ax.plot(train_sizes, te_m, 'o-', color='#FF6584', lw=2, label='Validation Accuracy')
ax.fill_between(train_sizes, te_m-te_s, te_m+te_s, alpha=0.1, color='#FF6584')
ax.set_xlabel('Training Set Size', fontsize=12)
ax.set_ylabel('Accuracy', fontsize=12)
ax.set_title('Learning Curve - LinearSVC', fontsize=15, fontweight='bold', pad=12)
ax.legend(fontsize=11)
ax.grid(True, alpha=0.3)
plt.tight_layout()
save('learning_curve.png')

# ── SCREENSHOT 8: Classification Report Heatmap ───────────────────────────────
print("  Generating classification report heatmap...")
precision = precision_score(y_test, best_pred, average=None, zero_division=0)
recall    = recall_score(   y_test, best_pred, average=None, zero_division=0)
f1        = f1_score(       y_test, best_pred, average=None, zero_division=0)

metrics_arr = np.array([precision, recall, f1]).T
metrics_df  = pd.DataFrame(metrics_arr, index=CLASS_NAMES,
                            columns=['Precision','Recall','F1-Score'])

fig, ax = plt.subplots(figsize=(9, 6))
sns.heatmap(metrics_df, annot=True, fmt='.3f', cmap='YlOrRd',
            linewidths=0.5, linecolor='gray',
            vmin=0.4, vmax=1.0, ax=ax,
            annot_kws={'size': 11, 'weight': 'bold'})
ax.set_title('Per-Class Metrics - ' + best_name,
             fontsize=15, fontweight='bold', pad=12)
ax.set_xlabel('Metric', fontsize=12)
ax.set_ylabel('Class', fontsize=12)
ax.tick_params(axis='y', rotation=0)
plt.tight_layout()
save('classification_report_heatmap.png')

# ── Save models ────────────────────────────────────────────────────────────────
print("\n[9/9] Saving models...")
with open(os.path.join(MODEL_DIR,'mental_health_model.pkl'),'wb') as f:
    pickle.dump(best_model, f)
with open(os.path.join(MODEL_DIR,'tfidf_vectorizer.pkl'),'wb') as f:
    pickle.dump(tfidf, f)
with open(os.path.join(MODEL_DIR,'label_encoder.pkl'),'wb') as f:
    pickle.dump(encoder, f)
print("  ✓  Models saved to models/")

# ── Summary ────────────────────────────────────────────────────────────────────
print("\n" + "="*55)
print("  ALL DONE!")
print("="*55)
print(f"  Best Model : {best_name}")
print(f"  Accuracy   : {results[best_name]['accuracy']*100:.2f}%")
print(f"  Weighted F1: {results[best_name]['f1']:.4f}")
print()

screenshots = [f for f in os.listdir(SHOT_DIR) if f.endswith('.png')]
print(f"  {len(screenshots)} screenshots saved to screenshots/:")
for s in sorted(screenshots):
    size = os.path.getsize(os.path.join(SHOT_DIR,s)) // 1024
    print(f"    • {s} ({size} KB)")
print()
