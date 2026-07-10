# 🧠 Mental Health Prediction Using Sentiment Analysis and Machine Learning

<div align="center">

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3+-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Gradio](https://img.shields.io/badge/Gradio-4.0+-FF6B6B?style=for-the-badge&logo=gradio&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green?style=for-the-badge)
![Status](https://img.shields.io/badge/Status-Active-brightgreen?style=for-the-badge)

**B.Tech 6th Semester Major Project**

*Classifying mental health states from text using NLP, Sentiment Analysis, and Machine Learning*

</div>

---

## 📋 Table of Contents

- [Overview](#overview)
- [Objectives](#objectives)
- [Dataset](#dataset)
- [Workflow](#workflow)
- [Algorithms](#algorithms)
- [Results](#results)
- [Screenshots](#screenshots)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Future Work](#future-work)
- [Author](#author)
- [License](#license)

---

## 🔍 Overview

This project predicts a person's mental health status based on their text (social media posts, journal entries, etc.) using a combination of:

- **Sentiment Analysis** (TextBlob polarity scoring)
- **TF-IDF Feature Extraction** (n-gram based text vectorization)
- **Classical Machine Learning** (Logistic Regression, LinearSVC, Random Forest)

The system classifies text into **7 mental health categories** and raises a crisis alert for suicidal ideation.

> ⚠️ **Disclaimer**: This tool is for **educational and research purposes only**. It is not a substitute for professional mental health diagnosis or treatment.

---

## 🎯 Objectives

1. Build an NLP pipeline to extract features from mental health-related text
2. Apply TextBlob sentiment analysis as a complementary feature
3. Train and compare multiple ML classifiers
4. Select the best-performing model based on weighted F1-score
5. Deploy a user-friendly Gradio web interface
6. Generate crisis alerts for potentially suicidal text

---

## 📊 Dataset

| Property | Value |
|----------|-------|
| **File** | `data/Combined Data.csv` |
| **Total Samples** | ~52,000+ rows (after cleaning) |
| **Classes** | 7 mental health categories |
| **Source** | Combined from Reddit mental health subreddits |

### Class Distribution

| Class | Samples |
|-------|---------|
| Normal | ~16,000 |
| Depression | ~15,000 |
| Suicidal | ~10,600 |
| Anxiety | ~3,800 |
| Bipolar | ~2,800 |
| Stress | ~2,600 |
| Personality Disorder | ~1,100 |

---

## 🔄 Workflow

```
┌─────────────────────────────────────────────────────────────────┐
│                    MENTAL HEALTH PREDICTION PIPELINE             │
└─────────────────────────────────────────────────────────────────┘

    Raw Text Input
         │
         ▼
    ┌────────────────────┐
    │  Text Preprocessing │  ← Lowercase, Remove URLs/HTML/@mentions
    │  + Lemmatization    │  ← Stopword removal (preserve negations)
    └────────────────────┘
         │
         ├────────────────────────────┐
         ▼                            ▼
    ┌──────────────┐         ┌──────────────────┐
    │  TF-IDF      │         │  TextBlob         │
    │  Vectorizer  │         │  Sentiment Score  │
    │  (10K feats) │         │  [-1.0 to +1.0]   │
    └──────────────┘         └──────────────────┘
         │                            │
         └────────────┬───────────────┘
                      ▼
              ┌───────────────┐
              │ Combined      │
              │ Feature Matrix│ ← 10,001 dimensions
              │ (TF-IDF+Sent) │
              └───────────────┘
                      │
                      ▼
              ┌───────────────┐
              │  Best ML Model│ ← Selected by weighted F1-score
              │  (LinearSVC / │
              │   Logistic R) │
              └───────────────┘
                      │
                      ▼
              ┌───────────────────────────────┐
              │  PREDICTION OUTPUT            │
              │  • Predicted Class            │
              │  • Sentiment Score            │
              │  • Confidence Score           │
              │  • Emoji                      │
              │  • Crisis Alert (if Suicidal) │
              └───────────────────────────────┘
```

---

## 🤖 Algorithms

### Models Compared

| Model | Accuracy | Weighted F1 | Notes |
|-------|----------|-------------|-------|
| **LinearSVC** | ~75% | ~0.75 | ✅ Best overall |
| **Logistic Regression** | ~75% | ~0.75 | Strong baseline |
| **Random Forest** | ~71% | ~0.70 | Slower training |
| **Naive Bayes** | ~66% | ~0.65 | Fast but limited |
| **XGBoost** | ~74% | ~0.73 | Good alternative |
| **LSTM (Deep Learning)** | ~75% | – | Optional, slower |

### Final Model: LinearSVC (or Logistic Regression)

- `C=1.0`, `class_weight='balanced'`, `max_iter=2000`

### TF-IDF Configuration

```python
TfidfVectorizer(
    max_features=10000,
    ngram_range=(1, 2),     # Unigrams + Bigrams
    min_df=2,
    max_df=0.95,
    sublinear_tf=True
)
```

### Text Preprocessing Pipeline

1. Lowercase conversion
2. Remove URLs, HTML entities, @mentions, #hashtags
3. Remove all non-alphabetic characters
4. Collapse whitespace
5. Remove stopwords (preserving negation: *not, no, never, can't, don't*)
6. WordNet Lemmatization
7. Drop tokens < 2 characters

---

## 📈 Results

```
=== Best Model: LinearSVC ===

              precision  recall  f1-score  support
Anxiety          0.79    0.79    0.79      ~755
Bipolar          0.85    0.75    0.79      ~527
Depression       0.69    0.69    0.69     ~3016
Normal           0.86    0.94    0.90     ~3308
Pers. Disorder   0.83    0.51    0.63      ~237
Stress           0.64    0.48    0.55      ~536
Suicidal         0.64    0.63    0.64     ~2158

accuracy                          0.75    ~10537
weighted avg    0.75    0.75      0.75    ~10537
```

---

## 🖼️ Screenshots

### Class Distribution
![Class Distribution](screenshots/class_distribution.png)

### Model Comparison
![Model Comparison](screenshots/model_comparison.png)

### Confusion Matrix
![Confusion Matrix](screenshots/confusion_matrix.png)

### ROC Curves
![ROC Curves](screenshots/roc_curves.png)

### Sentiment by Class
![Sentiment by Class](screenshots/sentiment_by_class.png)

### Word Clouds
![Word Clouds](screenshots/wordclouds.png)

### Learning Curve
![Learning Curve](screenshots/learning_curve.png)

---

## 📁 Project Structure

```
Mental-Health-Prediction/
│
├── 📂 data/
│   └── Combined Data.csv            # Raw dataset
│
├── 📂 models/
│   ├── mental_health_model.pkl      # Trained best model
│   ├── tfidf_vectorizer.pkl         # Fitted TF-IDF vectorizer
│   └── label_encoder.pkl            # Label encoder
│
├── 📂 notebooks/
│   ├── Mental_Health_Prediction.ipynb           # Main improved notebook
│   └── Mental_Health_Prediction_Final (1).ipynb # Original notebook
│
├── 📂 screenshots/
│   ├── class_distribution.png
│   ├── model_comparison.png
│   ├── confusion_matrix.png
│   ├── roc_curves.png
│   ├── sentiment_by_class.png
│   ├── wordclouds.png
│   └── learning_curve.png
│
├── 📂 src/
│   ├── __init__.py                  # Package init
│   └── preprocessing.py             # Reusable NLP preprocessing utilities
│
├── app.py                           # Standalone Gradio web app
├── generate_screenshots.py          # Script to regenerate all charts
├── requirements.txt                 # Python dependencies
├── .gitignore                       # Git ignore rules
├── LICENSE                          # MIT License
└── README.md                        # This file
```

---

## 🚀 Installation

### Prerequisites

- Python 3.10+
- pip

### Steps

```bash
# 1. Clone the repository
git clone https://github.com/YOUR_USERNAME/Mental-Health-Prediction.git
cd Mental-Health-Prediction

# 2. Create a virtual environment (recommended)
python -m venv venv
source venv/bin/activate        # Linux/Mac
venv\Scripts\activate           # Windows

# 3. Install dependencies
pip install -r requirements.txt

# 4. Download NLTK data
python -c "import nltk; nltk.download('stopwords'); nltk.download('wordnet')"
```

---

## 💻 Usage

### Option 1: Run the Jupyter Notebook (Train + Evaluate + UI)

```bash
cd notebooks
jupyter notebook Mental_Health_Prediction.ipynb
```

Run all cells in order. The notebook will:
- Load and preprocess the dataset
- Train and compare all models
- Save the best model to `models/`
- Launch the Gradio interface

### Option 2: Run the Standalone App (requires trained models)

```bash
# First, ensure models are saved (run the notebook at least once)
python app.py
```

Opens the Gradio interface at `http://localhost:7860`

### Option 3: Run in Google Colab

1. Upload `Mental_Health_Prediction.ipynb` to Google Colab
2. Upload `Combined Data.csv` to the Colab session
3. Run all cells

---

## 🔮 Future Work

- [ ] **BERT / RoBERTa** – Replace TF-IDF with transformer embeddings for higher accuracy
- [ ] **Multi-label classification** – Allow overlapping conditions (e.g., Depression + Anxiety)
- [ ] **Real-time monitoring** – Integration with social media APIs
- [ ] **Explainability** – SHAP/LIME for model interpretation
- [ ] **Mobile app** – React Native frontend consuming a REST API
- [ ] **Dataset expansion** – Include clinical notes and multilingual data
- [ ] **Active learning** – Continuously improve model with new labeled data
- [ ] **Federated learning** – Privacy-preserving model training

---

## 👤 Author

**Fidah**
- 🎓 B.Tech 6th Semester
- 📧 GitHub: [YOUR_USERNAME](https://github.com/YOUR_USERNAME)

---

## 📜 License

This project is licensed under the **MIT License** – see [LICENSE](LICENSE) for details.

---

## 🙏 Acknowledgements

- [NLTK](https://www.nltk.org/) – Natural Language Toolkit
- [TextBlob](https://textblob.readthedocs.io/) – Sentiment analysis library
- [scikit-learn](https://scikit-learn.org/) – ML framework
- [Gradio](https://gradio.app/) – UI framework
- Reddit mental health communities for the dataset

---

<div align="center">

⭐ **If this project helped you, please give it a star!** ⭐

</div>
