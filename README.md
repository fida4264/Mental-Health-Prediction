# Explainable Mental Health Discourse Triage (v2.0)

An end-to-end NLP and psycholinguistic research framework with an interactive web application for multi-class mental health discourse screening across 7 categories (`Normal`, `Depression`, `Suicidal`, `Anxiety`, `Bipolar`, `Stress`, `Personality Disorder`).

- **Live Web Application:** https://mental-health-prediction.onrender.com *(replace with your exact Render URL)*
- **Previous Baseline (v1.0):** [View v1.0 Branch](https://github.com/fida4264/Mental-Health-Prediction/tree/v1.0)

## Key Upgrades in v2.0
- **Leakage-Free Pipeline:** Deduplicated training corpus before stratified splitting and fitted vectorizers strictly on training folds.
- **Psycholinguistic & Affective Fusion:** Combines negation-preserving TF-IDF n-grams with sentiment polarity, subjectivity, first-person pronoun ratio, and negation density.
- **Imbalance-Aware & Explainable:** Cost-sensitive weighting, SHAP feature attribution, and a FastAPI + interactive triage UI with crisis helpline support.
