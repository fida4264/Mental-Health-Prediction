"""
app.py – Standalone Gradio application for Mental Health Prediction.

Loads pre-trained model from models/ directory and serves the Gradio UI.
Run with: python app.py

Pipeline:
    Raw Text → Preprocessing → TF-IDF + Sentiment → Best Model → Prediction
"""

import os
import re
import pickle
import warnings
warnings.filterwarnings('ignore')

import numpy as np
from scipy.sparse import hstack, csr_matrix
from textblob import TextBlob
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
# pyrefly: ignore [missing-import]
import gradio as gr

# ── NLTK downloads ─────────────────────────────────────────────────────────────
for resource in ['stopwords', 'wordnet', 'omw-1.4']:
    nltk.download(resource, quiet=True)

# ── Load saved models ──────────────────────────────────────────────────────────
MODEL_DIR = os.path.join(os.path.dirname(__file__), 'models')

def load_artifact(filename):
    """Load a pickle artifact from the models/ directory."""
    path = os.path.join(MODEL_DIR, filename)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Model file not found: {path}\n"
            "Please run the notebook first to train and save the models."
        )
    with open(path, 'rb') as f:
        return pickle.load(f)

print("Loading models...")
model   = load_artifact('mental_health_model.pkl')
tfidf   = load_artifact('tfidf_vectorizer.pkl')
encoder = load_artifact('label_encoder.pkl')
CLASS_NAMES = encoder.classes_.tolist()
print(f"Models loaded. Classes: {CLASS_NAMES}")

# ── Preprocessing ──────────────────────────────────────────────────────────────
lemmatizer = WordNetLemmatizer()
STOP_WORDS = set(stopwords.words('english'))
DOMAIN_KEEP = {
    'not', 'no', 'never', 'nothing', 'nobody', 'nowhere',
    'neither', 'nor', "n't", "don't", "won't", "can't",
    'against', 'without'
}
STOP_WORDS = STOP_WORDS - DOMAIN_KEEP


def preprocess_text(text: str) -> str:
    """
    Clean and normalize raw text for ML inference.

    Steps:
        1. Lowercase
        2. Remove URLs
        3. Remove HTML entities
        4. Remove @mentions and #hashtags
        5. Remove non-alphabetic characters
        6. Collapse whitespace
        7. Remove stopwords (preserve negation)
        8. Lemmatize

    Args:
        text: Raw input string.

    Returns:
        Cleaned, space-joined token string.
    """
    text = str(text).lower()
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    text = re.sub(r'&[a-z]+;', ' ', text)
    text = re.sub(r'[@#]\w+', '', text)
    text = re.sub(r'[^a-z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()

    words = [
        lemmatizer.lemmatize(w)
        for w in text.split()
        if w not in STOP_WORDS and len(w) >= 2
    ]
    return ' '.join(words)


def get_sentiment(text: str) -> float:
    """Compute TextBlob sentiment polarity [-1, 1]."""
    return TextBlob(str(text)).sentiment.polarity


def get_confidence(clf, X_input) -> float:
    """
    Estimate prediction confidence.
    Uses predict_proba if available, else softmax of decision_function.
    """
    if hasattr(clf, 'predict_proba'):
        return float(np.max(clf.predict_proba(X_input)[0]))
    elif hasattr(clf, 'decision_function'):
        scores = clf.decision_function(X_input)[0]
        exp_s = np.exp(scores - np.max(scores))
        return float(np.max(exp_s / exp_s.sum()))
    return 0.0


# ── Emoji & class metadata ─────────────────────────────────────────────────────
CLASS_EMOJI = {
    'Normal'               : '😊',
    'Anxiety'              : '😰',
    'Depression'           : '😞',
    'Suicidal'             : '🆘',
    'Bipolar'              : '🔄',
    'Stress'               : '😤',
    'Personality disorder' : '🧩',
}

CRISIS_MESSAGE = (
    "⚠️ CRISIS ALERT: This text shows signs of suicidal ideation.\n"
    "Please reach out immediately:\n"
    "📞 National Crisis Helpline: 9152987821\n"
    "💬 iCall: 9152987821 | Vandrevala Foundation: 1860-2662-345"
)


# ── Core prediction ────────────────────────────────────────────────────────────
def predict_mental_health(raw_text: str) -> dict:
    """
    Full inference pipeline.

    Args:
        raw_text: User-supplied text.

    Returns:
        dict with predicted_class, sentiment_score, confidence, emoji, warning.
    """
    if not str(raw_text).strip():
        return dict(predicted_class='Unknown', sentiment_score=0.0,
                    confidence=0.0, emoji='❓', warning='')

    clean         = preprocess_text(raw_text)
    sentiment_val = get_sentiment(clean)
    X_text        = tfidf.transform([clean])
    X_sent        = csr_matrix([[sentiment_val]])
    X_input       = hstack([X_text, X_sent])

    pred_encoded    = model.predict(X_input)[0]
    predicted_class = encoder.inverse_transform([pred_encoded])[0]
    confidence      = get_confidence(model, X_input)

    return dict(
        predicted_class = predicted_class,
        sentiment_score = round(sentiment_val, 4),
        confidence      = round(confidence * 100, 2),
        emoji           = CLASS_EMOJI.get(predicted_class, '🧠'),
        warning         = CRISIS_MESSAGE if predicted_class == 'Suicidal' else ''
    )


# ── Gradio wrapper ─────────────────────────────────────────────────────────────
def gradio_predict(text: str):
    """Format prediction output for Gradio components."""
    r = predict_mental_health(text)

    prediction = f"{r['emoji']}  {r['predicted_class']}"

    sv = r['sentiment_score']
    if sv > 0.1:
        sentiment_label = f"🟢 Positive ({sv:+.3f})"
    elif sv < -0.1:
        sentiment_label = f"🔴 Negative ({sv:+.3f})"
    else:
        sentiment_label = f"🟡 Neutral ({sv:+.3f})"

    conf_label = f"{r['confidence']}%"
    warning    = r['warning'] if r['warning'] else "✅ No crisis indicators detected."

    return prediction, sentiment_label, conf_label, warning


# ── Gradio UI ──────────────────────────────────────────────────────────────────
TITLE       = "🧠 Mental Health Prediction"
DESCRIPTION = """
### B.Tech 6th Semester Project
**Predict mental health status from text using Sentiment Analysis + Machine Learning**

Analyzes text across 7 categories:
`Normal` | `Anxiety` | `Depression` | `Suicidal` | `Bipolar` | `Stress` | `Personality Disorder`

> ⚠️ **Disclaimer**: For educational purposes only. Not a substitute for professional advice.
"""

EXAMPLES = [
    ["I feel great today, everything is going well in my life!"],
    ["I can't sleep at night, my heart races and I'm constantly worried."],
    ["I don't see any point in living anymore. I feel so alone and hopeless."],
    ["I feel completely empty. I've lost interest in everything I used to love."],
    ["Sometimes I feel on top of the world, then suddenly crash into deep sadness."],
    ["Work pressure is overwhelming. I'm exhausted and stressed all the time."],
]

CSS = """
#output-prediction { font-size:1.4em !important; font-weight:bold !important;
    text-align:center; border-radius:10px; background:linear-gradient(135deg,#667eea,#764ba2);
    color:white !important; padding:12px; }
"""

with gr.Blocks(theme=gr.themes.Soft(), css=CSS, title=TITLE) as demo:

    gr.Markdown(f"# {TITLE}")
    gr.Markdown(DESCRIPTION)
    gr.Markdown("---")

    with gr.Row():
        with gr.Column(scale=3):
            text_input = gr.Textbox(
                label="📝 Enter text to analyze",
                placeholder="Type or paste any text here...",
                lines=6
            )
            predict_btn = gr.Button("🔍 Analyze Mental Health", variant="primary", size="lg")
            gr.Examples(examples=EXAMPLES, inputs=[text_input], label="💡 Example Texts")

        with gr.Column(scale=2):
            gr.Markdown("### 📊 Analysis Results")
            prediction_out  = gr.Textbox(label="🎯 Predicted Status",  interactive=False, elem_id="output-prediction")
            sentiment_out   = gr.Textbox(label="💭 Sentiment Score",   interactive=False)
            confidence_out  = gr.Textbox(label="📈 Confidence Score",  interactive=False)
            warning_out     = gr.Textbox(label="🚨 Crisis Alert",      interactive=False, lines=4)

    gr.Markdown("---")

    with gr.Accordion("ℹ️ About This Model", open=False):
        gr.Markdown(f"""
        | Parameter | Value |
        |-----------|-------|
        | **Classes** | {', '.join(CLASS_NAMES)} |
        | **Features** | TF-IDF (10K n-grams) + TextBlob Sentiment |
        | **NLP Pipeline** | Regex → Lemmatization → Stopword removal |
        """)

    with gr.Accordion("📐 Pipeline Diagram", open=False):
        gr.Markdown("""
        ```
        Raw Text → Preprocessing → TF-IDF + Sentiment → ML Model → Prediction
        ```
        """)

    gr.Markdown("""
    ---
    <div style='text-align:center;color:gray;font-size:0.85em;'>
    🎓 B.Tech 6th Semester Project | Mental Health Prediction Using Sentiment Analysis & ML<br>
    Python · scikit-learn · TextBlob · Gradio
    </div>
    """)

    # Bind events
    for trigger in [predict_btn.click, text_input.submit]:
        trigger(
            fn=gradio_predict,
            inputs=[text_input],
            outputs=[prediction_out, sentiment_out, confidence_out, warning_out]
        )


if __name__ == '__main__':
    demo.launch(server_name='0.0.0.0', server_port=7860, share=False, debug=False)
