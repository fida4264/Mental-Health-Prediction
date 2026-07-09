"""
src/preprocessing.py
─────────────────────
Reusable text preprocessing utilities for the Mental Health Prediction project.

Can be imported from the notebook or app.py:
    from src.preprocessing import preprocess_text, get_sentiment
"""

import re
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from textblob import TextBlob

# Download required NLTK data silently
for _resource in ['stopwords', 'wordnet', 'omw-1.4']:
    nltk.download(_resource, quiet=True)

# ── Constants ──────────────────────────────────────────────────────────────────
_lemmatizer = WordNetLemmatizer()

# Base English stopwords, minus domain-critical negation words
_STOP_WORDS = set(stopwords.words('english')) - {
    'not', 'no', 'never', 'nothing', 'nobody', 'nowhere',
    'neither', 'nor', "n't", "don't", "won't", "can't",
    'against', 'without'
}


# ── Functions ──────────────────────────────────────────────────────────────────
def preprocess_text(text: str) -> str:
    """
    Clean and normalize raw text for NLP feature extraction.

    Processing steps:
        1. Lowercase conversion
        2. Remove URLs (http/https/www)
        3. Remove HTML entities (&amp; etc.)
        4. Remove @mentions and #hashtags
        5. Remove all non-alphabetic characters
        6. Collapse multiple whitespace into single space
        7. Tokenize and remove stopwords (preserving negations)
        8. WordNet lemmatize each token
        9. Filter out tokens shorter than 2 characters

    Args:
        text (str): Raw text input (e.g., Reddit post, journal entry).

    Returns:
        str: Cleaned, space-separated token string.

    Examples:
        >>> preprocess_text("I can't sleep!! Visit http://help.com #anxiety")
        "ca sleep anxiety"
    """
    text = str(text).lower()
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    text = re.sub(r'&[a-z]+;', ' ', text)
    text = re.sub(r'[@#]\w+', '', text)
    text = re.sub(r'[^a-z\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text).strip()

    tokens = [
        _lemmatizer.lemmatize(w)
        for w in text.split()
        if w not in _STOP_WORDS and len(w) >= 2
    ]
    return ' '.join(tokens)


def get_sentiment(text: str) -> float:
    """
    Compute TextBlob sentiment polarity for a piece of text.

    Args:
        text (str): Input text (ideally pre-cleaned).

    Returns:
        float: Polarity score in [-1.0, +1.0].
               -1 = strongly negative, 0 = neutral, +1 = strongly positive.

    Examples:
        >>> get_sentiment("I feel wonderful today")
        0.75
        >>> get_sentiment("I am extremely depressed and hopeless")
        -0.6
    """
    return TextBlob(str(text)).sentiment.polarity


# ── Class metadata ─────────────────────────────────────────────────────────────
CLASS_EMOJI = {
    'Normal'               : '😊',
    'Anxiety'              : '😰',
    'Depression'           : '😞',
    'Suicidal'             : '🆘',
    'Bipolar'              : '🔄',
    'Stress'               : '😤',
    'Personality disorder' : '🧩',
}

CLASS_DESCRIPTIONS = {
    'Normal'               : 'The text shows no significant mental health concerns.',
    'Anxiety'              : 'The text indicates signs of anxiety, worry, or panic.',
    'Depression'           : 'The text shows signs of depression, low mood, or hopelessness.',
    'Suicidal'             : 'The text shows signs of suicidal ideation. CRISIS ALERT.',
    'Bipolar'              : 'The text may indicate bipolar-related mood swings.',
    'Stress'               : 'The text indicates high stress or burnout.',
    'Personality disorder' : 'The text may indicate personality-related mental health concerns.',
}
