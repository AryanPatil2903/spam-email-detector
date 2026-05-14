"""
Text preprocessing — same logic as train.py
so predictions are consistent.
"""

import string
import nltk
from nltk.corpus import stopwords

nltk.download('stopwords', quiet=True)

_stop_words   = set(stopwords.words('english'))
_punct_table  = str.maketrans('', '', string.punctuation)


def clean_text(text: str) -> str:
    """
    Clean raw email text:
    1. Remove 'Subject' header artifact
    2. Strip punctuation
    3. Lowercase + remove stopwords
    """
    text  = str(text).replace('Subject', '')
    text  = text.translate(_punct_table)
    words = [
        w.lower() for w in text.split()
        if w.lower() not in _stop_words
    ]
    return " ".join(words)