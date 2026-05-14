"""
Run inference on a cleaned email string.
"""

import numpy as np
from tensorflow.keras.preprocessing.sequence import pad_sequences


def predict_email(model, tokenizer, cleaned_text: str, max_len: int):
    """
    Args:
        model        : loaded Keras model
        tokenizer    : fitted Keras Tokenizer
        cleaned_text : output from preprocessor.clean_text()
        max_len      : must match Config.MAX_SEQ_LEN (100)

    Returns:
        label      : "Spam" or "Ham"
        confidence : float 0.0 – 1.0
    """
    # Convert text → integer sequence → padded array
    sequence = tokenizer.texts_to_sequences([cleaned_text])
    padded   = pad_sequences(sequence, maxlen=max_len,
                             padding='post', truncating='post')

    # Model outputs a sigmoid score (0 = Ham, 1 = Spam)
    score = float(model.predict(padded, verbose=0)[0][0])

    label      = "Spam" if score >= 0.5 else "Ham"
    confidence = score if score >= 0.5 else 1.0 - score

    return label, confidence