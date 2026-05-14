"""
Load trained model and tokenizer from disk.
Called once at Flask app startup.
"""

import pickle
import tensorflow as tf
from config import Config


def load_model_and_tokenizer():
    """
    Returns: (model, tokenizer) tuple
    Raises FileNotFoundError if models/ not found —
    means train.py hasn't been run yet.
    """
    try:
        model = tf.keras.models.load_model(Config.MODEL_PATH)
        print(f"  ✅ Model loaded from {Config.MODEL_PATH}")
    except Exception as e:
        raise FileNotFoundError(
            f"Model not found at {Config.MODEL_PATH}.\n"
            "Run: python train.py first!\n"
            f"Original error: {e}"
        )

    try:
        with open(Config.TOKENIZER_PATH, "rb") as f:
            tokenizer = pickle.load(f)
        print(f"  ✅ Tokenizer loaded from {Config.TOKENIZER_PATH}")
    except Exception as e:
        raise FileNotFoundError(
            f"Tokenizer not found at {Config.TOKENIZER_PATH}.\n"
            "Run: python train.py first!\n"
            f"Original error: {e}"
        )

    return model, tokenizer