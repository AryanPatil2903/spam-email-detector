import os

class Config:
    # Flask
    HOST        = "0.0.0.0"
    PORT        = 5000
    DEBUG       = True
    SECRET_KEY  = os.getenv("SECRET_KEY", "spam-detector-secret")

    # Model
    MAX_SEQ_LEN  = 100       # Must match train.py
    MODEL_PATH   = "models/spam_model.h5"
    TOKENIZER_PATH = "models/tokenizer.pkl"

    # Training
    EMBEDDING_DIM = 32
    LSTM_UNITS    = 16
    DENSE_UNITS   = 32
    EPOCHS        = 20
    BATCH_SIZE    = 32
    TEST_SPLIT    = 0.2