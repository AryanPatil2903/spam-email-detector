"""
STEP 4: Run this file to train and save the model.
Command: python train.py
"""

import os
import pickle
import numpy as np
import pandas as pd
import string
import nltk
import tensorflow as tf
from nltk.corpus import stopwords
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from keras.callbacks import EarlyStopping, ReduceLROnPlateau
from config import Config

nltk.download('stopwords')
os.makedirs("models", exist_ok=True)

# ── 1. Load Data ──────────────────────────────────────────
print("[1/6] Loading dataset...")
data = pd.read_csv("data/Emails.csv")
print(f"  Shape: {data.shape}")

# ── 2. Balance Dataset ────────────────────────────────────
print("[2/6] Balancing dataset...")
ham  = data[data['label'] == 'ham']
spam = data[data['label'] == 'spam']
ham_balanced = ham.sample(n=len(spam), random_state=42)
data = pd.concat([ham_balanced, spam]).reset_index(drop=True)
print(f"  Balanced shape: {data.shape}")

# ── 3. Clean Text ─────────────────────────────────────────
print("[3/6] Cleaning text...")

stop_words = set(stopwords.words('english'))
punct_table = str.maketrans('', '', string.punctuation)

def clean_text(text):
    text = str(text).replace('Subject', '')          # remove email header
    text = text.translate(punct_table)               # remove punctuation
    words = [
        w.lower() for w in text.split()
        if w.lower() not in stop_words               # remove stopwords
    ]
    return " ".join(words)

data['text'] = data['text'].apply(clean_text)

# ── 4. Tokenize + Pad ─────────────────────────────────────
print("[4/6] Tokenizing and padding...")
train_X, test_X, train_Y, test_Y = train_test_split(
    data['text'], data['label'],
    test_size=Config.TEST_SPLIT, random_state=42
)

tokenizer = Tokenizer()
tokenizer.fit_on_texts(train_X)

train_seq = pad_sequences(tokenizer.texts_to_sequences(train_X),
                          maxlen=Config.MAX_SEQ_LEN, padding='post', truncating='post')
test_seq  = pad_sequences(tokenizer.texts_to_sequences(test_X),
                          maxlen=Config.MAX_SEQ_LEN, padding='post', truncating='post')

train_Y = (train_Y == 'spam').astype(int)
test_Y  = (test_Y  == 'spam').astype(int)

vocab_size = len(tokenizer.word_index) + 1
print(f"  Vocab size: {vocab_size}")

# ── 5. Build + Train Model ────────────────────────────────
print("[5/6] Building and training model...")

model = tf.keras.models.Sequential([
    tf.keras.layers.Embedding(input_dim=vocab_size,
                              output_dim=Config.EMBEDDING_DIM,
                              input_length=Config.MAX_SEQ_LEN),
    tf.keras.layers.LSTM(Config.LSTM_UNITS),
    tf.keras.layers.Dense(Config.DENSE_UNITS, activation='relu'),
    tf.keras.layers.Dense(1, activation='sigmoid')
])

model.compile(
    loss=tf.keras.losses.BinaryCrossentropy(),
    optimizer='adam',
    metrics=['accuracy']
)
model.summary()

callbacks = [
    EarlyStopping(patience=3, monitor='val_accuracy', restore_best_weights=True),
    ReduceLROnPlateau(patience=2, monitor='val_loss', factor=0.5, verbose=0)
]

history = model.fit(
    train_seq, train_Y,
    validation_data=(test_seq, test_Y),
    epochs=Config.EPOCHS,
    batch_size=Config.BATCH_SIZE,
    callbacks=callbacks
)

loss, acc = model.evaluate(test_seq, test_Y)
print(f"\n  ✅ Test Accuracy: {acc:.4f} | Test Loss: {loss:.4f}")

# ── 6. Save Model + Tokenizer ─────────────────────────────
print("[6/6] Saving model and tokenizer...")

model.save("models/spam_model.h5")

with open("models/tokenizer.pkl", "wb") as f:
    pickle.dump(tokenizer, f)

print("  ✅ Saved: models/spam_model.h5")
print("  ✅ Saved: models/tokenizer.pkl")
print("\n🎉 Training complete! Now run: python app.py")