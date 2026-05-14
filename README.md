# 📧 Spam Email Detector

A machine learning web application that classifies emails as **Spam** or **Ham (Not Spam)** 
using a deep learning model built with TensorFlow LSTM, served via a Flask web interface.

---

## 🧠 How It Works

1. User pastes email text into the web interface
2. Text is cleaned — punctuation removed, stopwords filtered
3. Cleaned text is tokenized and padded to fixed length
4. LSTM model predicts Spam or Ham with confidence score
5. Result is displayed instantly on the UI

---

## ✨ Features

- 🔍 Real-time spam detection via browser
- 🧹 Automatic text preprocessing (stopwords, punctuation)
- 📊 Confidence score shown with every prediction
- ⚡ Fast inference using saved TensorFlow model
- 🌐 Clean web UI built with Flask + Vanilla JS
- 💾 Model trained once, reused every time

---

## 🛠️ Tech Stack

| Layer        | Technology              |
|--------------|-------------------------|
| Model        | TensorFlow + Keras LSTM |
| Backend      | Flask (Python)          |
| Frontend     | HTML + CSS + JavaScript |
| NLP          | NLTK (stopwords)        |
| Data         | Pandas + NumPy          |
| Persistence  | Pickle + H5 format      |

---

## 📁 Project Structure