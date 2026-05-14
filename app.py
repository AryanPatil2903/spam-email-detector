"""
Flask Web Server — Spam Email Detector
Run: python app.py
"""

from flask import Flask, render_template, request, jsonify
from src.preprocessor import clean_text
from src.model_loader import load_model_and_tokenizer
from src.predictor import predict_email
from config import Config

app = Flask(__name__)
app.config.from_object(Config)

print("Loading model...")
model, tokenizer = load_model_and_tokenizer()
print("Server ready.\n")


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    data       = request.get_json(force=True)
    email_text = data.get('email_text', '').strip()

    if not email_text:
        return jsonify({'error': 'No email text provided.'}), 400

    cleaned              = clean_text(email_text)
    label, confidence    = predict_email(model, tokenizer, cleaned,
                                         max_len=Config.MAX_SEQ_LEN)

    return jsonify({
        'label'     : label,               # "Spam" or "Ham"
        'confidence': round(confidence * 100, 2),
        'cleaned'   : cleaned
    })


@app.route('/health')
def health():
    return jsonify({'status': 'ok'})


if __name__ == '__main__':
    app.run(host=Config.HOST, port=Config.PORT, debug=Config.DEBUG)