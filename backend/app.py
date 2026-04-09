from flask import Flask, request, jsonify
from flask_cors import CORS
import json
from sms_model import SMSModel
from news_model import NewsModel

app = Flask(__name__)
CORS(app)

sms_model = SMSModel()
news_model = NewsModel()

@app.route('/train', methods=['POST'])
def train():
    data = request.json
    dataset = data.get('dataset')
    if dataset == 'sms':
        result = sms_model.train()
    elif dataset == 'news':
        result = news_model.train()
    else:
        return jsonify({'error': 'Unknown dataset'}), 400
    return jsonify(result)

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    dataset = data.get('dataset')
    text = data.get('text', '')
    if dataset == 'sms':
        result = sms_model.predict(text)
    elif dataset == 'news':
        result = news_model.predict(text)
    else:
        return jsonify({'error': 'Unknown dataset'}), 400
    return jsonify(result)

if __name__ == '__main__':
    app.run(debug=True, port=5000)
