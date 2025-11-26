
from flask import Flask, render_template, request, jsonify
from flask_cors import CORS
import joblib

app = Flask(__name__, template_folder='templates')
CORS(app)

# Load model and vectorizer
model = joblib.load('model/model.pkl')
vectorizer = joblib.load('model/vectorizer.pkl')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/analyze', methods=['POST'])
def analyze():
    try:
        data = request.get_json(force=True)
        content = data.get('content', '').strip()

        if not content:
            return jsonify({'error': 'Email content is empty'}), 400

        vectorized_input = vectorizer.transform([content])
        prediction = model.predict(vectorized_input)[0]
        prob = model.predict_proba(vectorized_input)[0]
        confidence = round(prob[prediction] * 100, 2)

        is_spam = prediction == 1
        spam_keywords = ['free', 'win', 'click', 'offer', 'money', 'urgent']
        found_keywords = [word for word in content.lower().split() if word in spam_keywords]

        return jsonify({
            'is_spam': int(is_spam),
            'confidence': confidence,
            'keywords': found_keywords
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True)
