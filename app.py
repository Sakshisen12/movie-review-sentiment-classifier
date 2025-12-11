from flask import Flask, render_template, request
import joblib
import nltk
from nltk.corpus import stopwords
import re

nltk.download('stopwords')
stop_words = set(stopwords.words('english'))

# Load model and vectorizer
model = joblib.load('model.pkl')
vectorizer = joblib.load('vectorizer.pkl')

app = Flask(__name__)  # Must be FIRST before @app.route

def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    words = text.split()
    words = [w for w in words if w not in stop_words]
    return ' '.join(words)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    review = request.form['review']
    cleaned = preprocess_text(review)
    vect = vectorizer.transform([cleaned])
    prediction = model.predict(vect)[0]
    return render_template('index.html', review=review, prediction=prediction)

if __name__ == '__main__':
    app.run(debug=True)
