# Movie Review Sentiment Classifier

A web app that reads a movie review and predicts whether it is **positive** or **negative**.
Built with Python, scikit-learn and Flask.

## Results

Trained on the IMDB 50K Movie Reviews dataset (80% train / 20% test).

| Model | Accuracy | F1 |
|---|---|---|
| Logistic Regression | XX.X% | XX.X% |
| Multinomial Naive Bayes | XX.X% | XX.X% |
| Linear SVM | XX.X% | XX.X% |

(Replace XX.X with the numbers printed by `train_model.py`.)

## How it works

1. Clean the text: lowercase, remove symbols and numbers, remove stopwords.
2. Turn text into numbers with TF-IDF (top 5000 words).
3. A trained classifier predicts the sentiment.
4. Flask shows the result on a web page.

## Run it on your computer

```bash
git clone https://github.com/Sakshisen12/movie-review-sentiment-classifier.git
cd movie-review-sentiment-classifier
pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:5000 in your browser.

## Train the model again

1. Download `IMDB Dataset.csv` from Kaggle (50K Movie Reviews) and put it in this folder.
2. Run:

```bash
python train_model.py
```

This compares three models, prints the results, and saves the best one as `model.pkl` and `vectorizer.pkl`.

## Files

- `app.py` - Flask web app
- `train_model.py` - trains and compares models
- `templates/index.html` - web page
- `model.pkl`, `vectorizer.pkl` - saved model and TF-IDF vectorizer

## Tech

Python, Flask, scikit-learn, NLTK, pandas, joblib
