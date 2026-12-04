

import re
import sys

import joblib
import nltk
import pandas as pd
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC

DATA_FILE = "IMDB Dataset.csv"

nltk.download("stopwords", quiet=True)
stop_words = set(stopwords.words("english"))


def preprocess_text(text):
    # Must stay identical to preprocess_text() in app.py
    text = text.lower()
    text = re.sub(r"[^a-zA-Z\s]", "", text)
    words = [w for w in text.split() if w not in stop_words]
    return " ".join(words)


def main():
    try:
        df = pd.read_csv(DATA_FILE)
    except FileNotFoundError:
        sys.exit(f"Could not find '{DATA_FILE}'. Download it from Kaggle and put it next to this file.")

    print(f"Dataset size: {len(df)} reviews")
    print(df["sentiment"].value_counts().to_string(), "\n")

    df["clean"] = df["review"].apply(preprocess_text)

    X_train, X_test, y_train, y_test = train_test_split(
        df["clean"], df["sentiment"], test_size=0.2, random_state=42, stratify=df["sentiment"]
    )
    print(f"Train: {len(X_train)} | Test: {len(X_test)}\n")

    vectorizer = TfidfVectorizer(max_features=5000)
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Multinomial Naive Bayes": MultinomialNB(),
        "Linear SVM": LinearSVC(),
    }

    results = {}
    for name, model in models.items():
        model.fit(X_train_vec, y_train)
        preds = model.predict(X_test_vec)
        acc = accuracy_score(y_test, preds)
        f1 = f1_score(y_test, preds, pos_label="positive")
        results[name] = (acc, f1, model, preds)
        print(f"{name:25s} accuracy = {acc:.4f} | F1 = {f1:.4f}")

    best_name = max(results, key=lambda k: results[k][0])
    acc, f1, best_model, best_preds = results[best_name]

    print(f"\nBest model: {best_name}")
    print(classification_report(y_test, best_preds))
    print("Confusion matrix (rows = true, cols = predicted; order: negative, positive):")
    print(confusion_matrix(y_test, best_preds, labels=["negative", "positive"]))

    joblib.dump(best_model, "model.pkl")
    joblib.dump(vectorizer, "vectorizer.pkl")
    print("\nSaved model.pkl and vectorizer.pkl")
    


if __name__ == "__main__":
    main()
