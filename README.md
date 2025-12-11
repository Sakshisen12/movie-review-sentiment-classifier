# Sentiment Analysis Web App (Flask + Machine Learning)

This project is a **web-based Sentiment Analysis Application** built using **Flask**, **Python**, and a **Machine Learning model** trained to classify text as *Positive* or *Negative*.  
Users can enter a review in the web interface, and the model predicts the sentiment in real time.

---

## 🚀 Features
- ✔ Real-time sentiment prediction  
- ✔ Clean Flask-based web interface  
- ✔ Preprocessing: stopword removal, lowercasing, regex cleaning  
- ✔ ML model trained and saved using `joblib`  
- ✔ Works with vectorizer (`vectorizer.pkl`) + model (`model.pkl`)  

---

## 📁 Project Structure
project-folder/
│
├── app.py # Flask backend
├── model.pkl # Trained ML model
├── vectorizer.pkl # TF-IDF/CountVectorizer object
├── templates/
│ └── index.html # Frontend UI
└── README.md # Documentation



---

## 🧰 Technologies Used
- **Python**
- **Flask**
- **Scikit-learn**
- **NLTK**
- **Joblib**
- **HTML (Jinja2 templates)**

---

## 🛠 Installation & Setup

### 1️⃣ Clone the Repository
```bash
git clone https://github.com/your-username/your-repo-name.git
cd your-repo-name
2️⃣ Create a Virtual Environment (Optional but recommended)
bash
Copy code
python -m venv venv
source venv/bin/activate      # Mac/Linux
venv\Scripts\activate         # Windows
3️⃣ Install Dependencies
bash
Copy code
pip install -r requirements.txt
If you don't have a requirements file, install manually:

bash
Copy code
pip install flask nltk scikit-learn joblib
4️⃣ Download NLTK Stopwords
(Already included in app.py but safe to run once)

python
Copy code
import nltk
nltk.download('stopwords')
5️⃣ Run the Flask App
bash
Copy code
python app.py
The server will start at:

cpp
Copy code
http://127.0.0.1:5000
🧠 How It Works
User enters a review in the website.

The input text is cleaned:

Lowercase

Remove punctuation

Remove stopwords

Text is converted into numerical form using vectorizer.pkl.

The ML model (model.pkl) predicts sentiment.

Result is shown on the webpage