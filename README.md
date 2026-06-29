# 📧 AI Spam Email Classifier

A Machine Learning-based web application that classifies SMS or Email messages as **Spam** or **Not Spam** using Natural Language Processing (NLP) and the Multinomial Naive Bayes algorithm.

---

## 🚀 Features

- Detects Spam and Non-Spam messages
- User-friendly Streamlit interface
- Real-time prediction
- Displays prediction confidence
- Built using Machine Learning and NLP
- Clean and responsive UI

---

## 🛠️ Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Streamlit
- Joblib
- TF-IDF Vectorizer
- Multinomial Naive Bayes

---

## 📂 Project Structure

```
Spam-Email-Classifier/
│
├── dataset/
│   └── spam.csv
│
├── model/
│   ├── model.pkl
│   └── vectorizer.pkl
│
├── screenshots/
│   ├── home.png
│   ├── spam_prediction.png
│   └── not_spam_prediction.png
│
├── app.py
├── train_model.py
├── requirements.txt
└── README.md
```

---

## 📸 Screenshots

### 🏠 Home Page

![Home](screenshots/home.png)

---

### 🚨 Spam Prediction

![Spam](screenshots/spam_prediction.png)

---

### ✅ Not Spam Prediction

![Not Spam](screenshots/not_spam_prediction.png)

---

## ⚙️ Installation

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/Spam-Email-Classifier.git
```

Go to the project folder:

```bash
cd Spam-Email-Classifier
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
python3 -m streamlit run app.py
```

---

## 📊 Machine Learning Model

- Algorithm: Multinomial Naive Bayes
- Feature Extraction: TF-IDF Vectorizer
- Dataset Size: 5,572 SMS Messages
- Accuracy: **96.86%**

---

## 📈 Future Improvements

- Email file upload
- Multiple language support
- Deep Learning model
- BERT Transformer
- Dark Mode
- User Authentication
- Cloud Deployment

---

## 👨‍💻 Developer

**Anmol Rupak**

Machine Learning Internship Project

---

## ⭐ If you like this project

Please give this repository a ⭐ on GitHub.