import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report

# Read CSV using latin-1 encoding
df = pd.read_csv("dataset/spam.csv", encoding="latin-1")

# Keep only the first two columns
df = df.iloc[:, :2]

# Rename columns
df.columns = ["label", "message"]

print("First 5 rows:")
print(df.head())

# Convert labels to numbers
df["label"] = df["label"].map({"ham": 0, "spam": 1})

# Features and target
X = df["message"]
y = df["label"]

# Convert text to numerical vectors
vectorizer = TfidfVectorizer(stop_words="english")
X = vectorizer.fit_transform(X)

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = MultinomialNB()
model.fit(X_train, y_train)

# Test model
predictions = model.predict(X_test)

print("\nAccuracy:", accuracy_score(y_test, predictions))
print("\nClassification Report:")
print(classification_report(y_test, predictions))

# Save model
joblib.dump(model, "model/model.pkl")
joblib.dump(vectorizer, "model/vectorizer.pkl")

print("\n✅ Model saved successfully!")